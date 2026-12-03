#!/usr/bin/env python3
"""OSDI v14 Final-Callback G0 Verification + Fair Same-Prefix/Same-Trigger G3/G4/G5 Serving.

Directly satisfies G0, G3, G4, G5 from paper/osdi/STRONG_ACCEPT_METRICS_20261129.md:
1. G0 (Real Continuation Concurrency + Exclusive Winner Storage):
   - Uses natural long-output + mixed short-output cases (natural EOS, official limits,
     no artificial padding) so requests genuinely cross verification prefix h and reach
     achieved active concurrency 1/4/8/16 in ContinuousBatchPool.
   - Verifies >=1,000 final QCC/Selective requests token-for-token against serial (B=1)
     references with zero unexplained diffs on deterministic path.
   - Fixes winner extraction (.contiguous().clone()) and verifies exclusive GPU storage
     (untyped_storage().nbytes() == tensor bytes, distinct data_ptr from batched scratch)
     plus dense/reference/loser release timestamps.
2. G3/G4/G5 (Same-Prefix & Same-Trigger Fair Serving):
   - Zero per-request gc.collect()/empty_cache() across ALL arms.
   - Residual-Selective and Replay-Selective share IDENTICAL trigger policy, prefix length h,
     candidate pool, verify_topk, and uniform prompt budget.
   - Includes BOTH native (1-token return) and same-prefix (h-token return without reference
     search) controls for Static and Native SnapKV at their calibrated quality-matched budgets.
   - Records full memory hierarchy (live KV, allocated, reserved, compile peak, NVML peak),
     achieved continued residents, compile breakdown, and paired ratio + abs-diff 95% CIs.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import socket
import sys
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from transformers import DynamicCache


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def atomic_write(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def doc_split(context_text: str, calib_frac: float = 0.30) -> str:
    h = int(hashlib.sha256(context_text.encode("utf-8")).hexdigest()[:8], 16) / float(0xFFFFFFFF)
    return "calib" if h < calib_frac else "test"


def batched_prefix_verify_exclusive(
    model,
    dense: DynamicCache,
    cand_indices_list: list[list[torch.Tensor]],
    first_logit: torch.Tensor,
    length: int,
    h: int,
    eos: set[int],
    fw: tuple,
    ref_tokens: list[int],
    g,
) -> tuple[int, int, tuple[DynamicCache, list[int]] | None, dict]:
    """Verify K candidates in ONE batched B=K forward pass of h-1 steps.
    Clones winner cache to guarantee exclusive GPU storage and verifies zero aliasing.
    """
    K = len(cand_indices_list)
    if K == 0:
        return -1, -1, None, {"winner_storage_exclusive_ok": True}
    device = model.device
    first_tok = int(first_logit.argmax().item())
    n_layers = len(dense.layers)

    batched = DynamicCache()
    for li in range(n_layers):
        k_src = dense.layers[li].keys.expand(K, -1, -1, -1)
        v_src = dense.layers[li].values.expand(K, -1, -1, -1)
        idx_k = torch.stack([ci[li].to(device) for ci in cand_indices_list], dim=0)
        ek = idx_k.unsqueeze(-1).expand(-1, -1, -1, k_src.shape[-1])
        batched.update(k_src.gather(2, ek).contiguous(), v_src.gather(2, ek).contiguous(), li)

    tok_seqs = [[first_tok] for _ in range(K)]
    alive = [first_tok not in eos for _ in range(K)]
    for step in range(h - 1):
        if not any(alive):
            break
        cur_toks = torch.tensor([[s[-1]] for s in tok_seqs], device=device, dtype=torch.long)
        pos_ids = torch.full((K, 1), length + step, device=device, dtype=torch.long)
        mask = torch.ones((K, batched.get_seq_length() + 1), device=device, dtype=torch.long)
        call = dict(past_key_values=batched, attention_mask=mask, position_ids=pos_ids, use_cache=True)
        if "cache_position" in fw:
            call["cache_position"] = torch.tensor([length + step], device=device, dtype=torch.long)
        out = model(cur_toks, **call)
        nxt = out.logits[:, -1].argmax(dim=-1).tolist()
        del out, cur_toks, pos_ids, mask, call
        for k_i in range(K):
            if alive[k_i]:
                tok_seqs[k_i].append(int(nxt[k_i]))
                if nxt[k_i] in eos:
                    alive[k_i] = False

    best_k = 0
    best_m = -1
    for k_i in range(K):
        m, _ = g.c1lib.prefix_agreement(tok_seqs[k_i], ref_tokens)
        if m > best_m:
            best_m = m
            best_k = k_i

    win_kv_len = cand_indices_list[best_k][0].shape[1] + len(tok_seqs[best_k]) - 1
    win_cache = DynamicCache()
    exclusive_ok = True
    win_storage_bytes = 0
    win_tensor_bytes = 0
    for li in range(n_layers):
        b_k_ptr = batched.layers[li].keys.untyped_storage().data_ptr()
        b_v_ptr = batched.layers[li].values.untyped_storage().data_ptr()
        wk = batched.layers[li].keys[best_k:best_k + 1, :, :win_kv_len, :].contiguous().clone()
        wv = batched.layers[li].values[best_k:best_k + 1, :, :win_kv_len, :].contiguous().clone()
        wk_tb = wk.numel() * wk.element_size()
        wv_tb = wv.numel() * wv.element_size()
        wk_sb = wk.untyped_storage().nbytes()
        wv_sb = wv.untyped_storage().nbytes()
        win_tensor_bytes += wk_tb + wv_tb
        win_storage_bytes += wk_sb + wv_sb
        if wk_sb != wk_tb or wv_sb != wv_tb or wk.untyped_storage().data_ptr() == b_k_ptr or wv.untyped_storage().data_ptr() == b_v_ptr:
            exclusive_ok = False
        win_cache.update(wk, wv, li)
        batched.layers[li].keys = None
        batched.layers[li].values = None
    del batched
    meta = {
        "winner_storage_exclusive_ok": exclusive_ok,
        "winner_tensor_bytes": int(win_tensor_bytes),
        "winner_storage_bytes": int(win_storage_bytes),
    }
    return best_k, int(best_m), (win_cache, tok_seqs[best_k]), meta


def compile_unified_v14(
    g,
    runtime,
    g1mod,
    transform_fn,
    model,
    tokenizer,
    ctx: dict,
    record: dict,
    arm_args,
    arm_cfg,
    base_mode: str,
    count: int,
    eos: set[int],
    fw: tuple,
    mapping: dict,
    ref_tokens_h: int = 8,
    n_plans: int = 64,
    verify_topk: int = 1,
    replay_chunk: int = 32,
    trigger_policy: str = "half_mismatch",
):
    """Unified zero-GC compiler callback for ALL v14 arms:
    base_mode in {
      'full',
      'snapkv_native', 'snapkv_prefix',
      'static_native', 'static_prefix',
      'residual_selective', 'replay_selective', 'replay_refined'
    }.
    """
    ids = ctx["ids"].to(model.device)
    length = int(ids.shape[1])
    h = min(ref_tokens_h, count)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    stages: dict[str, Any] = {
        "search_invoked": False,
        "accepted": False,
        "winner_storage_exclusive_ok": True,
    }

    with g.fixed_rope_length(model, length):
        statistics = None
        if base_mode == "residual_selective":
            from residual_estimate import ForwardStatistics
            statistics = ForwardStatistics(model).start()

        dense, first, obs = g.prefill_capture(model, ids, arm_cfg.observation_window, arm_cfg.prefill_chunk)
        if statistics is not None:
            statistics.phase = None
        first = first.clone()
        torch.cuda.synchronize()
        t_prefill = time.perf_counter()
        stages["prefill_s"] = t_prefill - t0
        dense_state = g1mod.exact_cache_state_bytes(dense)

        if base_mode == "full":
            cursor = runtime.start(g, model, dense, first[0, -1], length, 1, eos, fw)
            committed_bytes = dense_state["total_persistent_bytes"]
            stages["select_s"] = 0.0
            stages["replay_s"] = 0.0
            del obs, dense
            stages["dense_release_s"] = time.perf_counter() - t0
        elif base_mode in ("snapkv_native", "snapkv_prefix"):
            t_s0 = time.perf_counter()
            indices = g.snapkv_gqa_indices(
                model, obs, dense, length, capacity=arm_args.budget,
                window=arm_args.snapkv_window, kernel=arm_args.snapkv_kernel,
                pooling=arm_args.snapkv_pooling, aggregate=arm_args.snapkv_gqa_aggregate,
            )
            cache = g1mod.gather_exact_dense(dense, indices)
            committed_bytes = g1mod.exact_cache_state_bytes(cache)["total_persistent_bytes"]
            del obs, dense, indices
            stages["dense_release_s"] = time.perf_counter() - t0
            torch.cuda.synchronize()
            stages["select_s"] = time.perf_counter() - t_s0
            stages["replay_s"] = 0.0
            ret_steps = h if base_mode == "snapkv_prefix" else 1
            cursor = runtime.start(g, model, cache, first[0, -1], length, ret_steps, eos, fw)
        else:
            t_s0 = time.perf_counter()
            scores = g.observation_scores(model, obs, dense, length, arm_cfg)
            prompt_text = tokenizer.decode(ids[0].tolist(), skip_special_tokens=False)
            anchors = g.lexical_anchors(tokenizer, prompt_text, arm_cfg)
            forced_list = g._forced_positions(length, arm_cfg)
            transformed = [transform_fn(sc, length, arm_cfg) for sc in scores]
            target = min(arm_args.budget, length)
            static_idx = g1mod.select_uniform_indices(transformed, target, anchors, forced_list)
            static_cache = g1mod.gather_exact_dense(dense, static_idx)
            committed_bytes = g1mod.exact_cache_state_bytes(static_cache)["total_persistent_bytes"]
            torch.cuda.synchronize()
            stages["select_s"] = time.perf_counter() - t_s0

            if base_mode in ("static_native", "static_prefix"):
                del obs, dense, scores, transformed, static_idx
                stages["dense_release_s"] = time.perf_counter() - t0
                stages["replay_s"] = 0.0
                ret_steps = h if base_mode == "static_prefix" else 1
                cursor = runtime.start(g, model, static_cache, first[0, -1], length, ret_steps, eos, fw)
            elif base_mode in ("residual_selective", "replay_selective", "replay_refined") and length > arm_args.replay_suffix and target > arm_args.replay_suffix:
                t_r0 = time.perf_counter()
                ref_dense = DynamicCache()
                for li, layer in enumerate(dense.layers):
                    ref_dense.update(layer.keys[:, :, :length, :].clone(), layer.values[:, :, :length, :].clone(), li)
                if statistics is not None:
                    statistics.phase = "reference"
                reference = runtime.start(g, model, ref_dense, first[0, -1], length, h, eos, fw)
                if statistics is not None:
                    statistics.stop()

                cursor = runtime.start(g, model, static_cache, first[0, -1], length, h, eos, fw)
                base_matches, ref_len = g.c1lib.prefix_agreement(cursor.tokens, reference.tokens)

                # Identical Selective trigger for BOTH residual_selective and replay_selective!
                if base_mode == "replay_refined" or trigger_policy == "strict_mismatch":
                    do_search = (base_matches < ref_len)
                else:
                    do_search = (base_matches < ref_len) and (base_matches <= ref_len // 2)

                stages["search_invoked"] = do_search
                if do_search:
                    r = int(arm_args.replay_suffix)
                    mandatory_pins = g.c1lib.pinned_context(anchors, forced_list, length, target)
                    cap_room = max(0, target - len(mandatory_pins))
                    page_sizes = [int(m) for m in arm_args.plan_page_sizes if 0 < int(m) <= cap_room] or [max(1, min(16, cap_room))]
                    c1args = SimpleNamespace(
                        budget=target, attn_budget=max(64, target - arm_cfg.lex_cap),
                        lex_cap=arm_cfg.lex_cap, replay_suffix=r,
                        replay_prefix=h, replay_chunk=replay_chunk, ref_tokens=h,
                        accept_mode="ref-prefix", replay_ratio_beta=0.6,
                        plan_tie_epsilon=0.0, plan_tie_epsilon_mode="abs",
                        replay_dtype="auto", plans=n_plans, plan_page_sizes=page_sizes,
                        seed=int(arm_args.seed), score_dtype=str(arm_args.score_dtype),
                        page_score_quantum=float(arm_args.page_score_quantum),
                        candidate_mode="single", swap_only_arm=False,
                    )
                    plan_seed = int.from_bytes(
                        hashlib.sha256(f"{int(arm_args.seed)}|{record['dataset']}|{record.get('_id')}".encode()).digest()[:8],
                        "big",
                    )
                    tops = [torch.topk(t, target, dim=-1).indices for t in transformed]
                    g.c1lib._SELECTION_CONTEXT["anchors"] = list(anchors)
                    g.c1lib._SELECTION_CONTEXT["forced"] = list(forced_list)
                    base_union = torch.zeros(length, dtype=torch.bool, device=model.device)
                    for li_idx in static_idx:
                        base_union[li_idx.reshape(-1)] = True
                    plans = g.c1lib.build_plan_pages(
                        prompt_text, ids, scores, tokenizer, arm_cfg, c1args,
                        random.Random(plan_seed), anchors, forced_list, base_union, page_sizes=page_sizes,
                    )
                    extras_list = [pl["positions"] for pl in plans]

                    estimator = None
                    ranker_name = "replay_kl"
                    if base_mode == "residual_selective":
                        from residual_estimate import Estimate
                        estimator = Estimate(g, model, ref_dense, statistics, reference.logits, length)
                        ranker_name = "residual"

                    cand_scores = g1mod.score_candidates_v14(
                        ranker_name, g, model, dense, transformed, tops, extras_list,
                        length, target, reference.tokens, reference.logits,
                        replay_chunk, model.device, estimator=estimator, skip_step0=True,
                    )
                    order = sorted(range(len(cand_scores)), key=lambda i: (cand_scores[i], i))
                    top_k_ids = order[:verify_topk]
                    cand_indices_list = [
                        g1mod.select_uniform_indices(transformed, target, anchors, forced_list, extras_list[cid])
                        for cid in top_k_ids
                    ]
                    best_k, best_m, win_pair, win_meta = batched_prefix_verify_exclusive(
                        model, dense, cand_indices_list, first[0, -1], length, h, eos, fw, reference.tokens, g
                    )
                    stages["winner_storage_exclusive_ok"] = win_meta["winner_storage_exclusive_ok"]
                    stages["loser_release_s"] = time.perf_counter() - t0
                    if best_m > base_matches and win_pair is not None:
                        win_cache, win_toks = win_pair
                        cursor.cache = None
                        cursor = runtime.Cursor(win_cache, win_toks, [])
                        stages["accepted"] = True
                    elif win_pair is not None:
                        win_pair[0].layers.clear()
                    del win_pair, estimator, cand_indices_list
                del ref_dense, reference
                stages["ref_release_s"] = time.perf_counter() - t0
                del obs, dense, scores, transformed, static_idx
                stages["dense_release_s"] = time.perf_counter() - t0
                torch.cuda.synchronize()
                stages["replay_s"] = time.perf_counter() - t_r0
            else:
                if statistics is not None:
                    statistics.stop()
                del obs, dense, scores, transformed, static_idx
                stages["dense_release_s"] = time.perf_counter() - t0
                stages["replay_s"] = 0.0
                cursor = runtime.start(g, model, static_cache, first[0, -1], length, 1, eos, fw)

    torch.cuda.synchronize()
    stages["first_emittable_s"] = time.perf_counter() - t0
    stages["prompt_kv_bytes"] = committed_bytes
    stages["peak_allocated_bytes"] = int(torch.cuda.max_memory_allocated())
    stages["peak_reserved_bytes"] = int(torch.cuda.max_memory_reserved())
    return cursor, stages


def paired_stats(vals_a: list[float], vals_b: list[float], n_boot: int = 10000, seed: int = 20261130) -> dict:
    a = np.array(vals_a, dtype=np.float64)
    b = np.array(vals_b, dtype=np.float64)
    if len(a) == 0:
        return {}
    obs_diff = float(np.mean(a - b))
    obs_ratio = float(np.mean(a) / np.mean(b)) if np.mean(b) > 0 else None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    ba = a[idx].mean(axis=1)
    bb = b[idx].mean(axis=1)
    diffs = ba - bb
    d_lo, d_hi = np.percentile(diffs, [2.5, 97.5])
    out: dict[str, Any] = {
        "mean_a": round(float(np.mean(a)), 4),
        "mean_b": round(float(np.mean(b)), 4),
        "abs_diff": round(obs_diff, 4),
        "abs_diff_ci95": [round(float(d_lo), 4), round(float(d_hi), 4)],
    }
    valid = bb > 0
    out["ratio_zero_denom_draws"] = int((~valid).sum())
    if obs_ratio is not None and valid.any():
        ratios = ba[valid] / bb[valid]
        r_lo, r_hi = np.percentile(ratios, [2.5, 97.5])
        out["ratio"] = round(obs_ratio, 4)
        out["ratio_ci95"] = [round(float(r_lo), 4), round(float(r_hi), 4)]
    return out


def run_g0_real_concurrency(g, runtime, g1mod, svc, transform_fn, model, tokenizer, cases, args, cfg, eos, fw, mapping, opt):
    """G0: >=1,000 final QCC/Selective requests verified token-for-token against serial
    references, achieving REAL continuation concurrency 1/4/8/16 on natural long+short cases."""
    if torch.cuda.is_available():
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)

    modes = ["replay_selective", "replay_refined"]
    concurrencies = [1, 4, 8, 16]
    n_cells = len(modes) * len(concurrencies)
    per_cell_target = max(len(cases), (opt.g0_target_requests + n_cells - 1) // n_cells)

    serial_refs: dict[tuple[str, int], list[int]] = {}
    t0 = time.perf_counter()
    with torch.inference_mode():
        for mode in modes:
            for ci, case in enumerate(cases):
                cur, _ = compile_unified_v14(
                    g, runtime, g1mod, transform_fn, model, tokenizer,
                    case["ctx"], case["record"], args, cfg, mode, case["limit"], eos, fw, mapping,
                    ref_tokens_h=opt.ref_tokens, n_plans=opt.plans, verify_topk=opt.verify_topk,
                    replay_chunk=opt.replay_chunk, trigger_policy=opt.trigger_policy,
                )
                runtime.advance(g, model, cur, case["ctx"]["prompt_tokens"], case["limit"], eos, fw)
                serial_refs[(mode, ci)] = list(cur.tokens)
                cur.cache = None
                del cur
    serial_s = time.perf_counter() - t0

    num_layers = model.config.num_hidden_layers
    scalar_bytes = next(model.parameters()).element_size()
    slot_bytes = 2 * num_layers * model.config.num_key_value_heads * (model.config.hidden_size // model.config.num_attention_heads) * scalar_bytes

    cells = []
    total_v = total_ok = total_diff = total_crossed = 0
    all_storage_exclusive = True
    mismatches = []

    with torch.inference_mode():
        for mode in modes:
            for conc in concurrencies:
                rng = random.Random(20261130 + conc * 97 + (0 if mode == "replay_selective" else 503))
                sched = [i % len(cases) for i in range(per_cell_target)]
                rng.shuffle(sched)
                pool = svc.ContinuousBatchPool(num_layers, model.device)
                ptr = 0
                completed = []
                peak_active = reentry = early_eos = crossed_prefix = 0
                ever_rel = False
                cell_excl_ok = True
                ct0 = time.perf_counter()

                while ptr < len(sched) or len(pool) > 0:
                    admit = []
                    while ptr < len(sched) and (len(pool) + len(admit)) < conc:
                        ci = sched[ptr]
                        case = cases[ci]
                        cur, setup = compile_unified_v14(
                            g, runtime, g1mod, transform_fn, model, tokenizer,
                            case["ctx"], case["record"], args, cfg, mode, case["limit"], eos, fw, mapping,
                            ref_tokens_h=opt.ref_tokens, n_plans=opt.plans, verify_topk=opt.verify_topk,
                            replay_chunk=opt.replay_chunk, trigger_policy=opt.trigger_policy,
                        )
                        if not setup.get("winner_storage_exclusive_ok", True):
                            cell_excl_ok = False
                            all_storage_exclusive = False
                        now = time.perf_counter() - ct0
                        if ever_rel:
                            reentry += 1
                        if cur.tokens[-1] in eos or len(cur.tokens) >= case["limit"]:
                            if cur.tokens[-1] in eos and len(cur.tokens) < case["limit"]:
                                early_eos += 1
                            completed.append((ci, list(cur.tokens)))
                            cur.cache = None
                            ever_rel = True
                        else:
                            crossed_prefix += 1
                            need = (cur.cache.get_seq_length() + case["limit"]) * slot_bytes
                            admit.append(svc.ActiveRequest(
                                req_idx=ptr, row_id=ci, prompt_len=case["ctx"]["prompt_tokens"],
                                kv_len=cur.cache.get_seq_length(), tokens=list(cur.tokens),
                                output_limit=case["limit"], reservation_bytes=need,
                                arrival_s=0.0, admit_s=now, ttft_s=now, setup=setup, cache=cur.cache,
                            ))
                        ptr += 1
                    if admit:
                        pool.add_requests(admit)
                        peak_active = max(peak_active, len(pool))
                    if len(pool) > 0:
                        fin = pool.step(model, eos, fw, lambda: time.perf_counter() - ct0)
                        if fin:
                            ever_rel = True
                            for r in fin:
                                if r.tokens[-1] in eos and len(r.tokens) < r.output_limit:
                                    early_eos += 1
                                completed.append((r.row_id, list(r.tokens)))

                ok = diff = 0
                for ci, toks in completed:
                    if toks == serial_refs[(mode, ci)]:
                        ok += 1
                    else:
                        diff += 1
                        if len(mismatches) < 10:
                            mismatches.append({"mode": mode, "conc": conc, "case": ci})
                total_v += len(completed)
                total_ok += ok
                total_diff += diff
                total_crossed += crossed_prefix
                cells.append({
                    "mode": mode, "target_concurrency": conc, "n": len(completed),
                    "exact": ok, "diff": diff,
                    "achieved_peak_active": peak_active,
                    "crossed_prefix_requests": crossed_prefix,
                    "early_eos": early_eos, "reentry": reentry,
                    "winner_storage_exclusive_ok": cell_excl_ok,
                    "wall_s": round(time.perf_counter() - ct0, 2),
                })
                print(
                    f"[G0] {mode:18s} conc={conc:2d} | n={len(completed):3d} exact={ok:3d} diff={diff} "
                    f"achieved_peak_active={peak_active:2d} crossed={crossed_prefix:3d} "
                    f"early_eos={early_eos:3d} reentry={reentry:3d} excl={cell_excl_ok}",
                    flush=True,
                )
                gc.collect()
                torch.cuda.empty_cache()

    achieved_all_conc = all(c["achieved_peak_active"] >= c["target_concurrency"] for c in cells)
    report = {
        "schema": "osdi-v14-g0-real-concurrency",
        "driver_sha256": sha256_file(Path(__file__)),
        "model": opt.model,
        "ref_tokens": opt.ref_tokens, "plans": opt.plans, "verify_topk": opt.verify_topk,
        "trigger_policy": opt.trigger_policy,
        "unique_cases": len(cases),
        "prompt_lengths": sorted({c["ctx"]["prompt_tokens"] for c in cases}),
        "serial_output_lengths": sorted({len(v) for v in serial_refs.values()}),
        "serial_s": round(serial_s, 2),
        "total_verified": total_v,
        "total_exact": total_ok,
        "total_diff": total_diff,
        "total_crossed_prefix": total_crossed,
        "achieved_all_target_concurrencies": achieved_all_conc,
        "winner_storage_exclusive_all_ok": all_storage_exclusive,
        "pass_g0": (total_v >= opt.g0_target_requests and total_diff == 0 and achieved_all_conc and all_storage_exclusive),
        "cells": cells,
        "mismatches": mismatches,
    }
    atomic_write(opt.out, report)
    print("G0 v14 COMPLETE:", json.dumps(
        {k: report[k] for k in ("pass_g0", "total_verified", "total_exact", "total_diff",
                                "total_crossed_prefix", "achieved_all_target_concurrencies",
                                "winner_storage_exclusive_all_ok")},
        indent=2,
    ), flush=True)


def run_fair_serving_v14(g, runtime, g1mod, svc, transform_fn, model, tokenizer, cases, base_args, base_cfg, eos, fw, mapping, opt):
    """G3/G4/G5: Unified-cleanup fair serving with same-prefix & same-trigger controls."""
    from run_slo_serving import generate_frozen_traces
    pool_bytes = int(opt.pool_gib * (2 ** 30))

    arm_specs = []
    for item in opt.arm_specs:
        label, bmode, b_str = item.split(":")
        arm_specs.append((label, bmode, int(b_str)))

    def make_cb(bmode: str):
        def _cb(g_m, mdl, tok, ctx, rec, a_args, a_cfg, _mode, count, eos_i, fw_k, m_d):
            return compile_unified_v14(
                g_m, runtime, g1mod, transform_fn, mdl, tok, ctx, rec, a_args, a_cfg,
                bmode, count, eos_i, fw_k, m_d,
                ref_tokens_h=opt.ref_tokens, n_plans=opt.plans,
                verify_topk=opt.verify_topk, replay_chunk=opt.replay_chunk,
                trigger_policy=opt.trigger_policy,
            )
        return _cb

    # 1. Calibrate SLO thresholds from ten-request Full calibration
    calib_events = [{"req_id": i, "case_idx": i % len(cases), "arrival_s": i * 2.0} for i in range(min(10, len(cases)))]
    calib_full = svc.serve_trace(
        g, runtime, model, tokenizer, cases, calib_events, base_args, base_cfg,
        "full", eos, fw, mapping, pool_bytes=pool_bytes, max_batch=opt.max_batch,
        gpu_index=opt.gpu_index, extra_compile_fn=make_cb("full"),
    )
    base_ttft = max(0.5, calib_full["ttft_p95_s"])
    base_e2e = max(2.0, calib_full["e2e_p95_s"])
    slo_tiers = {
        "tight": {"ttft_s": round(base_ttft * 1.5, 3), "e2e_s": round(base_e2e * 1.5, 3)},
        "medium": {"ttft_s": round(base_ttft * 2.5, 3), "e2e_s": round(base_e2e * 2.5, 3)},
        "loose": {"ttft_s": round(base_ttft * 4.0, 3), "e2e_s": round(base_e2e * 4.0, 3)},
    }
    print("FROZEN SLO TIERS:", json.dumps(slo_tiers), flush=True)

    traces = generate_frozen_traces(len(cases), opt.n_traces, opt.reqs_per_trace, opt.rates_rps)
    trace_results = []

    for t_idx, tr in enumerate(traces):
        ordered = arm_specs[t_idx % len(arm_specs):] + arm_specs[:t_idx % len(arm_specs)]
        tr_out = {"trace_id": tr["trace_id"], "rate_rps": tr["rate_rps"], "bursty": tr["bursty"], "arms": {}}
        for label, bmode, budget in ordered:
            if budget > 0:
                lex_cap = int(round(budget * opt.anchor_ratio))
                attn_b = max(64, budget - lex_cap)
                arm_args = g.parse_args([
                    "--model", opt.model, "--cache-dir", opt.cache_dir, "--out", str(opt.out),
                    "--limit", str(opt.scan_limit), "--max-input-tokens", str(opt.max_input),
                    "--prefill-chunk", str(opt.prefill_chunk),
                    "--budget", str(budget), "--attn-budget", str(attn_b), "--lex-cap", str(lex_cap),
                    "--dilate", str(opt.dilate), "--pool", str(opt.pool),
                    "--plan-tie-epsilon", "0",
                    "--arms", "full", "qcc768_static", "qcc768_gate", "snapkv_gqa",
                    "--tasks", *opt.tasks,
                ])
                arm_cfg, _ = g.build_configs(arm_args)
            else:
                arm_args, arm_cfg = base_args, base_cfg

            res = svc.serve_trace(
                g, runtime, model, tokenizer, cases, tr["events"], arm_args, arm_cfg,
                "full" if budget == 0 else "static", eos, fw, mapping,
                pool_bytes=pool_bytes, max_batch=opt.max_batch,
                ttft_slo_s=slo_tiers["medium"]["ttft_s"],
                e2e_slo_s=slo_tiers["medium"]["e2e_s"],
                gpu_index=opt.gpu_index, extra_compile_fn=make_cb(bmode),
            )
            ok_rows = [r for r in res["rows"] if r["status"] == "ok"]
            res["peak_reserved_bytes"] = int(torch.cuda.max_memory_reserved()) if torch.cuda.is_available() else 0
            res["mean_gen_tokens"] = round(float(np.mean([r.get("generated_tokens", 0) for r in ok_rows])), 2) if ok_rows else 0.0
            res["mean_ttft_s"] = round(float(np.mean([r.get("ttft_s", 0.0) for r in ok_rows])), 4) if ok_rows else 0.0
            res["mean_compile_s"] = round(float(np.mean([r.get("setup", {}).get("first_emittable_s", 0.0) for r in ok_rows])), 4) if ok_rows else 0.0
            res["search_invoked_rate"] = round(float(np.mean([1.0 if r.get("setup", {}).get("search_invoked", False) else 0.0 for r in ok_rows])), 4) if ok_rows else 0.0
            res["accept_rate"] = round(float(np.mean([1.0 if r.get("setup", {}).get("accepted", False) else 0.0 for r in ok_rows])), 4) if ok_rows else 0.0
            res["winner_storage_exclusive_all_ok"] = all(r.get("setup", {}).get("winner_storage_exclusive_ok", True) for r in ok_rows)
            tier_gp = {}
            for tn, th in slo_tiers.items():
                met = sum(1 for r in ok_rows if r["ttft_s"] <= th["ttft_s"] and r["e2e_s"] <= th["e2e_s"])
                tier_gp[tn] = {"slo_met": met, "goodput_req_s": round(met / max(1e-9, res["wall_s"]), 4)}
            res["tier_goodput"] = tier_gp
            tr_out["arms"][label] = {k: v for k, v in res.items() if k != "rows"}
            print(
                f"[{tr['trace_id']}] {label:20s}(B={budget:4d}) | wall={res['wall_s']:6.2f}s | "
                f"gp={res['goodput_req_s']:.3f} | res={res['peak_resident_requests']:2d} | "
                f"kv={res['peak_live_kv_bytes']/1048576:5.1f}MiB | alloc={res['peak_allocated_bytes']/1048576:6.1f}MiB | "
                f"tok={res['mean_gen_tokens']:5.1f} | score={res['mean_score_all']*100:5.2f}pt",
                flush=True,
            )
        trace_results.append(tr_out)

    labels = [x[0] for x in arm_specs]
    agg = {}
    for lb in labels:
        gp_m = [tr["arms"][lb]["tier_goodput"]["medium"]["goodput_req_s"] for tr in trace_results]
        gp_t = [tr["arms"][lb]["tier_goodput"]["tight"]["goodput_req_s"] for tr in trace_results]
        gp_l = [tr["arms"][lb]["tier_goodput"]["loose"]["goodput_req_s"] for tr in trace_results]
        agg[lb] = {
            "budget": dict((x[0], x[2]) for x in arm_specs)[lb],
            "goodput_med_mean": round(float(np.mean(gp_m)), 4),
            "goodput_med_per_trace": [round(x, 4) for x in gp_m],
            "goodput_tight_mean": round(float(np.mean(gp_t)), 4),
            "goodput_loose_mean": round(float(np.mean(gp_l)), 4),
            "throughput_mean": round(float(np.mean([tr["arms"][lb]["throughput_req_s"] for tr in trace_results])), 4),
            "peak_resident_mean": round(float(np.mean([tr["arms"][lb]["peak_resident_requests"] for tr in trace_results])), 2),
            "peak_live_kv_mib_mean": round(float(np.mean([tr["arms"][lb]["peak_live_kv_bytes"] / 1048576.0 for tr in trace_results])), 2),
            "peak_allocated_mib_mean": round(float(np.mean([tr["arms"][lb]["peak_allocated_bytes"] / 1048576.0 for tr in trace_results])), 2),
            "peak_reserved_mib_mean": round(float(np.mean([tr["arms"][lb].get("peak_reserved_bytes", 0) / 1048576.0 for tr in trace_results])), 2),
            "nvml_peak_mib_mean": round(float(np.mean([tr["arms"][lb].get("nvml_peak_bytes", 0) / 1048576.0 for tr in trace_results])), 2),
            "mean_gen_tokens": round(float(np.mean([tr["arms"][lb]["mean_gen_tokens"] for tr in trace_results])), 2),
            "mean_compile_s": round(float(np.mean([tr["arms"][lb]["mean_compile_s"] for tr in trace_results])), 4),
            "search_invoked_rate": round(float(np.mean([tr["arms"][lb]["search_invoked_rate"] for tr in trace_results])), 4),
            "accept_rate": round(float(np.mean([tr["arms"][lb]["accept_rate"] for tr in trace_results])), 4),
            "mean_score_pt": round(float(np.mean([tr["arms"][lb]["mean_score_all"] * 100.0 for tr in trace_results])), 4),
            "winner_storage_exclusive_all_ok": all(tr["arms"][lb]["winner_storage_exclusive_all_ok"] for tr in trace_results),
        }

    comparisons = {}
    qcc_labels = [lb for lb in labels if "replay" in lb]
    for ql in qcc_labels:
        for bl in labels:
            if bl != ql:
                qa = [tr["arms"][ql]["tier_goodput"]["medium"]["goodput_req_s"] for tr in trace_results]
                qb = [tr["arms"][bl]["tier_goodput"]["medium"]["goodput_req_s"] for tr in trace_results]
                comparisons[f"{ql}_vs_{bl}_goodput"] = paired_stats(qa, qb)
                ra = [tr["arms"][ql]["peak_resident_requests"] for tr in trace_results]
                rb = [tr["arms"][bl]["peak_resident_requests"] for tr in trace_results]
                comparisons[f"{ql}_vs_{bl}_residents"] = paired_stats(ra, rb)

    out_obj = {
        "schema": "osdi-v14-fair-serving",
        "driver_sha256": sha256_file(Path(__file__)),
        "host": socket.gethostname(),
        "workload": opt.workload_name,
        "model": opt.model,
        "tasks": opt.tasks,
        "split": opt.split,
        "dilate": opt.dilate, "pool": opt.pool, "anchor_ratio": opt.anchor_ratio,
        "ref_tokens": opt.ref_tokens, "plans": opt.plans, "verify_topk": opt.verify_topk,
        "trigger_policy": opt.trigger_policy,
        "pool_gib": opt.pool_gib, "max_batch": opt.max_batch,
        "n_traces": opt.n_traces, "reqs_per_trace": opt.reqs_per_trace,
        "slo_tiers": slo_tiers,
        "aggregate": agg,
        "paired_comparisons": comparisons,
        "traces": trace_results,
    }
    atomic_write(opt.out, out_obj)
    print("FAIR SERVING v14 COMPLETE:", json.dumps(agg, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workload-name", default="qa")
    p.add_argument("--tasks", nargs="+", default=["hotpotqa", "2wikimqa", "qasper", "narrativeqa"])
    p.add_argument("--scan-limit", type=int, default=60)
    p.add_argument("--case-count", type=int, default=24)
    p.add_argument("--split", choices=["test", "calib", "all"], default="test")
    p.add_argument("--calib-frac", type=float, default=0.30)
    p.add_argument("--max-input", type=int, default=32768)
    p.add_argument("--prefill-chunk", type=int, default=4096)
    p.add_argument("--budget", type=int, default=512)
    p.add_argument("--anchor-ratio", type=float, default=0.25)
    p.add_argument("--dilate", type=int, default=1)
    p.add_argument("--pool", type=int, default=5)
    p.add_argument("--ref-tokens", type=int, default=8)
    p.add_argument("--plans", type=int, default=64)
    p.add_argument("--verify-topk", type=int, default=1)
    p.add_argument("--replay-chunk", type=int, default=32)
    p.add_argument("--trigger-policy", choices=["strict_mismatch", "half_mismatch"], default="half_mismatch")
    p.add_argument("--pool-gib", type=float, default=1.0)
    p.add_argument("--max-batch", type=int, default=32)
    p.add_argument("--n-traces", type=int, default=5)
    p.add_argument("--reqs-per-trace", type=int, default=48)
    p.add_argument("--rates-rps", nargs="+", type=float, default=[1.0, 2.0, 3.0, 4.0, 5.0])
    p.add_argument("--gpu-index", type=int, default=0)
    p.add_argument("--memory-fraction", type=float, default=0.90)
    p.add_argument("--verify-g0", action="store_true")
    p.add_argument("--fp32-deterministic", action="store_true")
    p.add_argument("--g0-target-requests", type=int, default=1040)
    p.add_argument("--g0-max-output-cap", type=int, default=48)
    p.add_argument("--arm-specs", nargs="+", default=[
        "full:full:0",
        "snapkv_native_L:snapkv_native:768",
        "snapkv_prefix_L:snapkv_prefix:768",
        "static_native_L:static_native:768",
        "static_prefix_L:static_prefix:768",
        "residual_sel_S:residual_selective:512",
        "replay_sel_S:replay_selective:512",
    ])
    opt = p.parse_args()

    repo = opt.repo.resolve()
    for path in [
        repo, repo / "benchmarks", repo / "experiments",
        repo / "research/osdi_accept_20261128",
        repo / "research/osdi_sota_20261128",
        Path(__file__).resolve().parent,
    ]:
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))

    spec = importlib.util.spec_from_file_location("osdi_v14_srv", repo / "experiments/sota_gpu_v3.frozen.py")
    g = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = g
    spec.loader.exec_module(g)

    from vector_selection import select, transform
    import prefix_runtime as runtime
    import g1_g2_mechanism_frontier_v14 as g1mod
    import continuous_service as svc

    g.select_indices, g._transform = select, transform
    g.force_deterministic_math()
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(opt.memory_fraction)

    lex_cap = int(round(opt.budget * opt.anchor_ratio))
    attn_b = max(64, opt.budget - lex_cap)
    base_args = g.parse_args([
        "--model", opt.model, "--cache-dir", opt.cache_dir, "--out", str(opt.out),
        "--limit", str(opt.scan_limit), "--max-input-tokens", str(opt.max_input),
        "--prefill-chunk", str(opt.prefill_chunk),
        "--budget", str(opt.budget), "--attn-budget", str(attn_b), "--lex-cap", str(lex_cap),
        "--dilate", str(opt.dilate), "--pool", str(opt.pool),
        "--plan-tie-epsilon", "0",
        "--arms", "full", "qcc768_static", "qcc768_gate", "snapkv_gqa",
        "--tasks", *opt.tasks,
    ])
    base_cfg, _ = g.build_configs(base_args)
    model, tokenizer = g.load_model_and_tokenizer(base_args)
    if opt.fp32_deterministic:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        model = model.float()
    chat = g.resolve_use_chat_template(base_args, tokenizer)
    _, _, templates, maxlens, records = g.load_dataset(base_args)
    mapping = g.lbm.load_dataset2metric(base_args.cache_dir)
    eos = g.harness.eos_token_ids(model)
    fw = g.harness.forward_kwargs_of(model)

    cases = []
    for rec in records:
        if opt.split != "all" and doc_split(rec["context"], opt.calib_frac) != opt.split:
            continue
        ctx, skip = g._prepare_ids(tokenizer, rec, templates, chat, base_args, base_cfg)
        if skip or ctx is None:
            continue
        lim = int(maxlens.get(rec["dataset"], 128))
        if opt.verify_g0 and opt.g0_max_output_cap > 0:
            lim = min(lim, opt.g0_max_output_cap)
        cases.append({"record": rec, "ctx": ctx, "limit": lim})
        if len(cases) >= opt.case_count:
            break
    print(f"Loaded {len(cases)} cases from {opt.tasks} (split={opt.split})", flush=True)

    if opt.verify_g0:
        run_g0_real_concurrency(g, runtime, g1mod, svc, transform, model, tokenizer, cases, base_args, base_cfg, eos, fw, mapping, opt)
    else:
        run_fair_serving_v14(g, runtime, g1mod, svc, transform, model, tokenizer, cases, base_args, base_cfg, eos, fw, mapping, opt)


if __name__ == "__main__":
    main()
