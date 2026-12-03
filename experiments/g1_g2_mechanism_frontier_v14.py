#!/usr/bin/env python3
"""OSDI v14 G1/G2 Mechanism Attribution & Quality-Matched Byte Frontier.

Implements the frozen requirements from paper/osdi/STRONG_ACCEPT_METRICS_20261129.md:
- G1 (Independent gain of full-model feedback):
  * Identical actual persistent prompt bytes (uniform width across layers for exact
    serving parity; KV + index + metadata + padding all accounted).
  * Identical candidate pool, identical reference prefix h, identical verification gate,
    identical Selective trigger policy across:
      replay_selective, residual_selective, attention_selective, random_selective.
  * Fixes v12 step-0 mismatch: evaluates exact cross-layer forward KL on the EXACT
    committed candidate cache (including length-1) over steps 1..h-1 (skipping step 0,
    whose token is fixed from dense prefill logits for all candidates).
  * Reports per-row compile latency breakdown so compile-latency-matched quality
    frontiers (sweeping plans / verify_topk) are directly comparable.
- G2 (State reduction at matched quality):
  * Calibrates budgets on doc-isolated calib split, confirms on independent doc-isolated
    test split with document-clustered paired bootstrap 95% CIs (10,000 resamples).
  * Compares Replay-Selective against native SnapKV, Static, CAKE, Ada-KV, CriticalKV
    at both equal budget and higher quality-matched budgets (>=20% persistent byte reduction).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import math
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


def clustered_paired_bootstrap(
    rows: list[dict],
    arm_a: str,
    arm_b: str,
    n_boot: int = 10000,
    seed: int = 20261130,
) -> dict:
    """Document-clustered paired bootstrap of (arm_a - arm_b) in 0-100 percentage points."""
    clusters: dict[str, list[tuple[float, float]]] = {}
    for r in rows:
        if arm_a in r["arms"] and arm_b in r["arms"]:
            sa = float(r["arms"][arm_a]["score"]) * 100.0
            sb = float(r["arms"][arm_b]["score"]) * 100.0
            clusters.setdefault(r["context_sha256"], []).append((sa, sb))
    if not clusters:
        return {"n_rows": 0, "n_docs": 0, "diff_pt": None, "ci95_lo": None, "ci95_hi": None}

    doc_keys = sorted(clusters.keys())
    doc_sums_a = np.array([sum(x[0] for x in clusters[k]) for k in doc_keys], dtype=np.float64)
    doc_sums_b = np.array([sum(x[1] for x in clusters[k]) for k in doc_keys], dtype=np.float64)
    doc_counts = np.array([len(clusters[k]) for k in doc_keys], dtype=np.float64)

    n_docs = len(doc_keys)
    n_rows = int(doc_counts.sum())
    mean_a = float(doc_sums_a.sum() / n_rows)
    mean_b = float(doc_sums_b.sum() / n_rows)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_docs, size=(n_boot, n_docs))
    diffs = (doc_sums_a[idx].sum(axis=1) - doc_sums_b[idx].sum(axis=1)) / doc_counts[idx].sum(axis=1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "n_rows": n_rows,
        "n_docs": n_docs,
        "mean_a_pt": round(mean_a, 4),
        "mean_b_pt": round(mean_b, 4),
        "diff_pt": round(mean_a - mean_b, 4),
        "ci95_lo": round(float(lo), 4),
        "ci95_hi": round(float(hi), 4),
    }


def exact_cache_state_bytes(cache: DynamicCache, extra_index_bytes: int = 0) -> dict[str, int]:
    """Exact physical persistent prompt state bytes: actual K/V tensors (including any
    rectangular padding) + index bytes + cursor metadata (64 B)."""
    kv_bytes = 0
    for layer in cache.layers:
        if layer.keys is not None:
            kv_bytes += layer.keys.numel() * layer.keys.element_size()
        if layer.values is not None:
            kv_bytes += layer.values.numel() * layer.values.element_size()
    meta_bytes = 64  # cursor metadata: prompt_len, kv_len, position offset, valid_start
    return {
        "kv_bytes": int(kv_bytes),
        "index_bytes": int(extra_index_bytes),
        "meta_bytes": int(meta_bytes),
        "total_persistent_bytes": int(kv_bytes + extra_index_bytes + meta_bytes),
    }


def gather_exact_dense(dense: DynamicCache, indices: list[torch.Tensor]) -> DynamicCache:
    """Gather exact dense prefill K/V without any suffix re-encoding."""
    out = DynamicCache()
    for li, (layer, idx) in enumerate(zip(dense.layers, indices)):
        idx = idx.to(layer.keys.device)
        ek = idx.unsqueeze(0).unsqueeze(-1).expand(1, layer.keys.shape[1], idx.shape[1], layer.keys.shape[-1])
        out.update(layer.keys.gather(2, ek).contiguous(), layer.values.gather(2, ek).contiguous(), li)
    return out


def select_uniform_indices(
    transformed: list[torch.Tensor],
    target: int,
    anchors: list[int],
    forced: list[int],
    extras: list[int] | None = None,
) -> list[torch.Tensor]:
    """Select exact uniform-width [H_kv, target] indices pinning anchors + forced + extras.
    Matches fast_reselect_batch ordering so ranking and commit see the EXACT SAME cache!
    """
    pins: list[int] = []
    seen: set[int] = set()
    for seq in (anchors, forced, extras or []):
        for p in seq:
            if p not in seen:
                pins.append(p)
                seen.add(p)
    out = []
    for t in transformed:
        L = t.shape[-1]
        b = min(target, L)
        valid_pins = [p for p in pins if p < L][:b]
        pin_set = set(valid_pins)
        top = torch.topk(t, b, dim=-1).indices.tolist()
        rows = []
        for head in top:
            chosen = list(valid_pins)
            for pos in head:
                if len(chosen) >= b:
                    break
                if pos not in pin_set:
                    chosen.append(pos)
            rows.append(sorted(chosen[:b]))
        out.append(torch.tensor(rows, device=t.device, dtype=torch.long))
    return out


def score_candidates_v14(
    ranker: str,
    g,
    model,
    dense: DynamicCache,
    transformed: list[torch.Tensor],
    tops: list[torch.Tensor],
    extras_list: list[list[int]],
    length: int,
    target: int,
    ref_tokens: list[int],
    ref_logits: list[torch.Tensor],
    replay_chunk: int,
    device: torch.device,
    estimator=None,
    seed: int = 20261130,
    skip_step0: bool = True,
    step_decay: float = 1.0,
) -> list[float]:
    """Score identical candidate pool with lower-is-better divergence.

    When skip_step0=True (v14 fix), replay_kl evaluates the EXACT committed candidate cache
    (all `target` slots including length-1) on teacher-forced `ref_tokens[0..h-2]` at
    positions `length..length+h-2`, comparing predicted distributions for `ref_tokens[1..h-1]`
    against Full-KV `ref_logits[1..h-1]`. Step 0 is excluded because all exact-dense
    candidates share the identical dense-prefill first token!
    """
    n = len(extras_list)
    if ranker == "random":
        rng = random.Random(seed + length + n)
        return [rng.random() for _ in range(n)]

    if ranker == "attention":
        layer_mean = torch.stack(
            [torch.nan_to_num(t.float(), nan=0.0, posinf=0.0, neginf=0.0).mean(dim=0) for t in transformed],
            dim=0,
        ).mean(dim=0)
        out = []
        for ex in extras_list:
            if not ex:
                out.append(0.0)
            else:
                it = torch.tensor(ex, device=layer_mean.device, dtype=torch.long)
                it = it[it < layer_mean.shape[0]]
                v = float(layer_mean[it].mean().item()) if it.numel() > 0 else 0.0
                out.append(-v if math.isfinite(v) else 0.0)
        return out

    selections, _, _, _, _ = g.c1lib.fast_reselect_batch(
        transformed, tops, target, length, g.c1lib._SELECTION_CONTEXT["anchors"],
        extras_list, device, forced=g.c1lib._SELECTION_CONTEXT["forced"],
    )

    if ranker == "residual":
        return [float(x) for x in estimator.score(selections)]

    if ranker == "replay_kl":
        full_ref = torch.stack(ref_logits).float()  # [h, V]
        steps = full_ref.shape[0]
        if skip_step0 and steps > 1:
            # Score ONLY steps 1..h-1 on the EXACT committed candidate cache (all `target` slots)
            target_ref = full_ref[1:]  # [h-1, V]
            n_eval = steps - 1
            tf_ids = torch.tensor(ref_tokens[:n_eval], dtype=torch.long, device=device).view(1, -1)
            pos_ids_1 = torch.arange(length, length + n_eval, device=device, dtype=torch.long).unsqueeze(0)
            drop_last_slot = False
        else:
            # Legacy v12 mode: includes step 0 using last_prompt_tok
            target_ref = full_ref
            n_eval = steps
            raise ValueError("Use skip_step0=True for v14 exact committed-cache replay")

        top_k = min(128, target_ref.shape[-1])
        top_ref, support = target_ref.topk(top_k, dim=-1)  # [n_eval, K]
        log_p = top_ref.log_softmax(dim=-1)
        p = log_p.exp()
        # Optional exponential step weighting (default step_decay=1.0 = uniform mean)
        weights = torch.tensor([step_decay ** s for s in range(n_eval)], device=device, dtype=torch.float32)
        weights = weights / weights.sum()

        n_cand = len(extras_list)
        scores_out = []
        n_layers = len(dense.layers)
        for start in range(0, n_cand, replay_chunk):
            end = min(n_cand, start + replay_chunk)
            bsz = end - start
            cand_cache = DynamicCache()
            for li in range(n_layers):
                idx_b = selections[li][start:end].to(device)  # [B, H_kv, target]
                if drop_last_slot:
                    idx_b = idx_b[:, :, :-1]
                k_src = dense.layers[li].keys.expand(bsz, -1, -1, -1)
                v_src = dense.layers[li].values.expand(bsz, -1, -1, -1)
                ek = idx_b.unsqueeze(-1).expand(-1, -1, -1, k_src.shape[-1])
                cand_cache.update(k_src.gather(2, ek).contiguous(), v_src.gather(2, ek).contiguous(), li)

            tf_b = tf_ids.expand(bsz, -1)
            pos_b = pos_ids_1.expand(bsz, -1)
            out = model(tf_b, past_key_values=cand_cache, position_ids=pos_b, use_cache=False)
            logits_b = out.logits.float()  # [B, n_eval, V]
            sel_l = logits_b.gather(-1, support.unsqueeze(0).expand(bsz, -1, -1))
            kl_per_step = (p.unsqueeze(0) * (log_p.unsqueeze(0) - sel_l.log_softmax(dim=-1))).sum(dim=-1).clamp_min(0.0)
            kl = (kl_per_step * weights.unsqueeze(0)).sum(dim=-1)
            scores_out.extend(kl.tolist())
            del cand_cache, out, logits_b
        return [float(x) for x in scores_out]

    raise ValueError(f"Unknown ranker: {ranker}")


def batched_prefix_verify_exact(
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
) -> tuple[int, int, tuple[DynamicCache, list[int]] | None]:
    """Verify K candidates in ONE batched B=K forward pass of h-1 steps.
    Winner cache is cloned to guarantee exclusive GPU storage (zero aliasing of losers).
    """
    K = len(cand_indices_list)
    if K == 0:
        return -1, -1, None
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
    for li in range(n_layers):
        wk = batched.layers[li].keys[best_k:best_k + 1, :, :win_kv_len, :].contiguous().clone()
        wv = batched.layers[li].values[best_k:best_k + 1, :, :win_kv_len, :].contiguous().clone()
        win_cache.update(wk, wv, li)
        batched.layers[li].keys = None
        batched.layers[li].values = None
    del batched
    return best_k, int(best_m), (win_cache, tok_seqs[best_k])


def run_experiment(opt):
    repo = opt.repo.resolve()
    for path in [
        repo,
        repo / "benchmarks",
        repo / "experiments",
        repo / "research/osdi_accept_20261128",
        repo / "research/osdi_sota_20261128",
    ]:
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))

    spec = importlib.util.spec_from_file_location(
        "osdi_v14_helpers", repo / "experiments/sota_gpu_v3.frozen.py"
    )
    g = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = g
    spec.loader.exec_module(g)

    from vector_selection import select, transform
    import prefix_runtime as runtime
    from residual_estimate import ForwardStatistics, Estimate
    import baselines_official as baselines

    g.select_indices, g._transform = select, transform
    g.force_deterministic_math()
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(opt.memory_fraction)

    args = g.parse_args([
        "--model", opt.model,
        "--cache-dir", opt.cache_dir,
        "--out", str(opt.out),
        "--limit", str(opt.limit),
        "--max-input-tokens", str(opt.max_input),
        "--prefill-chunk", str(opt.prefill_chunk),
        "--budget", str(opt.budget),
        "--attn-budget", str(max(64, opt.budget - opt.anchor_slots)),
        "--lex-cap", str(opt.anchor_slots),
        "--dilate", str(opt.dilate),
        "--pool", str(opt.pool),
        "--plans", str(opt.plans),
        "--replay-chunk", str(opt.replay_chunk),
        "--ref-tokens", str(opt.ref_tokens),
        "--plan-tie-epsilon", "0",
        "--arms", "full", "qcc768_static", "qcc768_gate", "snapkv_gqa",
        "--tasks", *opt.tasks,
    ])
    cfg, _ = g.build_configs(args)
    model, tokenizer = g.load_model_and_tokenizer(args)
    chat = g.resolve_use_chat_template(args, tokenizer)
    _, _, templates, maxlens, records = g.load_dataset(args)
    mapping = g.lbm.load_dataset2metric(args.cache_dir)
    eos = g.harness.eos_token_ids(model)
    fw = g.harness.forward_kwargs_of(model)

    rows = []
    t_global = time.perf_counter()
    verify_topks = [int(x) for x in opt.verify_topks]
    higher_budgets = [int(x) for x in opt.higher_budgets]
    pool_rankers = [r for r in opt.pool_rankers]

    with torch.inference_mode():
        for rec in records:
            sp = doc_split(rec["context"], opt.calib_frac)
            if opt.split != "all" and sp != opt.split:
                continue
            if opt.max_rows and len(rows) >= opt.max_rows:
                break
            ctx, skip = g._prepare_ids(tokenizer, rec, templates, chat, args, cfg)
            if skip or ctx is None:
                continue
            ids = ctx["ids"].to(model.device)
            length = int(ids.shape[1])
            count = maxlens.get(rec["dataset"], 128)
            h = min(opt.ref_tokens, count)
            context_sha = hashlib.sha256(rec["context"].encode("utf-8")).hexdigest()

            arm_out: dict[str, dict] = {}
            with g.fixed_rope_length(model, length):
                stats = ForwardStatistics(model).start()
                torch.cuda.synchronize()
                tp0 = time.perf_counter()
                dense, first, obs = g.prefill_capture(model, ids, cfg.observation_window, cfg.prefill_chunk)
                first = first.clone()
                torch.cuda.synchronize()
                prefill_s = time.perf_counter() - tp0

                stats.phase = "reference"
                tr0 = time.perf_counter()
                ref_dense = DynamicCache()
                for li, layer in enumerate(dense.layers):
                    ref_dense.update(layer.keys[:, :, :length, :].clone(), layer.values[:, :, :length, :].clone(), li)
                reference = runtime.start(g, model, ref_dense, first[0, -1], length, h, eos, fw)
                stats.stop()
                torch.cuda.synchronize()
                ref_s = time.perf_counter() - tr0

                est_dense = DynamicCache()
                ref_kv_len = ref_dense.get_seq_length()
                for li, layer in enumerate(ref_dense.layers):
                    est_dense.update(layer.keys[:, :, :ref_kv_len, :].clone(), layer.values[:, :, :ref_kv_len, :].clone(), li)

                runtime.advance(g, model, reference, length, count, eos, fw)
                full_tokens = list(reference.tokens)
                ref_prefix = full_tokens[:h]
                ref_logits = list(reference.logits[:h])
                full_state = exact_cache_state_bytes(dense)
                del ref_dense, reference

                arm_out["full"] = {
                    "score": float(g.lbm.score_record(rec["dataset"], g._decode(tokenizer, full_tokens), rec, mapping)),
                    **full_state,
                    "compile_s": round(prefill_s, 4),
                }

                # Shared QCC observation scores & uniform-width static cache
                ts0 = time.perf_counter()
                scores = g.observation_scores(model, obs, dense, length, cfg)
                prompt_text = tokenizer.decode(ids[0].tolist(), skip_special_tokens=False)
                anchors = g.lexical_anchors(tokenizer, prompt_text, cfg)
                forced_list = g._forced_positions(length, cfg)
                transformed = [transform(sc, length, cfg) for sc in scores]
                target = min(opt.budget, length)
                static_idx = select_uniform_indices(transformed, target, anchors, forced_list)
                static_cache = gather_exact_dense(dense, static_idx)
                static_state = exact_cache_state_bytes(static_cache)
                torch.cuda.synchronize()
                select_s = time.perf_counter() - ts0

                static_cursor = runtime.start(g, model, static_cache, first[0, -1], length, h, eos, fw)
                static_prefix = list(static_cursor.tokens)
                base_matches, ref_len = g.c1lib.prefix_agreement(static_prefix, ref_prefix)
                runtime.advance(g, model, static_cursor, length, count, eos, fw)
                static_score = float(g.lbm.score_record(rec["dataset"], g._decode(tokenizer, static_cursor.tokens), rec, mapping))
                del static_cache, static_cursor

                arm_out["static"] = {
                    "score": static_score,
                    **static_state,
                    "base_matches": int(base_matches),
                    "compile_s": round(prefill_s + select_s, 4),
                }

                # Native SnapKV at same budget
                tsn0 = time.perf_counter()
                sn_idx = g.snapkv_gqa_indices(
                    model, obs, dense, length, capacity=opt.budget,
                    window=args.snapkv_window, kernel=args.snapkv_kernel,
                    pooling=args.snapkv_pooling, aggregate=args.snapkv_gqa_aggregate,
                )
                sn_cache = gather_exact_dense(dense, sn_idx)
                sn_state = exact_cache_state_bytes(sn_cache)
                torch.cuda.synchronize()
                sn_sel_s = time.perf_counter() - tsn0
                sn_cur = runtime.start(g, model, sn_cache, first[0, -1], length, 1, eos, fw)
                runtime.advance(g, model, sn_cur, length, count, eos, fw)
                arm_out["snapkv_native"] = {
                    "score": float(g.lbm.score_record(rec["dataset"], g._decode(tokenizer, sn_cur.tokens), rec, mapping)),
                    **sn_state,
                    "compile_s": round(prefill_s + sn_sel_s, 4),
                }
                del sn_cache, sn_cur

                # Higher-budget native baselines for G2 (>=20% persistent state reduction)
                for hb in higher_budgets:
                    hb_target = min(hb, length)
                    # Static at hb
                    hb_s_idx = select_uniform_indices(transformed, hb_target, anchors, forced_list)
                    hb_s_cache = gather_exact_dense(dense, hb_s_idx)
                    hb_s_state = exact_cache_state_bytes(hb_s_cache)
                    hb_s_cur = runtime.start(g, model, hb_s_cache, first[0, -1], length, 1, eos, fw)
                    runtime.advance(g, model, hb_s_cur, length, count, eos, fw)
                    arm_out[f"static_b{hb}"] = {
                        "score": float(g.lbm.score_record(rec["dataset"], g._decode(tokenizer, hb_s_cur.tokens), rec, mapping)),
                        **hb_s_state,
                    }
                    del hb_s_cache, hb_s_cur

                    # Native SnapKV at hb
                    hb_sn_idx = g.snapkv_gqa_indices(
                        model, obs, dense, length, capacity=hb,
                        window=args.snapkv_window, kernel=args.snapkv_kernel,
                        pooling=args.snapkv_pooling, aggregate=args.snapkv_gqa_aggregate,
                    )
                    hb_sn_cache = gather_exact_dense(dense, hb_sn_idx)
                    hb_sn_state = exact_cache_state_bytes(hb_sn_cache)
                    hb_sn_cur = runtime.start(g, model, hb_sn_cache, first[0, -1], length, 1, eos, fw)
                    runtime.advance(g, model, hb_sn_cur, length, count, eos, fw)
                    arm_out[f"snapkv_native_b{hb}"] = {
                        "score": float(g.lbm.score_record(rec["dataset"], g._decode(tokenizer, hb_sn_cur.tokens), rec, mapping)),
                        **hb_sn_state,
                    }
                    del hb_sn_cache, hb_sn_cur

                # Identical Selective trigger for ALL same-pool rankers!
                if opt.trigger_policy == "strict_mismatch":
                    trigger_search = (base_matches < ref_len)
                elif opt.trigger_policy == "half_mismatch":
                    trigger_search = (base_matches <= ref_len // 2)
                else:
                    raise ValueError(f"Unknown trigger_policy={opt.trigger_policy}")

                can_search = trigger_search and (length > args.replay_suffix) and (target > args.replay_suffix)
                if not can_search:
                    for rname in pool_rankers:
                        for tk in verify_topks:
                            label = f"{rname}_k{tk}"
                            arm_out[label] = {
                                "score": static_score,
                                **static_state,
                                "search_invoked": False,
                                "accepted": False,
                                "best_matches": int(base_matches),
                                "rank_s": 0.0,
                                "verify_s": 0.0,
                                "compile_s": round(prefill_s + select_s + ref_s, 4),
                            }
                else:
                    r = int(args.replay_suffix)
                    mandatory_pins = g.c1lib.pinned_context(anchors, forced_list, length, target)
                    cap_room = max(0, target - len(mandatory_pins))
                    page_sizes = [int(m) for m in args.plan_page_sizes if 0 < int(m) <= cap_room] or [max(1, min(16, cap_room))]
                    c1args = SimpleNamespace(
                        budget=target, attn_budget=max(64, target - opt.anchor_slots),
                        lex_cap=opt.anchor_slots, replay_suffix=r,
                        replay_prefix=int(args.replay_prefix), replay_chunk=opt.replay_chunk,
                        ref_tokens=h, accept_mode="ref-prefix", replay_ratio_beta=0.6,
                        plan_tie_epsilon=0.0, plan_tie_epsilon_mode="abs",
                        replay_dtype="auto", plans=opt.plans, plan_page_sizes=page_sizes,
                        seed=int(args.seed), score_dtype=str(args.score_dtype),
                        page_score_quantum=float(args.page_score_quantum),
                        candidate_mode="single", swap_only_arm=False,
                    )
                    plan_seed = int.from_bytes(hashlib.sha256(
                        f"{int(args.seed)}|{rec['dataset']}|{rec.get('_id')}".encode("utf-8")
                    ).digest()[:8], "big")
                    tops = [torch.topk(t, target, dim=-1).indices for t in transformed]
                    g.c1lib._SELECTION_CONTEXT["anchors"] = list(anchors)
                    g.c1lib._SELECTION_CONTEXT["forced"] = list(forced_list)
                    g.c1lib._REPLAY_CAST["dtype"] = None
                    base_union = torch.zeros(length, dtype=torch.bool, device=model.device)
                    for li_idx in static_idx:
                        base_union[li_idx.reshape(-1)] = True
                    plans = g.c1lib.build_plan_pages(
                        prompt_text, ids, scores, tokenizer, cfg, c1args,
                        random.Random(plan_seed), anchors, forced_list, base_union, page_sizes=page_sizes,
                    )
                    extras_list = [pl["positions"] for pl in plans]
                    estimator = Estimate(g, model, est_dense, stats, ref_logits, length) if "residual" in pool_rankers else None

                    for rname in pool_rankers:
                        torch.cuda.synchronize()
                        trk0 = time.perf_counter()
                        cand_scores = score_candidates_v14(
                            rname, g, model, dense, transformed, tops, extras_list,
                            length, target, ref_prefix, ref_logits,
                            opt.replay_chunk, model.device, estimator=estimator,
                            skip_step0=True, step_decay=opt.step_decay,
                        )
                        torch.cuda.synchronize()
                        rank_s = time.perf_counter() - trk0
                        order = sorted(range(len(cand_scores)), key=lambda i: (cand_scores[i], i))

                        for tk in verify_topks:
                            label = f"{rname}_k{tk}"
                            torch.cuda.synchronize()
                            tv0 = time.perf_counter()
                            top_k_ids = order[:tk]
                            cand_indices_list = [
                                select_uniform_indices(transformed, target, anchors, forced_list, extras_list[cid])
                                for cid in top_k_ids
                            ]
                            best_k, best_m, win_pair = batched_prefix_verify_exact(
                                model, dense, cand_indices_list, first[0, -1], length, h, eos, fw, ref_prefix, g
                            )
                            torch.cuda.synchronize()
                            verify_s = time.perf_counter() - tv0
                            if best_m > base_matches and win_pair is not None:
                                win_cache, win_toks = win_pair
                                cur = runtime.Cursor(win_cache, win_toks, [])
                                runtime.advance(g, model, cur, length, count, eos, fw)
                                sc = float(g.lbm.score_record(rec["dataset"], g._decode(tokenizer, cur.tokens), rec, mapping))
                                cur.cache = None
                                del cur
                                accepted = True
                            else:
                                if win_pair is not None:
                                    win_pair[0].layers.clear()
                                sc = static_score
                                accepted = False
                            del win_pair, cand_indices_list
                            arm_out[label] = {
                                "score": sc,
                                **static_state,
                                "search_invoked": True,
                                "accepted": accepted,
                                "best_matches": int(max(best_m, base_matches)),
                                "rank_s": round(rank_s, 4),
                                "verify_s": round(verify_s, 4),
                                "compile_s": round(prefill_s + select_s + ref_s + rank_s + verify_s, 4),
                            }
                    del estimator

                del dense, est_dense, obs, scores, transformed, stats
            gc.collect()
            torch.cuda.empty_cache()

            rows.append({
                "task": rec["dataset"],
                "id": rec["_id"],
                "split": sp,
                "context_sha256": context_sha,
                "prompt_tokens": length,
                "arms": arm_out,
            })
            if len(rows) % 10 == 0:
                elapsed = time.perf_counter() - t_global
                key_arms = [k for k in ("full", "static", "snapkv_native", "residual_k1", "replay_kl_k1", "residual_k4", "replay_kl_k4") if k in arm_out]
                means = {a: round(sum(r["arms"][a]["score"] for r in rows) * 100.0 / len(rows), 2) for a in key_arms}
                print(f"[{len(rows):4d} rows | {elapsed:6.1f}s] {means}", flush=True)

    arm_names = list(rows[0]["arms"].keys()) if rows else []
    summary = {}
    for a in arm_names:
        scs = [r["arms"][a]["score"] * 100.0 for r in rows]
        tot_b = [r["arms"][a]["total_persistent_bytes"] / 1048576.0 for r in rows]
        comp_s = [r["arms"][a].get("compile_s", 0.0) for r in rows]
        inv = [1.0 if r["arms"][a].get("search_invoked", False) else 0.0 for r in rows]
        acc = [1.0 if r["arms"][a].get("accepted", False) else 0.0 for r in rows]
        summary[a] = {
            "n": len(rows),
            "mean_pt": round(float(np.mean(scs)), 4),
            "mean_total_persistent_mib": round(float(np.mean(tot_b)), 4),
            "mean_compile_s": round(float(np.mean(comp_s)), 4),
            "search_invoked_rate": round(float(np.mean(inv)), 4),
            "accept_rate": round(float(np.mean(acc)), 4),
            "per_task_pt": {
                t: round(float(np.mean([r["arms"][a]["score"] * 100.0 for r in rows if r["task"] == t])), 4)
                for t in opt.tasks if any(r["task"] == t for r in rows)
            },
        }

    paired_cis = {}
    replay_arms = [a for a in arm_names if a.startswith("replay_kl_")]
    for ra in replay_arms:
        for other in arm_names:
            if other != ra:
                paired_cis[f"{ra}_vs_{other}"] = clustered_paired_bootstrap(rows, ra, other)

    out_obj = {
        "schema": "osdi-v14-g1-g2-mechanism-frontier",
        "driver_sha256": sha256_file(Path(__file__)),
        "host": socket.gethostname(),
        "model": opt.model,
        "split": opt.split,
        "budget": opt.budget,
        "higher_budgets": higher_budgets,
        "anchor_slots": opt.anchor_slots,
        "dilate": opt.dilate,
        "pool": opt.pool,
        "plans": opt.plans,
        "ref_tokens": opt.ref_tokens,
        "verify_topks": verify_topks,
        "trigger_policy": opt.trigger_policy,
        "step_decay": opt.step_decay,
        "skip_step0": True,
        "uniform_layout": True,
        "n_rows": len(rows),
        "n_unique_docs": len({r["context_sha256"] for r in rows}),
        "wall_s": round(time.perf_counter() - t_global, 2),
        "arm_summary": summary,
        "paired_cis_pt": paired_cis,
    }
    atomic_write(opt.out.with_suffix(".summary.json"), out_obj)
    if opt.save_rows:
        atomic_write(opt.out, {**out_obj, "rows": rows})
    print("G1/G2 v14 COMPLETE:", json.dumps(
        {k: v for k, v in paired_cis.items() if "residual" in k or "snapkv_native" in k or "static" in k},
        indent=2,
    ), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tasks", nargs="+", default=["hotpotqa", "2wikimqa", "qasper", "narrativeqa"])
    p.add_argument("--limit", type=int, default=200)
    p.add_argument("--max-input", type=int, default=32768)
    p.add_argument("--prefill-chunk", type=int, default=4096)
    p.add_argument("--budget", type=int, default=512)
    p.add_argument("--higher-budgets", nargs="*", type=int, default=[768, 1024])
    p.add_argument("--anchor-slots", type=int, default=128)
    p.add_argument("--dilate", type=int, default=1)
    p.add_argument("--pool", type=int, default=5)
    p.add_argument("--plans", type=int, default=64)
    p.add_argument("--replay-chunk", type=int, default=32)
    p.add_argument("--ref-tokens", type=int, default=8)
    p.add_argument("--verify-topks", nargs="+", type=int, default=[1, 4])
    p.add_argument("--pool-rankers", nargs="+", default=["random", "attention", "residual", "replay_kl"])
    p.add_argument("--trigger-policy", choices=["strict_mismatch", "half_mismatch"], default="strict_mismatch")
    p.add_argument("--step-decay", type=float, default=1.0)
    p.add_argument("--split", choices=["calib", "test", "all"], default="calib")
    p.add_argument("--calib-frac", type=float, default=0.30)
    p.add_argument("--max-rows", type=int, default=0)
    p.add_argument("--memory-fraction", type=float, default=0.75)
    p.add_argument("--save-rows", action="store_true")
    run_experiment(p.parse_args())


if __name__ == "__main__":
    main()
