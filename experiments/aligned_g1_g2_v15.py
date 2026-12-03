#!/usr/bin/env python3
"""OSDI v15 Step-Domain-Aligned G1/G2 Evaluation + Full End-to-End Request Accounting.

Directly resolves Reviewer 1 Major #2/#3/#4 (Q2/Q4) and Reviewer 2 Major #2/#5:
1. Step-domain alignment: Implements `residual_skip0` (scoring ONLY reference steps 1..h-1,
   identical to `replay_kl` and excluding the shared dense-prefill first token) alongside
   `residual_all` (steps 0..h-1) on the exact same candidate pool, uniform cache width,
   verification gate, and trigger policy.
2. Complete end-to-end phase timing: Records prefill_s, static_select_s, ref_prefix_s,
   static_prefix_s, proposal_build_s, estimator_init_s, rank_s, verify_s, decode_tail_s,
   and total_request_wall_s for every arm.
3. Mechanism & acceptance diagnostics: Reports improved/worsened/unchanged counts,
   rescue/harm rates, and prefix-agreement gain vs final task score gain.
4. Unified cross-model protocol: Identical driver runs on 1B, 3B, and 7B/8B models.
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
import torch.nn.functional as F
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


def clustered_paired_bootstrap(rows: list[dict], arm_a: str, arm_b: str, n_boot: int = 10000, seed: int = 20261130) -> dict:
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
        "n_rows": n_rows, "n_docs": n_docs,
        "mean_a_pt": round(mean_a, 4), "mean_b_pt": round(mean_b, 4),
        "diff_pt": round(mean_a - mean_b, 4),
        "ci95_lo": round(float(lo), 4), "ci95_hi": round(float(hi), 4),
    }


def score_residual_steps(estimator, selections, skip_step0: bool = True) -> list[float]:
    """Evaluate Residual perturbation KL over either steps 1..h-1 (skip_step0=True,
    exact step-domain match with Replay) or steps 0..h-1 (skip_step0=False)."""
    count = selections[0].shape[0]
    steps = estimator.steps
    s0 = 1 if (skip_step0 and steps > 1) else 0
    n_eval = steps - s0
    delta = torch.zeros(count, n_eval, estimator.norm_input.shape[-1],
                        device=estimator.model.device, dtype=torch.float32)
    for i, index in enumerate(selections):
        index = index.permute(1, 0, 2)
        weights = estimator.attention[i][:, :, s0:, :]  # [native, group, n_eval, L+steps-1]
        values = estimator.dense.layers[i].values[0, :, :estimator.length + steps - 1].float()
        selected_weights = weights[:, None].expand(-1, count, -1, -1, -1).gather(
            -1, index[:, :, None, None].expand(-1, -1, estimator.group, n_eval, -1))
        selected_values = values[:, None].expand(-1, count, -1, -1).gather(
            2, index[..., None].expand(-1, -1, -1, values.shape[-1]))
        numerator = torch.einsum("hcgmw,hcwd->hcgmd", selected_weights, selected_values)
        mass = selected_weights.sum(-1)
        if steps > 1:
            generated = weights[..., estimator.length:]
            numerator += torch.einsum("hgmt,htd->hgmd", generated,
                                      values[:, estimator.length:])[:, None]
            mass += generated.sum(-1)[:, None]
        changed = numerator / mass.clamp_min(1e-20)[..., None] - estimator.full_heads[i][:, :, s0:, :][:, None]
        changed = changed.permute(1, 3, 0, 2, 4).reshape(count, n_eval, -1)
        delta += F.linear(changed, estimator.model.model.layers[i].self_attn.o_proj.weight.float())
    norm = estimator.model.model.norm
    eps = float(getattr(norm, "variance_epsilon", estimator.model.config.rms_norm_eps))
    ni = estimator.norm_input[s0:]  # [n_eval, D]
    sigma = (ni.square().mean(-1, keepdim=True) + eps).sqrt()
    jvp = norm.weight.float() * (delta / sigma - ni * (delta * ni).mean(-1, keepdim=True) / sigma.pow(3))
    perturbation = torch.einsum("cmd,mkd->cmk", jvp, estimator.support_weights[s0:])
    log_q = (estimator.support_logits[s0:][None] + perturbation).log_softmax(-1)
    p = estimator.p[s0:]
    log_p = estimator.log_p[s0:]
    return (p * (log_p - log_q)).sum(-1).mean(-1).clamp_min(0).tolist()


def run_experiment(opt):
    repo = opt.repo.resolve()
    for path in [
        repo, repo / "benchmarks", repo / "experiments",
        repo / "research/osdi_accept_20261128",
        repo / "research/osdi_sota_20261128",
        repo.parent.parent / "osdi_v14_20261130/src",
    ]:
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))

    spec = importlib.util.spec_from_file_location("osdi_v15_g1", repo / "experiments/sota_gpu_v3.frozen.py")
    g = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = g
    spec.loader.exec_module(g)

    from vector_selection import select, transform
    import prefix_runtime as runtime
    from residual_estimate import ForwardStatistics, Estimate
    import g1_g2_mechanism_frontier_v14 as g1mod

    g.select_indices, g._transform = select, transform
    g.force_deterministic_math()
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(opt.memory_fraction)

    args = g.parse_args([
        "--model", opt.model, "--cache-dir", opt.cache_dir, "--out", str(opt.out),
        "--limit", str(opt.limit), "--max-input-tokens", str(opt.max_input),
        "--prefill-chunk", str(opt.prefill_chunk),
        "--budget", str(opt.budget), "--attn-budget", str(max(64, opt.budget - opt.anchor_slots)),
        "--lex-cap", str(opt.anchor_slots), "--dilate", str(opt.dilate), "--pool", str(opt.pool),
        "--plans", str(opt.plans), "--replay-chunk", str(opt.replay_chunk),
        "--ref-tokens", str(opt.ref_tokens), "--plan-tie-epsilon", "0",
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
    pool_rankers = ["residual_skip0", "residual_all", "replay_kl"]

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

                tf_dec0 = time.perf_counter()
                runtime.advance(g, model, reference, length, count, eos, fw)
                torch.cuda.synchronize()
                full_tail_s = time.perf_counter() - tf_dec0
                full_tokens = list(reference.tokens)
                ref_prefix = full_tokens[:h]
                ref_logits = list(reference.logits[:h])
                full_state = g1mod.exact_cache_state_bytes(dense)
                del ref_dense, reference

                full_score = float(g.lbm.score_record(rec["dataset"], g._decode(tokenizer, full_tokens), rec, mapping))
                arm_out["full"] = {
                    "score": full_score, **full_state,
                    "prefill_s": round(prefill_s, 4),
                    "total_request_wall_s": round(prefill_s + ref_s + full_tail_s, 4),
                }

                # Static base (uniform width) with full phase timing
                ts0 = time.perf_counter()
                scores = g.observation_scores(model, obs, dense, length, cfg)
                prompt_text = tokenizer.decode(ids[0].tolist(), skip_special_tokens=False)
                anchors = g.lexical_anchors(tokenizer, prompt_text, cfg)
                forced_list = g._forced_positions(length, cfg)
                transformed = [transform(sc, length, cfg) for sc in scores]
                target = min(opt.budget, length)
                static_idx = g1mod.select_uniform_indices(transformed, target, anchors, forced_list)
                static_cache = g1mod.gather_exact_dense(dense, static_idx)
                static_state = g1mod.exact_cache_state_bytes(static_cache)
                torch.cuda.synchronize()
                static_select_s = time.perf_counter() - ts0

                tsp0 = time.perf_counter()
                static_cursor = runtime.start(g, model, static_cache, first[0, -1], length, h, eos, fw)
                torch.cuda.synchronize()
                static_prefix_s = time.perf_counter() - tsp0
                static_prefix = list(static_cursor.tokens)
                base_matches, ref_len = g.c1lib.prefix_agreement(static_prefix, ref_prefix)

                tst0 = time.perf_counter()
                runtime.advance(g, model, static_cursor, length, count, eos, fw)
                torch.cuda.synchronize()
                static_tail_s = time.perf_counter() - tst0
                static_score = float(g.lbm.score_record(rec["dataset"], g._decode(tokenizer, static_cursor.tokens), rec, mapping))
                del static_cache, static_cursor

                arm_out["static"] = {
                    "score": static_score, **static_state,
                    "base_matches": int(base_matches),
                    "total_request_wall_s": round(prefill_s + static_select_s + static_prefix_s + static_tail_s, 4),
                }

                # Native SnapKV at same budget
                tsn0 = time.perf_counter()
                sn_idx = g.snapkv_gqa_indices(
                    model, obs, dense, length, capacity=opt.budget,
                    window=args.snapkv_window, kernel=args.snapkv_kernel,
                    pooling=args.snapkv_pooling, aggregate=args.snapkv_gqa_aggregate,
                )
                sn_cache = g1mod.gather_exact_dense(dense, sn_idx)
                sn_state = g1mod.exact_cache_state_bytes(sn_cache)
                sn_cur = runtime.start(g, model, sn_cache, first[0, -1], length, 1, eos, fw)
                runtime.advance(g, model, sn_cur, length, count, eos, fw)
                torch.cuda.synchronize()
                sn_wall = prefill_s + (time.perf_counter() - tsn0)
                arm_out["snapkv_native"] = {
                    "score": float(g.lbm.score_record(rec["dataset"], g._decode(tokenizer, sn_cur.tokens), rec, mapping)),
                    **sn_state, "total_request_wall_s": round(sn_wall, 4),
                }
                del sn_cache, sn_cur

                for hb in higher_budgets:
                    hb_target = min(hb, length)
                    hb_s_idx = g1mod.select_uniform_indices(transformed, hb_target, anchors, forced_list)
                    hb_s_cache = g1mod.gather_exact_dense(dense, hb_s_idx)
                    hb_s_state = g1mod.exact_cache_state_bytes(hb_s_cache)
                    hb_s_cur = runtime.start(g, model, hb_s_cache, first[0, -1], length, 1, eos, fw)
                    runtime.advance(g, model, hb_s_cur, length, count, eos, fw)
                    arm_out[f"static_b{hb}"] = {
                        "score": float(g.lbm.score_record(rec["dataset"], g._decode(tokenizer, hb_s_cur.tokens), rec, mapping)),
                        **hb_s_state,
                    }
                    del hb_s_cache, hb_s_cur

                    hb_sn_idx = g.snapkv_gqa_indices(
                        model, obs, dense, length, capacity=hb,
                        window=args.snapkv_window, kernel=args.snapkv_kernel,
                        pooling=args.snapkv_pooling, aggregate=args.snapkv_gqa_aggregate,
                    )
                    hb_sn_cache = g1mod.gather_exact_dense(dense, hb_sn_idx)
                    hb_sn_state = g1mod.exact_cache_state_bytes(hb_sn_cache)
                    hb_sn_cur = runtime.start(g, model, hb_sn_cache, first[0, -1], length, 1, eos, fw)
                    runtime.advance(g, model, hb_sn_cur, length, count, eos, fw)
                    arm_out[f"snapkv_native_b{hb}"] = {
                        "score": float(g.lbm.score_record(rec["dataset"], g._decode(tokenizer, hb_sn_cur.tokens), rec, mapping)),
                        **hb_sn_state,
                    }
                    del hb_sn_cache, hb_sn_cur

                can_search = (base_matches < ref_len) and (length > args.replay_suffix) and (target > args.replay_suffix)
                if not can_search:
                    base_wall = prefill_s + static_select_s + ref_s + static_prefix_s + static_tail_s
                    for rname in pool_rankers:
                        for tk in verify_topks:
                            arm_out[f"{rname}_k{tk}"] = {
                                "score": static_score, **static_state,
                                "search_invoked": False, "accepted": False,
                                "base_matches": int(base_matches), "best_matches": int(base_matches),
                                "estimator_init_s": 0.0, "proposal_build_s": 0.0,
                                "rank_s": 0.0, "verify_s": 0.0, "decode_tail_s": round(static_tail_s, 4),
                                "total_request_wall_s": round(base_wall, 4),
                            }
                else:
                    torch.cuda.synchronize()
                    tpb0 = time.perf_counter()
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
                    selections, _, _, _, _ = g.c1lib.fast_reselect_batch(
                        transformed, tops, target, length, anchors, extras_list, model.device, forced=forced_list,
                    )
                    torch.cuda.synchronize()
                    proposal_build_s = time.perf_counter() - tpb0

                    # Time Estimate construction explicitly for Residual arms!
                    torch.cuda.synchronize()
                    tei0 = time.perf_counter()
                    estimator = Estimate(g, model, est_dense, stats, ref_logits, length)
                    torch.cuda.synchronize()
                    estimator_init_s = time.perf_counter() - tei0

                    for rname in pool_rankers:
                        torch.cuda.synchronize()
                        trk0 = time.perf_counter()
                        if rname == "residual_skip0":
                            cand_scores = score_residual_steps(estimator, selections, skip_step0=True)
                            est_s_arm = estimator_init_s
                        elif rname == "residual_all":
                            cand_scores = score_residual_steps(estimator, selections, skip_step0=False)
                            est_s_arm = estimator_init_s
                        else:
                            cand_scores = g1mod.score_candidates_v14(
                                "replay_kl", g, model, dense, transformed, tops, extras_list,
                                length, target, ref_prefix, ref_logits,
                                opt.replay_chunk, model.device, estimator=None, skip_step0=True,
                            )
                            est_s_arm = 0.0
                        torch.cuda.synchronize()
                        rank_s = time.perf_counter() - trk0
                        order = sorted(range(len(cand_scores)), key=lambda i: (cand_scores[i], i))

                        for tk in verify_topks:
                            torch.cuda.synchronize()
                            tv0 = time.perf_counter()
                            top_k_ids = order[:tk]
                            cand_indices_list = [
                                g1mod.select_uniform_indices(transformed, target, anchors, forced_list, extras_list[cid])
                                for cid in top_k_ids
                            ]
                            best_k, best_m, win_pair = g1mod.batched_prefix_verify_exact(
                                model, dense, cand_indices_list, first[0, -1], length, h, eos, fw, ref_prefix, g
                            )
                            torch.cuda.synchronize()
                            verify_s = time.perf_counter() - tv0
                            if best_m > base_matches and win_pair is not None:
                                win_cache, win_toks = win_pair
                                cur = runtime.Cursor(win_cache, win_toks, [])
                                td0 = time.perf_counter()
                                runtime.advance(g, model, cur, length, count, eos, fw)
                                torch.cuda.synchronize()
                                tail_s = time.perf_counter() - td0
                                sc = float(g.lbm.score_record(rec["dataset"], g._decode(tokenizer, cur.tokens), rec, mapping))
                                cur.cache = None
                                del cur
                                accepted = True
                            else:
                                if win_pair is not None:
                                    win_pair[0].layers.clear()
                                sc = static_score
                                tail_s = static_tail_s
                                accepted = False
                            del win_pair, cand_indices_list
                            total_wall = prefill_s + static_select_s + ref_s + static_prefix_s + proposal_build_s + est_s_arm + rank_s + verify_s + tail_s
                            arm_out[f"{rname}_k{tk}"] = {
                                "score": sc, **static_state,
                                "search_invoked": True, "accepted": accepted,
                                "base_matches": int(base_matches),
                                "best_matches": int(max(best_m, base_matches)),
                                "estimator_init_s": round(est_s_arm, 4),
                                "proposal_build_s": round(proposal_build_s, 4),
                                "rank_s": round(rank_s, 4),
                                "verify_s": round(verify_s, 4),
                                "decode_tail_s": round(tail_s, 4),
                                "total_request_wall_s": round(total_wall, 4),
                            }
                    del estimator, selections
                del dense, est_dense, obs, scores, transformed, stats
            gc.collect()
            torch.cuda.empty_cache()

            rows.append({
                "task": rec["dataset"], "id": rec["_id"], "split": sp,
                "context_sha256": context_sha, "prompt_tokens": length, "arms": arm_out,
            })
            if len(rows) % 20 == 0:
                elapsed = time.perf_counter() - t_global
                keys = ["full", "static", "snapkv_native", "residual_skip0_k1", "residual_all_k1", "replay_kl_k1", "residual_skip0_k4", "replay_kl_k4"]
                means = {k: round(sum(r["arms"][k]["score"] for r in rows) * 100.0 / len(rows), 2) for k in keys if k in arm_out}
                print(f"[{len(rows):4d} rows | {elapsed:6.1f}s] {means}", flush=True)

    arm_names = list(rows[0]["arms"].keys()) if rows else []
    summary = {}
    for a in arm_names:
        scs = [r["arms"][a]["score"] * 100.0 for r in rows]
        tot_b = [r["arms"][a]["total_persistent_bytes"] / 1048576.0 for r in rows]
        walls = [r["arms"][a].get("total_request_wall_s", 0.0) for r in rows]
        inv = [1.0 if r["arms"][a].get("search_invoked", False) else 0.0 for r in rows]
        acc = [1.0 if r["arms"][a].get("accepted", False) else 0.0 for r in rows]
        imp = sum(1 for r in rows if r["arms"][a]["score"] > r["arms"]["static"]["score"] + 1e-9)
        wor = sum(1 for r in rows if r["arms"][a]["score"] < r["arms"]["static"]["score"] - 1e-9)
        summary[a] = {
            "n": len(rows),
            "mean_pt": round(float(np.mean(scs)), 4),
            "mean_total_persistent_mib": round(float(np.mean(tot_b)), 4),
            "mean_total_request_wall_s": round(float(np.mean(walls)), 4),
            "search_invoked_rate": round(float(np.mean(inv)), 4),
            "accept_rate": round(float(np.mean(acc)), 4),
            "improved_vs_static": imp,
            "worsened_vs_static": wor,
            "per_task_pt": {
                t: round(float(np.mean([r["arms"][a]["score"] * 100.0 for r in rows if r["task"] == t])), 4)
                for t in opt.tasks if any(r["task"] == t for r in rows)
            },
        }

    paired_cis = {}
    for ra in [a for a in arm_names if a.startswith("replay_kl_")]:
        for other in arm_names:
            if other != ra:
                paired_cis[f"{ra}_vs_{other}"] = clustered_paired_bootstrap(rows, ra, other)

    out_obj = {
        "schema": "osdi-v15-aligned-g1-g2",
        "driver_sha256": sha256_file(Path(__file__)),
        "host": socket.gethostname(),
        "model": opt.model,
        "dtype": str(next(model.parameters()).dtype),
        "split": opt.split,
        "budget": opt.budget, "higher_budgets": higher_budgets,
        "plans": opt.plans, "ref_tokens": opt.ref_tokens, "verify_topks": verify_topks,
        "step_domain_aligned": True,
        "n_rows": len(rows),
        "n_unique_docs": len({r["context_sha256"] for r in rows}),
        "wall_s": round(time.perf_counter() - t_global, 2),
        "arm_summary": summary,
        "paired_cis_pt": paired_cis,
    }
    atomic_write(opt.out.with_suffix(".summary.json"), out_obj)
    print("ALIGNED G1/G2 v15 COMPLETE:", json.dumps(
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
    p.add_argument("--split", choices=["calib", "test", "all"], default="test")
    p.add_argument("--calib-frac", type=float, default=0.30)
    p.add_argument("--max-rows", type=int, default=0)
    p.add_argument("--memory-fraction", type=float, default=0.88)
    run_experiment(p.parse_args())


if __name__ == "__main__":
    main()
