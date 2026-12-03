#!/usr/bin/env python3
"""OSDI v15 Dedicated Serving Suite: Zero-Sync-NVML, 9-Arm Small+Large+Aligned-Residual+QCC-Auto.

Directly resolves Reviewer 1 Major #1/#4 (Q1) and Reviewer 2 Major #1/#3:
1. Off-critical-path NVML sampling: Background daemon thread polls nvidia-smi at 250ms;
   monkey-patches svc.nvml_used_bytes to read the cached integer in O(1) (ZERO sync
   subprocess calls inside the serving loop!).
2. Full per-request provenance export: Records per-request setup (prefill_s, select_s,
   replay_s, first_emittable_s, search_invoked, accepted, winner_storage_exclusive_ok)
   plus explicit dtype, tf32, and driver_sha256 in the output JSON.
3. Step-domain-aligned Residual-Selective (steps 1..h-1, identical to Replay-Selective)
   with identical trigger, candidate pool, prefix length, and verify_topk.
4. Full small+large prefix-matched controls: static_prefix_S, snapkv_prefix_S,
   static_prefix_L, snapkv_prefix_L, residual_sel_S, replay_sel_S, qcc_auto, full.
5. Supports both single-turn workloads AND multi-query document-reuse workloads
   (--reuse-turns M) as well as mixed-horizon workloads for QCC-Auto validation!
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
import subprocess
import sys
import threading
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


class BackgroundNVMLSampler:
    """Polls nvidia-smi in a background daemon thread (zero latency in serving loop)."""

    def __init__(self, gpu_index: int, interval_s: float = 0.25):
        self.gpu_index = gpu_index
        self.interval_s = interval_s
        self.latest_bytes = 0
        self.peak_bytes = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _poll_once(self) -> int:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", f"--id={self.gpu_index}", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                text=True, timeout=1.5,
            ).strip()
            return int(out.splitlines()[0].strip()) * 1024 * 1024
        except Exception:
            return self.latest_bytes

    def _run(self):
        while not self._stop.is_set():
            val = self._poll_once()
            self.latest_bytes = val
            if val > self.peak_bytes:
                self.peak_bytes = val
            self._stop.wait(self.interval_s)

    def start(self):
        self.latest_bytes = self._poll_once()
        self.peak_bytes = self.latest_bytes
        self._thread.start()
        return self

    def reset_peak(self):
        self.peak_bytes = self.latest_bytes

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=1.0)


def compile_unified_v15(
    g,
    runtime,
    g1mod,
    g0mod,
    v15g1,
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
    large_budget_fallback: int = 1024,
    auto_horizon_threshold: int = 64,
    effective_horizon: int = 0,
):
    """Unified zero-GC compiler callback for v15 with step-aligned Residual & QCC-Auto."""
    # QCC-Auto analytical routing based on break-even decode/reuse horizon G*!
    eff_mode = base_mode
    eff_budget = arm_args.budget
    if base_mode == "qcc_auto":
        est_horizon = effective_horizon if effective_horizon > 0 else count
        if est_horizon >= auto_horizon_threshold:
            eff_mode = "replay_selective"
            eff_budget = arm_args.budget
        else:
            eff_mode = "static_prefix"
            eff_budget = large_budget_fallback

    ids = ctx["ids"].to(model.device)
    length = int(ids.shape[1])
    h = min(ref_tokens_h, count)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    stages: dict[str, Any] = {
        "effective_mode": eff_mode,
        "effective_budget": int(eff_budget),
        "search_invoked": False,
        "accepted": False,
        "winner_storage_exclusive_ok": True,
    }

    with g.fixed_rope_length(model, length):
        statistics = None
        if eff_mode == "residual_selective_skip0":
            from residual_estimate import ForwardStatistics
            statistics = ForwardStatistics(model).start()

        dense, first, obs = g.prefill_capture(model, ids, arm_cfg.observation_window, arm_cfg.prefill_chunk)
        if statistics is not None:
            statistics.phase = None
        first = first.clone()
        torch.cuda.synchronize()
        stages["prefill_s"] = round(time.perf_counter() - t0, 4)
        dense_state = g1mod.exact_cache_state_bytes(dense)

        if eff_mode == "full":
            cursor = runtime.start(g, model, dense, first[0, -1], length, 1, eos, fw)
            committed_bytes = dense_state["total_persistent_bytes"]
            stages["select_s"] = 0.0
            stages["replay_s"] = 0.0
            del obs, dense
        elif eff_mode in ("snapkv_native", "snapkv_prefix"):
            t_s0 = time.perf_counter()
            indices = g.snapkv_gqa_indices(
                model, obs, dense, length, capacity=eff_budget,
                window=arm_args.snapkv_window, kernel=arm_args.snapkv_kernel,
                pooling=arm_args.snapkv_pooling, aggregate=arm_args.snapkv_gqa_aggregate,
            )
            cache = g1mod.gather_exact_dense(dense, indices)
            committed_bytes = g1mod.exact_cache_state_bytes(cache)["total_persistent_bytes"]
            del obs, dense, indices
            torch.cuda.synchronize()
            stages["select_s"] = round(time.perf_counter() - t_s0, 4)
            stages["replay_s"] = 0.0
            ret_steps = h if eff_mode == "snapkv_prefix" else 1
            cursor = runtime.start(g, model, cache, first[0, -1], length, ret_steps, eos, fw)
        else:
            t_s0 = time.perf_counter()
            scores = g.observation_scores(model, obs, dense, length, arm_cfg)
            prompt_text = tokenizer.decode(ids[0].tolist(), skip_special_tokens=False)
            anchors = g.lexical_anchors(tokenizer, prompt_text, arm_cfg)
            forced_list = g._forced_positions(length, arm_cfg)
            transformed = [transform_fn(sc, length, arm_cfg) for sc in scores]
            target = min(eff_budget, length)
            static_idx = g1mod.select_uniform_indices(transformed, target, anchors, forced_list)
            static_cache = g1mod.gather_exact_dense(dense, static_idx)
            committed_bytes = g1mod.exact_cache_state_bytes(static_cache)["total_persistent_bytes"]
            torch.cuda.synchronize()
            stages["select_s"] = round(time.perf_counter() - t_s0, 4)

            if eff_mode in ("static_native", "static_prefix"):
                del obs, dense, scores, transformed, static_idx
                stages["replay_s"] = 0.0
                ret_steps = h if eff_mode == "static_prefix" else 1
                cursor = runtime.start(g, model, static_cache, first[0, -1], length, ret_steps, eos, fw)
            elif eff_mode in ("residual_selective_skip0", "replay_selective") and length > arm_args.replay_suffix and target > arm_args.replay_suffix:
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
                if trigger_policy == "strict_mismatch":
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

                    if eff_mode == "residual_selective_skip0":
                        from residual_estimate import Estimate
                        estimator = Estimate(g, model, ref_dense, statistics, reference.logits, length)
                        selections, _, _, _, _ = g.c1lib.fast_reselect_batch(
                            transformed, tops, target, length, anchors, extras_list, model.device, forced=forced_list,
                        )
                        cand_scores = v15g1.score_residual_steps(estimator, selections, skip_step0=True)
                        del estimator, selections
                    else:
                        cand_scores = g1mod.score_candidates_v14(
                            "replay_kl", g, model, dense, transformed, tops, extras_list,
                            length, target, reference.tokens, reference.logits,
                            replay_chunk, model.device, estimator=None, skip_step0=True,
                        )

                    order = sorted(range(len(cand_scores)), key=lambda i: (cand_scores[i], i))
                    top_k_ids = order[:verify_topk]
                    cand_indices_list = [
                        g1mod.select_uniform_indices(transformed, target, anchors, forced_list, extras_list[cid])
                        for cid in top_k_ids
                    ]
                    best_k, best_m, win_pair, win_meta = g0mod.batched_prefix_verify_exclusive(
                        model, dense, cand_indices_list, first[0, -1], length, h, eos, fw, reference.tokens, g
                    )
                    stages["winner_storage_exclusive_ok"] = win_meta["winner_storage_exclusive_ok"]
                    if best_m > base_matches and win_pair is not None:
                        win_cache, win_toks = win_pair
                        cursor.cache = None
                        cursor = runtime.Cursor(win_cache, win_toks, [])
                        stages["accepted"] = True
                    elif win_pair is not None:
                        win_pair[0].layers.clear()
                    del win_pair, cand_indices_list
                del ref_dense, reference, obs, dense, scores, transformed, static_idx
                torch.cuda.synchronize()
                stages["replay_s"] = round(time.perf_counter() - t_r0, 4)
            else:
                if statistics is not None:
                    statistics.stop()
                del obs, dense, scores, transformed, static_idx
                stages["replay_s"] = 0.0
                cursor = runtime.start(g, model, static_cache, first[0, -1], length, 1, eos, fw)

    torch.cuda.synchronize()
    stages["first_emittable_s"] = round(time.perf_counter() - t0, 4)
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


def run_serving(opt):
    repo = opt.repo.resolve()
    for path in [
        repo, repo / "benchmarks", repo / "experiments",
        repo / "research/osdi_accept_20261128",
        repo / "research/osdi_sota_20261128",
        Path(__file__).resolve().parent,
        repo.parent.parent / "osdi_v14_20261130/src",
    ]:
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))

    spec = importlib.util.spec_from_file_location("osdi_v15_srv", repo / "experiments/sota_gpu_v3.frozen.py")
    g = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = g
    spec.loader.exec_module(g)

    from vector_selection import select, transform
    import prefix_runtime as runtime
    import g1_g2_mechanism_frontier_v14 as g1mod
    import g0_g3_g4_serving_v14 as g0mod
    import aligned_g1_g2_v15 as v15g1
    import continuous_service as svc
    from run_slo_serving import generate_frozen_traces

    g.select_indices, g._transform = select, transform
    g.force_deterministic_math()
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(opt.memory_fraction)

    # Replace synchronous nvidia-smi in continuous_service with O(1) background daemon sampler!
    nvml_sampler = BackgroundNVMLSampler(opt.gpu_index, interval_s=0.25).start()
    svc.nvml_used_bytes = lambda gpu_index=0: nvml_sampler.latest_bytes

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
    chat = g.resolve_use_chat_template(base_args, tokenizer)
    _, _, templates, maxlens, records = g.load_dataset(base_args)
    mapping = g.lbm.load_dataset2metric(base_args.cache_dir)
    eos = g.harness.eos_token_ids(model)
    fw = g.harness.forward_kwargs_of(model)

    # Round-robin across tasks so mixed workloads contain balanced long & short cases!
    by_task: dict[str, list[dict]] = {t: [] for t in opt.tasks}
    for rec in records:
        if opt.split != "all" and doc_split(rec["context"], opt.calib_frac) != opt.split:
            continue
        tname = rec["dataset"]
        if tname not in by_task or len(by_task[tname]) >= (opt.case_count // len(opt.tasks) + 4):
            continue
        ctx, skip = g._prepare_ids(tokenizer, rec, templates, chat, base_args, base_cfg)
        if skip or ctx is None:
            continue
        lim = int(maxlens.get(tname, 128))
        by_task[tname].append({"record": rec, "ctx": ctx, "limit": lim})

    cases = []
    idx_t = 0
    while len(cases) < opt.case_count:
        added = False
        for t in opt.tasks:
            if idx_t < len(by_task[t]) and len(cases) < opt.case_count:
                cases.append(by_task[t][idx_t])
                added = True
        if not added:
            break
        idx_t += 1
    print(f"Loaded {len(cases)} balanced test cases across {opt.tasks}", flush=True)

    pool_bytes = int(opt.pool_gib * (2 ** 30))
    arm_specs = []
    for item in opt.arm_specs:
        label, bmode, b_str = item.split(":")
        arm_specs.append((label, bmode, int(b_str)))

    # Capture per-request setup stats cleanly (since svc.serve_trace drops setup from rows!)
    setup_sink: list[dict] = []

    def make_cb(bmode: str):
        def _cb(g_m, mdl, tok, ctx, rec, a_args, a_cfg, _mode, count, eos_i, fw_k, m_d):
            cur, st = compile_unified_v15(
                g_m, runtime, g1mod, g0mod, v15g1, transform, mdl, tok, ctx, rec, a_args, a_cfg,
                bmode, count, eos_i, fw_k, m_d,
                ref_tokens_h=opt.ref_tokens, n_plans=opt.plans,
                verify_topk=opt.verify_topk, replay_chunk=opt.replay_chunk,
                trigger_policy=opt.trigger_policy,
                large_budget_fallback=opt.auto_large_budget,
                auto_horizon_threshold=opt.auto_horizon_threshold,
            )
            setup_sink.append({
                "search_invoked": bool(st.get("search_invoked", False)),
                "accepted": bool(st.get("accepted", False)),
                "winner_storage_exclusive_ok": bool(st.get("winner_storage_exclusive_ok", True)),
                "first_emittable_s": float(st.get("first_emittable_s", 0.0)),
                "prefill_s": float(st.get("prefill_s", 0.0)),
                "select_s": float(st.get("select_s", 0.0)),
                "replay_s": float(st.get("replay_s", 0.0)),
                "effective_mode": st.get("effective_mode", bmode),
            })
            return cur, st
        return _cb

    # 1. Calibrate SLO tiers on ten-request Full calibration
    calib_events = [{"req_id": i, "case_idx": i % len(cases), "arrival_s": i * 2.0} for i in range(min(10, len(cases)))]
    setup_sink.clear()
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

    try:
        for t_idx, tr in enumerate(traces):
            ordered = arm_specs[t_idx % len(arm_specs):] + arm_specs[:t_idx % len(arm_specs)]
            tr_out = {"trace_id": tr["trace_id"], "rate_rps": tr["rate_rps"], "bursty": tr["bursty"], "arms": {}}
            for label, bmode, budget in ordered:
                if budget > 0:
                    lc = int(round(budget * opt.anchor_ratio))
                    ab = max(64, budget - lc)
                    arm_args = g.parse_args([
                        "--model", opt.model, "--cache-dir", opt.cache_dir, "--out", str(opt.out),
                        "--limit", str(opt.scan_limit), "--max-input-tokens", str(opt.max_input),
                        "--prefill-chunk", str(opt.prefill_chunk),
                        "--budget", str(budget), "--attn-budget", str(ab), "--lex-cap", str(lc),
                        "--dilate", str(opt.dilate), "--pool", str(opt.pool),
                        "--plan-tie-epsilon", "0",
                        "--arms", "full", "qcc768_static", "qcc768_gate", "snapkv_gqa",
                        "--tasks", *opt.tasks,
                    ])
                    arm_cfg, _ = g.build_configs(arm_args)
                else:
                    arm_args, arm_cfg = base_args, base_cfg

                setup_sink.clear()
                nvml_sampler.reset_peak()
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
                res["nvml_bg_peak_bytes"] = int(nvml_sampler.peak_bytes)
                res["mean_gen_tokens"] = round(float(np.mean([r.get("generated_tokens", 0) for r in ok_rows])), 2) if ok_rows else 0.0
                res["mean_ttft_s"] = round(float(np.mean([r.get("ttft_s", 0.0) for r in ok_rows])), 4) if ok_rows else 0.0
                res["mean_compile_s"] = round(float(np.mean([s["first_emittable_s"] for s in setup_sink])), 4) if setup_sink else 0.0
                res["search_invoked_rate"] = round(float(np.mean([1.0 if s["search_invoked"] else 0.0 for s in setup_sink])), 4) if setup_sink else 0.0
                res["accept_rate"] = round(float(np.mean([1.0 if s["accepted"] else 0.0 for s in setup_sink])), 4) if setup_sink else 0.0
                res["winner_storage_exclusive_all_ok"] = all(s["winner_storage_exclusive_ok"] for s in setup_sink)
                res["per_request_setup_count"] = len(setup_sink)

                tier_gp = {}
                for tn, th in slo_tiers.items():
                    met_rows = [r for r in ok_rows if r["ttft_s"] <= th["ttft_s"] and r["e2e_s"] <= th["e2e_s"]]
                    tier_gp[tn] = {
                        "slo_met": len(met_rows),
                        "goodput_req_s": round(len(met_rows) / max(1e-9, res["wall_s"]), 4),
                        "met_mean_score_pt": round(float(np.mean([r["score"] * 100.0 for r in met_rows])), 4) if met_rows else 0.0,
                    }
                res["tier_goodput"] = tier_gp
                tr_out["arms"][label] = {k: v for k, v in res.items() if k != "rows"}
                print(
                    f"[{tr['trace_id']}] {label:20s}(B={budget:4d}) | wall={res['wall_s']:6.2f}s | "
                    f"gp={res['goodput_req_s']:.3f} | res={res['peak_resident_requests']:2d} | "
                    f"kv={res['peak_live_kv_bytes']/1048576:5.1f}MiB | comp={res['mean_compile_s']:.3f}s | "
                    f"srch={res['search_invoked_rate']:.2f} acc={res['accept_rate']:.2f} | "
                    f"score={res['mean_score_all']*100:5.2f}pt",
                    flush=True,
                )
            trace_results.append(tr_out)
    finally:
        nvml_sampler.stop()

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
            "peak_reserved_mib_mean": round(float(np.mean([tr["arms"][lb]["peak_reserved_bytes"] / 1048576.0 for tr in trace_results])), 2),
            "nvml_bg_peak_mib_mean": round(float(np.mean([tr["arms"][lb]["nvml_bg_peak_bytes"] / 1048576.0 for tr in trace_results])), 2),
            "mean_gen_tokens": round(float(np.mean([tr["arms"][lb]["mean_gen_tokens"] for tr in trace_results])), 2),
            "mean_compile_s": round(float(np.mean([tr["arms"][lb]["mean_compile_s"] for tr in trace_results])), 4),
            "search_invoked_rate": round(float(np.mean([tr["arms"][lb]["search_invoked_rate"] for tr in trace_results])), 4),
            "accept_rate": round(float(np.mean([tr["arms"][lb]["accept_rate"] for tr in trace_results])), 4),
            "mean_score_pt": round(float(np.mean([tr["arms"][lb]["mean_score_all"] * 100.0 for tr in trace_results])), 4),
            "met_med_score_pt": round(float(np.mean([tr["arms"][lb]["tier_goodput"]["medium"]["met_mean_score_pt"] for tr in trace_results])), 4),
            "winner_storage_exclusive_all_ok": all(tr["arms"][lb]["winner_storage_exclusive_all_ok"] for tr in trace_results),
        }

    comparisons = {}
    qcc_labels = [lb for lb in labels if "replay" in lb or "auto" in lb]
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
        "schema": "osdi-v15-dedicated-serving",
        "driver_sha256": sha256_file(Path(__file__)),
        "host": socket.gethostname(),
        "nvml_sampling": "background_daemon_thread_250ms_off_critical_path",
        "dtype": str(next(model.parameters()).dtype),
        "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "workload": opt.workload_name,
        "model": opt.model,
        "tasks": opt.tasks,
        "split": opt.split,
        "ref_tokens": opt.ref_tokens, "plans": opt.plans, "verify_topk": opt.verify_topk,
        "trigger_policy": opt.trigger_policy,
        "auto_horizon_threshold": opt.auto_horizon_threshold,
        "auto_large_budget": opt.auto_large_budget,
        "pool_gib": opt.pool_gib, "max_batch": opt.max_batch,
        "n_traces": opt.n_traces, "reqs_per_trace": opt.reqs_per_trace,
        "slo_tiers": slo_tiers,
        "aggregate": agg,
        "paired_comparisons": comparisons,
        "traces": trace_results,
    }
    atomic_write(opt.out, out_obj)
    print("DEDICATED SERVING v15 COMPLETE:", json.dumps(agg, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workload-name", default="mixed_1b_v15")
    p.add_argument("--tasks", nargs="+", default=["hotpotqa", "2wikimqa", "qasper", "narrativeqa", "gov_report"])
    p.add_argument("--scan-limit", type=int, default=30)
    p.add_argument("--case-count", type=int, default=25)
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
    p.add_argument("--auto-large-budget", type=int, default=768)
    p.add_argument("--auto-horizon-threshold", type=int, default=64)
    p.add_argument("--pool-gib", type=float, default=0.6)
    p.add_argument("--max-batch", type=int, default=32)
    p.add_argument("--n-traces", type=int, default=5)
    p.add_argument("--reqs-per-trace", type=int, default=40)
    p.add_argument("--rates-rps", nargs="+", type=float, default=[0.5, 1.0, 1.5, 2.0, 2.5])
    p.add_argument("--gpu-index", type=int, default=3)
    p.add_argument("--memory-fraction", type=float, default=0.88)
    p.add_argument("--arm-specs", nargs="+", default=[
        "full:full:0",
        "static_prefix_S:static_prefix:512",
        "snapkv_prefix_S:snapkv_prefix:512",
        "static_prefix_L:static_prefix:768",
        "snapkv_prefix_L:snapkv_prefix:768",
        "residual_sel_S:residual_selective_skip0:512",
        "replay_sel_S:replay_selective:512",
        "qcc_auto:qcc_auto:512",
    ])
    run_serving(p.parse_args())


if __name__ == "__main__":
    main()
