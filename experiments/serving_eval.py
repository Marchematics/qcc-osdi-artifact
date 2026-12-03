#!/usr/bin/env python3
"""OSDI v17 Dedicated Serving Suite: Active Replay Continuation, Fixed Reservation, Decode-OOM Safety.

Closes all v16 independent review serving & accounting gaps:
1. Default strict_mismatch + verify_topk=4 so Replay and step-aligned Residual achieve real
   non-zero accepted candidate substitutions that enter batched continuation.
2. Separates all verification and continuation counters:
   - winner_checks_executed / winner_checks_passed
   - accepted_substitutions (compiler accepted a verified winner)
   - accepted_substitutions_admitted (accepted winner entered ContinuousBatchPool)
   - accepted_continuation_steps (batched decode steps executed by admitted winners)
3. Exact post-compile reservation: actual_need = (kv_len + max(0, limit - len(cur.tokens) + 1)) * slot_bytes.
4. Decode-time CUDA OOM handler wrapping pool.step(...) cleanly.
5. Reports both offered-request quality (rejected=0) and common-admitted-cohort quality,
   plus paired bootstrap 95% CIs for both goodput and quality.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import sys
import time
from typing import Any

import numpy as np
import torch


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


def serve_trace_v17(
    g,
    runtime,
    g1mod,
    g0mod,
    v15g1,
    v15srv,
    transform_fn,
    model,
    tokenizer,
    cases: list[dict],
    events: list[dict],
    base_args,
    base_cfg,
    bmode: str,
    arm_budget: int,
    eos: set[int],
    fw: tuple,
    mapping: dict,
    pool_bytes: int,
    max_batch: int,
    ttft_slo_s: float,
    e2e_slo_s: float,
    opt,
    nvml_sampler,
) -> dict:
    """Continuous-batching trace loop with exact reservation, decode-OOM safety, and full winner tracking."""
    import continuous_service as svc

    num_layers = model.config.num_hidden_layers
    scalar_bytes = next(model.parameters()).element_size()
    slot_bytes = 2 * num_layers * model.config.num_key_value_heads * (
        model.config.hidden_size // model.config.num_attention_heads
    ) * scalar_bytes

    def build_arm_cfg(budget: int):
        if budget <= 0:
            return base_args, base_cfg
        lc = int(round(budget * opt.anchor_ratio))
        ab = max(64, budget - lc)
        a_args = g.parse_args([
            "--model", opt.model, "--cache-dir", opt.cache_dir, "--out", str(opt.out),
            "--limit", str(opt.scan_limit), "--max-input-tokens", str(opt.max_input),
            "--prefill-chunk", str(opt.prefill_chunk),
            "--budget", str(budget), "--attn-budget", str(ab), "--lex-cap", str(lc),
            "--dilate", str(opt.dilate), "--pool", str(opt.pool),
            "--plan-tie-epsilon", "0",
            "--arms", "full", "qcc768_static", "qcc768_gate", "snapkv_gqa",
            "--tasks", *opt.tasks,
        ])
        a_cfg, _ = g.build_configs(a_args)
        return a_args, a_cfg

    cfg_cache: dict[int, tuple] = {}

    def get_cfg(b: int):
        if b not in cfg_cache:
            cfg_cache[b] = build_arm_cfg(b)
        return cfg_cache[b]

    pool = svc.ContinuousBatchPool(num_layers, model.device)
    waiting = list(events)
    completed: list[dict] = []
    reserved_bytes = 0
    peak_live_kv_bytes = 0
    peak_allocated_bytes = 0
    peak_resident = 0
    n_pool_reject = 0
    n_cuda_oom = 0
    winner_checks_executed = 0
    winner_checks_passed = 0
    accepted_substitutions = 0
    accepted_substitutions_admitted = 0
    accepted_continuation_steps = 0
    setup_records: list[dict] = []

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    nvml_sampler.reset_peak()
    t_start = time.perf_counter()

    def now_s() -> float:
        return time.perf_counter() - t_start

    with torch.inference_mode():
        while waiting or len(pool) > 0:
            now = now_s()
            admitted_any = False
            while waiting and waiting[0]["arrival_s"] <= now and (len(pool) < max_batch):
                ev = waiting[0]
                case = cases[ev["case_idx"]]
                prompt_len = case["ctx"]["prompt_tokens"]
                limit = case["limit"]

                if bmode == "qcc_auto":
                    if limit >= opt.auto_horizon_threshold:
                        eff_mode = "replay_selective"
                        eff_budget = arm_budget
                    else:
                        eff_mode = "static_prefix"
                        eff_budget = opt.auto_large_budget
                else:
                    eff_mode = bmode
                    eff_budget = arm_budget

                kept_est = prompt_len if eff_mode == "full" else min(eff_budget, prompt_len)
                prefix_est = 1 if eff_mode in ("full", "static_native", "snapkv_native") else min(opt.ref_tokens, limit)
                rem_est = max(0, limit - prefix_est + 1)
                need_bytes = (kept_est + prefix_est - 1 + rem_est) * slot_bytes

                if need_bytes > pool_bytes:
                    waiting.pop(0)
                    n_pool_reject += 1
                    completed.append({
                        "req_id": ev["req_id"], "status": "pool_reject",
                        "score": 0.0, "ttft_s": float("inf"), "e2e_s": float("inf"),
                        "generated_tokens": 0, "accepted": False,
                    })
                    continue

                if reserved_bytes + need_bytes > pool_bytes:
                    break

                waiting.pop(0)
                a_args, a_cfg = get_cfg(eff_budget)
                try:
                    cur, setup = v15srv.compile_unified_v15(
                        g, runtime, g1mod, g0mod, v15g1, transform_fn, model, tokenizer,
                        case["ctx"], case["record"], a_args, a_cfg,
                        eff_mode, limit, eos, fw, mapping,
                        ref_tokens_h=opt.ref_tokens, n_plans=opt.plans,
                        verify_topk=opt.verify_topk, replay_chunk=opt.replay_chunk,
                        trigger_policy=opt.trigger_policy,
                    )
                    setup_records.append(setup)
                    if setup.get("search_invoked", False):
                        winner_checks_executed += 1
                        if setup.get("winner_storage_exclusive_ok", False):
                            winner_checks_passed += 1
                    is_accepted = bool(setup.get("accepted", False))
                    if is_accepted:
                        accepted_substitutions += 1

                    ttft = now_s() - ev["arrival_s"]
                    if cur.tokens[-1] in eos or len(cur.tokens) >= limit:
                        fin = now_s()
                        e2e = fin - ev["arrival_s"]
                        txt = g._decode(tokenizer, cur.tokens)
                        sc = float(g.lbm.score_record(case["record"]["dataset"], txt, case["record"], mapping))
                        cur.cache = None
                        completed.append({
                            "req_id": ev["req_id"], "status": "ok",
                            "score": sc, "ttft_s": ttft, "e2e_s": e2e,
                            "generated_tokens": len(cur.tokens), "accepted": is_accepted,
                        })
                    else:
                        if is_accepted:
                            accepted_substitutions_admitted += 1
                        setup["init_tokens_len"] = len(cur.tokens)
                        rem_tokens = max(0, limit - len(cur.tokens) + 1)
                        actual_need = (cur.cache.get_seq_length() + rem_tokens) * slot_bytes
                        req = svc.ActiveRequest(
                            req_idx=ev["req_id"], row_id=ev["case_idx"],
                            prompt_len=prompt_len, kv_len=cur.cache.get_seq_length(),
                            tokens=list(cur.tokens), output_limit=limit,
                            reservation_bytes=actual_need, arrival_s=ev["arrival_s"],
                            admit_s=now_s(), ttft_s=ttft, setup=setup, cache=cur.cache,
                        )
                        pool.add_requests([req])
                        reserved_bytes += actual_need
                        admitted_any = True
                except torch.OutOfMemoryError:
                    n_cuda_oom += 1
                    gc.collect()
                    torch.cuda.empty_cache()
                    completed.append({
                        "req_id": ev["req_id"], "status": "cuda_oom",
                        "score": 0.0, "ttft_s": float("inf"), "e2e_s": float("inf"),
                        "generated_tokens": 0, "accepted": False,
                    })

            peak_resident = max(peak_resident, len(pool))
            peak_live_kv_bytes = max(peak_live_kv_bytes, pool.live_kv_bytes())
            if torch.cuda.is_available():
                peak_allocated_bytes = max(peak_allocated_bytes, int(torch.cuda.max_memory_allocated()))

            if len(pool) > 0:
                try:
                    fin_reqs = pool.step(model, eos, fw, now_s)
                    for r in fin_reqs:
                        reserved_bytes = max(0, reserved_bytes - r.reservation_bytes)
                        txt = g._decode(tokenizer, r.tokens)
                        case = cases[r.row_id]
                        sc = float(g.lbm.score_record(case["record"]["dataset"], txt, case["record"], mapping))
                        r_acc = bool(r.setup.get("accepted", False))
                        if r_acc:
                            accepted_continuation_steps += max(0, len(r.tokens) - int(r.setup.get("init_tokens_len", len(r.tokens))))
                        completed.append({
                            "req_id": r.req_idx, "status": "ok",
                            "score": sc, "ttft_s": r.ttft_s, "e2e_s": r.finish_s - r.arrival_s,
                            "generated_tokens": len(r.tokens), "accepted": r_acc,
                        })
                    peak_live_kv_bytes = max(peak_live_kv_bytes, pool.live_kv_bytes())
                except torch.OutOfMemoryError:
                    for r in pool.requests:
                        n_cuda_oom += 1
                        reserved_bytes = max(0, reserved_bytes - r.reservation_bytes)
                        completed.append({
                            "req_id": r.req_idx, "status": "cuda_oom",
                            "score": 0.0, "ttft_s": float("inf"), "e2e_s": float("inf"),
                            "generated_tokens": len(r.tokens), "accepted": bool(r.setup.get("accepted", False)),
                        })
                    if pool.cache is not None:
                        pool.cache.layers.clear()
                    pool.cache = None
                    pool.requests.clear()
                    pool.valid_starts.clear()
                    pool.width = 0
                    gc.collect()
                    torch.cuda.empty_cache()
            elif not admitted_any and waiting:
                sleep_dt = min(0.02, max(0.0, waiting[0]["arrival_s"] - now_s()))
                if sleep_dt > 0:
                    time.sleep(sleep_dt)

    wall_s = now_s()
    ok_rows = [r for r in completed if r["status"] == "ok"]
    slo_met = sum(1 for r in ok_rows if r["ttft_s"] <= ttft_slo_s and r["e2e_s"] <= e2e_slo_s)
    return {
        "n_total": len(events),
        "n_completed": len(ok_rows),
        "n_pool_reject": n_pool_reject,
        "n_cuda_oom": n_cuda_oom,
        "slo_met": slo_met,
        "wall_s": round(wall_s, 4),
        "throughput_req_s": round(len(ok_rows) / max(1e-9, wall_s), 4),
        "goodput_req_s": round(slo_met / max(1e-9, wall_s), 4),
        "mean_score_all": round(float(np.mean([r["score"] for r in completed])), 6) if completed else 0.0,
        "mean_score_ok": round(float(np.mean([r["score"] for r in ok_rows])), 6) if ok_rows else 0.0,
        "ttft_p50_s": round(float(np.percentile([r["ttft_s"] for r in ok_rows], 50)), 4) if ok_rows else 0.0,
        "ttft_p95_s": round(float(np.percentile([r["ttft_s"] for r in ok_rows], 95)), 4) if ok_rows else 0.0,
        "e2e_p50_s": round(float(np.percentile([r["e2e_s"] for r in ok_rows], 50)), 4) if ok_rows else 0.0,
        "e2e_p95_s": round(float(np.percentile([r["e2e_s"] for r in ok_rows], 95)), 4) if ok_rows else 0.0,
        "peak_resident_requests": peak_resident,
        "peak_live_kv_bytes": int(peak_live_kv_bytes),
        "peak_allocated_bytes": int(peak_allocated_bytes),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()) if torch.cuda.is_available() else 0,
        "nvml_bg_peak_bytes": int(nvml_sampler.peak_bytes),
        "mean_gen_tokens": round(float(np.mean([r["generated_tokens"] for r in ok_rows])), 2) if ok_rows else 0.0,
        "mean_compile_s": round(float(np.mean([s["first_emittable_s"] for s in setup_records])), 4) if setup_records else 0.0,
        "search_invoked_rate": round(float(np.mean([1.0 if s["search_invoked"] else 0.0 for s in setup_records])), 4) if setup_records else 0.0,
        "accept_rate": round(float(np.mean([1.0 if s["accepted"] else 0.0 for s in setup_records])), 4) if setup_records else 0.0,
        "winner_checks_executed": winner_checks_executed,
        "winner_checks_passed": winner_checks_passed,
        "accepted_substitutions": accepted_substitutions,
        "accepted_substitutions_admitted": accepted_substitutions_admitted,
        "accepted_continuation_steps": accepted_continuation_steps,
        "rows": completed,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workload-name", default="long_1b_v17")
    p.add_argument("--tasks", nargs="+", default=["qasper", "narrativeqa", "gov_report", "multi_news"])
    p.add_argument("--scan-limit", type=int, default=40)
    p.add_argument("--case-count", type=int, default=32)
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
    p.add_argument("--verify-topk", type=int, default=4)
    p.add_argument("--replay-chunk", type=int, default=32)
    p.add_argument("--trigger-policy", choices=["strict_mismatch", "half_mismatch"], default="strict_mismatch")
    p.add_argument("--auto-large-budget", type=int, default=1024)
    p.add_argument("--auto-horizon-threshold", type=int, default=128)
    p.add_argument("--pool-gib", type=float, default=0.22)
    p.add_argument("--max-batch", type=int, default=32)
    p.add_argument("--n-traces", type=int, default=5)
    p.add_argument("--reqs-per-trace", type=int, default=48)
    p.add_argument("--rates-rps", nargs="+", type=float, default=[0.5, 1.0, 1.5, 2.0, 2.5])
    p.add_argument("--gpu-index", type=int, default=0)
    p.add_argument("--memory-fraction", type=float, default=0.88)
    p.add_argument("--arm-specs", nargs="+", default=[
        "full:full:0",
        "static_prefix_512:static_prefix:512",
        "snapkv_prefix_512:snapkv_prefix:512",
        "static_prefix_1024:static_prefix:1024",
        "snapkv_prefix_1024:snapkv_prefix:1024",
        "residual_sel_512:residual_selective_skip0:512",
        "replay_sel_512:replay_selective:512",
        "qcc_auto:qcc_auto:512",
    ])
    opt = p.parse_args()

    repo = opt.repo.resolve()
    for path in [
        repo, repo / "benchmarks", repo / "experiments",
        repo / "research/osdi_accept_20261128",
        repo / "research/osdi_sota_20261128",
        repo / "research/osdi_v14_20261130/src",
        repo / "research/osdi_v15_20261130/src",
        repo.parent.parent / "osdi_v14_20261130/src",
        repo.parent.parent / "osdi_v15_20261130/src",
        Path(__file__).resolve().parent,
    ]:
        if path.exists() and str(path) not in sys.path:
            sys.path.insert(0, str(path))

    spec = importlib.util.spec_from_file_location("osdi_v17_srv", repo / "experiments/sota_gpu_v3.frozen.py")
    g = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = g
    spec.loader.exec_module(g)

    from vector_selection import select, transform
    import prefix_runtime as runtime
    import g1_g2_mechanism_frontier_v14 as g1mod
    import g0_g3_g4_serving_v14 as g0mod
    import aligned_g1_g2_v15 as v15g1
    import dedicated_serving_v15 as v15srv
    import continuous_service as svc
    from run_slo_serving import generate_frozen_traces

    g.select_indices, g._transform = select, transform
    g.force_deterministic_math()
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(opt.memory_fraction)

    nvml_sampler = v15srv.BackgroundNVMLSampler(opt.gpu_index, interval_s=0.25).start()
    svc.nvml_used_bytes = lambda gpu_index=0: nvml_sampler.latest_bytes

    lc = int(round(opt.budget * opt.anchor_ratio))
    ab = max(64, opt.budget - lc)
    base_args = g.parse_args([
        "--model", opt.model, "--cache-dir", opt.cache_dir, "--out", str(opt.out),
        "--limit", str(opt.scan_limit), "--max-input-tokens", str(opt.max_input),
        "--prefill-chunk", str(opt.prefill_chunk),
        "--budget", str(opt.budget), "--attn-budget", str(ab), "--lex-cap", str(lc),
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
        by_task[tname].append({"record": rec, "ctx": ctx, "limit": int(maxlens.get(tname, 128))})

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
    print(f"Loaded {len(cases)} balanced {opt.split} cases across {opt.tasks}", flush=True)

    pool_bytes = int(opt.pool_gib * (2 ** 30))
    arm_specs = [(s.split(":")[0], s.split(":")[1], int(s.split(":")[2])) for s in opt.arm_specs]

    calib_events = [{"req_id": i, "case_idx": i % len(cases), "arrival_s": i * 2.0} for i in range(min(10, len(cases)))]
    calib_full = serve_trace_v17(
        g, runtime, g1mod, g0mod, v15g1, v15srv, transform, model, tokenizer,
        cases, calib_events, base_args, base_cfg, "full", 0, eos, fw, mapping,
        pool_bytes=max(pool_bytes, 4 * (2 ** 30)), max_batch=opt.max_batch, ttft_slo_s=1e9, e2e_slo_s=1e9,
        opt=opt, nvml_sampler=nvml_sampler,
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
            raw_rows_by_arm: dict[str, list[dict]] = {}
            for label, bmode, budget in ordered:
                res = serve_trace_v17(
                    g, runtime, g1mod, g0mod, v15g1, v15srv, transform, model, tokenizer,
                    cases, tr["events"], base_args, base_cfg, bmode, budget, eos, fw, mapping,
                    pool_bytes=pool_bytes, max_batch=opt.max_batch,
                    ttft_slo_s=slo_tiers["medium"]["ttft_s"],
                    e2e_slo_s=slo_tiers["medium"]["e2e_s"],
                    opt=opt, nvml_sampler=nvml_sampler,
                )
                ok_rows = [r for r in res["rows"] if r["status"] == "ok"]
                raw_rows_by_arm[label] = res["rows"]
                tier_gp = {}
                for tn, th in slo_tiers.items():
                    met_rows = [r for r in ok_rows if r["ttft_s"] <= th["ttft_s"] and r["e2e_s"] <= th["e2e_s"]]
                    tier_gp[tn] = {
                        "slo_met": len(met_rows),
                        "goodput_req_s": round(len(met_rows) / max(1e-9, res["wall_s"]), 4),
                    }
                res["tier_goodput"] = tier_gp
                tr_out["arms"][label] = {k: v for k, v in res.items() if k != "rows"}
                print(
                    f"[{tr['trace_id']}] {label:20s}(B={budget:4d}) | wall={res['wall_s']:6.2f}s | "
                    f"gp={res['goodput_req_s']:.3f} | res={res['peak_resident_requests']:2d} | "
                    f"kv={res['peak_live_kv_bytes']/1048576:5.1f}MiB | rej={res['n_pool_reject']} oom={res['n_cuda_oom']} | "
                    f"acc_adm={res['accepted_substitutions_admitted']}/{res['accepted_substitutions']} "
                    f"steps={res['accepted_continuation_steps']} | score={res['mean_score_all']*100:5.2f}pt",
                    flush=True,
                )

            # Common-admitted cohort across all compressed arms (and across all arms incl full)
            comp_labels = [lb for lb, bm, _ in arm_specs if bm != "full"]
            common_comp_ids = None
            for lb in comp_labels:
                ok_ids = {r["req_id"] for r in raw_rows_by_arm[lb] if r["status"] == "ok"}
                common_comp_ids = ok_ids if common_comp_ids is None else (common_comp_ids & ok_ids)
            common_all_ids = set(common_comp_ids or set())
            for lb, bm, _ in arm_specs:
                if bm == "full":
                    ok_ids = {r["req_id"] for r in raw_rows_by_arm[lb] if r["status"] == "ok"}
                    common_all_ids &= ok_ids
            for lb in raw_rows_by_arm:
                by_id = {r["req_id"]: r["score"] for r in raw_rows_by_arm[lb] if r["status"] == "ok"}
                tr_out["arms"][lb]["common_comp_n"] = len(common_comp_ids or set())
                tr_out["arms"][lb]["mean_score_common_comp"] = round(
                    float(np.mean([by_id.get(i, 0.0) for i in common_comp_ids])) if common_comp_ids else 0.0, 6
                )
                tr_out["arms"][lb]["common_all_n"] = len(common_all_ids)
                tr_out["arms"][lb]["mean_score_common_all"] = round(
                    float(np.mean([by_id[i] for i in common_all_ids])) if common_all_ids else 0.0, 6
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
            "n_completed_total": sum(tr["arms"][lb]["n_completed"] for tr in trace_results),
            "n_pool_reject_total": sum(tr["arms"][lb]["n_pool_reject"] for tr in trace_results),
            "n_cuda_oom_total": sum(tr["arms"][lb]["n_cuda_oom"] for tr in trace_results),
            "slo_met_tight_total": sum(tr["arms"][lb]["tier_goodput"]["tight"]["slo_met"] for tr in trace_results),
            "slo_met_med_total": sum(tr["arms"][lb]["tier_goodput"]["medium"]["slo_met"] for tr in trace_results),
            "slo_met_loose_total": sum(tr["arms"][lb]["tier_goodput"]["loose"]["slo_met"] for tr in trace_results),
            "goodput_med_mean": round(float(np.mean(gp_m)), 4),
            "goodput_tight_mean": round(float(np.mean(gp_t)), 4),
            "goodput_loose_mean": round(float(np.mean(gp_l)), 4),
            "throughput_mean": round(float(np.mean([tr["arms"][lb]["throughput_req_s"] for tr in trace_results])), 4),
            "peak_resident_mean": round(float(np.mean([tr["arms"][lb]["peak_resident_requests"] for tr in trace_results])), 2),
            "peak_live_kv_mib_mean": round(float(np.mean([tr["arms"][lb]["peak_live_kv_bytes"] / 1048576.0 for tr in trace_results])), 2),
            "peak_allocated_mib_mean": round(float(np.mean([tr["arms"][lb]["peak_allocated_bytes"] / 1048576.0 for tr in trace_results])), 2),
            "nvml_bg_peak_mib_mean": round(float(np.mean([tr["arms"][lb]["nvml_bg_peak_bytes"] / 1048576.0 for tr in trace_results])), 2),
            "mean_gen_tokens": round(float(np.mean([tr["arms"][lb]["mean_gen_tokens"] for tr in trace_results])), 2),
            "mean_compile_s": round(float(np.mean([tr["arms"][lb]["mean_compile_s"] for tr in trace_results])), 4),
            "search_invoked_rate": round(float(np.mean([tr["arms"][lb]["search_invoked_rate"] for tr in trace_results])), 4),
            "accept_rate": round(float(np.mean([tr["arms"][lb]["accept_rate"] for tr in trace_results])), 4),
            "winner_checks_executed": sum(tr["arms"][lb]["winner_checks_executed"] for tr in trace_results),
            "winner_checks_passed": sum(tr["arms"][lb]["winner_checks_passed"] for tr in trace_results),
            "accepted_substitutions_total": sum(tr["arms"][lb]["accepted_substitutions"] for tr in trace_results),
            "accepted_substitutions_admitted_total": sum(tr["arms"][lb]["accepted_substitutions_admitted"] for tr in trace_results),
            "accepted_continuation_steps_total": sum(tr["arms"][lb]["accepted_continuation_steps"] for tr in trace_results),
            "mean_score_pt": round(float(np.mean([tr["arms"][lb]["mean_score_all"] * 100.0 for tr in trace_results])), 4),
            "mean_score_ok_pt": round(float(np.mean([tr["arms"][lb]["mean_score_ok"] * 100.0 for tr in trace_results])), 4),
            "mean_score_common_comp_pt": round(float(np.mean([tr["arms"][lb]["mean_score_common_comp"] * 100.0 for tr in trace_results])), 4),
        }

    comparisons = {}
    qcc_labels = [lb for lb in labels if "replay" in lb or "auto" in lb]
    for ql in qcc_labels:
        for bl in labels:
            if bl != ql:
                qa = [tr["arms"][ql]["tier_goodput"]["medium"]["goodput_req_s"] for tr in trace_results]
                qb = [tr["arms"][bl]["tier_goodput"]["medium"]["goodput_req_s"] for tr in trace_results]
                comparisons[f"{ql}_vs_{bl}_goodput"] = v15srv.paired_stats(qa, qb)
                sa = [tr["arms"][ql]["mean_score_all"] * 100.0 for tr in trace_results]
                sb = [tr["arms"][bl]["mean_score_all"] * 100.0 for tr in trace_results]
                comparisons[f"{ql}_vs_{bl}_score"] = v15srv.paired_stats(sa, sb)

    out_obj = {
        "schema": "osdi-v17-dedicated-serving",
        "driver_sha256": sha256_file(Path(__file__)),
        "host": socket.gethostname(),
        "nvml_sampling": "background_daemon_thread_250ms_off_critical_path",
        "dtype": str(next(model.parameters()).dtype),
        "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "workload": opt.workload_name,
        "model": opt.model,
        "tasks": opt.tasks,
        "split": opt.split,
        "trigger_policy": opt.trigger_policy,
        "verify_topk": opt.verify_topk,
        "pool_gib": opt.pool_gib, "max_batch": opt.max_batch,
        "auto_large_budget": opt.auto_large_budget,
        "auto_horizon_threshold": opt.auto_horizon_threshold,
        "slo_tiers": slo_tiers,
        "aggregate": agg,
        "paired_comparisons": comparisons,
        "traces": trace_results,
    }
    atomic_write(opt.out, out_obj)
    print("DEDICATED SERVING v17 COMPLETE:", json.dumps(agg, indent=2), flush=True)


if __name__ == "__main__":
    main()
