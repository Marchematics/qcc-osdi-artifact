#!/usr/bin/env python3
"""OSDI v17 Controlled Decode-Horizon Crossover Probe (G* Measurement).

Measures the empirical compute-state-horizon crossover G* predicted by Eq. 2:
at short decode horizons G, one-time replay compilation dominates; as G grows,
compact 512-slot Replay admits ~2x more concurrent continuations in a tight
0.22 GiB KV pool and overtakes 1024-slot SnapKV-P in throughput and goodput.

Note: Uses calib split and ignore_eos=True (eos=set()) ONLY for this controlled
fixed-horizon sweep so every request executes exact horizon G.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import socket
import sys
from pathlib import Path

import numpy as np
import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tasks", nargs="+", default=["gov_report", "multi_news", "qasper"])
    p.add_argument("--horizons", nargs="+", type=int, default=[16, 32, 64, 128, 256, 384])
    p.add_argument("--case-count", type=int, default=16)
    p.add_argument("--pool-gib", type=float, default=0.22)
    p.add_argument("--max-batch", type=int, default=32)
    p.add_argument("--n-traces", type=int, default=3)
    p.add_argument("--reqs-per-trace", type=int, default=24)
    p.add_argument("--rates-rps", nargs="+", type=float, default=[2.0, 2.5, 3.0])
    p.add_argument("--budget", type=int, default=512)
    p.add_argument("--large-budget", type=int, default=1024)
    p.add_argument("--anchor-ratio", type=float, default=0.25)
    p.add_argument("--dilate", type=int, default=1)
    p.add_argument("--pool", type=int, default=5)
    p.add_argument("--ref-tokens", type=int, default=8)
    p.add_argument("--plans", type=int, default=64)
    p.add_argument("--verify-topk", type=int, default=4)
    p.add_argument("--replay-chunk", type=int, default=32)
    p.add_argument("--trigger-policy", default="strict_mismatch")
    p.add_argument("--scan-limit", type=int, default=30)
    p.add_argument("--max-input", type=int, default=32768)
    p.add_argument("--prefill-chunk", type=int, default=4096)
    p.add_argument("--gpu-index", type=int, default=0)
    p.add_argument("--memory-fraction", type=float, default=0.88)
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

    spec = importlib.util.spec_from_file_location("osdi_v17_xover", repo / "experiments/sota_gpu_v3.frozen.py")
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
    import serving_v17 as srv17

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
    _, _, templates, _, records = g.load_dataset(base_args)
    mapping = g.lbm.load_dataset2metric(base_args.cache_dir)
    eos = set()  # Controlled fixed-horizon sweep
    fw = g.harness.forward_kwargs_of(model)

    cases = []
    for rec in records:
        if srv17.doc_split(rec["context"], 0.30) != "calib":
            continue
        if rec["dataset"] not in opt.tasks:
            continue
        ctx, skip = g._prepare_ids(tokenizer, rec, templates, chat, base_args, base_cfg)
        if skip or ctx is None:
            continue
        cases.append({"record": rec, "ctx": ctx, "limit": 128})
        if len(cases) >= opt.case_count:
            break

    pool_bytes = int(opt.pool_gib * (2 ** 30))
    traces = generate_frozen_traces(len(cases), opt.n_traces, opt.reqs_per_trace, opt.rates_rps)
    arm_specs = [
        (f"static_prefix_{opt.budget}", "static_prefix", opt.budget),
        (f"snapkv_prefix_{opt.budget}", "snapkv_prefix", opt.budget),
        (f"snapkv_prefix_{opt.large_budget}", "snapkv_prefix", opt.large_budget),
        (f"residual_sel_{opt.budget}", "residual_selective_skip0", opt.budget),
        (f"replay_sel_{opt.budget}", "replay_selective", opt.budget),
    ]

    horizon_rows = []
    try:
        for G in opt.horizons:
            for c in cases:
                c["limit"] = int(G)
            arm_agg = {lb: [] for lb, _, _ in arm_specs}
            for t_idx, tr in enumerate(traces):
                ordered = arm_specs[t_idx % len(arm_specs):] + arm_specs[:t_idx % len(arm_specs)]
                for label, bmode, budget in ordered:
                    res = srv17.serve_trace_v17(
                        g, runtime, g1mod, g0mod, v15g1, v15srv, transform, model, tokenizer,
                        cases, tr["events"], base_args, base_cfg, bmode, budget, eos, fw, mapping,
                        pool_bytes=pool_bytes, max_batch=opt.max_batch,
                        ttft_slo_s=1e9, e2e_slo_s=1e9,
                        opt=opt, nvml_sampler=nvml_sampler,
                    )
                    arm_agg[label].append(res)
            summary_g = {"horizon_G": int(G), "arms": {}}
            for lb, _, _ in arm_specs:
                runs = arm_agg[lb]
                summary_g["arms"][lb] = {
                    "throughput_req_s": round(float(np.mean([r["throughput_req_s"] for r in runs])), 4),
                    "e2e_p50_s": round(float(np.mean([r["e2e_p50_s"] for r in runs])), 4),
                    "e2e_p95_s": round(float(np.mean([r["e2e_p95_s"] for r in runs])), 4),
                    "peak_resident_mean": round(float(np.mean([r["peak_resident_requests"] for r in runs])), 2),
                    "peak_live_kv_mib_mean": round(float(np.mean([r["peak_live_kv_bytes"] / 1048576.0 for r in runs])), 2),
                    "peak_allocated_mib_mean": round(float(np.mean([r["peak_allocated_bytes"] / 1048576.0 for r in runs])), 2),
                    "accepted_substitutions_admitted": sum(r["accepted_substitutions_admitted"] for r in runs),
                    "mean_compile_s": round(float(np.mean([r["mean_compile_s"] for r in runs])), 4),
                }
            r_tp = summary_g["arms"][f"replay_sel_{opt.budget}"]["throughput_req_s"]
            l_tp = summary_g["arms"][f"snapkv_prefix_{opt.large_budget}"]["throughput_req_s"]
            summary_g["replay_vs_large_snapkv_ratio"] = round(r_tp / max(1e-9, l_tp), 4)
            horizon_rows.append(summary_g)
            print(
                f"[XOVER G={G:3d}] replay_{opt.budget}={r_tp:.3f} req/s vs snap_{opt.large_budget}={l_tp:.3f} req/s "
                f"(ratio={r_tp/max(1e-9,l_tp):.3f}x)",
                flush=True,
            )
    finally:
        nvml_sampler.stop()

    xover_g = None
    for row in horizon_rows:
        if row["replay_vs_large_snapkv_ratio"] > 1.0:
            xover_g = row["horizon_G"]
            break

    out_obj = {
        "schema": "osdi-v17-horizon-crossover",
        "driver_sha256": srv17.sha256_file(Path(__file__)),
        "host": socket.gethostname(),
        "controlled_fixed_horizon": True,
        "ignore_eos": True,
        "split": "calib",
        "model": opt.model,
        "pool_gib": opt.pool_gib,
        "budget_small": opt.budget,
        "budget_large": opt.large_budget,
        "empirical_crossover_G": xover_g,
        "horizons": horizon_rows,
    }
    srv17.atomic_write(opt.out, out_obj)
    print("HORIZON CROSSOVER v17 COMPLETE: crossover_G =", xover_g, flush=True)


if __name__ == "__main__":
    main()
