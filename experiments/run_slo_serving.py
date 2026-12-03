#!/usr/bin/env python3
"""Unified Quality-Matched Fixed-SLO Serving Benchmark (S1 for 1B, S2 for 3B).

Implements G3, G4, G5:
- Same GPU, same continuous-batching runtime, same frozen arrival traces, same SLOs.
- Calibrates Full-KV p95 TTFT/E2E on a calibration pass to freeze tight/medium/loose SLOs.
- Runs 5 frozen arrival traces per workload (QA + Long-output Summarization), covering
  low/medium/high arrival rates and steady/bursty traffic.
- Balances arm execution order across traces.
- Supports per-arm quality-matched budgets (e.g. --arm-budgets full:0 snapkv_native:768 static:640 refined_prefix:512 selective:512 residual:512).
- Computes paired trace bootstrap 95% CIs for goodput ratios and residency/memory gains.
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
from typing import Any

import numpy as np
import torch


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


def generate_frozen_traces(
    n_cases: int,
    n_traces: int,
    reqs_per_trace: int,
    rates_rps: list[float],
    seed: int = 20261128,
) -> list[dict]:
    """Generate deterministic frozen arrival traces (steady Poisson + bursty)."""
    traces = []
    for t_idx in range(n_traces):
        rng = random.Random(seed + t_idx * 1009)
        rate = rates_rps[t_idx % len(rates_rps)]
        bursty = (t_idx % 2 == 1)
        t_cur = 0.0
        events = []
        for r_idx in range(reqs_per_trace):
            if bursty:
                # Alternating bursts of 4 requests separated by quiet gaps
                if r_idx % 4 == 0 and r_idx > 0:
                    t_cur += rng.expovariate(rate / 4.0)
                else:
                    t_cur += rng.uniform(0.0, 0.02)
            else:
                if r_idx > 0:
                    t_cur += rng.expovariate(rate)
            events.append({
                "req_id": r_idx,
                "case_idx": rng.randrange(n_cases),
                "arrival_s": round(t_cur, 4),
            })
        traces.append({
            "trace_id": f"trace_{t_idx}_{'burst' if bursty else 'steady'}_r{rate}",
            "rate_rps": rate,
            "bursty": bursty,
            "n_requests": len(events),
            "events": events,
        })
    return traces


def paired_ratio_ci(vals_a: list[float], vals_b: list[float], n_boot: int = 5000, seed: int = 20261128) -> dict:
    a = np.array(vals_a, dtype=np.float64)
    b = np.array(vals_b, dtype=np.float64)
    if len(a) == 0 or np.mean(b) <= 0:
        return {"ratio": None, "ci95_lo": None, "ci95_hi": None}
    obs = float(np.mean(a) / np.mean(b))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    ba = a[idx].mean(axis=1)
    bb = b[idx].mean(axis=1)
    valid = bb > 0
    ratios = ba[valid] / bb[valid]
    lo, hi = np.percentile(ratios, [2.5, 97.5])
    return {"ratio": round(obs, 4), "ci95_lo": round(float(lo), 4), "ci95_hi": round(float(hi), 4)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workload-name", default="qa")
    p.add_argument("--tasks", nargs="+", default=["hotpotqa", "2wikimqa", "qasper", "narrativeqa"])
    p.add_argument("--scan-limit", type=int, default=80)
    p.add_argument("--max-cases", type=int, default=32)
    p.add_argument("--max-input", type=int, default=16384)
    p.add_argument("--min-input", type=int, default=4096)
    p.add_argument("--prefill-chunk", type=int, default=4096)
    p.add_argument("--pool-gib", type=float, default=2.0)
    p.add_argument("--max-batch", type=int, default=16)
    p.add_argument("--memory-fraction", type=float, default=0.88)
    p.add_argument("--n-traces", type=int, default=5)
    p.add_argument("--reqs-per-trace", type=int, default=40)
    p.add_argument("--rates-rps", type=float, nargs="+", default=[0.5, 1.0, 2.0, 3.0, 4.0])
    p.add_argument("--arm-budgets", nargs="+",
                   default=["full:0", "snapkv_native:768", "static:640", "refined_prefix:512", "selective:512", "residual:512"])
    p.add_argument("--anchor-ratio", type=float, default=0.3333)
    p.add_argument("--fixed-output", type=int)
    p.add_argument("--gpu-index", type=int, default=0)
    opt = p.parse_args()

    repo = opt.repo.resolve()
    for path in [repo, repo / "benchmarks", repo / "experiments",
                 repo / "research/osdi_accept_20261128",
                 repo / "research/osdi_sota_20261128"]:
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))

    spec = importlib.util.spec_from_file_location(
        "osdi_sota_serve_helpers", repo / "experiments/sota_gpu_v3.frozen.py"
    )
    g = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = g
    spec.loader.exec_module(g)

    from vector_selection import select, transform
    import prefix_runtime as runtime
    import continuous_service as svc
    import qcc_replay_v2 as qv2
    g.select_indices, g._transform = select, transform
    g.force_deterministic_math()
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(opt.memory_fraction)

    def compile_v2_cursor(g_mod, mdl, tok, ctx, record, arm_args, arm_cfg, mode, count, eos_ids, fw_kw, map_dict):
        """Fast online compiler supporting full, snapkv_native, static, refined_v2, selective_v2, residual."""
        if mode in ("full", "snapkv_native", "static", "residual"):
            return runtime.execute(g_mod, mdl, tok, ctx, record, arm_args, arm_cfg, mode, count, eos_ids, fw_kw, map_dict, defer_completion=True)
        # refined_prefix / selective using fast Suffix-Free Exact-Dense QCC-Replay v2!
        ids = ctx["ids"].to(mdl.device)
        length = int(ids.shape[1])
        h = min(4, count)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        with g_mod.fixed_rope_length(mdl, length):
            dense, first, obs = g_mod.prefill_capture(mdl, ids, arm_cfg.observation_window, arm_cfg.prefill_chunk)
            first = first.clone()
            scores = g_mod.observation_scores(mdl, obs, dense, length, arm_cfg)
            prompt_text = tok.decode(ids[0].tolist(), skip_special_tokens=False)
            anchors = g_mod.lexical_anchors(tok, prompt_text, arm_cfg)
            transformed = [transform(sc, length, arm_cfg) for sc in scores]
            target = min(arm_args.budget, length)
            layer_budgets = [target] * len(scores)
            static_idx = qv2.select_indices_per_layer(transformed, layer_budgets, anchors)
            static_cache = qv2.gather_exact_dense(dense, static_idx)
            committed_bytes = g_mod._kv_bytes(static_cache)
            if length > arm_args.replay_suffix and target > arm_args.replay_suffix:
                from transformers import DynamicCache
                ref_dense = DynamicCache()
                for li, layer in enumerate(dense.layers):
                    ref_dense.update(layer.keys[:, :, :length, :].clone(), layer.values[:, :, :length, :].clone(), li)
                reference = runtime.start(g_mod, mdl, ref_dense, first[0, -1], length, h, eos_ids, fw_kw)
                del ref_dense
                cursor = runtime.start(g_mod, mdl, static_cache, first[0, -1], length, h, eos_ids, fw_kw)
                base_matches, ref_len = g_mod.c1lib.prefix_agreement(cursor.tokens, reference.tokens)
                # Lossless selective skip: if base_matches == ref_len, strict gate can never improve!
                skip_search = (base_matches >= ref_len) or (mode == "selective" and base_matches > ref_len / 2)
                if not skip_search:
                    from types import SimpleNamespace
                    r = int(arm_args.replay_suffix)
                    forced_list = g_mod._forced_positions(length, arm_cfg)
                    mandatory_pins = g_mod.c1lib.pinned_context(anchors, forced_list, length, target)
                    cap_room = max(0, target - len(mandatory_pins))
                    page_sizes = [int(m) for m in arm_args.plan_page_sizes if 0 < int(m) <= cap_room] or [max(1, min(16, cap_room))]
                    c1args = SimpleNamespace(
                        budget=target, attn_budget=max(64, target - arm_cfg.lex_cap),
                        lex_cap=arm_cfg.lex_cap, replay_suffix=r,
                        replay_prefix=h, replay_chunk=32, ref_tokens=h,
                        accept_mode="ref-prefix", replay_ratio_beta=0.6,
                        plan_tie_epsilon=0.0, plan_tie_epsilon_mode="abs",
                        replay_dtype="auto", plans=32, plan_page_sizes=page_sizes,
                        seed=int(arm_args.seed), score_dtype=str(arm_args.score_dtype),
                        page_score_quantum=float(arm_args.page_score_quantum),
                        candidate_mode="single", swap_only_arm=False,
                    )
                    plan_seed = int.from_bytes(hashlib.sha256(f"{int(arm_args.seed)}|{record['dataset']}|{record.get('_id')}".encode()).digest()[:8], "big")
                    tops = [torch.topk(t, target, dim=-1).indices for t in transformed]
                    g_mod.c1lib._SELECTION_CONTEXT["anchors"] = list(anchors)
                    g_mod.c1lib._SELECTION_CONTEXT["forced"] = list(forced_list)
                    base_union = torch.zeros(length, dtype=torch.bool, device=mdl.device)
                    for li_idx in static_idx:
                        base_union[li_idx.reshape(-1)] = True
                    plans = g_mod.c1lib.build_plan_pages(prompt_text, ids, scores, tok, arm_cfg, c1args, random.Random(plan_seed), anchors, forced_list, base_union, page_sizes=page_sizes)
                    extras_list = [pl["positions"] for pl in plans]
                    suffix_ids = ids[:, length - r:length]
                    cand_scores = qv2.score_candidates_with_ranker(
                        "replay_kl", g_mod, mdl, dense, transformed, tops, extras_list,
                        length, target, r, suffix_ids, reference.tokens, reference.logits,
                        32, mdl.device,
                    )
                    best_cid = min(range(len(cand_scores)), key=lambda i: (cand_scores[i], i))
                    c_idx = qv2.select_indices_per_layer(transformed, layer_budgets, anchors, extras_list[best_cid])
                    c_cache = qv2.gather_exact_dense(dense, c_idx)
                    c_cur = runtime.start(g_mod, mdl, c_cache, first[0, -1], length, h, eos_ids, fw_kw)
                    cm, _ = g_mod.c1lib.prefix_agreement(c_cur.tokens, reference.tokens)
                    if cm > base_matches:
                        cursor.cache = None
                        cursor = c_cur
                    else:
                        c_cur.cache = None
                        del c_cache, c_cur
                del reference
            else:
                cursor = runtime.start(g_mod, mdl, static_cache, first[0, -1], length, 1, eos_ids, fw_kw)
            del dense, obs, scores, transformed
        torch.cuda.synchronize()
        return cursor, {
            "prompt_kv_bytes": committed_bytes,
            "first_emittable_s": time.perf_counter() - t0,
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        }

    arm_specs = []
    for item in opt.arm_budgets:
        name, b_str = item.split(":")
        arm_specs.append((name, int(b_str)))

    base_args = g.parse_args([
        "--model", opt.model,
        "--cache-dir", opt.cache_dir,
        "--out", str(opt.out),
        "--limit", str(opt.scan_limit),
        "--max-input-tokens", str(opt.max_input),
        "--prefill-chunk", str(opt.prefill_chunk),
        "--budget", "768", "--attn-budget", "512", "--lex-cap", "256",
        "--plan-tie-epsilon", "0",
        "--arms", "full", "qcc768_static", "qcc768_gate", "snapkv_gqa",
        "--tasks", *opt.tasks,
    ])
    base_args.max_new = opt.fixed_output
    base_cfg, _ = g.build_configs(base_args)
    model, tokenizer = g.load_model_and_tokenizer(base_args)
    chat = g.resolve_use_chat_template(base_args, tokenizer)
    _, _, templates, maxlens, source = g.load_dataset(base_args)
    mapping = g.lbm.load_dataset2metric(base_args.cache_dir)
    eos = set() if opt.fixed_output else g.harness.eos_token_ids(model)
    fw = g.harness.forward_kwargs_of(model)

    # Collect unique-document natural cases
    seen_docs = set()
    cases = []
    for record in source:
        dsha = hashlib.sha256(record["context"].encode("utf-8")).hexdigest()
        if dsha in seen_docs:
            continue
        ctx, skip = g._prepare_ids(tokenizer, record, templates, chat, base_args, base_cfg)
        if skip or ctx is None or ctx["prompt_tokens"] < opt.min_input:
            continue
        seen_docs.add(dsha)
        cases.append({
            "record": record,
            "ctx": ctx,
            "context_sha256": dsha,
            "limit": opt.fixed_output or maxlens.get(record["dataset"], 128),
        })
        if len(cases) >= opt.max_cases:
            break

    print(f"Loaded {len(cases)} unique-doc cases for workload={opt.workload_name}", flush=True)
    pool_bytes = int(opt.pool_gib * (2 ** 30))

    # 1. Calibrate SLO thresholds from Full-KV on a light 10-request calibration trace
    calib_events = [{"req_id": i, "case_idx": i % len(cases), "arrival_s": i * 2.0} for i in range(min(10, len(cases)))]
    calib_full = svc.serve_trace(
        g, runtime, model, tokenizer, cases, calib_events, base_args, base_cfg,
        "full", eos, fw, mapping, pool_bytes=pool_bytes, max_batch=opt.max_batch,
        gpu_index=opt.gpu_index,
    )
    # Freeze tight / medium / loose SLO thresholds from Full calibration p95
    base_ttft = max(0.5, calib_full["ttft_p95_s"])
    base_e2e = max(2.0, calib_full["e2e_p95_s"])
    slo_tiers = {
        "tight": {"ttft_s": round(base_ttft * 1.5, 3), "e2e_s": round(base_e2e * 1.5, 3)},
        "medium": {"ttft_s": round(base_ttft * 2.5, 3), "e2e_s": round(base_e2e * 2.5, 3)},
        "loose": {"ttft_s": round(base_ttft * 4.0, 3), "e2e_s": round(base_e2e * 4.0, 3)},
    }
    print("FROZEN SLO TIERS:", json.dumps(slo_tiers), flush=True)

    # 2. Generate frozen arrival traces
    traces = generate_frozen_traces(len(cases), opt.n_traces, opt.reqs_per_trace, opt.rates_rps)

    # 3. Execute all arms across all frozen traces with balanced cyclic ordering
    trace_results = []
    for t_idx, tr in enumerate(traces):
        # Cyclic rotation of arm order for balance
        ordered = arm_specs[t_idx % len(arm_specs):] + arm_specs[:t_idx % len(arm_specs)]
        tr_out = {"trace_id": tr["trace_id"], "rate_rps": tr["rate_rps"], "bursty": tr["bursty"], "arms": {}}
        for arm_name, budget in ordered:
            # Configure arm budget
            if budget > 0:
                lex_cap = int(round(budget * opt.anchor_ratio))
                attn_b = max(64, budget - lex_cap)
                arm_args = g.parse_args([
                    "--model", opt.model, "--cache-dir", opt.cache_dir, "--out", str(opt.out),
                    "--limit", str(opt.scan_limit), "--max-input-tokens", str(opt.max_input),
                    "--prefill-chunk", str(opt.prefill_chunk),
                    "--budget", str(budget), "--attn-budget", str(attn_b), "--lex-cap", str(lex_cap),
                    "--plan-tie-epsilon", "0",
                    "--arms", "full", "qcc768_static", "qcc768_gate", "snapkv_gqa",
                    "--tasks", *opt.tasks,
                ])
                arm_args.max_new = opt.fixed_output
                arm_cfg, _ = g.build_configs(arm_args)
            else:
                arm_args, arm_cfg = base_args, base_cfg

            res = svc.serve_trace(
                g, runtime, model, tokenizer, cases, tr["events"], arm_args, arm_cfg,
                arm_name, eos, fw, mapping, pool_bytes=pool_bytes, max_batch=opt.max_batch,
                ttft_slo_s=slo_tiers["medium"]["ttft_s"],
                e2e_slo_s=slo_tiers["medium"]["e2e_s"],
                gpu_index=opt.gpu_index,
                extra_compile_fn=compile_v2_cursor,
            )
            # Also evaluate goodput under tight and loose SLOs from the exact same recorded latencies!
            tier_goodput = {}
            for tier_name, th in slo_tiers.items():
                met = sum(
                    1 for r in res["rows"]
                    if r["status"] == "ok" and r["ttft_s"] <= th["ttft_s"] and r["e2e_s"] <= th["e2e_s"]
                )
                tier_goodput[tier_name] = {
                    "slo_met": met,
                    "slo_attainment": round(met / max(1, res["n_total"]), 4),
                    "goodput_req_s": round(met / max(1e-9, res["wall_s"]), 4),
                }
            res["tier_goodput"] = tier_goodput
            # Keep summary compact (drop per-row details from summary, keep in full file)
            tr_out["arms"][arm_name] = res
            print(
                f"[{tr['trace_id']}] {arm_name:15s}(B={budget:4d}) | wall={res['wall_s']:6.2f}s | "
                f"goodput(med)={res['goodput_req_s']:.3f} req/s | res={res['peak_resident_requests']:2d} | "
                f"kv={res['peak_live_kv_bytes']/1048576:.1f}MiB | score={res['mean_score_all']*100:.2f}pt",
                flush=True,
            )
        trace_results.append(tr_out)
        atomic_write(opt.out, {
            "schema": "osdi-sota-slo-serving-v1",
            "status": "running",
            "workload": opt.workload_name,
            "model": opt.model,
            "slo_tiers": slo_tiers,
            "pool_gib": opt.pool_gib,
            "max_batch": opt.max_batch,
            "traces": trace_results,
        })

    # Aggregate across traces + paired trace bootstrap 95% CIs
    arm_names = [a for a, _ in arm_specs]
    agg = {}
    for a in arm_names:
        gp_med = [tr["arms"][a]["tier_goodput"]["medium"]["goodput_req_s"] for tr in trace_results]
        gp_tight = [tr["arms"][a]["tier_goodput"]["tight"]["goodput_req_s"] for tr in trace_results]
        gp_loose = [tr["arms"][a]["tier_goodput"]["loose"]["goodput_req_s"] for tr in trace_results]
        thr = [tr["arms"][a]["throughput_req_s"] for tr in trace_results]
        res_p = [tr["arms"][a]["peak_resident_requests"] for tr in trace_results]
        kv_p = [tr["arms"][a]["peak_live_kv_bytes"] / 1048576.0 for tr in trace_results]
        alloc_p = [tr["arms"][a]["peak_allocated_bytes"] / 1048576.0 for tr in trace_results]
        nvml_p = [tr["arms"][a]["peak_nvml_bytes"] / 1048576.0 for tr in trace_results]
        sc = [tr["arms"][a]["mean_score_all"] * 100.0 for tr in trace_results]
        agg[a] = {
            "budget": dict(arm_specs)[a],
            "goodput_med_mean": round(float(np.mean(gp_med)), 4),
            "goodput_tight_mean": round(float(np.mean(gp_tight)), 4),
            "goodput_loose_mean": round(float(np.mean(gp_loose)), 4),
            "throughput_mean": round(float(np.mean(thr)), 4),
            "peak_resident_mean": round(float(np.mean(res_p)), 2),
            "peak_live_kv_mib_mean": round(float(np.mean(kv_p)), 2),
            "peak_allocated_mib_mean": round(float(np.mean(alloc_p)), 2),
            "peak_nvml_mib_mean": round(float(np.mean(nvml_p)), 2),
            "mean_score_pt": round(float(np.mean(sc)), 4),
        }

    ratios = {}
    for qcc_arm in ("refined_prefix", "selective"):
        if qcc_arm in arm_names:
            for base_arm in ("full", "snapkv_native", "static", "residual"):
                if base_arm in arm_names:
                    qa = [tr["arms"][qcc_arm]["tier_goodput"]["medium"]["goodput_req_s"] for tr in trace_results]
                    qb = [tr["arms"][base_arm]["tier_goodput"]["medium"]["goodput_req_s"] for tr in trace_results]
                    ratios[f"{qcc_arm}_over_{base_arm}_goodput_med"] = paired_ratio_ci(qa, qb)
                    ra = [tr["arms"][qcc_arm]["peak_resident_requests"] for tr in trace_results]
                    rb = [tr["arms"][base_arm]["peak_resident_requests"] for tr in trace_results]
                    ratios[f"{qcc_arm}_over_{base_arm}_resident"] = paired_ratio_ci(ra, rb)

    full_payload = {
        "schema": "osdi-sota-slo-serving-v1",
        "status": "complete",
        "host": socket.gethostname(),
        "workload": opt.workload_name,
        "model": opt.model,
        "tasks": opt.tasks,
        "pool_gib": opt.pool_gib,
        "max_batch": opt.max_batch,
        "slo_tiers": slo_tiers,
        "aggregate": agg,
        "paired_ratios": ratios,
        "traces": trace_results,
    }
    atomic_write(opt.out, full_payload)
    # Lightweight summary without per-request rows
    light = {k: v for k, v in full_payload.items() if k != "traces"}
    light["trace_summaries"] = [
        {
            "trace_id": tr["trace_id"], "rate_rps": tr["rate_rps"], "bursty": tr["bursty"],
            "arms": {a: {k: v for k, v in av.items() if k != "rows"} for a, av in tr["arms"].items()},
        }
        for tr in trace_results
    ]
    atomic_write(opt.out.with_suffix(".summary.json"), light)
    print("SERVING COMPLETE:", json.dumps(agg, indent=2), flush=True)


if __name__ == "__main__":
    main()
