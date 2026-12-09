"""WP-B online serving SOTA: equal total VRAM, chunked-prefill interleaving, on-demand paging, 640M/1G/2G + saturation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from artifacts_v21 import MIB, checkpoint, digest
from compiler_v21 import ConfigV21
from paged_backend_v21 import PAGE
from serving_v21 import (
    ARMS_V21, MODEL, MemorySampler, arrival_schedule, make_flat_pool, trace_summary_v21, trace_v21,
)
from study_v21 import MIX, QA, arm_config, cases_for, paired, paired_ratio, setup

PROCESS_VRAM_FRACTION = 0.480  # ~11,790 MiB hard allocator ceiling on 24,564 MiB RTX 4090


def main():
    p = argparse.ArgumentParser()
    p.add_argument("suite", choices=("pilot", "vramcap_1g", "tight_640m", "pool_2g", "saturation", "short_qa"))
    p.add_argument("--freeze", type=Path, required=True)
    p.add_argument("--config-json", type=Path, default=None)
    opt = p.parse_args()

    f = json.loads(opt.freeze.read_text())
    settings = ConfigV21()
    if opt.config_json and opt.config_json.exists():
        raw_cfg = json.loads(opt.config_json.read_text())
        if "best_config" in raw_cfg:
            settings = ConfigV21(**raw_cfg["best_config"])

    g, model, tok, eos = setup(MODEL, memory_fraction=PROCESS_VRAM_FRACTION)
    conf = {w: arm_config(g, MODEL, w) for w in (768, 1024, 1536, 2304, 3072)}
    tasks = QA if opt.suite == "short_qa" else MIX
    metric = g.lbm.load_dataset2metric(conf[1536][0].cache_dir)
    L = model.config.num_hidden_layers

    with torch.inference_mode(), MemorySampler() as sampler:
        model_idle_mib = torch.cuda.memory_allocated() / MIB
        args, cfg = conf[1536]
        calib, _ = cases_for(g, tok, args, cfg, tasks, "calib", stop_per_task=1, distinct=True)
        stop_n = 15 if opt.suite == "short_qa" else 36
        cases, skips = cases_for(g, tok, args, cfg, tasks, "test", stop_per_task=stop_n, distinct=True)
        if set(f["calibration_context_sha256"]) & {c["context_sha256"] for c in cases}:
            raise ValueError("test overlaps calibration")

        per_task_n = stop_n // 3 if len(tasks) == 3 else stop_n // 4
        permutation = {
            task: np.random.default_rng(18030 + j).permutation(
                [i for i, c in enumerate(cases) if c["task"] == task]
            ).tolist()
            for j, task in enumerate(tasks)
        }

        # Warmup Triton kernels & compile paths once
        warm_pool = make_flat_pool(model, L * 1820, 1024 * MIB, model_idle_mib)
        with warm_pool.install(model):
            wcase = calib[0] | {"cap": 10}
            for warm_arm in ("full", "snapkv_n_1536", "laqpp_n_1536", "dge_1536", "deferkv_1536", "qcc_v21_base_1024", "qcc_v21_replay_1536"):
                trace_v21(g, model, tok, eos, warm_pool, conf, metric, [wcase], [0], [0.0],
                          warm_arm, {"trace_id": "warmup"}, sampler, settings)
        del warm_pool
        torch.cuda.empty_cache()

        if opt.suite == "pilot":
            pool_specs = [
                ("640m", L * 1140, 640 * MIB, "high", 0.95, "bursty", f["arrival_seeds"][0]),
                ("1g", L * 1820, 1024 * MIB, "high", 0.95, "steady", f["arrival_seeds"][0]),
            ]
            arm_names = ["full", "snapkv_n_3072", "laqpp_n_1536", "laqpp_n_3072", "dge_1536", "qcc_v21_base_1024", "qcc_v21_base_1536"]
        elif opt.suite == "vramcap_1g":
            pool_specs = [
                ("1g", L * 1820, 1024 * MIB, load, f["rates_rps"][load], pat, seed)
                for load in ("mid", "high")
                for pat in ("steady", "bursty")
                for seed in f["arrival_seeds"][:2]
            ]
            arm_names = [
                "full", "snapkv_n_1536", "snapkv_n_3072", "snapkv_n_3072_comp",
                "laqpp_orig_1536", "laqpp_n_1536", "laqpp_n_3072", "laqpp_n_3072_comp",
                "dge_1536", "deferkv_1536",
                "qcc_v21_base_1024", "qcc_v21_base_1536", "qcc_v21_replay_1536",
            ]
        elif opt.suite == "tight_640m":
            pool_specs = [
                ("640m", L * 1140, 640 * MIB, "high", r, "bursty", seed)
                for r in (0.60, 0.85, 1.15)
                for seed in f["arrival_seeds"][:2]
            ]
            arm_names = ["snapkv_n_3072", "laqpp_n_1536", "laqpp_n_3072", "dge_1536", "qcc_v21_base_1024", "qcc_v21_base_1536"]
        elif opt.suite == "pool_2g":
            pool_specs = [
                ("2g", L * 3640, 2048 * MIB, load, f["rates_rps"][load], pat, seed)
                for load in ("low", "high")
                for pat in ("steady", "bursty")
                for seed in f["arrival_seeds"][:2]
            ]
            arm_names = ["full", "snapkv_n_3072", "laqpp_n_1536", "laqpp_n_3072", "dge_1536", "qcc_v21_base_1536", "qcc_v21_replay_1536"]
        elif opt.suite == "saturation":
            pool_specs = [
                ("1g", L * 1820, 1024 * MIB, f"r{r:.2f}", r, "steady", f["arrival_seeds"][0])
                for r in (0.55, 0.75, 0.95, 1.15, 1.35)
            ]
            arm_names = ["full", "laqpp_n_1536", "laqpp_n_3072", "dge_1536", "qcc_v21_base_1024", "qcc_v21_base_1536"]
        else:  # short_qa
            pool_specs = [
                ("1g", L * 1820, 1024 * MIB, load, r, "steady", seed)
                for load, r in (("mid", 0.70), ("high", 1.10))
                for seed in f["arrival_seeds"][:2]
            ]
            arm_names = ["full", "snapkv_n_2304", "laqpp_n_1536", "laqpp_n_2304", "dge_1536", "qcc_v21_base_1024", "qcc_v21_base_1536", "qcc_v21_replay_1536"]

        all_rows, traces = [], []
        for idx_t, (pool_tag, total_blocks, phys_bytes, load, rate, pat, seed) in enumerate(pool_specs):
            # Build 36-request (or 27-request) trace from unique contexts
            si = idx_t % 2
            slice_sz = min(12, per_task_n)
            indices = [i for task in tasks for i in permutation[task][si * slice_sz:(si + 1) * slice_sz]]
            rng = np.random.default_rng(seed + (idx_t + 1) * 100)
            rng.shuffle(indices)
            arrivals = arrival_schedule(len(indices), rate, pat, seed + (idx_t + 1) * 1000)
            ident = dict(trace_id=f"{pool_tag}-{load}-{pat}-{seed}-t{idx_t}", pool_tag=pool_tag,
                         load_tier=load, rate_rps=rate, pattern=pat, seed=seed)
            rot = idx_t % len(arm_names)
            order = arm_names[rot:] + arm_names[:rot]
            summaries = {}
            for arm_label in order:
                # Scratch-compensated baseline controls (+256 MiB = +L*455 blocks permanent KV pool credit)
                arm_blocks = total_blocks + (L * 455 if arm_label.endswith("_comp") else 0)
                arm_bytes = phys_bytes + (256 * MIB if arm_label.endswith("_comp") else 0)
                pool = make_flat_pool(model, arm_blocks, arm_bytes, model_idle_mib)
                with pool.install(model):
                    rows, timing = trace_v21(
                        g, model, tok, eos, pool, conf, metric, cases, indices, arrivals,
                        arm_label, ident, sampler, settings, on_demand=True, interleave_prefill=True,
                    )
                del pool
                torch.cuda.empty_cache()
                summaries[arm_label] = trace_summary_v21(rows, timing, f["slo"])
                all_rows.extend(rows)
                s_arm = summaries[arm_label]
                print(ident["trace_id"], arm_label, f"score={100*s_arm['mean_score_all']:.2f}",
                      f"gp_med={s_arm['goodput_medium_ttft_commit_s']:.3f}",
                      f"gp_str={s_arm['goodput_stream_max_medium']:.3f}",
                      f"p95_itl={s_arm['itl_max_s_p95']:.3f}",
                      f"nvml={s_arm['peak_nvml_mib']:.0f}", flush=True)
            traces.append(ident | {"arm_order": order, "arms": summaries})
            checkpoint(f"wpb_{opt.suite}", "running", rows=all_rows, traces=traces)

        agg = {}
        for arm_label in arm_names:
            xs = [t["arms"][arm_label] for t in traces]
            agg[arm_label] = {
                k: float(np.mean([x[k] for x in xs if isinstance(x.get(k), (int, float))]))
                for k in xs[0] if isinstance(xs[0].get(k), (int, float))
            }

        paired_out = {}
        for focal in [a for a in ("qcc_v21_base_1024", "qcc_v21_base_1536", "qcc_v21_replay_1536") if a in arm_names]:
            paired_out[focal] = {}
            for other in arm_names:
                if other == focal:
                    continue
                paired_out[focal][other] = {
                    "score_delta": paired({t["trace_id"]: [t["arms"][focal]["mean_score_all"] - t["arms"][other]["mean_score_all"]] for t in traces}),
                    "goodput_medium_ratio": paired_ratio(
                        {t["trace_id"]: [t["arms"][focal]["goodput_medium_ttft_commit_s"]] for t in traces},
                        {t["trace_id"]: [t["arms"][other]["goodput_medium_ttft_commit_s"]] for t in traces},
                    ),
                    "goodput_stream_ratio": paired_ratio(
                        {t["trace_id"]: [t["arms"][focal]["goodput_stream_max_medium"]] for t in traces},
                        {t["trace_id"]: [t["arms"][other]["goodput_stream_max_medium"]] for t in traces},
                    ),
                }

        checkpoint(
            f"wpb_{opt.suite}", "verified",
            memory_fraction=PROCESS_VRAM_FRACTION,
            rows=all_rows, traces=traces, arm_means=agg, paired_comparisons=paired_out, skipped=skips,
        )
        print(f"DONE wpb_{opt.suite}", flush=True)


if __name__ == "__main__":
    main()
