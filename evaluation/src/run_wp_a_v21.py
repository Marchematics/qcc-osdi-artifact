"""WP-A/D offline evaluation: 3-path mechanism attribution, external baselines, budget frontier, 7B-16K, 9-task, RULER."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np
import torch

from artifacts_v21 import MIB, checkpoint, digest
from compiler_v21 import ConfigV21, compile_cursor_v21
from paged_backend_v21 import PhysicalPagedKVPoolV21
from study_v21 import MIX, NINE_TASK, QA, anon, arm_config, cases_for, paired, score, setup

COHORTS = {
    "1b_qa": ("Llama-3.2-1B-Instruct", QA, 150, None, 32768, 768, [512, 768, 1024]),
    "3b_qa": ("Qwen2.5-3B-Instruct", QA, 150, None, 32768, 1536, [768, 1024, 1536, 2304]),
    "3b_long": ("Qwen2.5-3B-Instruct", MIX, None, 60, 32768, 1536, [1024, 1536, 3072]),
    "7b_16k": ("Qwen2.5-7B-Instruct", QA, 60, None, 16384, 512, [512, 768, 1024]),
    "3b_9task": ("Qwen2.5-3B-Instruct", NINE_TASK, None, 15, 32768, 1536, [1536, 3072]),
}


def run_panel(g, model, tok, eos, pool: PhysicalPagedKVPoolV21, cases, metric, compiler: ConfigV21, arm: str, mode: str, w: int, a, c_cfg):
    rows = []
    active = {}

    def drain():
        while active:
            rids = list(active)
            start = time.perf_counter()
            nxt = pool.decode(model, rids, [active[i][1].tokens[-1] for i in rids]).argmax(-1).tolist()
            dt = time.perf_counter() - start
            for i, token in zip(rids, nxt):
                case, cursor, row = active[i]
                cursor.tokens.append(token)
                row["decode_s"] += dt
                if token in eos or len(cursor.tokens) >= case["cap"]:
                    pool.release(i)
                    del active[i]
                    finish(case, cursor, row)

    def finish(case, cursor, row):
        row.update(
            gen_len=len(cursor.tokens),
            status="ok",
            score=score(g, tok, case, cursor.tokens, metric),
            total_s=row["compile_s"] + row["decode_s"] + row["pool_copy_s"],
        )
        rows.append(row)

    for rid, case in enumerate(cases):
        cap = case["cap"]
        pages_need = model.config.num_hidden_layers * pool.blocks_needed(min(case["ctx"]["prompt_tokens"], w or case["ctx"]["prompt_tokens"]) + cap)
        if pages_need > pool.num_blocks:
            raise ValueError("prompt exceeds isolated evaluation pool")
        if not pool.free_rows or pages_need > len(pool.free):
            drain()
        cursor = compile_cursor_v21(g, model, tok, case, a, c_cfg, mode, w, eos, config=compiler)
        row = anon(case) | dict(arm=arm, width=w, decode_s=0.0, pool_copy_s=0.0, **cursor.stats)
        if cursor.tokens[-1] in eos or len(cursor.tokens) >= cap:
            del cursor.cache
            finish(case, cursor, row)
            continue
        started = time.perf_counter()
        layer_caps = [layer.keys.shape[2] + (cap - len(cursor.tokens)) for layer in cursor.cache.layers]
        pool.commit(rid, cursor.cache, cursor.next_position, layer_caps, on_demand=False)
        del cursor.cache
        torch.cuda.synchronize()
        row["pool_copy_s"] = time.perf_counter() - started
        active[rid] = (case, cursor, row)
    drain()
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cohort", choices=COHORTS)
    p.add_argument("--config-json", type=Path, default=None)
    p.add_argument("--max-cases", type=int, default=0)
    opt = p.parse_args()

    model_name, tasks, raw_limit, stop_per_task, max_in, base_w, width_grid = COHORTS[opt.cohort]
    settings = ConfigV21()
    if opt.config_json and opt.config_json.exists():
        raw_cfg = json.loads(opt.config_json.read_text())
        if "best_config" in raw_cfg:
            settings = ConfigV21(**raw_cfg["best_config"])

    g, model, tok, eos = setup(model_name, max_input_tokens=max_in)
    args, cfg = arm_config(g, model_name, base_w, max_input_tokens=max_in)
    cases, skipped = cases_for(
        g, tok, args, cfg, tasks, "test",
        stop_per_task=stop_per_task, distinct=stop_per_task is not None, raw_limit=raw_limit,
    )
    if opt.max_cases > 0:
        cases = cases[:opt.max_cases]

    # Build arm specification covering:
    # 1) Full + QCC-v21 across budget grid
    # 2) 3-path mechanism attribution at base_w (path1_carry_full_kv, path2_compact_verify, path3_verified_replay)
    # 3) External baselines at base_w and wider width (snapkv_n, laqpp_orig, laqpp_n, dge, deferkv, bpkv)
    specs = {"full": ("full", 0)}
    for w in width_grid:
        specs[f"qcc_v21_base_{w}"] = ("qcc_v21_base", w)
        if w == base_w:
            specs[f"qcc_v21_replay_{w}"] = ("qcc_v21_replay", w)
            specs[f"path1_carry_full_kv_{w}"] = ("path1_carry_full_kv", w)
            specs[f"path2_compact_verify_{w}"] = ("path2_compact_verify", w)
            specs[f"path3_verified_replay_{w}"] = ("path3_verified_replay", w)
            specs[f"dge_{w}"] = ("dge", w)
            specs[f"deferkv_{w}"] = ("deferkv", w)
            specs[f"bpkv_{w}"] = ("bpkv", w)
        specs[f"snapkv_n_{w}"] = ("snapkv_n", w)
        specs[f"laqpp_orig_{w}"] = ("laqpp_orig", w)
        specs[f"laqpp_n_{w}"] = ("laqpp_n", w)

    conf = {w: arm_config(g, model_name, w or base_w, max_input_tokens=max_in) for _, w in specs.values()}
    metric = g.lbm.load_dataset2metric(args.cache_dir)
    L = model.config.num_hidden_layers
    largest = max(x["ctx"]["prompt_tokens"] + x["cap"] - 1 for x in cases)
    total_blocks = max(L * 3640, L * PhysicalPagedKVPoolV21.blocks_needed(largest) * 4)
    pool = PhysicalPagedKVPoolV21(model, total_blocks=total_blocks, max_batch=16)

    name = f"wpa_{opt.cohort}"
    rows = []
    labels = list(specs)
    with torch.inference_mode(), pool.install(model):
        for start in range(0, len(cases), 16):
            rot = (start // 16) % len(labels)
            for arm in labels[rot:] + labels[:rot]:
                mode, w = specs[arm]
                a, c_cfg = conf[w]
                rows.extend(run_panel(g, model, tok, eos, pool, cases[start:start + 16], metric, settings, arm, mode, w, a, c_cfg))
            finished = min(start + 16, len(cases))
            checkpoint(name, "running", rows=rows, n_rows=finished, n_total=len(cases), cohort=opt.cohort, model=model_name)
            print(name, finished, "/", len(cases), flush=True)

    # Summarize per-arm and paired CIs
    by_arm = defaultdict(list)
    for r in rows:
        by_arm[r["arm"]].append(r)
    arm_summary = {}
    for arm, rs in by_arm.items():
        per_task = defaultdict(list)
        for r in rs:
            per_task[r["task"]].append(r["score"])
        arm_summary[arm] = {
            "n": len(rs),
            "mean_score": float(np.mean([r["score"] for r in rs])),
            "mean_prompt_kv_mib": float(np.mean([r["prompt_kv_bytes"] / MIB for r in rs])),
            "mean_compile_s": float(np.mean([r["compile_s"] for r in rs])),
            "mean_decode_s": float(np.mean([r["decode_s"] for r in rs])),
            "mean_total_s": float(np.mean([r["total_s"] for r in rs])),
            "p95_total_s": float(np.percentile([r["total_s"] for r in rs], 95)),
            "accept_rate": float(np.mean([r["accepted"] for r in rs])),
            "per_task_mean": {t: float(np.mean(vs)) for t, vs in sorted(per_task.items())},
        }
    lookup = {(r["case_id"], r["arm"]): r for r in rows}
    paired_cis = {}
    for focal in (f"qcc_v21_base_{base_w}", f"qcc_v21_replay_{base_w}", f"path2_compact_verify_{base_w}", f"path3_verified_replay_{base_w}"):
        if focal not in by_arm:
            continue
        for other in specs:
            if other == focal:
                continue
            grp = defaultdict(list)
            for r in by_arm[focal]:
                grp[r["context_sha16"]].append(r["score"] - lookup[r["case_id"], other]["score"])
            paired_cis[f"{focal}_vs_{other}"] = paired(grp)

    checkpoint(
        name, "verified", rows=rows, n_rows=len(cases), cohort=opt.cohort, model=model_name,
        base_width=base_w, width_grid=width_grid, arm_summary=arm_summary, paired_cis=paired_cis, skipped=skipped,
    )
    print(f"DONE {name}", flush=True)


if __name__ == "__main__":
    main()
