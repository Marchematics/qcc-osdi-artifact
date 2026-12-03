#!/usr/bin/env python3
"""Test whether a fixed absolute per-layer page working set generalizes in L.

Unlike fraction-based calibration, this benchmark freezes the number of pages
per layer after calibration on shorter contexts. If the same absolute working
set works at a longer context, resident demand is decoupled from the size of
the logical address space for that layer/workload.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean, median

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from benchmark_real_certified_pages import (
    build_retrieval_ids,
    capture_attention_inputs,
    exact_page_partitions,
    project_layer,
)
from benchmark_page_discovery_policies import page_approx_error, summary_scores


def build_table(model, tokenizer, length, page_size, page_budgets):
    ids = build_retrieval_ids(tokenizer, length)
    _, captures = capture_attention_inputs(model, ids)
    cfg = model.config
    num_heads = int(cfg.num_attention_heads)
    num_kv_heads = int(getattr(cfg, "num_key_value_heads", num_heads))
    table = {}

    for layer_idx, layer in enumerate(model.model.layers):
        hidden, pe = captures[layer_idx]
        q, k, v, head_dim = project_layer(
            layer.self_attn, hidden, pe, num_heads, num_kv_heads
        )
        query = q[0, :, -1, :]
        hk, hv = k[0, :, :-1, :], v[0, :, :-1, :]
        ck, cv = k[0, :, -1, :], v[0, :, -1, :]
        scale = float(getattr(layer.self_attn, "scaling", head_dim**-0.5))
        page_z, page_num, cur_z, cur_num, _, full_out = exact_page_partitions(
            query, hk, hv, ck, cv, page_size=page_size, scale=scale
        )
        center, upper = summary_scores(
            query, hk, page_size=page_size, scale=scale
        )
        rankings = {
            "center": torch.argsort(center, descending=True).tolist(),
            "safe_upper_bound": torch.argsort(upper, descending=True).tolist(),
        }
        pages = int(page_z.shape[0])
        modes = {}
        for mode, ranking in rankings.items():
            modes[mode] = {}
            for requested in page_budgets:
                count = min(pages, requested)
                err = page_approx_error(
                    ranking[:count],
                    page_z,
                    page_num,
                    cur_z,
                    cur_num,
                    full_out,
                )
                modes[mode][str(requested)] = {
                    "requested_pages": requested,
                    "realized_pages": count,
                    "realized_fraction": count / pages,
                    "relative_max_head_error": err,
                }
        table[layer_idx] = {"pages": pages, "modes": modes}
    return table


def fit_profile(calibration, page_budgets, target):
    layers = sorted(next(iter(calibration.values())).keys())
    profile = {}
    for layer in layers:
        good = []
        for requested in page_budgets:
            for mode in ("center", "safe_upper_bound"):
                errors = [
                    calibration[length][layer]["modes"][mode][str(requested)][
                        "relative_max_head_error"
                    ]
                    for length in calibration
                ]
                worst = max(errors)
                if worst <= target:
                    good.append((requested, worst, mode, errors))
        if good:
            requested, worst, mode, errors = min(
                good, key=lambda x: (x[0], x[1])
            )
        else:
            requested = max(page_budgets)
            mode = "center"
            errors = [
                calibration[length][layer]["modes"][mode][str(requested)][
                    "relative_max_head_error"
                ]
                for length in calibration
            ]
            worst = max(errors)
        profile[layer] = {
            "mode": mode,
            "budget_pages": requested,
            "worst_calibration_error": worst,
            "calibration_errors": errors,
        }
    return profile


def evaluate(profile, table, target):
    rows = []
    for layer, spec in sorted(profile.items()):
        requested = spec["budget_pages"]
        point = table[layer]["modes"][spec["mode"]][str(requested)]
        rows.append({
            "layer": layer,
            **spec,
            "test_pages": point["realized_pages"],
            "test_page_fraction": point["realized_fraction"],
            "test_error": point["relative_max_head_error"],
        })
    return rows, {
        "mean_pages": mean(r["test_pages"] for r in rows),
        "median_pages": median(r["test_pages"] for r in rows),
        "mean_page_fraction": mean(r["test_page_fraction"] for r in rows),
        "median_page_fraction": median(r["test_page_fraction"] for r in rows),
        "mean_error": mean(r["test_error"] for r in rows),
        "median_error": median(r["test_error"] for r in rows),
        "max_error": max(r["test_error"] for r in rows),
        "layers_at_target": sum(r["test_error"] <= target for r in rows),
        "layers_below_25pct_error": sum(r["test_error"] <= 0.25 for r in rows),
        "failed_layers": [r["layer"] for r in rows if r["test_error"] > target],
        "budget_counts": {
            str(b): sum(r["budget_pages"] == b for r in rows)
            for b in sorted(set(r["budget_pages"] for r in rows))
        },
        "mode_counts": {
            m: sum(r["mode"] == m for r in rows)
            for m in ("center", "safe_upper_bound")
        },
    }


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--model",default="HuggingFaceTB/SmolLM2-135M-Instruct")
    ap.add_argument("--calibration-lengths",nargs="+",type=int,default=[256,512])
    ap.add_argument("--test-length",type=int,default=1024)
    ap.add_argument("--page-size",type=int,default=16)
    ap.add_argument("--page-budgets",nargs="+",type=int,default=[1,2,4,8,16,32])
    ap.add_argument("--target-error",type=float,default=0.1)
    ap.add_argument("--out",default="artifacts/absolute-working-set-profile.json")
    args=ap.parse_args()

    tok=AutoTokenizer.from_pretrained(args.model)
    model=AutoModelForCausalLM.from_pretrained(args.model,dtype=torch.float32)
    model.eval()

    calibration={
        L:build_table(model,tok,L,args.page_size,args.page_budgets)
        for L in args.calibration_lengths
    }
    test=build_table(
        model,tok,args.test_length,args.page_size,args.page_budgets
    )
    profile=fit_profile(calibration,args.page_budgets,args.target_error)
    rows,summ=evaluate(profile,test,args.target_error)

    result={
        "model":args.model,
        "workload":"old-fact-retrieval",
        "calibration_lengths":args.calibration_lengths,
        "test_length":args.test_length,
        "page_size":args.page_size,
        "target_error":args.target_error,
        "page_budgets":args.page_budgets,
        "profile":profile,
        "test_layers":rows,
        "test_summary":summ,
    }
    p=Path(args.out); p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps({"test_summary":summ,"profile":profile},indent=2))


if __name__=="__main__":
    main()
