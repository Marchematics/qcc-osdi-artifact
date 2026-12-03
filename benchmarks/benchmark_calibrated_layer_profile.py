#!/usr/bin/env python3
"""Calibrate a static per-layer paging profile at short contexts and test longer.

Each layer chooses only:
  * one metadata-only score: key-center or safe key upper bound;
  * one page budget fraction from a small discrete set.

The profile is fitted on calibration lengths by requiring the worst calibration
attention-output error to stay below target_error. It is then frozen and
evaluated on a longer unseen context length.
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
from benchmark_page_discovery_policies import (
    page_approx_error,
    summary_scores,
)


def layer_policy_table(
    model,
    tokenizer,
    length: int,
    page_size: int,
    budgets: list[float],
):
    ids = build_retrieval_ids(tokenizer, length)
    _, captures = capture_attention_inputs(model, ids)
    cfg = model.config
    num_heads = int(cfg.num_attention_heads)
    num_kv_heads = int(getattr(cfg, "num_key_value_heads", num_heads))
    table = {}

    for layer_idx, layer in enumerate(model.model.layers):
        hidden, pe = captures[layer_idx]
        q, k, v, head_dim = project_layer(
            layer.self_attn,
            hidden,
            pe,
            num_heads,
            num_kv_heads,
        )
        query = q[0, :, -1, :]
        history_k = k[0, :, :-1, :]
        history_v = v[0, :, :-1, :]
        current_k = k[0, :, -1, :]
        current_v = v[0, :, -1, :]
        scale = float(getattr(layer.self_attn, "scaling", head_dim**-0.5))
        (
            page_z,
            page_num,
            current_z,
            current_num,
            _,
            full_out,
        ) = exact_page_partitions(
            query,
            history_k,
            history_v,
            current_k,
            current_v,
            page_size=page_size,
            scale=scale,
        )
        center, upper = summary_scores(
            query,
            history_k,
            page_size=page_size,
            scale=scale,
        )
        rankings = {
            "center": torch.argsort(center, descending=True).tolist(),
            "safe_upper_bound": torch.argsort(upper, descending=True).tolist(),
        }
        pages = int(page_z.shape[0])
        rows = {}
        for mode, ranking in rankings.items():
            rows[mode] = {}
            for budget in budgets:
                count = max(1, min(pages, math.ceil(budget * pages)))
                error = page_approx_error(
                    ranking[:count],
                    page_z,
                    page_num,
                    current_z,
                    current_num,
                    full_out,
                )
                rows[mode][str(budget)] = {
                    "pages": count,
                    "page_fraction_realized": count / pages,
                    "relative_max_head_error": error,
                }
        table[layer_idx] = {
            "pages": pages,
            "modes": rows,
        }
    return table


def choose_profile(
    calibration: dict[int, dict[int, dict]],
    budgets: list[float],
    target_error: float,
):
    layers = sorted(next(iter(calibration.values())).keys())
    profile = {}
    for layer in layers:
        candidates = []
        for budget in budgets:
            for mode in ("center", "safe_upper_bound"):
                errors = [
                    calibration[length][layer]["modes"][mode][str(budget)][
                        "relative_max_head_error"
                    ]
                    for length in calibration
                ]
                worst = max(errors)
                if worst <= target_error:
                    candidates.append((budget, worst, mode, errors))
        if candidates:
            budget, worst, mode, errors = min(
                candidates,
                key=lambda x: (x[0], x[1]),
            )
        else:
            budget, worst, mode, errors = 1.0, 0.0, "center", []
        profile[layer] = {
            "mode": mode,
            "budget_fraction": budget,
            "worst_calibration_error": worst,
            "calibration_errors": errors,
        }
    return profile


def eval_profile(profile, table):
    rows = []
    for layer, spec in sorted(profile.items()):
        mode = spec["mode"]
        budget = spec["budget_fraction"]
        if budget >= 1.0:
            error = 0.0
            realized = 1.0
            pages = table[layer]["pages"]
        else:
            point = table[layer]["modes"][mode][str(budget)]
            error = point["relative_max_head_error"]
            realized = point["page_fraction_realized"]
            pages = point["pages"]
        rows.append({
            "layer": layer,
            **spec,
            "test_error": error,
            "test_page_fraction_realized": realized,
            "test_pages": pages,
        })
    return rows


def summary(rows, target):
    errors = [r["test_error"] for r in rows]
    budgets = [r["test_page_fraction_realized"] for r in rows]
    return {
        "mean_page_fraction": mean(budgets),
        "median_page_fraction": median(budgets),
        "mean_error": mean(errors),
        "median_error": median(errors),
        "max_error": max(errors),
        "layers_at_target": sum(e <= target for e in errors),
        "layers_below_25pct_error": sum(e <= 0.25 for e in errors),
        "failed_layers": [r["layer"] for r in rows if r["test_error"] > target],
        "mode_counts": {
            mode: sum(r["mode"] == mode for r in rows)
            for mode in ("center", "safe_upper_bound")
        },
        "budget_counts": {
            str(b): sum(r["budget_fraction"] == b for r in rows)
            for b in sorted(set(r["budget_fraction"] for r in rows))
        },
    }


def uniform_baseline(table, mode, budget, target):
    rows = []
    for layer in sorted(table):
        point = table[layer]["modes"][mode][str(budget)]
        rows.append({
            "layer": layer,
            "mode": mode,
            "budget_fraction": budget,
            "test_error": point["relative_max_head_error"],
            "test_page_fraction_realized": point["page_fraction_realized"],
        })
    return summary(rows, target)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    ap.add_argument("--calibration-lengths", nargs="+", type=int, default=[256, 512])
    ap.add_argument("--test-length", type=int, default=1024)
    ap.add_argument("--page-size", type=int, default=16)
    ap.add_argument(
        "--budgets",
        nargs="+",
        type=float,
        default=[0.05, 0.1, 0.25, 0.5],
    )
    ap.add_argument("--target-error", type=float, default=0.1)
    ap.add_argument("--out", default="artifacts/calibrated-layer-profile.json")
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    model.eval()

    calibration = {
        length: layer_policy_table(
            model,
            tokenizer,
            length,
            args.page_size,
            args.budgets,
        )
        for length in args.calibration_lengths
    }
    test = layer_policy_table(
        model,
        tokenizer,
        args.test_length,
        args.page_size,
        args.budgets,
    )
    profile = choose_profile(
        calibration,
        args.budgets,
        args.target_error,
    )
    rows = eval_profile(profile, test)
    result = {
        "model": args.model,
        "workload": "old-fact-retrieval",
        "calibration_lengths": args.calibration_lengths,
        "test_length": args.test_length,
        "page_size": args.page_size,
        "budgets": args.budgets,
        "target_error": args.target_error,
        "profile": profile,
        "test_layers": rows,
        "test_summary": summary(rows, args.target_error),
        "uniform_baselines": {
            "center_10pct": uniform_baseline(
                test, "center", 0.1, args.target_error
            ),
            "center_25pct": uniform_baseline(
                test, "center", 0.25, args.target_error
            ),
            "upper_10pct": uniform_baseline(
                test, "safe_upper_bound", 0.1, args.target_error
            ),
            "upper_25pct": uniform_baseline(
                test, "safe_upper_bound", 0.25, args.target_error
            ),
        },
    }

    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({
        "test_summary": result["test_summary"],
        "uniform_baselines": result["uniform_baselines"],
        "profile": profile,
    }, indent=2))


if __name__ == "__main__":
    main()
