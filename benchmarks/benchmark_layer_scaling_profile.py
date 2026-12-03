#!/usr/bin/env python3
"""Fit per-layer working-set scaling laws and test them out of distribution.

A static fraction over-allocates late sparse layers. A fixed absolute page
budget under-allocates early integration layers. This benchmark fits, per layer
and score mode,

    B_l(L) = a_l * L ** alpha_l

from shorter contexts, then freezes the profile and evaluates a longer unseen
context. The only runtime metadata signal is the existing page-center or safe
upper-bound score; no exact attention mass is used for page discovery at test.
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
from benchmark_page_sketches import page_sketch_scores


def layer_data(model, tokenizer, length: int, page_size: int):
    ids = build_retrieval_ids(tokenizer, length)
    _, captures = capture_attention_inputs(model, ids)
    cfg = model.config
    num_heads = int(cfg.num_attention_heads)
    num_kv_heads = int(getattr(cfg, "num_key_value_heads", num_heads))
    out = {}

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
        proto2 = page_sketch_scores(
            query, hk, page_size, scale, [2]
        )["proto2"]
        out[layer_idx] = {
            "pages": int(page_z.shape[0]),
            "rankings": {
                "center": torch.argsort(center, descending=True).tolist(),
                "safe_upper_bound": torch.argsort(upper, descending=True).tolist(),
                "proto2": torch.argsort(proto2, descending=True).tolist(),
            },
            "page_z": page_z,
            "page_num": page_num,
            "cur_z": cur_z,
            "cur_num": cur_num,
            "full_out": full_out,
        }
    return out


def error_at(row, mode: str, pages: int) -> float:
    count = min(row["pages"], max(0, int(pages)))
    return page_approx_error(
        row["rankings"][mode][:count],
        row["page_z"],
        row["page_num"],
        row["cur_z"],
        row["cur_num"],
        row["full_out"],
    )


def minimal_pages(row, mode: str, target: float) -> tuple[int, float]:
    # Binary search is valid enough for the ranked-prefix policy in practice,
    # but ranking error need not be mathematically monotone under renormalization.
    # Use a complete scan so calibration never relies on that assumption.
    best_count = row["pages"]
    best_error = error_at(row, mode, best_count)
    for count in range(0, row["pages"] + 1):
        err = error_at(row, mode, count)
        if err <= target:
            return count, err
    return best_count, best_error


def fit_power(lengths: list[int], counts: list[int], page_size: int):
    xs = torch.log(torch.tensor(lengths, dtype=torch.float64))
    # A zero-page calibration means current-token attention alone met target.
    ys = torch.log(torch.tensor([max(0.5, c) for c in counts], dtype=torch.float64))
    xm = xs.mean()
    denom = ((xs - xm) ** 2).sum()
    if float(denom.item()) == 0.0:
        alpha = 0.0
    else:
        alpha = float((((xs - xm) * (ys - ys.mean())).sum() / denom).item())
    # The runtime hypothesis is between fixed pages and linear-in-context pages.
    alpha = min(1.0, max(0.0, alpha))
    last_length = lengths[-1]
    last_count = max(0.5, counts[-1])
    a = last_count / (last_length ** alpha)
    return {
        "alpha": alpha,
        "a": a,
        "calibration_counts": counts,
        "calibration_page_fractions": [
            counts[i] / math.ceil(lengths[i] / page_size)
            for i in range(len(lengths))
        ],
    }


def choose_profile(calibration, lengths, page_size, target):
    layers = sorted(next(iter(calibration.values())).keys())
    profile = {}
    for layer in layers:
        candidates = []
        for mode in ("center", "safe_upper_bound", "proto2"):
            counts, errors = [], []
            for length in lengths:
                count, err = minimal_pages(
                    calibration[length][layer], mode, target
                )
                counts.append(count)
                errors.append(err)
            law = fit_power(lengths, counts, page_size)
            # Prefer smaller predicted asymptotic growth, then fewer pages at
            # the longest calibration point, then tighter calibration error.
            candidates.append((
                law["alpha"],
                counts[-1],
                max(errors),
                mode,
                counts,
                errors,
                law,
            ))
        alpha, last_count, worst, mode, counts, errors, law = min(candidates)
        profile[layer] = {
            "mode": mode,
            "alpha": alpha,
            "a": law["a"],
            "calibration_counts": counts,
            "calibration_errors": errors,
            "calibration_page_fractions": law["calibration_page_fractions"],
            "worst_calibration_error": worst,
            "last_calibration_pages": last_count,
        }
    return profile


def predicted_pages(spec, length: int, safety: float, max_pages: int):
    raw = spec["a"] * (length ** spec["alpha"]) * safety
    return min(max_pages, max(0, math.ceil(raw)))


def evaluate(profile, table, length, target, safety):
    rows = []
    for layer, spec in sorted(profile.items()):
        row = table[layer]
        count = predicted_pages(spec, length, safety, row["pages"])
        err = error_at(row, spec["mode"], count)
        rows.append({
            "layer": layer,
            "mode": spec["mode"],
            "alpha": spec["alpha"],
            "predicted_pages": count,
            "total_pages": row["pages"],
            "page_fraction": count / row["pages"] if row["pages"] else 0.0,
            "relative_max_head_error": err,
            "at_target": err <= target,
        })
    errors = [r["relative_max_head_error"] for r in rows]
    pages = [r["predicted_pages"] for r in rows]
    fractions = [r["page_fraction"] for r in rows]
    alphas = [r["alpha"] for r in rows]
    return rows, {
        "mean_pages": mean(pages),
        "median_pages": median(pages),
        "mean_page_fraction": mean(fractions),
        "median_page_fraction": median(fractions),
        "mean_error": mean(errors),
        "median_error": median(errors),
        "max_error": max(errors),
        "layers_at_target": sum(e <= target for e in errors),
        "failed_layers": [r["layer"] for r in rows if not r["at_target"]],
        "mean_alpha": mean(alphas),
        "median_alpha": median(alphas),
        "near_constant_layers": [r["layer"] for r in rows if r["alpha"] <= 0.25],
        "near_linear_layers": [r["layer"] for r in rows if r["alpha"] >= 0.75],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    ap.add_argument("--calibration-lengths", nargs="+", type=int,
                    default=[256, 512, 1024])
    ap.add_argument("--test-lengths", nargs="+", type=int,
                    default=[2048])
    ap.add_argument("--page-size", type=int, default=16)
    ap.add_argument("--target-error", type=float, default=0.1)
    ap.add_argument("--safety-factors", nargs="+", type=float,
                    default=[1.0, 1.25, 1.5, 2.0])
    ap.add_argument("--out", default="artifacts/layer-scaling-profile.json")
    args = ap.parse_args()

    calibration_lengths = sorted(args.calibration_lengths)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    model.eval()

    calibration = {
        length: layer_data(model, tokenizer, length, args.page_size)
        for length in calibration_lengths
    }
    profile = choose_profile(
        calibration,
        calibration_lengths,
        args.page_size,
        args.target_error,
    )

    tests = {}
    for length in args.test_lengths:
        table = layer_data(model, tokenizer, length, args.page_size)
        tests[str(length)] = {}
        for safety in args.safety_factors:
            rows, summary = evaluate(
                profile, table, length, args.target_error, safety
            )
            tests[str(length)][str(safety)] = {
                "summary": summary,
                "layers": rows,
            }

    result = {
        "model": args.model,
        "workload": "old-fact-retrieval",
        "calibration_lengths": calibration_lengths,
        "test_lengths": args.test_lengths,
        "page_size": args.page_size,
        "target_error": args.target_error,
        "safety_factors": args.safety_factors,
        "profile": profile,
        "tests": tests,
    }
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    compact = {
        length: {
            safety: payload["summary"]
            for safety, payload in by_safety.items()
        }
        for length, by_safety in tests.items()
    }
    print(json.dumps({
        "profile": {
            str(layer): {
                "mode": spec["mode"],
                "alpha": spec["alpha"],
                "counts": spec["calibration_counts"],
            }
            for layer, spec in profile.items()
        },
        "tests": compact,
    }, indent=2))


if __name__ == "__main__":
    main()
