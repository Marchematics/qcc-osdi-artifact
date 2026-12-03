#!/usr/bin/env python3
"""Estimate real-model attention-support scaling with logical context length.

The metric is descriptive, not a correctness guarantee. We measure the exact
last-token historical attention distribution from real post-RoPE Q/K and ask
how its effective page count and 90%-mass support grow as context length grows.
A near-zero log-log slope means the absolute live support stays almost flat even
while the address space grows.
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
    historical_mass_stats,
    project_layer,
)


def loglog_slope(xs: list[float], ys: list[float]) -> float:
    lx = [math.log(max(x, 1e-12)) for x in xs]
    ly = [math.log(max(y, 1e-12)) for y in ys]
    mx = mean(lx)
    my = mean(ly)
    denom = sum((x - mx) ** 2 for x in lx)
    if denom == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(lx, ly)) / denom


def head_mass_features(page_z: torch.Tensor) -> dict:
    mass = page_z / page_z.sum(dim=0, keepdim=True).clamp_min(1e-30)
    sorted_mass = torch.sort(mass, dim=0, descending=True).values
    top1 = sorted_mass[0]
    top4 = sorted_mass[: min(4, sorted_mass.shape[0])].sum(dim=0)
    entropy = -(mass * torch.log(mass.clamp_min(1e-30))).sum(dim=0)
    perplexity = torch.exp(entropy)
    return {
        "mean_top1_mass": float(top1.mean().item()),
        "median_top1_mass": float(top1.median().item()),
        "mean_top4_mass": float(top4.mean().item()),
        "median_top4_mass": float(top4.median().item()),
        "mean_entropy_effective_pages": float(perplexity.mean().item()),
        "median_entropy_effective_pages": float(perplexity.median().item()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    ap.add_argument(
        "--lengths",
        nargs="+",
        type=int,
        default=[256, 512, 1024, 2048, 4096],
    )
    ap.add_argument("--page-size", type=int, default=16)
    ap.add_argument("--out", default="artifacts/attention-support-scaling.json")
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    model.eval()
    cfg = model.config
    num_heads = int(cfg.num_attention_heads)
    num_kv_heads = int(getattr(cfg, "num_key_value_heads", num_heads))

    result = {
        "model": args.model,
        "workload": "old-fact-retrieval",
        "page_size": args.page_size,
        "lengths": args.lengths,
        "points": [],
    }

    per_layer: dict[int, list[dict]] = {}

    for length in args.lengths:
        ids = build_retrieval_ids(tokenizer, length)
        _, captures = capture_attention_inputs(model, ids)
        rows = []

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
                _page_num,
                _current_z,
                _current_num,
                _full_z,
                _full_out,
            ) = exact_page_partitions(
                query,
                history_k,
                history_v,
                current_k,
                current_v,
                page_size=args.page_size,
                scale=scale,
            )
            mass = historical_mass_stats(page_z)
            extra = head_mass_features(page_z)
            pages = int(page_z.shape[0])
            row = {
                "layer": layer_idx,
                "pages": pages,
                **mass,
                **extra,
                "effective_page_fraction": (
                    mass["mean_effective_pages"] / pages if pages else 0.0
                ),
                "mass90_page_fraction": (
                    mass["mean_pages_for_90pct_history_mass"] / pages
                    if pages else 0.0
                ),
            }
            rows.append(row)
            per_layer.setdefault(layer_idx, []).append({
                "length": length,
                **row,
            })

        point = {
            "length": length,
            "pages": rows[0]["pages"],
            "mean_effective_pages": mean(
                r["mean_effective_pages"] for r in rows
            ),
            "median_effective_pages": median(
                r["mean_effective_pages"] for r in rows
            ),
            "mean_mass90_pages": mean(
                r["mean_pages_for_90pct_history_mass"] for r in rows
            ),
            "median_mass90_pages": median(
                r["mean_pages_for_90pct_history_mass"] for r in rows
            ),
            "mean_entropy_effective_pages": mean(
                r["mean_entropy_effective_pages"] for r in rows
            ),
            "median_entropy_effective_pages": median(
                r["mean_entropy_effective_pages"] for r in rows
            ),
            "mean_top1_mass": mean(r["mean_top1_mass"] for r in rows),
            "mean_top4_mass": mean(r["mean_top4_mass"] for r in rows),
            "layers": rows,
        }
        result["points"].append(point)

    lengths = [p["length"] for p in result["points"]]
    metrics = [
        "mean_effective_pages",
        "median_effective_pages",
        "mean_mass90_pages",
        "median_mass90_pages",
        "mean_entropy_effective_pages",
        "median_entropy_effective_pages",
    ]
    result["aggregate_slopes"] = {
        metric: loglog_slope(
            lengths,
            [p[metric] for p in result["points"]],
        )
        for metric in metrics
    }

    layer_slopes = []
    for layer_idx, rows in sorted(per_layer.items()):
        xs = [r["length"] for r in rows]
        eff = [r["mean_effective_pages"] for r in rows]
        mass90 = [r["mean_pages_for_90pct_history_mass"] for r in rows]
        ent = [r["mean_entropy_effective_pages"] for r in rows]
        layer_slopes.append({
            "layer": layer_idx,
            "effective_pages_slope": loglog_slope(xs, eff),
            "mass90_pages_slope": loglog_slope(xs, mass90),
            "entropy_effective_pages_slope": loglog_slope(xs, ent),
            "effective_pages_start": eff[0],
            "effective_pages_end": eff[-1],
            "mass90_pages_start": mass90[0],
            "mass90_pages_end": mass90[-1],
        })
    result["layer_slopes"] = layer_slopes
    result["slope_summary"] = {
        "median_layer_effective_slope": median(
            x["effective_pages_slope"] for x in layer_slopes
        ),
        "max_layer_effective_slope": max(
            x["effective_pages_slope"] for x in layer_slopes
        ),
        "layers_effective_slope_le_0_25": [
            x["layer"] for x in layer_slopes
            if x["effective_pages_slope"] <= 0.25
        ],
        "layers_effective_slope_ge_0_75": [
            x["layer"] for x in layer_slopes
            if x["effective_pages_slope"] >= 0.75
        ],
    }

    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({
        "points": [
            {k: p[k] for k in (
                "length",
                "pages",
                "mean_effective_pages",
                "median_effective_pages",
                "mean_mass90_pages",
                "median_mass90_pages",
                "mean_top1_mass",
                "mean_top4_mass",
            )}
            for p in result["points"]
        ],
        "aggregate_slopes": result["aggregate_slopes"],
        "slope_summary": result["slope_summary"],
    }, indent=2))


if __name__ == "__main__":
    main()
