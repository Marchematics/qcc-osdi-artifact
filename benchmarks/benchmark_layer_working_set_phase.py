#!/usr/bin/env python3
"""Measure layer-wise working-set phases across context length and page size.

This benchmark uses real post-RoPE Q/K/V from a pretrained model. For every
(length, page_size, layer) point, an exact greedy page oracle asks how much cold
history is sufficient to reproduce the full attention output within a relative
per-head L2 tolerance.

The goal is not to propose a deployable oracle. The goal is to decide whether
there is a stable structural target for a deployable policy:
  sparse-addressing layers, mixed layers, and dense-integration layers.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from benchmark_real_certified_pages import (
    build_retrieval_ids,
    capture_attention_inputs,
    exact_page_partitions,
    greedy_oracle_curve,
    historical_mass_stats,
    project_layer,
)


def classify(page_fraction: float) -> str:
    if page_fraction <= 0.25:
        return "sparse"
    if page_fraction <= 0.75:
        return "mixed"
    return "dense"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    ap.add_argument("--lengths", nargs="+", type=int, default=[256, 512, 1024])
    ap.add_argument("--page-sizes", nargs="+", type=int, default=[8, 16, 32])
    ap.add_argument("--fractions", nargs="+", type=float, default=[0.1, 0.25])
    ap.add_argument("--out", default="artifacts/layer-working-set-phase.json")
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    model.eval()
    config = model.config
    num_heads = int(config.num_attention_heads)
    num_kv_heads = int(getattr(config, "num_key_value_heads", num_heads))

    result = {
        "model": args.model,
        "workload": "old-fact-retrieval",
        "lengths": args.lengths,
        "page_sizes": args.page_sizes,
        "fractions": args.fractions,
        "configs": [],
    }

    for length in args.lengths:
        ids = build_retrieval_ids(tokenizer, length)
        _, captures = capture_attention_inputs(model, ids)

        projected = []
        for layer_idx, layer in enumerate(model.model.layers):
            hidden, pe = captures[layer_idx]
            q, k, v, head_dim = project_layer(
                layer.self_attn,
                hidden,
                pe,
                num_heads,
                num_kv_heads,
            )
            projected.append((q, k, v, head_dim))

        for page_size in args.page_sizes:
            rows = []
            for layer_idx, layer in enumerate(model.model.layers):
                q, k, v, head_dim = projected[layer_idx]
                query = q[0, :, -1, :]
                history_k = k[0, :, :-1, :]
                history_v = v[0, :, :-1, :]
                current_k = k[0, :, -1, :]
                current_v = v[0, :, -1, :]
                scale = float(
                    getattr(layer.self_attn, "scaling", head_dim**-0.5)
                )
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
                oracle = greedy_oracle_curve(
                    page_z,
                    page_num,
                    current_z,
                    current_num,
                    full_out,
                    args.fractions,
                )
                mass = historical_mass_stats(page_z)
                by_fraction = {}
                for point in oracle:
                    by_fraction[str(point["fraction"])] = {
                        **point,
                        "class": classify(point["page_fraction"]),
                    }
                pages = int(page_z.shape[0])
                rows.append({
                    "layer": layer_idx,
                    "pages": pages,
                    "oracle": by_fraction,
                    "mass": {
                        **mass,
                        "effective_page_fraction": (
                            mass["mean_effective_pages"] / pages if pages else 0.0
                        ),
                        "mass90_page_fraction": (
                            mass["mean_pages_for_90pct_history_mass"] / pages
                            if pages else 0.0
                        ),
                    },
                })

            config_summary = []
            for frac in args.fractions:
                key = str(frac)
                vals = [row["oracle"][key]["page_fraction"] for row in rows]
                classes = [row["oracle"][key]["class"] for row in rows]
                config_summary.append({
                    "fraction": frac,
                    "mean_page_fraction": sum(vals) / len(vals),
                    "median_page_fraction": float(torch.tensor(vals).median().item()),
                    "max_page_fraction": max(vals),
                    "min_page_fraction": min(vals),
                    "sparse_layers": [
                        row["layer"] for row in rows
                        if row["oracle"][key]["class"] == "sparse"
                    ],
                    "mixed_layers": [
                        row["layer"] for row in rows
                        if row["oracle"][key]["class"] == "mixed"
                    ],
                    "dense_layers": [
                        row["layer"] for row in rows
                        if row["oracle"][key]["class"] == "dense"
                    ],
                    "counts": {
                        name: classes.count(name)
                        for name in ("sparse", "mixed", "dense")
                    },
                })
            result["configs"].append({
                "length": length,
                "page_size": page_size,
                "layers": rows,
                "summary": config_summary,
            })

    stability = []
    for page_size in args.page_sizes:
        for frac in args.fractions:
            key = str(frac)
            configs = [
                x for x in result["configs"]
                if x["page_size"] == page_size
            ]
            num_layers = len(configs[0]["layers"])
            stable = 0
            labels_by_layer = {}
            for layer_idx in range(num_layers):
                labels = [
                    cfg["layers"][layer_idx]["oracle"][key]["class"]
                    for cfg in configs
                ]
                labels_by_layer[str(layer_idx)] = labels
                if len(set(labels)) == 1:
                    stable += 1
            stability.append({
                "page_size": page_size,
                "fraction": frac,
                "stable_layer_fraction": stable / num_layers,
                "stable_layers": [
                    int(idx) for idx, labels in labels_by_layer.items()
                    if len(set(labels)) == 1
                ],
                "stable_sparse_layers": [
                    int(idx) for idx, labels in labels_by_layer.items()
                    if len(set(labels)) == 1 and labels[0] == "sparse"
                ],
                "stable_dense_layers": [
                    int(idx) for idx, labels in labels_by_layer.items()
                    if len(set(labels)) == 1 and labels[0] == "dense"
                ],
                "labels_by_layer": labels_by_layer,
            })
    result["stability"] = stability

    # Page-size robustness at the longest context.
    longest = max(args.lengths)
    page_robustness = []
    for frac in args.fractions:
        key = str(frac)
        configs = [
            x for x in result["configs"]
            if x["length"] == longest
        ]
        num_layers = len(configs[0]["layers"])
        stable = 0
        stable_sparse = []
        stable_dense = []
        for layer_idx in range(num_layers):
            labels = [
                cfg["layers"][layer_idx]["oracle"][key]["class"]
                for cfg in configs
            ]
            if len(set(labels)) == 1:
                stable += 1
                if labels[0] == "sparse":
                    stable_sparse.append(layer_idx)
                elif labels[0] == "dense":
                    stable_dense.append(layer_idx)
        page_robustness.append({
            "length": longest,
            "fraction": frac,
            "stable_across_page_sizes_fraction": stable / num_layers,
            "stable_sparse_layers": stable_sparse,
            "stable_dense_layers": stable_dense,
        })
    result["page_size_robustness"] = page_robustness

    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    compact = {
        "summaries": [
            {
                "length": cfg["length"],
                "page_size": cfg["page_size"],
                "summary": cfg["summary"],
            }
            for cfg in result["configs"]
        ],
        "stability": stability,
        "page_size_robustness": page_robustness,
    }
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
