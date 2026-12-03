#!/usr/bin/env python3
"""Test whether one routing layer can choose pages for many transformer layers.

If relevant physical token pages are shared across depth, QCC-VM need not scan a
separate metadata index for every attention layer. This benchmark measures that
upper bound directly with real post-RoPE Q/K/V.

For each candidate routing layer we form one page set using either that layer's
exact page mass (idealized) or its deployable proto2 sketch, then reuse those
page IDs in every target layer and measure each target layer's attention-output
error.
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
from benchmark_page_discovery_policies import page_approx_error
from benchmark_page_sketches import page_sketch_scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    ap.add_argument("--tokens", type=int, default=1024)
    ap.add_argument("--page-size", type=int, default=16)
    ap.add_argument("--budgets", nargs="+", type=float, default=[0.1, 0.25])
    ap.add_argument("--late-start", type=int, default=12)
    ap.add_argument("--out", default="artifacts/cross-layer-router.json")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    model.eval()
    ids = build_retrieval_ids(tok, args.tokens)
    _, captures = capture_attention_inputs(model, ids)
    cfg = model.config
    nh = int(cfg.num_attention_heads)
    nkh = int(getattr(cfg, "num_key_value_heads", nh))

    layers = []
    for idx, layer in enumerate(model.model.layers):
        hidden, pe = captures[idx]
        q, k, v, hd = project_layer(layer.self_attn, hidden, pe, nh, nkh)
        query = q[0, :, -1, :]
        hk, hv = k[0, :, :-1, :], v[0, :, :-1, :]
        ck, cv = k[0, :, -1, :], v[0, :, -1, :]
        scale = float(getattr(layer.self_attn, "scaling", hd**-0.5))
        page_z, page_num, cur_z, cur_num, _, full_out = exact_page_partitions(
            query, hk, hv, ck, cv, page_size=args.page_size, scale=scale
        )
        proto2 = page_sketch_scores(
            query, hk, args.page_size, scale, [2]
        )["proto2"]
        exact_mass = page_z.max(dim=1).values
        layers.append({
            "layer": idx,
            "pages": int(page_z.shape[0]),
            "exact_rank": torch.argsort(exact_mass, descending=True).tolist(),
            "proto2_rank": torch.argsort(proto2, descending=True).tolist(),
            "page_z": page_z,
            "page_num": page_num,
            "cur_z": cur_z,
            "cur_num": cur_num,
            "full_out": full_out,
        })

    n_layers = len(layers)
    late = list(range(min(args.late_start, n_layers), n_layers))
    scopes = {
        "all": list(range(n_layers)),
        "late": late,
    }
    result = {
        "model": args.model,
        "workload": "old-fact-retrieval",
        "tokens": args.tokens,
        "page_size": args.page_size,
        "budgets": args.budgets,
        "late_start": args.late_start,
        "router_results": [],
    }

    pages = layers[0]["pages"]
    for fraction in args.budgets:
        count = max(1, min(pages, math.ceil(fraction * pages)))
        for route_mode, rank_key in (
            ("exact_mass", "exact_rank"),
            ("proto2", "proto2_rank"),
        ):
            for router in range(n_layers):
                selected = layers[router][rank_key][:count]
                per_layer = []
                for target in range(n_layers):
                    row = layers[target]
                    err = page_approx_error(
                        selected,
                        row["page_z"],
                        row["page_num"],
                        row["cur_z"],
                        row["cur_num"],
                        row["full_out"],
                    )
                    per_layer.append(err)

                summaries = {}
                for scope_name, ids_scope in scopes.items():
                    vals = [per_layer[i] for i in ids_scope]
                    summaries[scope_name] = {
                        "mean_error": mean(vals),
                        "median_error": median(vals),
                        "max_error": max(vals),
                        "layers_below_10pct": sum(v <= 0.1 for v in vals),
                        "layers_below_25pct": sum(v <= 0.25 for v in vals),
                        "num_layers": len(vals),
                    }
                result["router_results"].append({
                    "budget_fraction": fraction,
                    "pages_selected": count,
                    "route_mode": route_mode,
                    "router_layer": router,
                    "errors_by_target_layer": per_layer,
                    "summaries": summaries,
                })

    best = {}
    for fraction in args.budgets:
        best[str(fraction)] = {}
        for mode in ("exact_mass", "proto2"):
            candidates = [
                r for r in result["router_results"]
                if r["budget_fraction"] == fraction and r["route_mode"] == mode
            ]
            best[str(fraction)][mode] = {}
            for scope in scopes:
                ranked = sorted(
                    candidates,
                    key=lambda r: (
                        -r["summaries"][scope]["layers_below_10pct"],
                        r["summaries"][scope]["mean_error"],
                    ),
                )
                best[str(fraction)][mode][scope] = [
                    {
                        "router_layer": r["router_layer"],
                        **r["summaries"][scope],
                    }
                    for r in ranked[:5]
                ]
    result["best_routers"] = best

    # Exact top-page overlap diagnoses whether shared physical evidence exists
    # independent of approximation quality.
    overlap = {}
    for fraction in args.budgets:
        count = max(1, min(pages, math.ceil(fraction * pages)))
        sets = [set(row["exact_rank"][:count]) for row in layers]
        vals = []
        late_vals = []
        for i in range(n_layers):
            for j in range(i + 1, n_layers):
                union = sets[i] | sets[j]
                jac = len(sets[i] & sets[j]) / len(union) if union else 1.0
                vals.append(jac)
                if i in late and j in late:
                    late_vals.append(jac)
        overlap[str(fraction)] = {
            "all_pair_mean_jaccard": mean(vals),
            "all_pair_median_jaccard": median(vals),
            "late_pair_mean_jaccard": mean(late_vals) if late_vals else None,
            "late_pair_median_jaccard": median(late_vals) if late_vals else None,
        }
    result["exact_mass_overlap"] = overlap

    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({
        "best_routers": best,
        "exact_mass_overlap": overlap,
    }, indent=2))


if __name__ == "__main__":
    main()
