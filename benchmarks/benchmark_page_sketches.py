#!/usr/bin/env python3
"""Compare compact page sketches for real-model page discovery.

The strict certificate proved too loose and a single page mean is not stable
enough across context lengths. This benchmark asks whether a slightly richer
query-independent sketch can approximate each page's log softmax partition.

Policies:
  exact_mass      ideal ranking oracle (not deployable)
  center          one key centroid per page/head
  gaussian_diag   centroid + diagonal key variance
  proto2/4/8      tiny per-page k-means mixture with cluster counts

All policies choose one physical page set shared across query heads.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from benchmark_real_certified_pages import (
    build_retrieval_ids,
    capture_attention_inputs,
    exact_page_partitions,
    project_layer,
)
from benchmark_page_discovery_policies import page_approx_error


def _repeat_kv_to_q(x: torch.Tensor, qh: int) -> torch.Tensor:
    kvh = int(x.shape[0])
    if qh % kvh:
        raise ValueError("query heads must be divisible by KV heads")
    return x.repeat_interleave(qh // kvh, dim=0)


def _deterministic_kmeans(keys: torch.Tensor, clusters: int, steps: int = 4):
    """keys [tokens, dim] -> centroids [r, dim], counts [r]."""
    n = int(keys.shape[0])
    r = min(clusters, n)
    if r == n:
        return keys.clone(), torch.ones(n, dtype=torch.long)

    mean = keys.mean(dim=0)
    first = int(torch.argmin(torch.linalg.vector_norm(keys - mean, dim=-1)).item())
    chosen = [first]
    while len(chosen) < r:
        centers = keys[torch.tensor(chosen)]
        dist = torch.cdist(keys.float(), centers.float()).amin(dim=1)
        # Never pick an already selected point.
        dist[torch.tensor(chosen)] = -1
        chosen.append(int(torch.argmax(dist).item()))
    centers = keys[torch.tensor(chosen)].float().clone()

    assign = torch.zeros(n, dtype=torch.long)
    for _ in range(steps):
        assign = torch.cdist(keys.float(), centers).argmin(dim=1)
        new = []
        for j in range(r):
            mask = assign == j
            if mask.any():
                new.append(keys[mask].float().mean(dim=0))
            else:
                new.append(centers[j])
        new_centers = torch.stack(new)
        if torch.allclose(new_centers, centers):
            centers = new_centers
            break
        centers = new_centers
    counts = torch.bincount(assign, minlength=r)
    return centers, counts


def page_sketch_scores(query, history_k, page_size, scale, prototypes):
    q = query.float()
    qh = int(q.shape[0])
    kvh = int(history_k.shape[0])
    group = qh // kvh
    out = {
        "center": [],
        "gaussian_diag": [],
    }
    for r in prototypes:
        out[f"proto{r}"] = []

    for start in range(0, history_k.shape[1], page_size):
        end = min(history_k.shape[1], start + page_size)
        page = history_k[:, start:end, :].float()
        tokens = end - start

        center = page.mean(dim=1)
        center_q = _repeat_kv_to_q(center, qh)
        center_logits = (q * center_q).sum(dim=-1) * scale
        out["center"].append(float(center_logits.max().item()))

        var = ((page - center[:, None, :]) ** 2).mean(dim=1)
        var_q = _repeat_kv_to_q(var, qh)
        # Cumulant approximation of log E[exp(scale q.k)] under a diagonal
        # Gaussian page model.
        variance_logit = (q.square() * var_q).sum(dim=-1) * (scale ** 2)
        approx_logz = math.log(tokens) + center_logits + 0.5 * variance_logit
        out["gaussian_diag"].append(float(approx_logz.max().item()))

        for r in prototypes:
            per_head = []
            for kv_head in range(kvh):
                centers, counts = _deterministic_kmeans(page[kv_head], r)
                qslice = q[kv_head * group : (kv_head + 1) * group]
                logits = torch.einsum("hd,rd->hr", qslice, centers) * scale
                logits = logits + torch.log(counts.clamp_min(1).float())[None, :]
                per_head.append(torch.logsumexp(logits, dim=-1))
            per_head = torch.cat(per_head, dim=0)
            out[f"proto{r}"].append(float(per_head.max().item()))

    return {k: torch.tensor(v) for k, v in out.items()}


def evaluate_ranking(
    ranking,
    fractions,
    page_z,
    page_num,
    current_z,
    current_num,
    full_out,
):
    pages = int(page_z.shape[0])
    rows = []
    for fraction in fractions:
        count = max(1, min(pages, math.ceil(fraction * pages)))
        err = page_approx_error(
            ranking[:count],
            page_z,
            page_num,
            current_z,
            current_num,
            full_out,
        )
        rows.append({
            "budget_fraction": fraction,
            "pages": count,
            "relative_max_head_error": err,
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    ap.add_argument("--tokens", type=int, default=1024)
    ap.add_argument("--page-size", type=int, default=16)
    ap.add_argument("--prototypes", nargs="+", type=int, default=[2, 4, 8])
    ap.add_argument("--budgets", nargs="+", type=float,
                    default=[0.05, 0.1, 0.25])
    ap.add_argument("--out", default="artifacts/page-sketches.json")
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    model.eval()
    ids = build_retrieval_ids(tokenizer, args.tokens)
    _, captures = capture_attention_inputs(model, ids)
    cfg = model.config
    num_heads = int(cfg.num_attention_heads)
    num_kv_heads = int(getattr(cfg, "num_key_value_heads", num_heads))

    rows = []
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
            query, hk, hv, ck, cv, page_size=args.page_size, scale=scale
        )
        exact_mass = page_z.max(dim=1).values
        scores = page_sketch_scores(
            query, hk, args.page_size, scale, args.prototypes
        )
        scores["exact_mass"] = exact_mass
        policies = {}
        for name, score in scores.items():
            ranking = torch.argsort(score, descending=True).tolist()
            policies[name] = evaluate_ranking(
                ranking,
                args.budgets,
                page_z,
                page_num,
                cur_z,
                cur_num,
                full_out,
            )
        rows.append({
            "layer": layer_idx,
            "pages": int(page_z.shape[0]),
            "policies": policies,
        })

    policy_names = ["exact_mass", "center", "gaussian_diag"] + [
        f"proto{r}" for r in args.prototypes
    ]
    aggregate = {}
    for name in policy_names:
        aggregate[name] = []
        for fraction in args.budgets:
            vals = [
                next(
                    x for x in row["policies"][name]
                    if x["budget_fraction"] == fraction
                )["relative_max_head_error"]
                for row in rows
            ]
            aggregate[name].append({
                "budget_fraction": fraction,
                "mean_error": sum(vals) / len(vals),
                "median_error": float(torch.tensor(vals).median().item()),
                "max_error": max(vals),
                "layers_below_10pct_error": sum(v <= 0.1 for v in vals),
                "layers_below_25pct_error": sum(v <= 0.25 for v in vals),
            })

    # Metadata ratios are relative to full bf16 KV bytes for one page. Counts
    # are negligible; prototype keys are assumed same precision here.
    metadata = {
        "center": 1.0 / (2.0 * args.page_size),
        "gaussian_diag": 2.0 / (2.0 * args.page_size),
    }
    for r in args.prototypes:
        metadata[f"proto{r}"] = r / (2.0 * args.page_size)

    result = {
        "model": args.model,
        "workload": "old-fact-retrieval",
        "tokens": args.tokens,
        "page_size": args.page_size,
        "budgets": args.budgets,
        "prototypes": args.prototypes,
        "metadata_ratio_vs_full_kv_bf16": metadata,
        "layers": rows,
        "aggregate": aggregate,
    }
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({
        "metadata_ratio_vs_full_kv_bf16": metadata,
        "aggregate": aggregate,
    }, indent=2))


if __name__ == "__main__":
    main()
