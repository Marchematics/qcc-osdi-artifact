#!/usr/bin/env python3
"""Diagnose whether sparse real-model working sets are cheaply discoverable.

This benchmark separates three questions:
  * existence: greedy output oracle;
  * an idealized ranking signal: exact page attention mass;
  * deployable metadata signals: page-center score and safe geometric upper bound;
plus recent and deterministic-random baselines.

All policies select one shared page set across query heads, matching the transfer
unit of the paged runtime.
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
    greedy_oracle_curve,
    project_layer,
)


def page_approx_error(
    selected: list[int],
    page_z: torch.Tensor,
    page_num: torch.Tensor,
    current_z: torch.Tensor,
    current_num: torch.Tensor,
    full_out: torch.Tensor,
) -> float:
    z = current_z.clone()
    num = current_num.clone()
    if selected:
        ids = torch.tensor(selected, dtype=torch.long)
        z = z + page_z.index_select(0, ids).sum(dim=0)
        num = num + page_num.index_select(0, ids).sum(dim=0)
    out = num / z[:, None]
    denom = max(
        float(torch.linalg.vector_norm(full_out, dim=-1).max().item()),
        1e-8,
    )
    return float(
        torch.linalg.vector_norm(full_out - out, dim=-1).max().item()
    ) / denom


def summary_scores(
    query: torch.Tensor,
    history_k: torch.Tensor,
    *,
    page_size: int,
    scale: float,
):
    qh = int(query.shape[0])
    kvh = int(history_k.shape[0])
    group = qh // kvh
    q = query.float()
    scores_center = []
    scores_bound = []
    for start in range(0, history_k.shape[1], page_size):
        end = min(history_k.shape[1], start + page_size)
        k = history_k[:, start:end, :].float()
        center = k.mean(dim=1)
        radius = torch.linalg.vector_norm(
            k - center[:, None, :],
            dim=-1,
        ).amax(dim=1)
        kmin = k.amin(dim=1)
        kmax = k.amax(dim=1)
        center = center.repeat_interleave(group, dim=0)
        radius = radius.repeat_interleave(group, dim=0)
        kmin = kmin.repeat_interleave(group, dim=0)
        kmax = kmax.repeat_interleave(group, dim=0)

        center_logit = (q * center).sum(dim=-1) * scale
        qnorm = torch.linalg.vector_norm(q, dim=-1)
        ball = ((q * center).sum(dim=-1) + qnorm * radius) * scale
        box = (
            torch.where(q >= 0, q * kmax, q * kmin).sum(dim=-1)
            * scale
        )
        upper = torch.minimum(ball, box) + math.log(end - start)
        # One transferred page must serve every head; take the head that values
        # it most to avoid hiding a head-specific dependency.
        scores_center.append(float(center_logit.max().item()))
        scores_bound.append(float(upper.max().item()))
    return (
        torch.tensor(scores_center),
        torch.tensor(scores_bound),
    )


def ranking_results(
    ranking: list[int],
    budgets: list[float],
    page_z,
    page_num,
    current_z,
    current_num,
    full_out,
):
    pages = int(page_z.shape[0])
    out = []
    for fraction in budgets:
        count = max(1, min(pages, math.ceil(fraction * pages)))
        selected = ranking[:count]
        out.append({
            "budget_fraction": fraction,
            "pages": count,
            "relative_max_head_error": page_approx_error(
                selected,
                page_z,
                page_num,
                current_z,
                current_num,
                full_out,
            ),
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    ap.add_argument("--tokens", type=int, default=512)
    ap.add_argument("--page-size", type=int, default=16)
    ap.add_argument(
        "--budgets",
        nargs="+",
        type=float,
        default=[0.0625, 0.125, 0.25, 0.5],
    )
    ap.add_argument("--oracle-tolerance", type=float, default=0.1)
    ap.add_argument("--out", default="artifacts/page-discovery-policies.json")
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    model.eval()
    ids = build_retrieval_ids(tokenizer, args.tokens)
    _, captures = capture_attention_inputs(model, ids)

    config = model.config
    num_heads = int(config.num_attention_heads)
    num_kv_heads = int(getattr(config, "num_key_value_heads", num_heads))
    generator = torch.Generator().manual_seed(92017)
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
            page_size=args.page_size,
            scale=scale,
        )
        pages = int(page_z.shape[0])

        mass_score = page_z.max(dim=1).values
        center_score, bound_score = summary_scores(
            query,
            history_k,
            page_size=args.page_size,
            scale=scale,
        )
        rankings = {
            "exact_mass": torch.argsort(mass_score, descending=True).tolist(),
            "center": torch.argsort(center_score, descending=True).tolist(),
            "safe_upper_bound": torch.argsort(bound_score, descending=True).tolist(),
            "recent": list(reversed(range(pages))),
            "random": torch.randperm(pages, generator=generator).tolist(),
        }

        oracle = greedy_oracle_curve(
            page_z,
            page_num,
            current_z,
            current_num,
            full_out,
            [args.oracle_tolerance],
        )[0]
        policies = {
            name: ranking_results(
                ranking,
                args.budgets,
                page_z,
                page_num,
                current_z,
                current_num,
                full_out,
            )
            for name, ranking in rankings.items()
        }
        rows.append({
            "layer": layer_idx,
            "pages": pages,
            "greedy_oracle_fraction_at_tolerance": oracle["page_fraction"],
            "policies": policies,
        })

    aggregate = {}
    for policy in ("exact_mass", "center", "safe_upper_bound", "recent", "random"):
        aggregate[policy] = []
        for budget in args.budgets:
            vals = [
                next(
                    x for x in row["policies"][policy]
                    if x["budget_fraction"] == budget
                )["relative_max_head_error"]
                for row in rows
            ]
            aggregate[policy].append({
                "budget_fraction": budget,
                "mean_relative_max_head_error": sum(vals) / len(vals),
                "median_relative_max_head_error": float(
                    torch.tensor(vals).median().item()
                ),
                "max_relative_max_head_error": max(vals),
                "layers_below_10pct_error": sum(v <= 0.1 for v in vals),
                "layers_below_25pct_error": sum(v <= 0.25 for v in vals),
            })

    result = {
        "model": args.model,
        "tokens": args.tokens,
        "page_size": args.page_size,
        "budgets": args.budgets,
        "oracle_tolerance": args.oracle_tolerance,
        "layers": rows,
        "aggregate": aggregate,
    }
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({
        "mean_greedy_oracle_fraction": sum(
            r["greedy_oracle_fraction_at_tolerance"] for r in rows
        ) / len(rows),
        "aggregate": aggregate,
    }, indent=2))


if __name__ == "__main__":
    main()
