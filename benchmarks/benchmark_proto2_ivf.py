#!/usr/bin/env python3
"""Evaluate a two-level IVF page table for sublinear proto2 discovery.

The late-stack shared router currently has only one metadata index, but a flat
proto2 scan is still linear in the number of context pages. This diagnostic
clusters page prototypes once, probes a few coarse cells per query head, then
runs the exact proto2 score only on candidate pages.

It reports both attention quality and an approximate metadata-dot-product ratio
relative to a full proto2 scan.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from benchmark_real_certified_pages import (
    build_retrieval_ids,
    capture_attention_inputs,
    exact_page_partitions,
    project_layer,
)
from benchmark_page_discovery_policies import page_approx_error
from benchmark_page_sketches import _deterministic_kmeans


def build_prototypes(history_k, page_size: int, r: int = 2):
    kvh, tokens, _ = history_k.shape
    pages = math.ceil(tokens / page_size)
    proto = []
    log_counts = []
    for page in range(pages):
        start = page * page_size
        end = min(tokens, start + page_size)
        page_k = history_k[:, start:end, :].float()
        heads, logs = [], []
        for h in range(kvh):
            c, counts = _deterministic_kmeans(page_k[h], r)
            if c.shape[0] < r:
                # Duplicate the final centroid; zero-weight duplicates are
                # represented with a tiny count only for tensor rectangularity.
                pad = r - c.shape[0]
                c = torch.cat([c, c[-1:].repeat(pad, 1)], dim=0)
                counts = torch.cat(
                    [counts, torch.zeros(pad, dtype=counts.dtype)]
                )
            heads.append(c)
            logs.append(
                torch.where(
                    counts > 0,
                    torch.log(counts.float()),
                    torch.full((r,), -torch.inf),
                )
            )
        proto.append(torch.stack(heads))
        log_counts.append(torch.stack(logs))
    # [pages, kv_heads, r, dim], [pages, kv_heads, r]
    return torch.stack(proto), torch.stack(log_counts)


def full_proto_scores(query, proto, log_counts, scale):
    pages, kvh, r, _ = proto.shape
    qh = query.shape[0]
    group = qh // kvh
    scores = []
    for page in range(pages):
        per_head = []
        for kh in range(kvh):
            q = query[kh * group : (kh + 1) * group].float()
            logits = torch.einsum(
                "hd,rd->hr", q, proto[page, kh].float()
            ) * scale
            per_head.append(
                torch.logsumexp(
                    logits + log_counts[page, kh][None, :],
                    dim=-1,
                )
            )
        scores.append(torch.cat(per_head).max())
    return torch.stack(scores)


def build_ivf(proto, coarse_clusters: int):
    pages, kvh, r, dim = proto.shape
    indexes = []
    for kh in range(kvh):
        points = proto[:, kh].reshape(pages * r, dim).float()
        k = min(coarse_clusters, points.shape[0])
        centers, _ = _deterministic_kmeans(points, k, steps=6)
        assignment = torch.cdist(points, centers.float()).argmin(dim=1)
        point_pages = (
            torch.arange(pages)[:, None]
            .repeat(1, r)
            .reshape(-1)
        )
        indexes.append((centers.float(), assignment, point_pages))
    return indexes


def ivf_candidates(query, indexes, group: int, nprobe: int):
    candidates = set()
    coarse_dots = 0
    for kh, (centers, assignment, point_pages) in enumerate(indexes):
        qs = query[kh * group : (kh + 1) * group].float()
        coarse = torch.matmul(qs, centers.T)
        coarse_dots += int(qs.shape[0] * centers.shape[0])
        probe = min(nprobe, centers.shape[0])
        cells = torch.topk(coarse, probe, dim=-1).indices.unique()
        mask = torch.zeros(centers.shape[0], dtype=torch.bool)
        mask[cells] = True
        points = mask[assignment]
        candidates.update(int(x) for x in point_pages[points].tolist())
    return sorted(candidates), coarse_dots


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    ap.add_argument("--tokens", type=int, default=2048)
    ap.add_argument("--page-size", type=int, default=16)
    ap.add_argument("--layers", nargs="+", type=int, default=[14, 20, 25])
    ap.add_argument("--budget-fraction", type=float, default=0.1)
    ap.add_argument("--coarse-clusters", nargs="+", type=int, default=[8, 16, 32])
    ap.add_argument("--nprobes", nargs="+", type=int, default=[1, 2, 4])
    ap.add_argument("--out", default="artifacts/proto2-ivf.json")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    model.eval()
    ids = build_retrieval_ids(tok, args.tokens)
    _, captures = capture_attention_inputs(model, ids)
    cfg = model.config
    nh = int(cfg.num_attention_heads)
    nkh = int(getattr(cfg, "num_key_value_heads", nh))
    rows = []

    for layer_idx in args.layers:
        layer = model.model.layers[layer_idx]
        hidden, pe = captures[layer_idx]
        q, k, v, hd = project_layer(layer.self_attn, hidden, pe, nh, nkh)
        query = q[0, :, -1, :]
        hk, hv = k[0, :, :-1, :], v[0, :, :-1, :]
        ck, cv = k[0, :, -1, :], v[0, :, -1, :]
        scale = float(getattr(layer.self_attn, "scaling", hd**-0.5))
        page_z, page_num, cur_z, cur_num, _, full_out = exact_page_partitions(
            query, hk, hv, ck, cv, page_size=args.page_size, scale=scale
        )
        proto, log_counts = build_prototypes(hk, args.page_size, 2)
        full_scores = full_proto_scores(query, proto, log_counts, scale)
        pages = int(proto.shape[0])
        target = max(1, math.ceil(args.budget_fraction * pages))
        full_rank = torch.argsort(full_scores, descending=True).tolist()
        full_selected = full_rank[:target]
        full_error = page_approx_error(
            full_selected,
            page_z,
            page_num,
            cur_z,
            cur_num,
            full_out,
        )
        qh = int(query.shape[0])
        group = qh // int(proto.shape[1])
        full_dots = pages * qh * 2

        configs = []
        for coarse_clusters in args.coarse_clusters:
            index = build_ivf(proto, coarse_clusters)
            for nprobe in args.nprobes:
                candidates, coarse_dots = ivf_candidates(
                    query, index, group, nprobe
                )
                candidate_set = set(candidates)
                candidate_rank = [
                    pid for pid in full_rank if pid in candidate_set
                ]
                selected = candidate_rank[:target]
                # If approximate search returned too few pages, it is better to
                # expose that failure than silently fill from a full scan.
                error = page_approx_error(
                    selected,
                    page_z,
                    page_num,
                    cur_z,
                    cur_num,
                    full_out,
                )
                top_recall = (
                    len(set(full_selected) & candidate_set) / len(full_selected)
                )
                fine_dots = len(candidates) * qh * 2
                configs.append({
                    "coarse_clusters": coarse_clusters,
                    "nprobe": nprobe,
                    "candidate_pages": len(candidates),
                    "candidate_fraction": len(candidates) / pages,
                    "selected_pages": len(selected),
                    "top_budget_candidate_recall": top_recall,
                    "relative_max_head_error": error,
                    "full_proto2_error": full_error,
                    "metadata_dot_ratio": (
                        (coarse_dots + fine_dots) / full_dots
                    ),
                })
        rows.append({
            "layer": layer_idx,
            "pages": pages,
            "target_pages": target,
            "full_proto2_error": full_error,
            "configs": configs,
        })

    aggregate = []
    for coarse in args.coarse_clusters:
        for nprobe in args.nprobes:
            vals = [
                next(
                    c for c in row["configs"]
                    if c["coarse_clusters"] == coarse
                    and c["nprobe"] == nprobe
                )
                for row in rows
            ]
            aggregate.append({
                "coarse_clusters": coarse,
                "nprobe": nprobe,
                "mean_candidate_fraction": mean(
                    x["candidate_fraction"] for x in vals
                ),
                "mean_top_budget_recall": mean(
                    x["top_budget_candidate_recall"] for x in vals
                ),
                "mean_error": mean(
                    x["relative_max_head_error"] for x in vals
                ),
                "mean_full_proto2_error": mean(
                    x["full_proto2_error"] for x in vals
                ),
                "mean_metadata_dot_ratio": mean(
                    x["metadata_dot_ratio"] for x in vals
                ),
                "layers_below_10pct_error": sum(
                    x["relative_max_head_error"] <= 0.1 for x in vals
                ),
            })

    result = {
        "model": args.model,
        "tokens": args.tokens,
        "page_size": args.page_size,
        "layers": args.layers,
        "budget_fraction": args.budget_fraction,
        "rows": rows,
        "aggregate": aggregate,
    }
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(aggregate, indent=2))


if __name__ == "__main__":
    main()
