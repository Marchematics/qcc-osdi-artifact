#!/usr/bin/env python3
"""Persistent multi-query QCC-VM session over one lossless cold context.

A single long record history is ingested once. Several later questions request
different old records, including returning to the first record after unrelated
queries. Query-prefix tokens are appended exactly; only the final query token
uses the shared late-layer proto2 route.

The gate measures:
  * whether physical page routes change with the query;
  * whether a page absent from one working set can be faulted back later;
  * whether the logical cold context grows without being destructively pruned;
  * end-to-end final-logit drift against native Full-KV for each turn.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from benchmark_end_to_end_layer_law import logit_metrics
from qcc_transformer.hf_paged import (
    paged_hf_stats,
    patch_llama_style_model_paged,
    stream_prefill_paged,
)


def encode(tokenizer, text: str):
    return tokenizer.encode(text, add_special_tokens=False)


def build_history(tokenizer, target_tokens: int, page_size: int):
    ids = []
    if tokenizer.bos_token_id is not None:
        ids.append(int(tokenizer.bos_token_id))

    record_pages = {}
    for i in range(32):
        start = len(ids)
        piece = encode(
            tokenizer,
            f"Record KEY{i:04d}: immutable value V{i:04d}; owner TEAM{i % 7}.\n",
        )
        ids.extend(piece)
        end = len(ids)
        record_pages[i] = sorted(
            set(range(start // page_size, max(start, end - 1) // page_size + 1))
        )

    filler = encode(
        tokenizer,
        "Persistent agents keep tool outputs, plans, ordinary conversation, "
        "identifiers, observations, and intermediate results.\n",
    )
    if not filler:
        raise RuntimeError("tokenizer produced empty filler")
    while len(ids) < target_tokens:
        take = min(len(filler), target_tokens - len(ids))
        ids.extend(filler[:take])
    ids = ids[:target_tokens]
    # Remove pages for any record truncated by an unusually small target.
    max_page = (len(ids) - 1) // page_size
    record_pages = {
        key: [p for p in pages if p <= max_page]
        for key, pages in record_pages.items()
    }
    return torch.tensor(ids, dtype=torch.long).unsqueeze(0), record_pages


def jaccard(a, b):
    a, b = set(a), set(b)
    union = a | b
    return len(a & b) / len(union) if union else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    ap.add_argument("--history-tokens", type=int, default=768)
    ap.add_argument("--page-size", type=int, default=16)
    ap.add_argument("--chunk-size", type=int, default=64)
    ap.add_argument("--router-layer", type=int, default=20)
    ap.add_argument("--budget-fraction", type=float, default=0.25)
    ap.add_argument("--keys", nargs="+", type=int, default=[1, 23, 7, 31, 1])
    ap.add_argument("--out", default="artifacts/persistent-query-drift.json")
    args = ap.parse_args()

    if args.chunk_size % args.page_size:
        raise ValueError(
            "chunk-size must be a multiple of page-size so initial page ids "
            "map directly to token positions"
        )

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    base.eval()
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    model.eval()

    patch_llama_style_model_paged(
        model,
        page_size=args.page_size,
        resident_token_budget=args.page_size,
        cold_device="cpu",
        resident_device="cpu",
        decode_layer_profile={
            args.router_layer: {
                "mode": "proto2",
                "budget_fraction": args.budget_fraction,
            }
        },
        decode_shared_router_layer=args.router_layer,
        decode_shared_from_layer=args.router_layer + 1,
    )

    history, record_pages = build_history(
        tokenizer,
        args.history_tokens,
        args.page_size,
    )
    stream_prefill_paged(
        model,
        history,
        chunk_size=args.chunk_size,
        reset=True,
    )
    session = history.clone()
    initial_pages = model.model.layers[args.router_layer].self_attn.bank.page_count

    turns = []
    previous_route = None
    ever_routed = set()
    for turn_idx, key in enumerate(args.keys):
        query_ids = encode(
            tokenizer,
            f"\nQuestion: What immutable value belongs to KEY{key:04d}?\nAnswer:",
        )
        if len(query_ids) < 2:
            raise RuntimeError("query must tokenize to at least two tokens")
        query = torch.tensor(query_ids, dtype=torch.long).unsqueeze(0)

        # Everything except the final query token is exact incremental context
        # ingestion. This updates the persistent cold store without selecting or
        # deleting historical pages.
        stream_prefill_paged(
            model,
            query[:, :-1],
            chunk_size=args.chunk_size,
            reset=False,
        )
        session = torch.cat([session, query[:, :-1]], dim=1)

        current = query[:, -1:]
        with torch.no_grad():
            reference = base(
                torch.cat([session, current], dim=1),
                use_cache=False,
            ).logits[0, -1].cpu()
            actual = model(
                current,
                position_ids=torch.tensor([[session.shape[1]]]),
                use_cache=False,
            ).logits[0, -1].cpu()
        session = torch.cat([session, current], dim=1)

        route_state = model.qcc_shared_page_route
        route = tuple(route_state.page_ids or ())
        target_pages = tuple(record_pages.get(key, ()))
        target_hit = any(p in route for p in target_pages)
        newly_recovered_target = any(
            p not in (previous_route or ()) and p in route
            for p in target_pages
        )
        previously_cold_now_active = any(
            p not in ever_routed for p in route
        )
        metrics = logit_metrics(reference, actual)
        stats = paged_hf_stats(model)

        turns.append({
            "turn": turn_idx,
            "key": key,
            "target_record_pages": target_pages,
            "route_pages": route,
            "route_size": len(route),
            "route_fraction_of_initial_history": (
                len([p for p in route if p < initial_pages]) / initial_pages
            ),
            "target_page_hit": target_hit,
            "target_recovered_after_previous_route": newly_recovered_target,
            "previous_route_jaccard": (
                None if previous_route is None else jaccard(previous_route, route)
            ),
            "contains_never_before_routed_page": previously_cold_now_active,
            "logical_tokens": stats[0].logical_tokens,
            "max_resident_tokens": max(s.resident_tokens for s in stats),
            "max_peak_resident_tokens": max(s.peak_resident_tokens for s in stats),
            "metrics": metrics,
            "shared_route_invocations": route_state.router_invocations,
        })
        ever_routed.update(route)
        previous_route = route

    result = {
        "model": args.model,
        "history_tokens": args.history_tokens,
        "page_size": args.page_size,
        "chunk_size": args.chunk_size,
        "router_layer": args.router_layer,
        "budget_fraction": args.budget_fraction,
        "keys": args.keys,
        "initial_history_pages": initial_pages,
        "turns": turns,
        "summary": {
            "distinct_routes": len({tuple(t["route_pages"]) for t in turns}),
            "target_hits": sum(t["target_page_hit"] for t in turns),
            "target_recoveries": sum(
                t["target_recovered_after_previous_route"] for t in turns[1:]
            ),
            "turns_with_newly_activated_cold_pages": sum(
                t["contains_never_before_routed_page"] for t in turns
            ),
            "top1_matches": sum(t["metrics"]["top1_match"] for t in turns),
            "final_logical_tokens": turns[-1]["logical_tokens"],
        },
    }

    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))
    print(json.dumps([
        {
            "turn": t["turn"],
            "key": t["key"],
            "target_page_hit": t["target_page_hit"],
            "recovered": t["target_recovered_after_previous_route"],
            "route_size": t["route_size"],
            "jaccard": t["previous_route_jaccard"],
            "top1_match": t["metrics"]["top1_match"],
        }
        for t in turns
    ], indent=2))


if __name__ == "__main__":
    main()
