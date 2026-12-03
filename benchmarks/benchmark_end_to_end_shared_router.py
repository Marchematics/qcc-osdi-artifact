#!/usr/bin/env python3
"""End-to-end test of one shared page router for the late transformer stack.

The experiment keeps early integration layers exact, lets one late routing
layer select physical token pages with the proto2 page table, and reuses those
page ids in all later layers. Each consumer layer attends exactly to its own
K/V tensors at those shared positions.

This isolates the systems value of a cross-layer page table:
  * cold context remains lossless;
  * early dense integration can remain exact;
  * the late stack pays one metadata search instead of one search per layer.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from benchmark_end_to_end_layer_law import (
    logit_metrics,
    populate_exact_prefix_banks,
)
from benchmark_real_certified_pages import (
    build_retrieval_ids,
    capture_attention_inputs,
)
from qcc_transformer.hf_paged import (
    iter_hf_paged_attention,
    paged_hf_stats,
    patch_llama_style_model_paged,
)


def _profile_for_layers(
    layers,
    *,
    mode: str,
    budget_fraction: float,
):
    return {
        int(layer): {
            "mode": mode,
            "budget_fraction": float(budget_fraction),
        }
        for layer in layers
    }


def run_trial(
    base,
    prefix_captures,
    current,
    reference,
    *,
    test_length: int,
    page_size: int,
    router_layer: int,
    budget_fraction: float,
    shared: bool,
    approximate_early: bool,
):
    model = copy.deepcopy(base)
    n_layers = len(model.model.layers)

    if approximate_early:
        profile = _profile_for_layers(
            range(n_layers),
            mode="proto2",
            budget_fraction=budget_fraction,
        )
    else:
        # Exact early integration, predictive late routing/attention.
        profile = _profile_for_layers(
            range(router_layer, n_layers),
            mode="proto2",
            budget_fraction=budget_fraction,
        )

    patch_kwargs = dict(
        page_size=page_size,
        resident_token_budget=page_size,
        cold_device="cpu",
        resident_device="cpu",
        decode_layer_profile=profile,
    )
    if shared:
        patch_kwargs.update(
            decode_shared_router_layer=router_layer,
            decode_shared_from_layer=router_layer + 1,
        )
    patch_llama_style_model_paged(model, **patch_kwargs)
    populate_exact_prefix_banks(model, prefix_captures, page_size)

    with torch.no_grad():
        actual = model(
            current,
            position_ids=torch.tensor([[test_length - 1]]),
            use_cache=False,
        ).logits[0, -1].cpu()

    metrics = logit_metrics(reference, actual)
    wrappers = list(iter_hf_paged_attention(model))
    stats = paged_hf_stats(model)
    total_pages = math.ceil((test_length - 1) / page_size)

    reports = [w.last_report for w in wrappers]
    pages_touched = [s.last_pages_touched for s in stats]
    index_bytes_by_layer = [
        int(getattr(w.bank, "index_nbytes", 0))
        for w in wrappers
    ]
    cold_kv_bytes_by_layer = [
        sum(
            page.keys.numel() * page.keys.element_size()
            + page.values.numel() * page.values.element_size()
            for page in w.bank._pages.values()
        )
        for w in wrappers
    ]
    score_modes = [
        getattr(report, "score_mode", "exact")
        if report is not None
        else "none"
        for report in reports
    ]
    search_layers = [
        i
        for i, mode in enumerate(score_modes)
        if mode in {"center", "safe_upper_bound", "proto2"}
    ]
    shared_consumers = [
        i for i, mode in enumerate(score_modes)
        if mode == "shared_route"
    ]
    route = getattr(model, "qcc_shared_page_route", None)

    return {
        "shared": shared,
        "approximate_early": approximate_early,
        "router_layer": router_layer,
        "budget_fraction": budget_fraction,
        "total_pages": total_pages,
        "metrics": metrics,
        "pages_touched_by_layer": pages_touched,
        "score_modes_by_layer": score_modes,
        "total_history_pages_read": sum(pages_touched),
        "full_history_pages_read": total_pages * n_layers,
        "history_read_fraction": (
            sum(pages_touched) / (total_pages * n_layers)
        ),
        "metadata_search_layers": search_layers,
        "metadata_search_count": len(search_layers),
        "shared_consumer_layers": shared_consumers,
        "shared_consumer_count": len(shared_consumers),
        "shared_route_page_ids": (
            list(route.page_ids)
            if route is not None and route.page_ids is not None
            else None
        ),
        "shared_route_invocations": (
            route.router_invocations if route is not None else 0
        ),
        "index_bytes_by_layer": index_bytes_by_layer,
        "total_page_index_bytes": sum(index_bytes_by_layer),
        "indexed_layers": [
            i for i, nbytes in enumerate(index_bytes_by_layer)
            if nbytes > 0
        ],
        "cold_kv_bytes": sum(cold_kv_bytes_by_layer),
        "page_index_to_cold_kv_ratio": (
            sum(index_bytes_by_layer) / sum(cold_kv_bytes_by_layer)
            if sum(cold_kv_bytes_by_layer) else 0.0
        ),
        "mean_pages_touched": sum(pages_touched) / len(pages_touched),
        "mean_page_fraction": (
            sum(pages_touched) / len(pages_touched) / total_pages
        ),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    ap.add_argument("--test-length", type=int, default=1024)
    ap.add_argument("--page-size", type=int, default=16)
    ap.add_argument("--router-layer", type=int, default=14)
    ap.add_argument("--budgets", nargs="+", type=float, default=[0.1, 0.25])
    ap.add_argument(
        "--out",
        default="artifacts/end-to-end-shared-router.json",
    )
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    base = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.float32,
    )
    base.eval()

    ids = build_retrieval_ids(tokenizer, args.test_length)
    prefix = ids[:, :-1]
    current = ids[:, -1:]

    with torch.no_grad():
        reference = base(ids, use_cache=False).logits[0, -1].cpu()
    _, prefix_captures = capture_attention_inputs(base, prefix)

    trials = []
    for budget in args.budgets:
        # Main QCC-VM hypothesis: exact early integration + one late router.
        trials.append(
            {
                "name": f"shared_late_{budget}",
                **run_trial(
                    base,
                    prefix_captures,
                    current,
                    reference,
                    test_length=args.test_length,
                    page_size=args.page_size,
                    router_layer=args.router_layer,
                    budget_fraction=budget,
                    shared=True,
                    approximate_early=False,
                ),
            }
        )
        # Apples-to-apples traffic baseline: same late budget, but every late
        # layer scans its own metadata and chooses its own pages.
        trials.append(
            {
                "name": f"independent_late_{budget}",
                **run_trial(
                    base,
                    prefix_captures,
                    current,
                    reference,
                    test_length=args.test_length,
                    page_size=args.page_size,
                    router_layer=args.router_layer,
                    budget_fraction=budget,
                    shared=False,
                    approximate_early=False,
                ),
            }
        )
        # Aggressive baseline: approximate every layer at the same budget.
        trials.append(
            {
                "name": f"independent_all_{budget}",
                **run_trial(
                    base,
                    prefix_captures,
                    current,
                    reference,
                    test_length=args.test_length,
                    page_size=args.page_size,
                    router_layer=args.router_layer,
                    budget_fraction=budget,
                    shared=False,
                    approximate_early=True,
                ),
            }
        )

    result = {
        "model": args.model,
        "workload": "old-fact-retrieval",
        "test_length": args.test_length,
        "page_size": args.page_size,
        "router_layer": args.router_layer,
        "budgets": args.budgets,
        "trials": trials,
    }

    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        json.dumps(
            [
                {
                    "name": t["name"],
                    "history_read_fraction": t["history_read_fraction"],
                    "metadata_search_count": t["metadata_search_count"],
                    "shared_consumer_count": t["shared_consumer_count"],
                    "total_page_index_bytes": t["total_page_index_bytes"],
                    "indexed_layers": t["indexed_layers"],
                    "page_index_to_cold_kv_ratio": t["page_index_to_cold_kv_ratio"],
                    "relative_l2": t["metrics"]["relative_l2"],
                    "kl": t["metrics"]["kl_ref_to_actual"],
                    "top1_match": t["metrics"]["top1_match"],
                }
                for t in trials
            ],
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
