#!/usr/bin/env python3
"""End-to-end one-token decode under a frozen layer working-set law.

Calibration uses native Full-KV attention at shorter contexts. At test time the
exact prefix KV is loaded into the cold address space, then the final token runs
through the actual patched model. Approximation therefore changes later-layer
queries and the reported logit error includes cross-layer propagation.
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
    project_layer,
)
from benchmark_layer_scaling_profile import (
    choose_profile,
    layer_data,
    predicted_pages,
)
from qcc_transformer.hf_paged import (
    iter_hf_paged_attention,
    paged_hf_stats,
    patch_llama_style_model_paged,
)


def populate_exact_prefix_banks(model, captures, page_size):
    cfg = model.config
    num_heads = int(cfg.num_attention_heads)
    num_kv_heads = int(getattr(cfg, "num_key_value_heads", num_heads))
    for idx, layer in enumerate(model.model.layers):
        wrapper = layer.self_attn
        base = wrapper.base_attention
        hidden, pe = captures[idx]
        _, k, v, _ = project_layer(
            base, hidden, pe, num_heads, num_kv_heads
        )
        wrapper.bank.clear()
        wrapper.bank.append(k[0], v[0])
        if wrapper.bank.page_size != page_size:
            raise AssertionError("page-size mismatch")


def set_profile(model, profile, test_length, safety):
    total_pages = math.ceil((test_length - 1) / next(
        iter(iter_hf_paged_attention(model))
    ).bank.page_size)
    realized = {}
    for idx, wrapper in enumerate(iter_hf_paged_attention(model)):
        spec = profile[idx]
        pages = predicted_pages(
            spec,
            test_length,
            safety,
            total_pages,
        )
        wrapper.decode_score_mode = spec["mode"]
        wrapper.decode_budget_fraction = None
        wrapper.decode_budget_pages = pages
        wrapper.decode_epsilon = None
        realized[idx] = {
            "mode": spec["mode"],
            "alpha": spec["alpha"],
            "budget_pages": pages,
            "total_pages": total_pages,
            "budget_fraction": pages / total_pages if total_pages else 0.0,
        }
    return realized


def logit_metrics(reference, actual):
    ref = reference.float()
    act = actual.float()
    delta = act - ref
    ref_norm = max(float(torch.linalg.vector_norm(ref).item()), 1e-12)
    ref_p = torch.softmax(ref, dim=-1)
    act_log_p = torch.log_softmax(act, dim=-1)
    kl = float(
        torch.sum(ref_p * (torch.log(ref_p.clamp_min(1e-30)) - act_log_p)).item()
    )
    ref_top = int(torch.argmax(ref).item())
    act_top = int(torch.argmax(act).item())
    top2 = torch.topk(ref, 2).values
    margin = float((top2[0] - top2[1]).item())
    act_top2 = torch.topk(act, 2).values
    act_margin = float((act_top2[0] - act_top2[1]).item())
    act_p = torch.softmax(act, dim=-1)
    return {
        "relative_l2": float(torch.linalg.vector_norm(delta).item()) / ref_norm,
        "max_abs": float(delta.abs().max().item()),
        "kl_ref_to_actual": kl,
        "reference_top1": ref_top,
        "actual_top1": act_top,
        "top1_match": ref_top == act_top,
        "reference_top1_margin": margin,
        "actual_top1_margin": act_margin,
        "actual_top1_probability": float(act_p[act_top].item()),
        "reference_top1_logit_error": float(delta[ref_top].abs().item()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    ap.add_argument("--calibration-lengths", nargs="+", type=int, default=[256, 512])
    ap.add_argument("--test-length", type=int, default=1024)
    ap.add_argument("--page-size", type=int, default=16)
    ap.add_argument("--target-error", type=float, default=0.1)
    ap.add_argument("--safety-factors", nargs="+", type=float,
                    default=[1.0, 1.25, 1.5, 2.0])
    ap.add_argument("--out", default="artifacts/end-to-end-layer-law.json")
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    model.eval()

    calibration_lengths = sorted(args.calibration_lengths)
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

    ids = build_retrieval_ids(tokenizer, args.test_length)
    prefix = ids[:, :-1]
    current = ids[:, -1:]

    with torch.no_grad():
        reference = model(ids, use_cache=False).logits[0, -1].cpu()
    _, prefix_captures = capture_attention_inputs(model, prefix)

    patch_llama_style_model_paged(
        model,
        page_size=args.page_size,
        resident_token_budget=args.page_size,
        cold_device="cpu",
        resident_device="cpu",
    )

    trials = []
    previous_logits = None
    previous_top1 = None
    for safety in args.safety_factors:
        populate_exact_prefix_banks(model, prefix_captures, args.page_size)
        realized = set_profile(model, profile, args.test_length, safety)
        with torch.no_grad():
            actual = model(
                current,
                position_ids=torch.tensor([[args.test_length - 1]]),
                use_cache=False,
            ).logits[0, -1].cpu()
        stats = paged_hf_stats(model)
        metrics = logit_metrics(reference, actual)
        if previous_logits is None:
            refinement = {
                "delta_inf_from_previous": None,
                "relative_l2_from_previous": None,
                "top1_same_as_previous": None,
                "margin_over_2delta": None,
            }
        else:
            step_delta = actual.float() - previous_logits.float()
            delta_inf = float(step_delta.abs().max().item())
            prev_norm = max(
                float(torch.linalg.vector_norm(previous_logits.float()).item()),
                1e-12,
            )
            refinement = {
                "delta_inf_from_previous": delta_inf,
                "relative_l2_from_previous": (
                    float(torch.linalg.vector_norm(step_delta).item()) / prev_norm
                ),
                "top1_same_as_previous": (
                    metrics["actual_top1"] == previous_top1
                ),
                "margin_over_2delta": (
                    metrics["actual_top1_margin"] / max(2.0 * delta_inf, 1e-12)
                ),
            }
        page_counts = [s.last_pages_touched for s in stats]
        total_pages = math.ceil((args.test_length - 1) / args.page_size)
        trials.append({
            "safety_factor": safety,
            "metrics": metrics,
            "refinement": refinement,
            "mean_pages_touched": sum(page_counts) / len(page_counts),
            "median_pages_touched": float(torch.tensor(page_counts).median().item()),
            "max_pages_touched": max(page_counts),
            "mean_page_fraction": (
                sum(page_counts) / len(page_counts) / total_pages
            ),
            "layers_full_history": [
                i for i, count in enumerate(page_counts)
                if count == total_pages
            ],
            "pages_by_layer": page_counts,
            "realized_profile": realized,
        })
        previous_logits = actual.clone()
        previous_top1 = metrics["actual_top1"]

    # Exact fallback trial: same cold prefix, but every layer reads all pages.
    populate_exact_prefix_banks(model, prefix_captures, args.page_size)
    total_pages = math.ceil((args.test_length - 1) / args.page_size)
    for wrapper in iter_hf_paged_attention(model):
        wrapper.decode_score_mode = "proto2"
        wrapper.decode_budget_fraction = None
        wrapper.decode_budget_pages = total_pages
        wrapper.decode_epsilon = None
    with torch.no_grad():
        full_actual = model(
            current,
            position_ids=torch.tensor([[args.test_length - 1]]),
            use_cache=False,
        ).logits[0, -1].cpu()
    full_metrics = logit_metrics(reference, full_actual)
    full_step = full_actual.float() - previous_logits.float()
    full_delta_inf = float(full_step.abs().max().item())
    full_stats = paged_hf_stats(model)
    trials.append({
        "safety_factor": "full",
        "metrics": full_metrics,
        "refinement": {
            "delta_inf_from_previous": full_delta_inf,
            "relative_l2_from_previous": (
                float(torch.linalg.vector_norm(full_step).item())
                / max(float(torch.linalg.vector_norm(previous_logits.float()).item()), 1e-12)
            ),
            "top1_same_as_previous": (
                full_metrics["actual_top1"] == previous_top1
            ),
            "margin_over_2delta": (
                full_metrics["actual_top1_margin"]
                / max(2.0 * full_delta_inf, 1e-12)
            ),
        },
        "mean_pages_touched": float(total_pages),
        "median_pages_touched": float(total_pages),
        "max_pages_touched": total_pages,
        "mean_page_fraction": 1.0,
        "layers_full_history": list(range(len(full_stats))),
        "pages_by_layer": [total_pages] * len(full_stats),
        "realized_profile": "full",
    })

    result = {
        "model": args.model,
        "workload": "old-fact-retrieval",
        "calibration_lengths": calibration_lengths,
        "test_length": args.test_length,
        "page_size": args.page_size,
        "target_layer_error": args.target_error,
        "profile": profile,
        "trials": trials,
    }
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({
        "test_length": args.test_length,
        "trials": [
            {
                "safety_factor": x["safety_factor"],
                "metrics": x["metrics"],
                "mean_pages_touched": x["mean_pages_touched"],
                "mean_page_fraction": x["mean_page_fraction"],
                "layers_full_history": x["layers_full_history"],
            }
            for x in trials
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
