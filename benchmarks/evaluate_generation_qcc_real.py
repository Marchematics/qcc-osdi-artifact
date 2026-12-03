"""Functional Full-KV vs QCC evaluator.

The evaluator keeps prefill and decode separate. It does not treat streamed
prefill as selective compression. QCC decode is executed exactly once for each
teacher-forced measurement after a fresh reset/prefill.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from qcc_transformer.hf_paged import (
    decode_paged,
    iter_hf_paged_attention,
    paged_hf_stats,
    patch_llama_style_model_paged,
    reset_hf_paged_cache,
    stream_prefill_paged,
)
from qcc_transformer.profiler_hook import attach_qcc_profiler
from qcc_transformer.runtime_profiler import QCCRuntimeProfiler


def assert_supported(model):
    layers = getattr(getattr(model, "model", None), "layers", None)
    if layers is None:
        raise RuntimeError("MODEL_UNSUPPORTED_FOR_QCC_PATCH")
    for layer in layers:
        if not all(hasattr(layer.self_attn, x) for x in ("q_proj", "k_proj", "v_proj")):
            raise RuntimeError("MODEL_UNSUPPORTED_FOR_QCC_PATCH")


def assert_same_weights(a, b):
    sa, sb = a.state_dict(), b.state_dict()
    assert sa.keys() == sb.keys()
    for k in sa:
        assert sa[k].shape == sb[k].shape, k
        assert torch.equal(sa[k].cpu(), sb[k].cpu()), k


def kl(a, b):
    p = torch.log_softmax(a.float(), -1)
    q = torch.softmax(a.float(), -1)
    return float((q * (p - torch.log_softmax(b.float(), -1))).sum(-1).mean())


def first_divergence(a, b):
    n = min(a.numel(), b.numel())
    for i in range(n):
        if int(a[i]) != int(b[i]):
            return i
    return n if a.numel() != b.numel() else None


def run(args):
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    full = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32).eval()
    qcc = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32).eval()
    assert_same_weights(full, qcc)
    assert_supported(qcc)

    patch_llama_style_model_paged(
        qcc, page_size=16, resident_token_budget=16,
        cold_device="cpu", resident_device="cpu",
        decode_score_mode="center", decode_budget_pages=args.budget_pages,
    )
    assert list(iter_hf_paged_attention(qcc))
    assert not list(iter_hf_paged_attention(full))

    ids = tok(args.prompt, return_tensors="pt").input_ids
    if ids.shape[1] <= 32:
        raise RuntimeError("prefix too short for paging gate")
    prefix, last = ids[:, :-1], ids[:, -1:]

    reset_hf_paged_cache(qcc)
    with torch.no_grad():
        stream_prefill_paged(qcc, prefix, chunk_size=8, return_last_logits=True)
        full_next = full(ids, use_cache=False).logits[:, -1]

    profiler = QCCRuntimeProfiler()
    handles = attach_qcc_profiler(qcc, profiler)
    try:
        with torch.no_grad():
            qcc_next = decode_paged(qcc, last)[:, -1]
    finally:
        for h in handles:
            h.remove()

    result = {
        "teacher_forced_same_prefix": {"kl": kl(full_next, qcc_next)},
        "qcc_stats": [s.__dict__ for s in paged_hf_stats(qcc)],
        "trace_events": len(profiler.events),
    }
    profiler.dump(str(out.with_suffix(".trace.json")))
    out.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--prompt", default="The answer is " * 20)
    ap.add_argument("--budget-pages", type=int, default=2)
    ap.add_argument("--out", default="artifacts/qcc-real-generation.json")
    run(ap.parse_args())
