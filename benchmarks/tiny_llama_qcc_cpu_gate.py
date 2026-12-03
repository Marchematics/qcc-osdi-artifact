"""Tiny random Llama CPU QCC execution gate.

Functional verification only. Random weights are not a language benchmark.
Full and QCC use identical weights. The QCC path is evaluated after real
stream prefill followed by one single-token decode at the true absolute
position.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from qcc_transformer.hf_paged import (
    iter_hf_paged_attention,
    paged_hf_stats,
    patch_llama_style_model_paged,
    reset_hf_paged_cache,
    stream_prefill_paged,
)
from qcc_transformer.profiler_hook import attach_qcc_profiler
from qcc_transformer.runtime_profiler import QCCRuntimeProfiler


def build_model(seed=0):
    torch.manual_seed(seed)
    return LlamaForCausalLM(LlamaConfig(
        vocab_size=128, hidden_size=64, intermediate_size=128,
        num_hidden_layers=1, num_attention_heads=4,
        num_key_value_heads=2, max_position_embeddings=256,
    )).eval()


def same_state(a, b):
    sa, sb = a.state_dict(), b.state_dict()
    assert sa.keys() == sb.keys()
    for k in sa:
        assert sa[k].shape == sb[k].shape
        assert torch.equal(sa[k], sb[k])


def patch_clone(full, budget_pages):
    qcc = LlamaForCausalLM(copy.deepcopy(full.config)).eval()
    qcc.load_state_dict(full.state_dict())
    same_state(full, qcc)
    patch_llama_style_model_paged(
        qcc, page_size=16, resident_token_budget=16,
        cold_device="cpu", resident_device="cpu",
        decode_score_mode="center", decode_budget_pages=budget_pages,
    )
    assert list(iter_hf_paged_attention(qcc))
    return qcc


def decode_once(qcc, prefix, token):
    reset_hf_paged_cache(qcc)
    with torch.no_grad():
        stream_prefill_paged(qcc, prefix, chunk_size=8)
    profiler = QCCRuntimeProfiler()
    handles = attach_qcc_profiler(qcc, profiler)
    try:
        with torch.no_grad():
            out = qcc(
                token,
                position_ids=torch.tensor([[prefix.shape[1]]]),
                use_cache=False,
            ).logits[:, -1]
    finally:
        for h in handles:
            h.remove()
    stats = [s.__dict__ for s in paged_hf_stats(qcc)]
    events = [e.__dict__ for e in profiler.events]
    assert events
    assert all(e["stage"] == "decode" for e in events)
    return out, stats, events


def run(out):
    full = build_model()
    ids = torch.arange(64).reshape(1, -1) % 128
    prefix, token = ids[:, :-1], ids[:, -1:]
    assert prefix.shape[1] == 63
    with torch.no_grad():
        full_logits = full(ids, use_cache=False).logits[:, -1]
    results = {}
    for name, budget in (("lossless", 16), ("low_budget", 2)):
        qcc = patch_clone(full, budget)
        logits, stats, events = decode_once(qcc, prefix, token)
        pages = [e["selected_pages"] for e in events]
        results[name] = {
            "budget_pages": budget,
            "max_logit_abs_error": float((logits-full_logits).abs().max()),
            "stats": stats,
            "events": events,
            "selected_pages": pages,
        }
    p = Path(out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="artifacts/tiny_llama_qcc_cpu_gate.json")
    args = ap.parse_args()
    print(json.dumps(run(args.out), indent=2))
