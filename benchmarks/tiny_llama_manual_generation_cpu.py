"""Tiny random Llama manual generation pilot.

Functional runtime validation only. It is not a language-quality benchmark.
The full path uses native incremental past_key_values. The QCC path uses its
paged history. Generated tokens are fed back independently.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from benchmarks.tiny_llama_qcc_cpu_gate import build_model, patch_clone
from qcc_transformer.hf_paged import (
    decode_paged,
    iter_hf_paged_attention,
    paged_hf_stats,
    reset_hf_paged_cache,
    stream_prefill_paged,
)


def kl_step(full_logits, qcc_logits):
    p = torch.log_softmax(full_logits.float(), -1)
    q = torch.softmax(full_logits.float(), -1)
    return float((q * (p - torch.log_softmax(qcc_logits.float(), -1))).sum(-1).item())


def next_full(model, token, position, past=None):
    with torch.no_grad():
        out = model(
            token,
            position_ids=torch.tensor([[position]]),
            past_key_values=past,
            use_cache=True,
        )
    return out.logits[:, -1], out.past_key_values


def next_qcc(model, token, position):
    lengths = {s.logical_tokens for s in paged_hf_stats(model)}
    if lengths != {position}:
        raise ValueError("decode position must match the paged history")
    with torch.no_grad():
        return decode_paged(model, token)[:, -1]


def qcc_prefill(model, prompt):
    reset_hf_paged_cache(model)
    with torch.no_grad():
        return stream_prefill_paged(
            model, prompt, chunk_size=8, return_last_logits=True
        )[:, -1]


def teacher_forced_stream(full, qcc, reference_tokens):
    """Compare the same reference continuation without feeding QCC outputs."""
    if reference_tokens.ndim != 2 or reference_tokens.shape[1] < 3:
        raise ValueError("reference_tokens needs a prefix and a held-out token")
    prefix = reference_tokens[:, :-1]
    with torch.no_grad():
        full_logits = full(prefix, use_cache=False).logits[:, -1]
    # Both distributions predict the same held-out token from the same prefix.
    qcc_prefill(qcc, prefix[:, :-1])
    qcc_logits = next_qcc(qcc, prefix[:, -1:], prefix.shape[1] - 1)
    return {"kl": kl_step(full_logits, qcc_logits)}


def run_trial(model, prompt, steps, qcc):
    if steps < 0:
        raise ValueError("steps must be non-negative")
    if qcc:
        logits = qcc_prefill(model, prompt)
        past = None
    else:
        past = None
        with torch.no_grad():
            pre = model(
                prompt,
                position_ids=torch.arange(prompt.shape[1]).reshape(1, -1),
                use_cache=True,
            )
        past = pre.past_key_values
        logits = pre.logits[:, -1]

    history = prompt.clone()
    generated = []
    t0 = time.perf_counter()

    for step in range(steps):
        nxt = torch.argmax(logits, dim=-1, keepdim=True)
        generated.append(int(nxt.item()))
        history = torch.cat([history, nxt], dim=1)
        if step + 1 < steps:
            position = history.shape[1] - 1
            if qcc:
                logits = next_qcc(model, nxt, position)
            else:
                logits, past = next_full(model, nxt, position, past)

    return {
        "tokens": generated,
        "elapsed_seconds": time.perf_counter() - t0,
        "steps": steps,
        "final_length": int(history.shape[1]),
        "stats": [s.__dict__ for s in paged_hf_stats(model)] if qcc else [],
    }


def run(out, steps=8):
    full = build_model()
    qcc = patch_clone(full, 2)
    assert list(iter_hf_paged_attention(qcc))
    assert not list(iter_hf_paged_attention(full))

    prompt = torch.arange(64).reshape(1, -1) % 128
    reference = torch.cat([prompt, torch.arange(8).reshape(1, -1) % 128], dim=1)

    result = {
        "mode": "tiny_random_functional_only",
        "quality_claim": False,
        "prompt_tokens": int(prompt.shape[1]),
        "generation_tokens": steps,
        "teacher_forced": teacher_forced_stream(full, qcc, reference),
        "full": run_trial(full, prompt, steps, False),
        "qcc": run_trial(qcc, prompt, steps, True),
        "gpu_memory": None,
        "hbm": None,
        "pcie": None,
        "transfer_ms": None,
    }
    p = Path(out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="artifacts/tiny_manual_generation_cpu.json")
    ap.add_argument("--steps", type=int, default=8)
    args = ap.parse_args()
    print(json.dumps(run(args.out, args.steps), indent=2))
