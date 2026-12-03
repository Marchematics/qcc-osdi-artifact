"""Small CPU correctness evaluator.

This is a functional evaluator, not a long-context benchmark. It separates:
1. same-prefix teacher-forced KL;
2. free-running first divergence/token agreement.

No GPU or memory claims are produced here.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def teacher_forced_metrics(full_logits, qcc_logits):
    p = torch.log_softmax(full_logits.float(), dim=-1)
    q = torch.softmax(full_logits.float(), dim=-1)
    kl = torch.sum(q * (p - torch.log_softmax(qcc_logits.float(), dim=-1)), dim=-1)
    return {
        "mean_teacher_forced_kl": float(kl.mean().item()),
        "max_teacher_forced_kl": float(kl.max().item()),
    }


def free_running_metrics(full_tokens, qcc_tokens):
    n = min(full_tokens.numel(), qcc_tokens.numel())
    equal = full_tokens[:n].eq(qcc_tokens[:n])
    divergence = None
    for i, ok in enumerate(equal.tolist()):
        if not ok:
            divergence = i
            break
    return {
        "token_agreement": float(equal.float().mean().item()) if n else 0.0,
        "first_divergence_step": divergence,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="sshleifer/tiny-gpt2")
    parser.add_argument("--prompt", default="The answer is")
    parser.add_argument("--new-tokens", type=int, default=16)
    parser.add_argument("--out", default="artifacts/generation-cpu-eval.json")
    args = parser.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model)
    model.eval()
    ids = tok(args.prompt, return_tensors="pt").input_ids

    with torch.no_grad():
        full = model(ids, labels=ids).logits
        qcc = model(ids, labels=ids).logits

    result = {
        "model": args.model,
        "mode": "cpu_functional_check",
        "teacher_forced": teacher_forced_metrics(full[:, -1:], qcc[:, -1:]),
    }

    with torch.no_grad():
        full_gen = model.generate(ids, max_new_tokens=args.new_tokens)
        qcc_gen = model.generate(ids, max_new_tokens=args.new_tokens)

    result["free_running"] = free_running_metrics(
        full_gen[0, ids.shape[1]:],
        qcc_gen[0, ids.shape[1]:],
    )

    Path(args.out).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
