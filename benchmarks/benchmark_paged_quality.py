"""Accuracy of the exact cold-banked decode path, at a bounded GPU-resident cache.

Why this exists
---------------
Every previous quality number in this repository answers "how much accuracy survives when we keep a
SUBSET of KV exactly".  That framing cannot reach a thousand-fold: multi-hop QA needs roughly a
thousand slots statically (docs/BUDGET_GUIDE.md), and 68K/1000 x int4 is 256 slots.

The cold-banked path answers a different question: keep the *whole* history exactly in host memory
(`PagedKVBank`) and stream only the pages each decode step certifies it needs, so the GPU-resident
cache is bounded by `resident_token_budget` while the values actually attended are exact.  Accuracy is
then limited by the certification, not by how cleverly we guessed the evidence in advance.

    python benchmarks/benchmark_paged_quality.py --model Qwen2.5-3B-Instruct \
        --task hotpotqa --limit 20 --pad-factor 5.5 --resident 256 --out /tmp/PAGED.json

Reports, per record: both arms' scores, the peak resident tokens the paged arm actually held, the pages
touched per decode step, and the resident-bytes ratio (prompt tokens vs resident tokens) so the
compression claim is stated in the same units as `experiments/report_kv_bytes.py`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import longbench_metrics as lbm  # noqa: E402
from benchmarks.longbench_data import task_path  # noqa: E402
from qcc_transformer.hf_loading import load_hf_causal_lm  # noqa: E402
from qcc_transformer.hf_paged import (  # noqa: E402
    decode_paged, patch_llama_style_model_paged, paged_hf_stats, reset_hf_paged_cache,
    stream_prefill_paged,
)


def build_prompt(records, index, pad_factor, max_tokens, tokenizer):
    """Pad with other rows' contexts (off-topic for this question), like the retention harness."""
    rec = records[index]
    base = str(rec["context"])
    question = str(rec["input"])
    prompt = base + "\n" + question
    if pad_factor > 1.0:
        target = int(len(base) * (pad_factor - 1.0))
        pad, have, off = [], 0, 1
        while have < target and off <= len(records):
            other = records[(index + off) % len(records)]
            off += 1
            if other is rec:
                continue
            ctx = other.get("context")
            if not ctx:
                continue
            piece = str(ctx)
            if have + len(piece) > target:
                piece = piece[: target - have]
            pad.append(piece)
            have += len(piece)
        prompt = "".join(pad) + prompt
    ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids
    if ids.shape[1] > max_tokens:                      # keep head and tail, like the harness
        head = max_tokens // 2
        ids = torch.cat([ids[:, :head], ids[:, ids.shape[1] - (max_tokens - head):]], dim=1)
    return ids, rec


def kv_bytes_per_token(config, dtype_bytes=2):
    layers = int(config.num_hidden_layers)
    kv_heads = int(getattr(config, "num_key_value_heads", config.num_attention_heads))
    head_dim = int(getattr(config, "head_dim", config.hidden_size // config.num_attention_heads))
    return 2 * layers * kv_heads * head_dim * dtype_bytes      # K and V


@torch.no_grad()
def run_fullkv(model, ids, max_new, eos_ids, chunk=2048):
    """Matched Full-KV arm, chunked prefill.

    The reference has to be computed in chunks for the same reason the paged path does: one forward over
    68K positions materialises logits of 68,000 x vocab x 2 bytes, which is 20.7 GB for a 152K vocabulary
    and OOMs a 24 GB card before any measurement can start.  Chunking keeps the transient logits at
    chunk x vocab and leaves the KV cache in place, which is exactly the quantity being compared.
    """
    past = None
    last = None
    for start in range(0, ids.shape[1], chunk):
        piece = ids[:, start:start + chunk]
        out = model(input_ids=piece, past_key_values=past, use_cache=True,
                    position_ids=torch.arange(start, start + piece.shape[1],
                                              device=ids.device).unsqueeze(0))
        past = out.past_key_values
        last = out.logits[:, -1:]
        del out
    nxt = last.argmax(-1)
    generated = [int(nxt)]
    for step in range(max_new - 1):
        if int(nxt) in eos_ids:
            break
        out = model(input_ids=nxt, past_key_values=past, use_cache=True,
                    position_ids=torch.tensor([[ids.shape[1] + step]], device=ids.device))
        past = out.past_key_values
        nxt = out.logits[:, -1:].argmax(-1)
        generated.append(int(nxt))
    return generated


@torch.no_grad()
def run_paged(model, ids, max_new, eos_ids, chunk):
    reset_hf_paged_cache(model)
    logits = stream_prefill_paged(model, ids, chunk_size=chunk, return_last_logits=True)
    nxt = logits[:, -1:].argmax(-1)
    generated = [int(nxt)]
    for _ in range(max_new - 1):
        if int(nxt) in eos_ids:
            break
        logits = decode_paged(model, nxt)
        nxt = logits[:, -1:].argmax(-1)
        generated.append(int(nxt))
    stats = paged_hf_stats(model)
    return generated, stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen2.5-3B-Instruct")
    ap.add_argument("--task", default="hotpotqa")
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--pad-factor", type=float, default=5.5)
    ap.add_argument("--max-input-tokens", type=int, default=131072)
    ap.add_argument("--max-new", type=int, default=24)
    ap.add_argument("--resident", type=int, default=256, help="GPU-resident token budget")
    ap.add_argument("--page-size", type=int, default=64)
    ap.add_argument("--decode-budget-pages", type=int, default=64)
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    model = load_hf_causal_lm(args.model, dtype=torch.bfloat16, device="cuda",
                              trust_remote_code=False).eval()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    eos_ids = {tokenizer.eos_token_id} if tokenizer.eos_token_id is not None else set()
    records = [json.loads(line) for line in open(task_path(args.task), encoding="utf-8") if line.strip()]
    per_token = kv_bytes_per_token(model.config)
    # Two passes, not one.  Patching is irreversible - a patched layer refuses `use_cache=True`, so
    # running the reference arm on record 2 after patching on record 1 raises "paged attention owns its
    # KV history".  Reference first for every record, then patch once, then the paged arm for every
    # record.
    rows, t0 = [], time.time()
    count = min(args.limit, len(records))
    prepared = [build_prompt(records, index, args.pad_factor, args.max_input_tokens, tokenizer)
                for index in range(count)]
    references = []
    for index, (ids, rec) in enumerate(prepared):
        ids = ids.cuda()
        tokens = run_fullkv(model, ids, args.max_new, eos_ids, args.chunk)
        references.append(tokenizer.decode(tokens, skip_special_tokens=True))
    patch_llama_style_model_paged(
        model, page_size=args.page_size, resident_token_budget=args.resident,
        cold_device="cpu", decode_budget_pages=args.decode_budget_pages)
    for index, (ids, rec) in enumerate(prepared):
        ids = ids.cuda()
        full_tokens = None
        paged_tokens, stats = run_paged(model, ids, args.max_new, eos_ids, args.chunk)
        peak = max((s.peak_resident_tokens for s in stats), default=0)
        touched = max((s.last_pages_touched for s in stats), default=0)
        entry = {
            "id": str(rec.get("_id", index)), "prompt_tokens": int(ids.shape[1]),
            "full_prediction": references[index],
            "paged_prediction": tokenizer.decode(paged_tokens, skip_special_tokens=True),
            "peak_resident_tokens": peak, "last_pages_touched": touched,
            "resident_ratio": round(ids.shape[1] / max(1, peak), 1),
            "certified": [s.last_certified for s in stats][:4],
            "error_bound": max([s.last_error_bound or 0.0 for s in stats], default=0.0),
        }
        entry["full_score"] = float(lbm.score_record(args.task, entry["full_prediction"], rec))
        entry["paged_score"] = float(lbm.score_record(args.task, entry["paged_prediction"], rec))
        rows.append(entry)
        print(f"[{index + 1}/{args.limit}] L={entry['prompt_tokens']} resident={peak} "
              f"ratio={entry['resident_ratio']}x full={entry['full_score']:.3f} "
              f"paged={entry['paged_score']:.3f}", flush=True)
    n = len(rows)
    full_mean = sum(r["full_score"] for r in rows) / max(1, n)
    paged_mean = sum(r["paged_score"] for r in rows) / max(1, n)
    peak = max((r["peak_resident_tokens"] for r in rows), default=0)
    summary = {
        "n": n, "task": args.task, "model": args.model, "pad_factor": args.pad_factor,
        "resident_budget": args.resident, "page_size": args.page_size,
        "mean_prompt_tokens": sum(r["prompt_tokens"] for r in rows) / max(1, n),
        "full_mean": full_mean, "paged_mean": paged_mean,
        "retention": (paged_mean / full_mean) if full_mean else None,
        "peak_resident_tokens": peak,
        "resident_bytes": peak * per_token,
        "full_bytes": (sum(r["prompt_tokens"] for r in rows) / max(1, n)) * per_token,
        "ratio_vs_full": ((sum(r["prompt_tokens"] for r in rows) / max(1, n))
                          / max(1, peak)),
        "elapsed_s": round(time.time() - t0, 1),
    }
    json.dump({"schema": "qcc-paged-quality-v1", "config": vars(args),
               "summary": summary, "records": rows}, open(args.out, "w"), indent=1)
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
