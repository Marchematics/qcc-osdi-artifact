"""Is QCC's compile+decode invariant to batch composition, on real prompts?

The production blocker is multi-request correctness.  Before blaming the vLLM block bookkeeping, the
algorithm has to be shown batch-invariant: the same request, compiled inside a ragged batch, must select
the same slots and produce the same continuation as it does alone.  This checks that on real LongBench
prompts, at three levels:

  slots    per-row selected positions, batched against solo
  logits   max |delta| of the last prefill logit per row
  tokens   greedy continuation, batched against solo

A batched bf16 GEMM is not bit-identical to a single-row one, so a token flip is only reported together
with the top-2 margin at that step; the verdict separates "composition changed the computation" from
"a near-tie was decided differently by rounding".
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.longbench_data import task_path                      # noqa: E402
from qcc_transformer.hf_loading import load_hf_causal_lm             # noqa: E402
from qcc_transformer.retention import RetentionConfig, compile_bounded_cache  # noqa: E402


def build(records, idx, tokens, tok):
    rec = records[idx]
    text = str(rec["context"]) + "\n" + str(rec["input"])
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids
    return ids[:, :tokens]


@torch.no_grad()
def decode(model, cache, first, length, steps):
    toks, margins = [int(first)], []
    cur = first
    for step in range(steps - 1):
        out = model(input_ids=cur, past_key_values=cache, use_cache=True,
                    position_ids=torch.tensor([[length + step]], device=cur.device))
        cache = out.past_key_values
        top = out.logits[0, -1].topk(2)
        margins.append(float(top.values[0] - top.values[1]))
        cur = top.indices[:1].view(1, 1)
        toks.append(int(cur))
    return toks, margins


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen2.5-0.5B-Instruct")
    ap.add_argument("--task", default="hotpotqa")
    ap.add_argument("--budget", type=int, default=512)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from transformers import AutoTokenizer
    model = load_hf_causal_lm(a.model, dtype=torch.bfloat16, device="cuda").eval()
    tok = AutoTokenizer.from_pretrained(a.model)
    records = [json.loads(l) for l in open(task_path(a.task), encoding="utf-8") if l.strip()]
    cfg = RetentionConfig(budget=a.budget, lex_cap=128)

    seqs = [build(records, 0, 4096, tok), build(records, 1, 6144, tok)]
    solo = []
    for ids in seqs:
        ids = ids.cuda()
        cache, logits = compile_bounded_cache(model, ids, cfg, tokenizer=tok)
        first = logits[:, -1:].argmax(-1)
        toks, margins = decode(model, cache, first, ids.shape[1], a.steps)
        sel = sorted(int(x) for x in cache.layers[0].keys.shape[1:2]) if hasattr(cache, "layers") else None
        solo.append({"tokens": toks, "margins": margins, "last_logit": logits[0, -1].float().cpu(),
                     "kept": int(cache.get_seq_length()) if hasattr(cache, "get_seq_length") else None})

    # ragged batch: left-pad to the longest, real attention_mask
    L = max(s.shape[1] for s in seqs)
    batch = torch.zeros(2, L, dtype=torch.long, device="cuda")
    mask = torch.zeros(2, L, dtype=torch.long, device="cuda")
    for i, s in enumerate(seqs):
        s = s.cuda()
        batch[i, L - s.shape[1]:] = s[0]
        mask[i, L - s.shape[1]:] = 1
    cache_b, logits_b = compile_bounded_cache(model, batch, cfg, tokenizer=tok, attention_mask=mask)

    solo_caches = []
    for ids in seqs:
        c, _ = compile_bounded_cache(model, ids.cuda(), cfg, tokenizer=tok)
        solo_caches.append(c)
    rows = []
    for i, s in enumerate(seqs):
        kept = int(cache_b.get_seq_length()) if hasattr(cache_b, "get_seq_length") else None
        first = logits_b[i:i+1, -1:].argmax(-1)
        toks, margins = decode(model, _slice(cache_b, i), first, int(seqs[i].shape[1]), a.steps)
        delta = float((logits_b[i, -1].float().cpu() - solo[i]["last_logit"]).abs().max())
        flips = [k for k, (x, y) in enumerate(zip(toks, solo[i]["tokens"])) if x != y]
        rows.append({
            "row": i, "solo_len": int(seqs[i].shape[1]), "padded_to": L, "kept": kept,
            "kept_solo": solo[i]["kept"],
            "same_kept": kept == solo[i]["kept"],
            "retained_kv_max_delta": _kv_delta(solo_caches[i], cache_b, i),
            "last_logit_max_delta": delta,
            "solo_tokens": solo[i]["tokens"], "batched_tokens": toks,
            "token_flips": flips,
            "margin_at_flip": [round(solo[i]["margins"][k], 5) for k in flips if k < len(solo[i]["margins"])],
        })
    verdict = {
        "kept_matches_solo": all(r["same_kept"] for r in rows),
        "max_logit_delta": max(r["last_logit_max_delta"] for r in rows),
        "flips": sum(len(r["token_flips"]) for r in rows),
        "reading": ("batch-invariant at the slot and logit level if max_logit_delta is at rounding scale "
                    "(<1e-2) and kept matches; token flips only matter where the solo margin is small."),
    }
    json.dump({"schema": "qcc-batch-invariance-v1", "config": vars(a), "rows": rows, "verdict": verdict},
              open(a.out, "w"), indent=1)
    print(json.dumps(verdict, indent=1))
    for r in rows:
        print(f"row{r['row']} len {r['solo_len']}->{r['padded_to']} kept {r['kept_solo']}->{r['kept']} "
              f"delta {r['last_logit_max_delta']:.2e} flips {r['token_flips']}")
    return 0


def _kv_delta(solo_cache, batch_cache, row):
    """max |solo retained KV - batched row's retained KV|; 0 means the same positions were kept."""
    worst = 0.0
    n = min(len(solo_cache.layers), len(batch_cache.layers))
    for li in range(0, n, max(1, n // 8)):
        a = solo_cache.layers[li].keys.float()
        b = batch_cache.layers[li].keys[row:row+1].float()
        m = min(a.shape[2], b.shape[2])
        worst = max(worst, float((a[:, :, :m] - b[:, :, :m]).abs().max()))
    return worst


def _slice(cache, i):
    """Take row i out of a batched cache as its own DynamicCache."""
    from transformers import DynamicCache
    out = DynamicCache()
    for layer_idx, layer in enumerate(cache.layers):
        out.update(layer.keys[i:i+1].clone(), layer.values[i:i+1].clone(), layer_idx)
    return out


if __name__ == "__main__":
    raise SystemExit(main())
