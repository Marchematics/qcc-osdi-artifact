"""Where do the retained slots actually land, on a padded prompt?

The compression ratio is prompt_tokens / kept_slots.  If a large share of the retained slots sits in the
off-topic text that the padding factor prepended, then the measured working set is inflated by the
benchmark's own construction: the model would need fewer slots on the real document, and the ratio would
be larger.  This reports the split directly - retained tokens inside the padded region against retained
tokens inside the real document - plus how much of the budget the forced channels (sinks, recent ring,
anchors) account for.
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.longbench_data import task_path                          # noqa: E402
from qcc_transformer.hf_loading import load_hf_causal_lm                  # noqa: E402
from qcc_transformer.retention import (                                   # noqa: E402
    RetentionConfig, _forced_positions, lexical_anchors, observation_scores,
    prefill_capture, select_indices,
)


def build(records, index, pad_factor, max_tokens, tok):
    """Same padding rule as benchmark_retention_longbench: other rows' contexts are prepended."""
    rec = records[index]
    base, q = str(rec["context"]), str(rec["input"])
    prompt = base + "\n" + q
    pad_chars = 0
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
        pad_text = "".join(pad)
        pad_chars = len(pad_text)
        prompt = pad_text + prompt
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids
    return ids[:, :max_tokens], len(tok(prompt[:pad_chars], add_special_tokens=False).input_ids)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen2.5-0.5B-Instruct")
    ap.add_argument("--task", default="hotpotqa")
    ap.add_argument("--records", type=int, default=4)
    ap.add_argument("--pad-factor", type=float, default=2.0)
    ap.add_argument("--max-input-tokens", type=int, default=32768)
    ap.add_argument("--budget", type=int, default=832)
    ap.add_argument("--lex-cap", type=int, default=512)   # RetentionConfig default
    ap.add_argument("--scoring", default="last", choices=("last","mean","max","vote"))
    ap.add_argument("--prior-strength", type=float, default=0.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from transformers import AutoTokenizer
    model = load_hf_causal_lm(a.model, dtype=torch.bfloat16, device="cuda").eval()
    tok = AutoTokenizer.from_pretrained(a.model)
    records = [json.loads(l) for l in open(task_path(a.task), encoding="utf-8") if l.strip()]
    cfg = RetentionConfig(budget=a.budget, lex_cap=a.lex_cap, lex_cap_adaptive=True,
                          scoring=a.scoring, prior_strength=a.prior_strength)

    rows = []
    for index in range(min(a.records, len(records))):
        ids, pad_tokens = build(records, index, a.pad_factor, a.max_input_tokens, tok)
        ids = ids.cuda()
        length = int(ids.shape[1])
        cache, _logits, captured = prefill_capture(
            model, ids, cfg.observation_window, cfg.prefill_chunk, cache=None)
        scores = observation_scores(model, captured, cache, length, cfg)
        prompt = tok.decode(ids[0].tolist(), skip_special_tokens=False)
        anchors = lexical_anchors(tok, prompt, cfg)
        indices = select_indices(scores, cache, length, cfg, anchors)
        sel = indices[0][0].tolist()
        forced = set(_forced_positions(length, cfg))
        anchor_set = set(anchors or [])
        in_pad = sum(1 for p in sel if p < pad_tokens)
        rows.append({
            "record": index, "prompt_tokens": length, "pad_tokens": pad_tokens,
            "pad_fraction_of_prompt": round(pad_tokens / max(1, length), 4),
            "kept": len(sel),
            "kept_in_pad": in_pad,
            "kept_in_pad_fraction": round(in_pad / max(1, len(sel)), 4),
            "kept_in_document": len(sel) - in_pad,
            "forced_slots": len(forced), "anchor_slots": len(anchor_set),
            # which channel is being hijacked by the off-topic text
            "anchors_in_pad": sum(1 for p in anchor_set if p < pad_tokens),
            "forced_in_pad": sum(1 for p in forced if p < pad_tokens),
            "attention_slots_in_pad": in_pad - sum(1 for p in sel if p < pad_tokens and p in anchor_set | forced),
            "ratio_vs_prompt": round(length / max(1, len(sel)), 2),
            "ratio_if_only_document": round((length - pad_tokens) / max(1, len(sel) - in_pad), 2),
        })
        print(json.dumps(rows[-1]), flush=True)
    json.dump({"schema": "qcc-slot-placement-v1", "config": vars(a), "rows": rows},
              open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
