"""Iterative compilation: compile once with the question, then again with what the first pass read.

A query-conditioned selector can only see what the query reaches.  On a two-hop question the bridge entity is
linked to the question but the second hop is linked only to the bridge, so it is invisible to a single pass -
measured: QCC keeps 84.4% of Full-KV on 2wikimqa at 704 slots while SnapKV keeps 98.4%, and neither the recency
prior nor the starved chain nor doubling the budget moves that (artifacts/G42).

Pass 2 is the structural answer: decode a short prefix from the first selection, take the entities it names that
the question does not, resolve those strings back to their occurrence positions in the prompt, and re-select with
them added to the anchor set.  No new model call is needed for the KV - the same prefilled cache is re-pruned -
so the cost is one extra prune plus a short decode.
"""
from __future__ import annotations

import argparse, json, re, sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.longbench_data import task_path                                  # noqa: E402
from qcc_transformer.hf_loading import load_hf_causal_lm                         # noqa: E402
import longbench_metrics as lbm                                                 # noqa: E402
from qcc_transformer.retention import (                                          # noqa: E402
    RetentionConfig, lexical_anchors, observation_scores, prefill_capture, prune_cache,
    select_indices,
)

ENTITY = re.compile(r"[A-Z][\w'’\-]{2,}(?:\s+[A-Z][\w'’\-]{2,})*")
# Capitalised words that start sentences, not entities.  The first version of this script treated "According" as
# a bridge entity and spent 35 anchor slots on it because the decode began "According to the passage...".
DISCOURSE = {
    "According", "The", "This", "That", "These", "Those", "There", "Their", "Then", "Than", "Thus", "Therefore",
    "However", "Based", "Also", "Both", "Each", "Every", "Some", "Many", "Most", "Such", "When", "Where", "While",
    "After", "Before", "Since", "Until", "During", "Given", "Here", "Now", "So", "As", "At", "By", "For", "From",
    "In", "It", "Its", "On", "To", "With", "Answer", "Question", "Note", "First", "Second", "Third", "Finally",
    "Yes", "No", "Not", "But", "And", "Or", "If", "Is", "Was", "Were", "A", "An",
}


def clone_cache(cache):
    from transformers import DynamicCache
    out = DynamicCache()
    for index, layer in enumerate(cache.layers):
        out.update(layer.keys.clone(), layer.values.clone(), index)
    return out


@torch.no_grad()
def greedy(model, cache, first, prompt_length, steps, eos_ids=()):
    tokens = [int(first)]
    current = first
    for step in range(steps - 1):
        out = model(input_ids=current, past_key_values=cache, use_cache=True,
                    position_ids=torch.tensor([[prompt_length + step]], device=current.device))
        cache = out.past_key_values
        current = out.logits[:, -1:].argmax(-1)
        token = int(current)
        if token in eos_ids:
            break
        tokens.append(token)
    return tokens


def entity_tokens(prompt, decoded, question, tokenizer, limit_tokens=64):
    """Positions in the prompt of entities the first pass named but the question did not."""
    question_terms = set(ENTITY.findall(question))
    counts = {}
    for name in ENTITY.findall(decoded):
        counts[name] = counts.get(name, 0) + 1
    wanted = []
    for name in counts:
        if name in question_terms or name in DISCOURSE or len(name) < 4:
            continue
        # an entity worth chasing is rare in the passage and not merely a sentence opener
        if prompt.count(name) > 8:
            continue
        if name.split()[0] in DISCOURSE:
            continue
        wanted.append(name)
    if not wanted:
        return [], []
    encoded = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    offsets = encoded["offset_mapping"]
    hits, names = [], []
    for name in dict.fromkeys(wanted):
        start = 0
        while len(hits) < limit_tokens:
            found = prompt.find(name, start)
            if found < 0:
                break
            start = found + 1
            token = next((i for i, (a, b) in enumerate(offsets) if a <= found < max(b, a + 1)), None)
            if token is not None:
                hits.append(token)
                names.append(name)
    return sorted(set(hits)), names


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--task", default="2wikimqa")
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--budget", type=int, default=448)
    ap.add_argument("--lex-cap", type=int, default=256)
    ap.add_argument("--prior-strength", type=float, default=2.0)
    ap.add_argument("--prefix-tokens", type=int, default=24)
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(a.model)
    model = load_hf_causal_lm(a.model, dtype=torch.bfloat16, device="cuda").eval()
    records = [json.loads(line) for line in open(task_path(a.task), encoding="utf-8") if line.strip()]
    records = records[: a.limit]
    config = RetentionConfig(budget=a.budget, lex_cap=a.lex_cap, lex_cap_adaptive=True,
                             prior_strength=a.prior_strength)
    eos = [tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else []
    rows = []
    for index, record in enumerate(records):
        raw = str(record.get("context", "")) + "\n" + str(record.get("input", ""))
        question = str(record.get("input", ""))
        # The harness formats with the tokenizer's own chat template; without it this script answers a prompt
        # the model was never tuned for and every score collapses to ~0.02, which would make the A/B meaningless
        # even though both arms share it.
        if tokenizer.chat_template:
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": raw}], tokenize=False, add_generation_prompt=True)
        else:
            prompt = raw
        ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False,
                        truncation=True, max_length=40960).input_ids.cuda()
        length = int(ids.shape[1])
        cache0, logits, captured = prefill_capture(model, ids, config.observation_window,
                                                   config.prefill_chunk, cache=None)
        scores = observation_scores(model, captured, cache0, length, config)
        anchors1 = lexical_anchors(tokenizer, prompt, config)
        first = logits[:, -1:].argmax(-1)

        selection1 = select_indices(scores, cache0, length, config, anchors1)
        cache1 = clone_cache(cache0)
        prune_cache(cache1, selection1)
        prefix = greedy(model, cache1, first, length, a.prefix_tokens, eos)
        # the ONE-PASS arm's full answer, from the same selection, so both arms are scored by the same metric
        cache1b = clone_cache(cache0)
        prune_cache(cache1b, selection1)
        answer1 = tokenizer.decode(greedy(model, cache1b, first, length, a.max_new, eos),
                                   skip_special_tokens=True)
        extra, names = entity_tokens(prompt, tokenizer.decode(prefix), question, tokenizer)
        anchors2 = sorted(set(anchors1) | set(extra))
        selection2 = select_indices(scores, cache0, length, config, anchors2)
        cache2 = clone_cache(cache0)
        prune_cache(cache2, selection2)
        answer = greedy(model, cache2, first, length, a.max_new, eos)

        expected = (record.get("answers") or [""])[0]
        text2 = tokenizer.decode(answer, skip_special_tokens=True)
        try:
            score1 = float(lbm.score_record(a.task, answer1, record))
            score2 = float(lbm.score_record(a.task, text2, record))
        except Exception as exc:
            if index == 0:
                print(f"[score] unavailable: {exc!r}", flush=True)
            score1 = score2 = float("nan")
        rows.append({"record": index, "prompt_tokens": length,
                     "score_one_pass": score1, "score_two_pass": score2,
                     "kept_one_pass": int(selection1[0].shape[1]),
                     "kept_two_pass": int(selection2[0].shape[1]),
                     "bridge_names": names[:8], "bridge_tokens_added": len(extra),
                     "prefix": tokenizer.decode(prefix, skip_special_tokens=True)[:80],
                     "expected": expected, "answer": text2[:160],
                     "contains_expected": expected.strip().lower() in text2.lower()})
        if index % 5 == 0:
            print(f"[{index}/{len(records)}] {rows[-1]['bridge_tokens_added']} bridge tokens "
                  f"{names[:3]} hit={rows[-1]['contains_expected']}", flush=True)
    n = len(rows)
    hit = sum(1 for r in rows if r["contains_expected"])
    scored = [r for r in rows if r["score_one_pass"] == r["score_one_pass"]]
    m1 = sum(r["score_one_pass"] for r in scored) / max(1, len(scored))
    m2 = sum(r["score_two_pass"] for r in scored) / max(1, len(scored))
    summary = {"records": n, "scored": len(scored),
               "one_pass_mean": round(m1, 4), "two_pass_mean": round(m2, 4),
               "delta": round(m2 - m1, 4),
               "records_with_bridge": sum(1 for r in rows if r["bridge_tokens_added"])}
    print(json.dumps(summary))
    json.dump({"schema": "qcc-two-pass-v1", "config": vars(a), "records": rows, "summary": summary},
              open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
