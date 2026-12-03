"""Is the second-hop channel dead, and does it matter?

`chain_hops` has run at 6 in every benchmark invocation while `chain_budget_share` stayed at its library default
of 0.0, which makes first_hop_cap = lex_cap: the first hop fills the anchor budget and the chain loop's guard is
false on its first test.  retention.py's own comment calls that state "structurally dead".

This probe answers two separate questions, which is why it exists:

  1. does widening the share change what gets anchored at all?           (the mechanism is wired)
  2. does the chain ever produce an anchor the context window would not?  (the mechanism is *needed*)

The answer to the second is not automatically yes.  Each anchor already takes `lex_context_right` tokens of
context, so a hop that sits within that window is reached without any chain logic.  On a synthetic two-hop
sentence pair the anchors contain the second-hop entity in EVERY configuration including chain_hops=0 - the
chain is starved, and its absence changes nothing there.  Attributing a real task's deficit to the starvation
therefore needs an attribution run, not this reasoning.
"""
from __future__ import annotations

import argparse


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--lex-cap", type=int, default=64)
    ap.add_argument("--right", type=int, default=32)
    a = ap.parse_args()

    from transformers import AutoTokenizer
    from qcc_transformer.retention import RetentionConfig, lexical_anchors

    tok = AutoTokenizer.from_pretrained(a.model)
    doc = (
        "Thirukkalachery is a village in the town of Tharangambadi. "
        "Tharangambadi is a town in the district of Karaikal, which lies on the coast. "
        "Much unrelated filler follows here about other places and their histories. " * 4
    )
    question = "\n\nWhich district contains the town that Thirukkalachery belongs to?"
    prompt = doc + question
    ids = tok(prompt, add_special_tokens=False)["input_ids"]

    for hops, share in ((0, 0.0), (2, 0.0), (2, 0.5), (2, 1.0)):
        config = RetentionConfig(lex_cap=a.lex_cap, chain_hops=hops, chain_budget_share=share,
                                 chain_trigger="auto", observation_window=32,
                                 lex_context_right=a.right)
        hits = lexical_anchors(tok, prompt, config)
        text = tok.decode([ids[p] for p in sorted(hits) if p < len(ids)])
        print(f"hops={hops} share={share}: anchors={len(hits)} "
              f"second_hop={'Karaikal' in text} first_hop={'Tharangambadi' in text}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
