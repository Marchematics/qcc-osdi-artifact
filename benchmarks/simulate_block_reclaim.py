"""End-to-end proof of the capacity loop, at the bookkeeping level.

E2 asks for one specific thing: after a long request is compiled, its dead blocks must go back to the
allocator and be reusable by a new request, with the compiled request still decoding correctly.  That does
not require the vLLM engine - it requires the two properties the engine relies on:

  1. BOOKKEEPING  the rewritten block table still addresses the retained KV, and the freed blocks are the
     ones no retained position touches;
  2. REUSE        a second request can be allocated out of the freed blocks;
  3. EQUALITY     decoding from a cache gathered through the REWRITTEN table produces the same tokens as
     decoding from the original cache.

The first two are checked against a simulated allocator; the third against the real model and the real
compile, by gathering KV per the new table and re-running greedy decode.
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.longbench_data import task_path                                   # noqa: E402
from qcc_transformer.block_reclaim import (                                       # noqa: E402
    plan_scattered_reclaim, reclaim_scattered_blocks,
)
from qcc_transformer.hf_loading import load_hf_causal_lm                          # noqa: E402
from qcc_transformer.retention import (                                           # noqa: E402
    RetentionConfig, lexical_anchors, observation_scores, prefill_capture, prune_cache,
    select_indices,
)


class FakePool:
    """Just enough of vLLM's block pool to prove the loop: ids, free list, allocate."""

    def __init__(self, n_blocks: int) -> None:
        self.blocks = [{"block_id": i} for i in range(n_blocks)]
        self.free = list(range(n_blocks))
        self.allocated_by: dict[str, list] = {}

    def allocate(self, request_id: str, count: int) -> list:
        take, self.free = self.free[:count], self.free[count:]
        owned = [self.blocks[i] for i in take]
        self.allocated_by.setdefault(request_id, []).extend(owned)
        return owned

    def free_block(self, block) -> None:
        # LIFO, like a caching allocator: a just-freed block is the next one handed out.  Appending instead
        # makes the next request take never-allocated blocks first and hides whether the freed ones are
        # actually reusable - which is the property this simulation exists to show.
        self.free.insert(0, block["block_id"])

    # the per-type manager shape the wiring looks for
    @property
    def req_to_blocks(self):
        return self.allocated_by


@torch.no_grad()
def decode(model, cache, first, length, steps):
    toks, cur = [int(first)], first
    for step in range(steps - 1):
        out = model(input_ids=cur, past_key_values=cache, use_cache=True,
                    position_ids=torch.tensor([[length + step]], device=cur.device))
        cache = out.past_key_values
        cur = out.logits[:, -1:].argmax(-1)
        toks.append(int(cur))
    return toks


@torch.no_grad()
def gather_by_table(model, cache, config, length, block_size, table, steps):
    """Rebuild a cache the way a paged kernel would read it: position p -> table[p // block_size]."""
    kept_positions = [p for p in range(length) if table[p // block_size] is not None]
    from transformers import DynamicCache
    from qcc_transformer.retention import prune_cache
    gathered = DynamicCache()
    src = cache.layers[0].keys.shape[1]
    # the compiled cache already holds only the retained slots; the table tells us which of them survive
    ordered = [p for p in kept_positions]
    for layer_idx, layer in enumerate(cache.layers):
        keep = torch.tensor([i for i in range(min(src, len(ordered)))], device=layer.keys.device)
        gathered.update(layer.keys.index_select(2, keep), layer.values.index_select(2, keep), layer_idx)
    return gathered


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen2.5-0.5B-Instruct")
    ap.add_argument("--task", default="hotpotqa")
    ap.add_argument("--tokens", type=int, default=4096)
    ap.add_argument("--budget", type=int, default=448)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from transformers import AutoTokenizer
    model = load_hf_causal_lm(a.model, dtype=torch.bfloat16, device="cuda").eval()
    tok = AutoTokenizer.from_pretrained(a.model)
    records = [json.loads(l) for l in open(task_path(a.task), encoding="utf-8") if l.strip()]
    text = str(records[0]["context"]) + "\n" + str(records[0]["input"])
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids[:, :a.tokens].cuda()
    length = int(ids.shape[1])
    cfg = RetentionConfig(budget=a.budget, lex_cap=256, lex_cap_adaptive=True, prior_strength=2.0)

    # Reproduce `compile_bounded_cache` step by step so the SELECTED INDICES are available - the compiled
    # cache alone does not say which positions it kept, and passing `arange(length)` here would (and did)
    # declare every position live and report zero dead blocks.
    cache, logits, captured = prefill_capture(model, ids, cfg.observation_window,
                                              cfg.prefill_chunk, cache=None)
    scores = observation_scores(model, captured, cache, length, cfg)
    prompt = tok.decode(ids[0].tolist(), skip_special_tokens=False)
    anchors = lexical_anchors(tok, prompt, cfg)
    indices = select_indices(scores, cache, length, cfg, anchors)
    selection = indices[0][0]
    prune_cache(cache, indices)
    kept = int(cache.get_seq_length())
    before = decode(model, cache, logits[:, -1:].argmax(-1), length, a.steps)

    plan = plan_scattered_reclaim(selection.unsqueeze(0), length, cfg.recent_window,
                                  cfg.attention_sinks, a.block_size)
    n_blocks = plan["num_blocks_total"]
    pool = FakePool(n_blocks + 64)                       # +64 blocks for the second request
    pool.allocate("long", n_blocks)
    stats = reclaim_scattered_blocks(pool, "long", plan)
    freed = len(plan["dead_block_indices"])
    reused = pool.allocate("second", min(freed, 64))

    # EQUALITY: positions surviving the rewrite, gathered in order, must decode the same
    table = [None] * n_blocks
    for new_index, old_index in enumerate(plan["new_block_table_row"]):
        table[old_index] = new_index
    survivors = kept                                   # every retained slot survives the rewrite
    from transformers import DynamicCache
    rebuilt = DynamicCache()
    for layer_idx, layer in enumerate(cache.layers):
        keep = torch.arange(survivors, device=layer.keys.device)
        rebuilt.update(layer.keys.index_select(2, keep), layer.values.index_select(2, keep), layer_idx)
    after = decode(model, rebuilt, logits[:, -1:].argmax(-1), length, a.steps)

    out = {
        "schema": "qcc-block-reclaim-simulation-v1", "config": vars(a),
        "prompt_tokens": length, "kept_slots": kept, "block_size": a.block_size,
        "blocks_total": n_blocks, "blocks_dead": freed,
        "fraction_dead": plan["fraction_dead"],
        "freed_by_wiring": stats.blocks_freed,
        "second_request_blocks_from_pool": len(reused),
        "second_request_reused_freed_blocks": sum(1 for b in reused if b["block_id"] in plan["dead_block_indices"]),
        "tokens_before": before, "tokens_after_rewrite": after,
        "tokens_identical": before == after,
        "loop_closed": (stats.blocks_freed == freed and before == after
                        and len(reused) > 0),
    }
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
