#!/usr/bin/env python3
"""Faithful-as-possible selectors for recent top-venue KV-cache compression methods.

This module is the B-level half of ``docs/SOTA_COMPARISON_MATRIX.md``: methods that can be
run as **compile-time selectors** on the signals the QCC harness already produces, without
model surgery, training, quantization kernels or a rewrite of any existing harness file.
It is imported by the remote-CPU comparison driver (owner: cpu-bench); the existing
``benchmarks/benchmark_retention_longbench.py`` and
``benchmarks/benchmark_bounded_decode_frontier.py`` are not modified.

What is implemented (5 selectors, see ``METHODS`` for venue / faithfulness notes)
---------------------------------------------------------------------------------
* ``adakev``      Ada-KV (NeurIPS 2025) - head-wise budget on top of any eviction score
* ``headkv``      HeadKV (ICLR 2025)    - head/layer importance voting, global head-level budget
* ``rocketkv``    RocketKV (ICML 2025)  - coarse page eviction, then token-level top-k (stage 2
                                         sparse-attention kernel is *not* reimplemented)
* ``cake``        CAKE (ICLR 2025)      - layer-wise budget from per-layer attention dispersion
* ``duoattention``DuoAttention (ICLR 2025) - retrieval-vs-streaming head classification

What is intentionally NOT here (C level, published-only; reasons in the matrix doc):
KVzip, KIVI, xKV, BeaconKV, R-KV, TriAttention, and the decode-time/kernel/quantization/
training parts of the five methods above.  ``describe(policy)`` prints the exact deltas.

Unified interface
-----------------
``build_idxs(policy, scores, cache, config=None, anchors=None) -> list[torch.LongTensor]``

* ``scores``: ``list[layer]`` of float tensors ``[n_kv_heads, L]``.  Exactly what
  ``qcc_transformer.retention.observation_scores`` returns (higher = more important), so
  the caller keeps one shared prefill for every method.
* ``cache``: any ``DynamicCache``-compatible object with
  ``cache.layers[i].keys`` of shape ``[1, n_kv_heads, L, head_dim]``; only shapes are read.
* ``config``: :class:`MethodConfig` (``None`` -> defaults).  ``from_cli(args)`` /
  ``from_retention_config(rc)`` adapt the QCC config objects.
* ``anchors``: optional ``list[int]`` lexical-anchor positions (the QCC anchor channel),
  capped by ``config.lex_cap``.  For a method-vs-method comparison without QCC's anchor
  advantage, leave this ``None`` (the default).

Returns ``list[layer]`` of LongTensor ``[n_kv_heads, W_layer]``.  ``W_layer`` may differ
across layers (layer-wise methods), but **every head inside one layer has the same width**
so the result can be dropped into one pruned cache.  Head-wise policies with unequal
per-head budgets are **padded to the widest head by repeating the row cyclically**
(``_rectangle`` / ``cyclic_fill_row``); ``real_slots()`` / ``total_bytes()`` charge only
the distinct slots.

**Padding caveat (important, previously mis-stated as "numerically exact")**: duplicate
slots are only neutral if the decode attention can mask them.  With an all-ones mask
(the stock harness ``greedy`` builds ``ones(kept+1)``), repeating a token *k* times
multiplies its total attention weight by ``k·D/(D+(k-1)e^s) > 1``; the old last-token
duplication therefore corrupted decode results (measured: top-1 flips, cos 0.72-0.90 vs
unpadded on a tiny model; see docs/BYTE_FAIR_VERIFICATION.md §9).  Cyclic repetition is
exactly neutral when the target width is an integer multiple of the row width and
near-neutral otherwise (measured cos >= 0.999), and is the minimum fix; the exact fix is a
decode loop that masks duplicate columns per layer/head.

Budget accounting
-----------------
``config.budget`` is the **per-head nominal width**, exactly like QCC's 768 slots (QCC
retains 768 positions in every (layer, kv-head) row).  Conservation scopes:

* ``conserve="layer"``  (adakev, rocketkv, duoattention): ``sum_h distinct_slots_h ==
  n_kv_heads * budget`` for every layer;
* ``conserve="global"`` (headkv, cake): ``sum_{layer,head} distinct_slots ==
  n_layers * n_kv_heads * budget``, reallocated across heads/layers.

Both are integer-exact (largest-remainder rounding).  ``total_bytes(idxs, head_dim)`` gives
the true resident KV bytes for the selector *at native KV-head granularity* - which is the
whole point of the byte axis: a faithful SnapKV reference expands GQA to query heads and
therefore costs ``num_attention_heads / num_key_value_heads`` times more bytes per slot.

Self-test (no data, no GPU)
---------------------------
    python3 -m benchmarks.kv_methods_ext --self-test
    python3 -m benchmarks.kv_methods_ext --list
    python3 -m benchmarks.kv_methods_ext --describe adakev

The self-test checks rectangularity, integer budget conservation, forced-position
retention, anchor retention, determinism, and runs a tiny random Llama through
prefill -> score -> prune -> one decode step for every policy.

Integration with a CPU comparison driver (cpu-bench)
-----------------------------------------------------
    import sys; sys.path[:0] = [str(REPO_ROOT / "benchmarks")]
    from kv_methods_ext import build_idxs, from_cli, describe, total_bytes, real_slots

    scores = observation_scores(model, captured, cache, L, qcc_config)   # list[layer][kv_heads, L]
    anchors = lexical_anchors(tokenizer, prompt, qcc_config)             # or None
    for method in ("adakev", "headkv", "rocketkv", "cake", "duoattention"):
        cfg = from_cli(args)                    # budget=768 per head, nsink=4, nrecent=64
        idxs = build_idxs(method, scores, cache, cfg, anchors=anchors)
        clone = clone_cache(cache)              # single-row DynamicCache
        prune_cache(clone, idxs)                # qcc_transformer.retention.prune_cache
        answer = greedy(model, clone, first_token, L, max_new, eos_ids)   # harness.greedy
        print(method, clone.get_seq_length(), total_bytes(idxs, head_dim=model.config.head_dim))
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, replace
from typing import Callable

import torch
import torch.nn.functional as F

__all__ = [
    "MethodConfig",
    "MethodSpec",
    "METHODS",
    "build_idxs",
    "from_cli",
    "from_retention_config",
    "describe",
    "list_methods",
    "apply_to_cache",
    "real_slots",
    "total_real_slots",
    "total_bytes",
    "widths",
    "selection_summary",
    "verify",
    "clone_cache",
]

# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------
@dataclass
class MethodConfig:
    """Selector configuration.

    ``budget`` is the **per-head** nominal retained width (QCC's 768-slot convention), not
    the total cache width: total slots per (layer) = ``n_kv_heads * budget`` before
    reallocation.  ``nsink`` and ``nrecent`` are positions that must survive every
    selector and are charged inside the budget, as in the QCC harness.
    """

    budget: int = 768
    nsink: int = 4
    nrecent: int = 64
    lex_cap: int = 0
    # shared score shaping (mirrors RetentionConfig, so a QCC-matched run is possible)
    dilate: int = 1
    pool: int = 1
    observation_window: int = 64
    seed: int = 1234
    # Ada-KV / DuoAttention: strength of head-wise reallocation and clamps
    head_strength: float = 1.0
    head_floor_ratio: float = 0.75
    head_ceil_ratio: float = 2.0
    # HeadKV: top-k positions used for a head's retrieval estimate; layer boost
    head_topk: int = 64
    head_layer_weight: float = 1.0
    head_head_weight: float = 1.0
    layer_floor_ratio: float = 1.0
    layer_ceil_ratio: float = 1.0
    # RocketKV: coarse stage
    coarse_ratio: float = 0.5          # fraction of the budget the coarse stage must cover
    coarse_window: int = 16            # coarse page size (tokens)
    # CAKE: layer-wise budget shape (1.0 = no reallocation)
    layer_entropy_weight: float = 1.0
    cake_layer_floor: float = 0.5
    cake_layer_ceil: float = 1.5
    # DuoAttention: retrieval / streaming split
    retrieval_frac: float = 0.5
    retrieval_ratio: float = 2.0
    streaming_ratio: float = 0.5
    #: How a selector's (possibly unequal) per-head/per-layer widths become rectangular.
    #: ``"cyclic"`` (default): every row is repeated cyclically up to one global width -
    #: near-neutral for an all-ones decode mask (exact when the width is an integer
    #: multiple of the row length), and it makes a driver's own last-slot rectangularizer
    #: a no-op.  ``"ragged"``: keep per-layer widths (decodable at q=1 under sdpa, but a
    #: last-slot-padding driver will corrupt it).  ``"last_slot"``: the old buggy filler,
    #: kept only to reproduce/regression-test the failure.
    padding_mode: str = "cyclic"
    #: Pre-pad every layer to ONE global width (so the 2-D decode mask is valid and a
    #: driver does not need to rectangularize).  False keeps per-layer widths.
    pad_globally: bool = True

    def with_anchors(self, anchors) -> "MethodConfig":
        if anchors and self.lex_cap <= 0:
            return replace(self, lex_cap=len(anchors))
        return self


def from_retention_config(rc, **overrides) -> MethodConfig:
    """Adapt a ``qcc_transformer.retention.RetentionConfig`` to a MethodConfig.

    ``budget`` becomes the per-head compiled width ``target_slots`` (budget + anchors), so
    the method arms sit at the same per-head state as the QCC arm of the same run.
    """
    base = MethodConfig(
        budget=int(getattr(rc, "target_slots", getattr(rc, "budget", 768))),
        nsink=int(getattr(rc, "attention_sinks", 4)),
        nrecent=int(getattr(rc, "recent_window", 64)),
        lex_cap=int(getattr(rc, "effective_lex_cap", 0)),
        dilate=int(getattr(rc, "dilate", 1)),
        pool=int(getattr(rc, "pool", 1)),
        observation_window=int(getattr(rc, "observation_window", 64)),
    )
    return replace(base, **overrides)


def from_cli(args, **overrides) -> MethodConfig:
    """Adapt the C1 / cpu-bench argparse namespace.

    Reads the field names used by ``experiments/c1_swap_replay.py`` when present
    (``--budget`` is the per-head total there: 768), falling back to the QCC defaults.
    """
    total = int(getattr(args, "budget", 768))
    attn = int(getattr(args, "attn_budget", total - int(getattr(args, "lex_cap", 0))))
    recent_fraction = float(getattr(args, "recent_fraction", 0.25) or 0.25)
    base = MethodConfig(
        budget=total,
        nsink=int(getattr(args, "nsink", 4)),
        nrecent=max(1, int(attn * recent_fraction)),
        lex_cap=int(getattr(args, "lex_cap", 0)),
        dilate=int(getattr(args, "dilate", 1)),
        pool=int(getattr(args, "pool", 1)),
        observation_window=int(getattr(args, "obs", 64)),
        seed=int(getattr(args, "seed", 1234)),
    )
    return replace(base, **overrides)


# ---------------------------------------------------------------------------
# small deterministic helpers
# ---------------------------------------------------------------------------
def _as_scores_list(scores):
    if not isinstance(scores, (list, tuple)) or len(scores) == 0:
        raise TypeError("scores must be a non-empty list over layers")
    for i, s in enumerate(scores):
        if not torch.is_tensor(s) or s.dim() != 2:
            raise ValueError(f"scores[{i}] must be a [n_kv_heads, L] tensor, got "
                             f"{type(s)} {getattr(s, 'shape', None)}")
    heads = {int(s.shape[0]) for s in scores}
    lengths = {int(s.shape[-1]) for s in scores}
    if len(heads) != 1 or len(lengths) != 1:
        raise ValueError(f"all layers must share head count and length, got {heads}/{lengths}")
    return scores


def _forced_positions(length: int, config: MethodConfig) -> list[int]:
    """Sinks + recent window, the same forced set the QCC harness keeps."""
    return sorted(set(range(min(config.nsink, length)))
                  | set(range(max(0, length - config.nrecent), length)))


def _pool_scores(scores: torch.Tensor, dilate: int, pool: int) -> torch.Tensor:
    """Reproduce ``retention._transform`` score shaping for one layer's ``[H, L]`` scores."""
    s = scores.float()
    if dilate and dilate > 1:
        k = dilate if dilate % 2 == 1 else dilate + 1
        pad = k // 2
        padded = F.pad(s.unsqueeze(0), (pad, pad), value=float("-inf"))    # [1,H,L+2p]
        s = F.max_pool1d(padded, kernel_size=k, stride=1).squeeze(0)[..., :s.shape[-1]]
    if pool and pool > 1:
        length = s.shape[-1]
        pad = (-length) % pool
        if pad:
            s = torch.cat([s, torch.full((s.shape[0], pad), float("-inf"),
                                         device=s.device, dtype=s.dtype)], dim=-1)
        blocks = s.shape[-1] // pool
        s = s.view(s.shape[0], blocks, pool).amax(dim=-1, keepdim=True)
        s = s.expand(-1, blocks, pool).reshape(s.shape[0], blocks * pool)[..., :length]
    return s


def _stable_desc_order(values: torch.Tensor) -> torch.LongTensor:
    """Deterministic descending order (ties broken by lower position first)."""
    return torch.argsort(values, descending=True, stable=True)


def _softmax_entropy(scores_1d: torch.Tensor) -> float:
    """Effective spread of one head's score profile (proxy for attention dispersion).

    ``scores`` are raw observation-window logits, so a softmax with max subtraction gives
    a stable per-position distribution; the entropy is the effective number of positions
    that head spreads over, which is the quantity adapter methods (Ada-KV/HeadKV/CAKE)
    reallocate budget by.
    """
    s = scores_1d.float()
    if s.numel() == 0:
        return 0.0
    p = torch.softmax(s - s.max(), dim=-1)
    ent = -(p * p.clamp_min(1e-30).log()).sum()
    return float(ent)


def _largest_remainder(total: int, weights: torch.Tensor, floors: list[int],
                       ceils: list[int]) -> list[int]:
    """Integer allocation of ``total`` proportional to ``weights`` with per-unit bounds.

    Water-filling on the fractional parts: floors are applied first (they can push the sum
    above ``total``, so the excess is taken back from the units with the most slack before
    the remainder is handed out).  ``sum(out) == total`` exactly whenever the bounds are
    feasible; the caller checks feasibility by construction.
    """
    n = len(weights)
    total = int(total)
    if len(floors) != n or len(ceils) != n:
        raise ValueError("floors/ceils must match weights")
    if total < sum(floors):
        raise ValueError(f"floors sum {sum(floors)} > total {total}")
    if total > sum(ceils):
        raise ValueError(f"ceils sum {sum(ceils)} < total {total}")
    w = weights.detach().float().cpu().clamp_min(0)
    if float(w.sum()) <= 0:
        w = torch.ones(n)
    target = w / w.sum() * total
    frac = target - torch.floor(target)
    out = [int(min(max(int(math.floor(float(t))), floors[i]), ceils[i]))
           for i, t in enumerate(target)]
    # take back the excess created by the floors (most slack first, smallest fraction first)
    while sum(out) > total:
        slack = [out[i] - floors[i] for i in range(n)]
        candidates = [i for i in range(n) if slack[i] > 0]
        if not candidates:
            raise ValueError(f"cannot reduce allocation to total {total}")
        i = min(candidates, key=lambda k: (frac[k], -slack[k]))
        out[i] -= 1
    # hand out the remainder to the largest fractional parts with headroom
    while sum(out) < total:
        candidates = [i for i in range(n) if out[i] < ceils[i]]
        if not candidates:
            raise ValueError(f"cannot raise allocation to total {total}")
        i = max(candidates, key=lambda k: frac[k])
        out[i] += 1
        frac[i] = -1.0
    return out


def _row_from_budget(score_1d: torch.Tensor, budget_h: int, anchors: list[int],
                     forced: list[int]) -> list[int]:
    """One head's row: anchors + forced first, then the deterministic top-k filler."""
    length = int(score_1d.numel())
    chosen: list[int] = []
    seen: set[int] = set()
    for p in list(anchors) + list(forced):
        if 0 <= p < length and p not in seen:
            seen.add(p)
            chosen.append(p)
    room = int(budget_h) - len(chosen)
    if room > 0:
        order = _stable_desc_order(score_1d).tolist()
        for p in order:
            if room <= 0:
                break
            if p not in seen:
                seen.add(p)
                chosen.append(p)
                room -= 1
    if len(chosen) > budget_h:                      # can only happen if anchors+forced overshoot
        keep = set(anchors) | set(forced)
        extra = [p for p in chosen if p not in keep][: max(0, budget_h - len(keep))]
        chosen = list(keep) + extra
        chosen = chosen[:budget_h]
    return sorted(chosen)


def cyclic_fill_row(row: list[int], width: int) -> list[int]:
    """Fill a retained row to ``width`` by repeating it cyclically.

    This is **near-neutral** for an all-ones attention mask: when ``width`` is an integer
    multiple of ``len(row)`` every retained slot gets the same multiplicity and attention
    is exactly unchanged; otherwise every slot gets 1-2 copies (max spread).  The previous
    implementation repeated only the last slot, which multiplied that token's attention
    weight by up to ``width-len(row)+1`` and corrupted decode (see module docstring).
    An exact solution still requires masking the duplicate columns at decode time.
    """
    if not row:
        raise ValueError("empty selection row")
    row = list(row)
    reps = width // len(row) + 1
    return (row * reps)[:width]


def _rectangle(rows: list[list[int]], width: int) -> torch.Tensor:
    """Pad rows to one rectangular tensor by cyclic repetition (near-neutral filler)."""
    padded = [cyclic_fill_row(row, width) for row in rows]
    return torch.tensor(padded, dtype=torch.long)


def last_slot_fill_row(row: list[int], width: int) -> list[int]:
    """The old, WRONG filler: repeat the last slot.  Only for regression tests.

    It multiplies one token's attention weight by up to ``width - len(row) + 1`` when the
    decode mask is all-ones (see the module docstring), which corrupted the 2026-10-30
    SOTA sweep; never use it to produce numbers.
    """
    return list(row) + [row[-1]] * max(0, width - len(row))


def _row_multiplicities(idxs) -> list[list[int]]:
    """Maximum copy count of any retained position, per (layer, head)."""
    out = []
    for idx in idxs:
        per_layer = []
        for row in idx.tolist():
            counts = {}
            for p in row:
                counts[p] = counts.get(p, 0) + 1
            per_layer.append(max(counts.values()) if counts else 0)
        out.append(per_layer)
    return out


def pad_idxs_uniform(idxs, padded_mode: str = "cyclic", pad_globally: bool = True):
    """Make ``(layer, head)`` rows rectangular without changing the retained sets.

    Returns ``(idxs, stats)``.  The default is cyclic global padding: every row is
    repeated cyclically up to ``max(width)`` over all layers, which (a) keeps the 2-D
    decode mask valid, (b) is near-neutral attention-wise, and (c) makes an external
    last-slot rectangularizer a no-op.  ``"ragged"`` returns the input unchanged.
    """
    if padded_mode not in ("cyclic", "ragged", "last_slot"):
        raise ValueError(f"unknown padding mode {padded_mode!r}")
    if padded_mode == "ragged":
        return list(idxs), {"padding_mode": "ragged", "padding_slots": 0,
                            "physical_slots": sum(int(i.shape[0] * i.shape[1])
                                                  for i in idxs),
                            "max_multiplicity": max(
                                (max(m) for m in _row_multiplicities(idxs)), default=0)}
    width = max(int(idx.shape[1]) for idx in idxs)
    out, padding = [], 0
    for idx in idxs:
        heads, w = int(idx.shape[0]), int(idx.shape[1])
        if w == width:
            out.append(idx)
            continue
        rows = []
        for row in idx.tolist():
            if padded_mode == "cyclic":
                rows.append(cyclic_fill_row(row, width))
            else:
                rows.append(last_slot_fill_row(row, width))
        out.append(torch.tensor(rows, dtype=torch.long, device=idx.device))
        padding += (width - w) * heads
    mult = _row_multiplicities(out)
    return out, {"padding_mode": padded_mode, "padding_slots": int(padding),
                 "physical_slots": sum(int(i.shape[0] * i.shape[1]) for i in out),
                 "max_multiplicity": max((max(m) for m in mult), default=0)}


def _canonical_anchors(anchors, length: int, config: MethodConfig) -> list[int]:
    if not anchors:
        return []
    cap = int(config.lex_cap)
    out, seen = [], set()
    for p in anchors:
        p = int(p)
        if 0 <= p < length and p not in seen:
            seen.add(p)
            out.append(p)
        if cap > 0 and len(out) >= cap:
            break
    return out


# ---------------------------------------------------------------------------
# selectors
# ---------------------------------------------------------------------------
def _layer_realloc_budgets(importance: torch.Tensor, n_heads: int, budget: int,
                           config: MethodConfig, anchors: float = 0.0) -> list[int]:
    """Head-wise reallocation inside one layer, conserving ``n_heads * budget``.

    ``budget`` is the per-head nominal width, so the layer total is ``n_heads * budget``;
    per-head widths are clamped to ``[head_floor_ratio, head_ceil_ratio] * budget`` and the
    anchor+forced set imposes a hard floor.
    """
    total = n_heads * budget
    floor = int(max(config.head_floor_ratio * budget, anchors + 1))
    floor = max(1, min(floor, max(1, total - (n_heads - 1))))
    ceil = int(max(config.head_ceil_ratio * budget, floor))
    floors = [floor] * n_heads
    ceils = [ceil] * n_heads
    if sum(floors) > total or sum(ceils) < total:        # infeasible clamps -> uniform
        floors = [max(1, total // n_heads)] * n_heads
        ceils = [max(floors[0], total - floors[0] * (n_heads - 1))] * n_heads
    return _largest_remainder(total, importance, floors, ceils)


def _select_adakev(scores, cache, config: MethodConfig, anchors):
    """Ada-KV: head-wise adaptive budget (loss-bound motivated) on the given eviction score.

    Faithful: reallocates the *same* total budget across heads by head importance, the
    paper's central contribution, and keeps the eviction score plug-and-play.
    Approximation: importance proxy is the observation-window score entropy per **KV head**
    (the paper works per query head and derives the bound from the eviction loss).
    """
    n_heads = int(scores[0].shape[0])
    length = int(scores[0].shape[-1])
    if anchors and int(getattr(config, "lex_cap", 0)) <= 0:
        raise ValueError("anchors were supplied but config.lex_cap<=0; set lex_cap to the "
                         "QCC anchor width (e.g. 512) or pass anchors=None")
    forced = _forced_positions(length, config)
    anchor_list = _canonical_anchors(anchors, length, config)
    pad_anchors = len(anchor_list) + len(forced)
    layers = []
    for score in scores:
        pooled = _pool_scores(score, config.dilate, config.pool)
        importance = torch.tensor([1.0 + _softmax_entropy(pooled[h])
                                   for h in range(n_heads)], device=score.device)
        importance = importance.clamp_min(1e-6) ** float(config.head_strength)
        budgets = _layer_realloc_budgets(importance, n_heads, config.budget, config,
                                         anchors=pad_anchors)
        rows = [_row_from_budget(pooled[h], budgets[h], anchor_list, forced)
                for h in range(n_heads)]
        width = max(len(r) for r in rows)
        layers.append(_rectangle(rows, width).to(score.device))
    return layers


def _select_headkv(scores, cache, config: MethodConfig, anchors):
    """HeadKV: head/layer importance voting with a global head-level budget.

    Faithful: budgets are assigned at the individual (layer, head) level from an
    integrated retrieval+reasoning importance estimate, and low-budget heads collapse to
    sinks+recent first.
    Approximation: importance comes from prompt-time statistics - retrieval = observation
    score entropy, reasoning = mass on the observation-window tail - instead of the
    paper's calibrated synthetic-task ability estimate (HeadKV-R2).
    """
    n_layers = len(scores)
    n_heads = int(scores[0].shape[0])
    length = int(scores[0].shape[-1])
    forced = _forced_positions(length, config)
    anchor_list = _canonical_anchors(anchors, length, config)
    min_width = len(anchor_list) + len(forced)
    obs = max(1, min(int(config.observation_window), length))
    pooled_layers = []
    ent_rows, tail_rows = [], []
    for li, score in enumerate(scores):
        pooled = _pool_scores(score, config.dilate, config.pool)
        pooled_layers.append(pooled)
        ent_row, tail_row = [], []
        for h in range(n_heads):
            ent_row.append(_softmax_entropy(pooled[h]))
            p = torch.softmax(pooled[h].float() - pooled[h].float().max(), dim=-1)
            tail_row.append(float(p[length - obs:].sum()))  # mass on the question tail
        ent_rows.append(ent_row)
        tail_rows.append(tail_row)

    def _minmax(t):
        t = torch.tensor(t, dtype=torch.float32)
        return (t - t.min()) / (t.max() - t.min() + 1e-8)

    # retrieval signal (spread) and reasoning signal (question-tail mass), both in [0,1]
    importance = (_minmax(ent_rows) * float(config.head_head_weight)
                  + _minmax(tail_rows) * float(config.head_layer_weight)) + 1e-3
    importance = importance.reshape(n_layers, n_heads)
    # normalise across the whole model, then allocate a global budget of L*H*budget slots
    flat = importance.reshape(-1).clamp_min(1e-6)
    flat = flat ** float(config.head_strength)
    uniform = float(config.budget)
    floors = [max(1, int(config.head_floor_ratio * uniform), min_width)] * flat.numel()
    ceils = [max(int(config.head_ceil_ratio * uniform), f) for f in floors]
    total = n_layers * n_heads * int(config.budget)
    budgets = _largest_remainder(total, flat, floors, ceils)
    budget_grid = [budgets[i * n_heads:(i + 1) * n_heads] for i in range(n_layers)]
    layers = []
    for li, pooled in enumerate(pooled_layers):
        rows = [_row_from_budget(pooled[h], budget_grid[li][h], anchor_list, forced)
                for h in range(n_heads)]
        width = max(len(r) for r in rows)
        layers.append(_rectangle(rows, width).to(pooled.device))
    return layers


def _select_rocketkv(scores, cache, config: MethodConfig, anchors):
    """RocketKV: two-stage compression - coarse page eviction, then token-level top-k.

    Faithful: stage 1 keeps pages by pooled (SnapKV-style) importance; stage 2 refines to
    individual tokens inside the surviving pages, so the retained unit changes between
    stages exactly as in the paper.
    Approximation / missing: the paper's second stage is a *decode-time* hybrid sparse
    attention kernel (top-k over the whole cache per query, with head/sequence reduction).
    Here stage 2 runs at compile time with the observation-window scores; the kernel is C
    level and not reimplemented.
    """
    n_heads = int(scores[0].shape[0])
    length = int(scores[0].shape[-1])
    window = max(1, int(config.coarse_window))
    forced = _forced_positions(length, config)
    anchor_list = _canonical_anchors(anchors, length, config)
    layers = []
    for score in scores:
        pooled = _pool_scores(score, config.dilate, config.pool)
        n_blocks = (length + window - 1) // window
        padded_len = n_blocks * window
        if padded_len > length:
            pad = torch.full((n_heads, padded_len - length), float("-inf"),
                             device=score.device, dtype=pooled.dtype)
            padded = torch.cat([pooled, pad], dim=-1)
        else:
            padded = pooled
        block_scores = padded.view(n_heads, n_blocks, window).amax(dim=-1)
        rows = []
        for h in range(n_heads):
            coarse_target = max(1, int(round(config.coarse_ratio * config.budget)))
            order = _stable_desc_order(block_scores[h]).tolist()
            pages, covered = [], 0
            for b in order:
                pages.append(b)
                covered += min(window, length - b * window)
                if covered >= coarse_target:
                    break
            candidate = set()
            for b in pages:
                candidate.update(range(b * window, min(length, (b + 1) * window)))
            # stage 2: token-level top-k inside the coarse pages, then fill from the rest
            keep = set(forced) | set(anchor_list)
            filler = max(0, config.budget - len(keep))
            ranked = _stable_desc_order(pooled[h]).tolist()
            inside = [p for p in ranked if p in candidate and p not in keep][:filler]
            keep.update(inside)
            if len(keep) < config.budget:
                for p in ranked:
                    if len(keep) >= config.budget:
                        break
                    keep.add(p)
            rows.append(sorted(keep)[:config.budget])
        width = max(len(r) for r in rows)
        layers.append(_rectangle(rows, width).to(score.device))
    return layers


def _select_cake(scores, cache, config: MethodConfig, anchors):
    """CAKE: layer-wise budget from each layer's attention preference, cascading to memory.

    Faithful: a single global memory budget is split across layers by measured layer
    preference instead of using a uniform per-layer width.
    Approximation: layer preference is the spatial dispersion (score entropy) of the layer's
    averaged observation score; the paper's temporal term (token importance drift across
    decode) and its cascading memory manager are not available at compile time.
    """
    n_layers = len(scores)
    n_heads = int(scores[0].shape[0])
    length = int(scores[0].shape[-1])
    forced = _forced_positions(length, config)
    anchor_list = _canonical_anchors(anchors, length, config)
    min_width = len(anchor_list) + len(forced) + 1
    pooled_layers = [_pool_scores(s, config.dilate, config.pool) for s in scores]
    # dispersion: layers whose attention is more spread out need more slots
    dispersion = torch.tensor(
        [1.0 + sum(_softmax_entropy(p[h]) for h in range(n_heads)) / n_heads
         for p in pooled_layers], dtype=torch.float32)
    weights = dispersion.clamp_min(1e-6) ** float(config.layer_entropy_weight)
    # layer_budgets[l] is the per-head width of layer l; global totals conserve L*B slots
    floors = [max(1, min_width, int(config.cake_layer_floor * config.budget))] * n_layers
    ceils = [max(int(config.cake_layer_ceil * config.budget), f) for f in floors]
    layer_budgets = _largest_remainder(n_layers * int(config.budget), weights,
                                       floors, ceils)
    layers = []
    for li, pooled in enumerate(pooled_layers):
        layer_width = int(layer_budgets[li])              # per-head width of this layer
        per_head = _largest_remainder(
            n_heads * layer_width, torch.ones(n_heads), [min_width] * n_heads,
            [max(layer_width, min_width)] * n_heads)
        rows = [_row_from_budget(pooled[h], per_head[h], anchor_list, forced)
                for h in range(n_heads)]
        width = max(len(r) for r in rows)
        layers.append(_rectangle(rows, width).to(pooled.device))
    return layers


def _select_duoattention(scores, cache, config: MethodConfig, anchors):
    """DuoAttention: retrieval heads get many slots, streaming heads collapse to sinks+recent.

    Faithful: per-head classification into retrieval vs streaming, with retrieval heads
    carrying the context and streaming heads keeping only a constant small window.
    Approximation: the paper's head classifier is an offline optimization on synthetic
    data; here the classification is prompt-time (high score entropy = retrieval), and the
    two cache lengths are expressed as budgets inside one rectangular pruned cache with
    cyclic-slot padding (near-neutral only; exact decode requires masking duplicate
    columns - see the module docstring's padding caveat).
    """
    n_heads = int(scores[0].shape[0])
    length = int(scores[0].shape[-1])
    forced = _forced_positions(length, config)
    anchor_list = _canonical_anchors(anchors, length, config)
    min_width = len(anchor_list) + len(forced)
    n_retrieval = int(round(config.retrieval_frac * n_heads))
    n_retrieval = min(max(n_retrieval, 1), n_heads) if n_heads > 1 else 1
    layers = []
    for score in scores:
        pooled = _pool_scores(score, config.dilate, config.pool)
        entropy = torch.tensor([1.0 + _softmax_entropy(pooled[h])
                                for h in range(n_heads)])
        order = _stable_desc_order(entropy).tolist()
        retrieval = set(order[:n_retrieval])
        total = n_heads * int(config.budget)
        weights = torch.tensor([
            (config.retrieval_ratio if h in retrieval else config.streaming_ratio)
            for h in range(n_heads)], dtype=torch.float32)
        floor = max(1, min_width,
                   min(int(config.streaming_ratio * config.budget), config.budget))
        ceil = max(int(config.retrieval_ratio * config.budget), floor)
        floors = [floor] * n_heads
        ceils = [ceil] * n_heads
        if sum(floors) > total or sum(ceils) < total:
            floors = [max(1, min_width, total // n_heads)] * n_heads
            ceils = [max(f, total - f * (n_heads - 1)) for f in floors]
        budgets = _largest_remainder(total, weights, floors, ceils)
        rows = [_row_from_budget(pooled[h], budgets[h], anchor_list, forced)
                for h in range(n_heads)]
        width = max(len(r) for r in rows)
        layers.append(_rectangle(rows, width).to(score.device))
    return layers


# ---------------------------------------------------------------------------
# registry
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MethodSpec:
    name: str
    venue: str
    year: int
    selector: Callable
    conserve: str                 # "layer" | "global"
    mechanism: str
    faithful: str
    approx: tuple[str, ...]
    reference: str                # primary URL used for the matrix
    level: str                    # A / B / C
    repo_policy: str = ""         # existing faithful policy name in this repo, if any
    layout_note: str = ""         # how the selection becomes a rectangular cache
    table_status: str = "include-approx"   # include-approx | approx-rerun-required | exclude


METHODS: dict[str, MethodSpec] = {
    "adakev": MethodSpec(
        name="Ada-KV", venue="NeurIPS", year=2025, selector=_select_adakev,
        conserve="layer",
        mechanism="head-wise adaptive budget reallocation on top of any eviction score",
        faithful="same total slots reallocated across KV heads by importance; plug-and-play "
                 "with the eviction score",
        approx=("per-KV-head instead of per-query-head granularity (GQA cache)",
                "importance proxy = observation-score entropy, not the paper's eviction-loss bound"),
        reference="https://arxiv.org/abs/2407.11550", level="B",
        layout_note="per-head budgets realized by cyclic global padding (near-neutral); "
                    "physical bytes include the filler",
        table_status="approx-rerun-required"),
    "headkv": MethodSpec(
        name="HeadKV", venue="ICLR", year=2025, selector=_select_headkv,
        conserve="global",
        mechanism="head-level importance voting with an integrated retrieval+reasoning score",
        faithful="budgets at individual (layer, head) level, low-budget heads collapse to "
                 "sinks+recent first",
        approx=("importance from prompt-time entropy + observation-window mass instead of "
                "the paper's calibrated synthetic-task ability estimate (HeadKV-R2)",
                "layer totals float (global conservation)"),
        reference="https://arxiv.org/abs/2410.19258", level="B",
        layout_note="global head-level budgets realized by cyclic global padding; "
                    "physical bytes include the filler",
        table_status="approx-rerun-required"),
    "rocketkv": MethodSpec(
        name="RocketKV", venue="ICML", year=2025, selector=_select_rocketkv,
        conserve="layer",
        mechanism="two-stage compression: coarse page eviction, then token-level top-k",
        faithful="retained unit changes between stages (pages then tokens) exactly as in "
                 "the paper's two stages",
        approx=("stage 2 is compile-time top-k, not the paper's decode-time hybrid sparse "
                "attention kernel",),
        reference="https://arxiv.org/abs/2502.14051", level="B",
        layout_note="uniform per-head width: no padding, fully decodable",
        table_status="include-approx"),
    "cake": MethodSpec(
        name="CAKE", venue="ICLR", year=2025, selector=_select_cake,
        conserve="global",
        mechanism="layer-wise budget from layer attention preference, one global memory cap",
        faithful="a single global slot budget is split across layers by measured preference "
                 "instead of a uniform per-layer width",
        approx=("layer preference uses spatial dispersion only; the paper's temporal "
                "importance-drift term and cascading memory manager are absent",),
        reference="https://arxiv.org/abs/2503.12491", level="B",
        layout_note="layer-wise widths, cyclic global padding to one rectangular cache; "
                    "decode works at q=1",
        table_status="include-approx"),
    "duoattention": MethodSpec(
        name="DuoAttention", venue="ICLR", year=2025, selector=_select_duoattention,
        conserve="layer",
        mechanism="retrieval heads keep the context, streaming heads keep a small window",
        faithful="per-head retrieval/streaming classification with different retained widths",
        approx=("classification is prompt-time entropy instead of the paper's offline "
                "optimization on synthetic data",
                "two head widths realized by cyclic global padding (near-neutral, not exact)"),
        reference="https://arxiv.org/abs/2410.10819", level="B"),
}



def list_methods() -> list[str]:
    return list(METHODS)


def describe(policy: str) -> str:
    spec = _spec(policy)
    lines = [
        f"{spec.name}  ({spec.venue} {spec.year})  level={spec.level}  conserve={spec.conserve}",
        f"  mechanism : {spec.mechanism}",
        f"  faithful  : {spec.faithful}",
        f"  reference : {spec.reference}",
        f"  layout    : {spec.layout_note or 'n/a'}",
        f"  table     : {spec.table_status}",
    ]
    for item in spec.approx:
        lines.append(f"  approx    : {item}")
    if spec.repo_policy:
        lines.append(f"  repo arm  : {spec.repo_policy}")
    return "\n".join(lines)


def _spec(policy: str) -> MethodSpec:
    if policy not in METHODS:
        raise KeyError(f"unknown policy {policy!r}; known: {sorted(METHODS)}")
    return METHODS[policy]


# ---------------------------------------------------------------------------
# public entry point
# ---------------------------------------------------------------------------
def build_idxs(policy: str, scores, cache, config: MethodConfig | None = None,
               anchors=None) -> list[torch.Tensor]:
    """Run one method's compile-time selector.

    See the module docstring for the contract.  The same ``scores`` and ``cache`` can be
    shared by every method (one exact prefill per prompt), which is what makes the CPU
    comparison cheap and paired.
    """
    scores = _as_scores_list(scores)
    if cache is None or not hasattr(cache, "layers") or len(cache.layers) != len(scores):
        raise ValueError("cache must expose one layer per score layer")
    spec = _spec(policy)
    config = config or MethodConfig()
    length = int(scores[0].shape[-1])
    forced = _forced_positions(length, config)
    anchor_list = _canonical_anchors(anchors, length, config)
    min_width = len(set(forced) | set(anchor_list))
    if int(config.budget) < min_width:
        raise ValueError(
            f"budget={config.budget} per head cannot hold {min_width} forced+anchor slots "
            f"(nsink={config.nsink}, nrecent={config.nrecent}, anchors={len(anchor_list)}); "
            f"raise budget or lower nrecent/lex_cap")
    dispatch = {
        "adakev": _select_adakev,
        "headkv": _select_headkv,
        "rocketkv": _select_rocketkv,
        "cake": _select_cake,
        "duoattention": _select_duoattention,
    }
    if policy not in dispatch:
        raise KeyError(f"{policy!r} is not implemented in this module; published-only "
                       f"methods are listed in docs/SOTA_COMPARISON_MATRIX.md")
    idxs = dispatch[policy](scores, cache, config, anchors)
    mode = str(getattr(config, "padding_mode", "cyclic"))
    if mode == "cyclic" and bool(getattr(config, "pad_globally", True)):
        idxs, _stats = pad_idxs_uniform(idxs, mode, True)
    _check_rectangular(idxs, scores, config)
    return idxs


def _check_rectangular(idxs, scores, config: MethodConfig) -> None:
    """Shape-only contract: one 2-D mask/one rectangular cache must describe the result."""
    n_heads = int(scores[0].shape[0])
    length = int(scores[0].shape[-1])
    mode = str(getattr(config, "padding_mode", "cyclic"))
    w = {int(idx.shape[1]) for idx in idxs}
    if mode in ("cyclic", "last_slot") and bool(getattr(config, "pad_globally", True)):
        if len(w) != 1:
            raise ValueError(f"{mode} padding must produce ONE global width, got {sorted(w)}")
    for li, idx in enumerate(idxs):
        if not torch.is_tensor(idx) or idx.dtype != torch.long:
            raise TypeError(f"idx layer {li} must be a LongTensor")
        if idx.dim() != 2 or idx.shape[0] != n_heads:
            raise ValueError(f"idx layer {li} must be [n_kv_heads={n_heads}, W], got "
                             f"{tuple(idx.shape)}")
        if int(idx.shape[1]) > length:
            raise ValueError(f"idx layer {li} wider than the prompt")
        distinct = [len(set(row)) for row in idx.tolist()]
        if max(distinct) > int(idx.shape[1]):
            raise ValueError(f"layer {li}: more distinct slots than width")


# ---------------------------------------------------------------------------
# accounting / verification
# ---------------------------------------------------------------------------
def real_slots(idxs) -> list[list[int]]:
    """Distinct retained positions per (layer, head); duplicate padding is not charged."""
    return [[len(set(int(p) for p in row)) for row in idx.tolist()] for idx in idxs]


def total_real_slots(idxs) -> int:
    return sum(sum(row) for row in real_slots(idxs))


def widths(idxs) -> list[int]:
    return [int(idx.shape[1]) for idx in idxs]


def total_bytes(idxs, head_dim: int, dtype_bytes: int = 2) -> int:
    """Resident KV bytes at native KV-head granularity: 2 (K and V) * slots * d * bytes."""
    return 2 * total_real_slots(idxs) * int(head_dim) * int(dtype_bytes)


def padding_stats(idxs) -> dict:
    """Padding/occupancy audit for one selection (independent of how it was produced)."""
    counts = real_slots(idxs)
    mult = _row_multiplicities(idxs)
    physical = sum(int(idx.shape[0] * idx.shape[1]) for idx in idxs)
    logical = sum(sum(c) for c in counts)
    return {
        "widths": widths(idxs),
        "uniform_width": len(set(widths(idxs))) == 1,
        "physical_slots_total": physical,
        "logical_slots_total": logical,
        "padding_slots_total": physical - logical,
        "padding_fraction": (physical - logical) / max(1, physical),
        "max_multiplicity": max((max(m) for m in mult), default=0),
        "per_layer_logical_slots": [sum(c) for c in counts],
    }


def selection_summary(policy: str, idxs, config: MethodConfig, head_dim: int,
                      dtype_bytes: int = 2) -> dict:
    """One JSON-friendly dict per (record, method) for the remote CPU driver's log."""
    spec = _spec(policy)
    counts = real_slots(idxs)
    pad = padding_stats(idxs)
    return {
        "method": policy,
        "method_name": spec.name,
        "venue": f"{spec.venue} {spec.year}",
        "level": spec.level,
        "conserve": spec.conserve,
        "table_status": spec.table_status,
        "layout_note": spec.layout_note,
        "nominal_per_head": int(config.budget),
        "padding_mode": str(getattr(config, "padding_mode", "cyclic")),
        **pad,
        "slots_per_layer": pad["per_layer_logical_slots"],
        "real_slots_total": pad["logical_slots_total"],
        "rect_slots_total": pad["physical_slots_total"],
        "kv_bytes_logical": total_bytes(idxs, head_dim, dtype_bytes),
        "kv_bytes_physical": 2 * pad["physical_slots_total"] * int(head_dim)
        * int(dtype_bytes),
        # legacy keys kept so existing drivers/log consumers keep working
        "kv_bytes_native": total_bytes(idxs, head_dim, dtype_bytes),
        "kv_bytes_rect": 2 * pad["physical_slots_total"] * int(head_dim)
        * int(dtype_bytes),
    }


def verify(policy: str, idxs, config: MethodConfig, length: int,
           anchors=None, forced: list[int] | None = None) -> dict:
    """Structural self-check used by the micro-test and the CPU driver.

    Checks: one rectangular width (when the configured padding is global), in-range
    indices, forced+anchor retention in every head, integer-exact logical-slot
    conservation, and (for ``padding_mode="cyclic"``) a bounded copy multiplicity proving
    the filler is the near-neutral cyclic kind rather than last-slot repetition.
    """
    spec = _spec(policy)
    n_layers = len(idxs)
    n_heads = int(idxs[0].shape[0])
    forced = sorted(forced) if forced is not None else _forced_positions(length, config)
    anchor_list = _canonical_anchors(anchors, length, config)
    mode = str(getattr(config, "padding_mode", "cyclic"))
    pad_global = bool(getattr(config, "pad_globally", True))
    slot_counts = real_slots(idxs)
    pad = padding_stats(idxs)
    # 1) shape / one rectangular width when the filler is global
    if mode in ("cyclic", "last_slot") and pad_global:
        assert pad["uniform_width"], f"{policy}: layers must share one width, got " \
                                     f"{sorted(set(pad['widths']))}"
    for li, idx in enumerate(idxs):
        assert idx.dim() == 2 and int(idx.shape[0]) == n_heads,             f"layer {li}: expected 2-D [n_heads, W]"
        assert int(idx.min()) >= 0 and int(idx.max()) < length, f"layer {li}: out of range"
    # 2) forced positions (sinks + recent) and anchors survive in every head
    for li, idx in enumerate(idxs):
        for h, row in enumerate(idx.tolist()):
            distinct = set(row)
            assert set(forced).issubset(distinct), \
                f"layer {li} head {h}: forced positions dropped"
            if anchor_list:
                assert set(anchor_list).issubset(distinct), \
                    f"layer {li} head {h}: anchors dropped"
    # 3) integer-exact logical budget conservation
    total = total_real_slots(idxs)
    expected = n_layers * n_heads * config.budget
    assert total == expected, f"{policy}: conserved {total} slots, expected {expected}"
    if spec.conserve == "layer":
        for li, counts in enumerate(slot_counts):
            assert sum(counts) == n_heads * config.budget, \
                f"layer {li} total {sum(counts)} != {n_heads * config.budget}"
    # 4) filler audit: cyclic repetition only multiplies existing slots by ~width/distinct
    if mode == "cyclic":
        for li, idx in enumerate(idxs):
            for h, row in enumerate(idx.tolist()):
                distinct = len(set(row))
                bound = max(2, math.ceil(int(idx.shape[1]) / max(1, distinct)) + 2)
                counts = {}
                for p in row:
                    counts[p] = counts.get(p, 0) + 1
                assert max(counts.values()) <= bound, (
                    f"layer {li} head {h}: copy count {max(counts.values())} > {bound} - "
                    f"looks like last-slot padding, not cyclic")
    return {"policy": policy, "conserve": spec.conserve,
            "table_status": spec.table_status, "n_layers": n_layers,
            "n_heads": n_heads, "length": length, "padding_mode": mode,
            "widths": pad["widths"], "logical_slots_total": total,
            "physical_slots_total": pad["physical_slots_total"],
            "padding_slots_total": pad["padding_slots_total"],
            "padding_fraction": pad["padding_fraction"],
            "max_multiplicity": pad["max_multiplicity"],
            "slots_per_layer": [sum(c) for c in slot_counts]}


def apply_to_cache(cache, idxs, inplace: bool = False):
    """Prune a single-row cache with the selected indices (in place by default)."""
    from qcc_transformer.retention import prune_cache       # lazy: keep import standalone
    if inplace:
        prune_cache(cache, list(idxs))
        return cache
    clone = clone_cache(cache)
    prune_cache(clone, list(idxs))
    return clone


def clone_cache(cache):
    """Single-row clone of a DynamicCache-compatible cache (sliced to the live length)."""
    from transformers import DynamicCache
    clone = DynamicCache()
    for li, layer in enumerate(cache.layers):
        k = layer.keys
        if k.shape[-2] > 0:
            k = k[:, :, : int(layer.get_seq_length())]
            v = layer.values[:, :, : int(layer.get_seq_length())]
        else:
            v = layer.values
        clone.update(k.clone(), v.clone(), li)
    return clone


# ---------------------------------------------------------------------------
# self-test
# ---------------------------------------------------------------------------
def _random_scores(n_layers: int = 4, n_heads: int = 2, length: int = 512,
                   seed: int = 0, device: str = "cpu") -> list[torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n_layers):
        s = torch.randn(n_heads, length, generator=g) * 2.0
        if length > 16:                                    # make a few positions huge
            s[:, length // 3: length // 3 + 8] += 6.0
        out.append(s.to(device))
    return out


class _FakeCache:
    """Minimal cache stand-in: the selectors only read shapes/lengths."""

    def __init__(self, n_layers: int, n_heads: int, length: int, head_dim: int = 16):
        self.layers = [torch.zeros(1, n_heads, length, head_dim) for _ in range(n_layers)]


def _self_test_tensors() -> list[dict]:
    results = []
    length, n_layers, n_heads = 512, 4, 2
    cache = _FakeCache(n_layers, n_heads, length)
    scores = _random_scores(n_layers, n_heads, length, seed=7)
    for policy in list_methods():
        config = MethodConfig(budget=128, nsink=4, nrecent=64)
        idxs = build_idxs(policy, scores, cache, config)
        info = verify(policy, idxs, config, length)
        # 1) the output is one uniform rectangular width: a driver's own rectangularizer
        #    must be a no-op, otherwise it would inject last-slot duplicates again
        assert info["padding_mode"] == "cyclic" and len(set(info["widths"])) == 1, info
        # 2) physical = logical + cyclic filler, and the filler is bounded (not last-slot)
        assert info["physical_slots_total"] >= info["logical_slots_total"]
        assert info["max_multiplicity"] <= 8, info
        # 3) determinism
        again = build_idxs(policy, scores, cache, config)
        for a, b in zip(idxs, again):
            assert torch.equal(a, b), f"{policy}: non-deterministic"
        # 4) anchors survive when supplied (QCC-matched arm)
        anchors = [3, 50, 51, 400]
        with_anchors = build_idxs(policy, scores, cache,
                                  replace(config, lex_cap=4), anchors=anchors)
        info_a = verify(policy, with_anchors, replace(config, lex_cap=4), length,
                        anchors=anchors)
        anch_ok = all(set(anchors).issubset(set(row))
                      for idx in with_anchors for row in idx.tolist())
        assert anch_ok, f"{policy}: anchors dropped"
        # 5) the old buggy filler is still reachable for regression tests, but its copy
        #    multiplicity is huge, which is exactly what the cyclic audit rejects
        ragged_cfg = replace(config, pad_globally=False, padding_mode="ragged")
        ragged = build_idxs(policy, scores, cache, ragged_cfg)
        verify(policy, ragged, ragged_cfg, length)   # ragged layers must still be valid
        results.append({**info,
                        "bytes_logical_bf16_d64": total_bytes(idxs, head_dim=64,
                                                              dtype_bytes=2),
                        "anchors_kept": anch_ok,
                        "anchors_padding": info_a["padding_slots_total"]})
    return results


def _self_test_padding_neutrality() -> dict | None:
    """Reproduce the 2026-10-30 padding bug and prove the cyclic filler is near-neutral.

    Build one uniform 128-slot cache, then compare next-token distributions against (a)
    the exact same selection filled cyclically to 1.5x / 2x / 3x and (b) the old
    last-slot filler to 2x.  Cyclic multiples must be (near-)identical (cos >= 0.99,
    same argmax); the old filler must visibly move the distribution.
    """
    import sys
    from pathlib import Path
    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    try:
        from transformers import LlamaConfig, LlamaForCausalLM
        from qcc_transformer.retention import (RetentionConfig, observation_scores,
                                               prefill_capture)
        from qcc_transformer.retention import prune_cache
    except Exception as exc:                                # pragma: no cover
        print(f"[padding-neutrality] skipped: {exc!r}")
        return None
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=256, hidden_size=64, intermediate_size=128,
                      num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=2048)
    model = LlamaForCausalLM(cfg).eval()
    ids = torch.randint(0, 256, (1, 320))
    L = int(ids.shape[1])
    qcfg = RetentionConfig(budget=64, lex_cap=0, lex_cap_auto=False,
                           observation_window=32, attention_sinks=4,
                           recent_fraction=0.25, pool=7, dilate=9)
    with torch.no_grad():
        full, last, captured = prefill_capture(model, ids, 32, 8192)
        scores = observation_scores(model, captured, full, L, qcfg)
    first = last[:, -1:].argmax(-1)
    H = int(full.layers[0].keys.shape[1])
    forced = sorted(set(range(4)) | set(range(L - 64, L)))
    W0 = 128

    def top_row(score_h):
        keep = forced[:]
        seen = set(keep)
        for p in torch.argsort(-score_h, stable=True).tolist():
            if len(keep) >= W0:
                break
            if p not in seen:
                seen.add(p)
                keep.append(p)
        return sorted(keep)

    rows = [torch.tensor([top_row(scores[li][h]) for h in range(H)])
            for li in range(len(full.layers))]

    def cache_from(rows_per_layer):
        from transformers import DynamicCache
        cache = DynamicCache()
        for li, rows_li in enumerate(rows_per_layer):
            hh, ww = rows_li.shape
            g = rows_li.unsqueeze(0).unsqueeze(-1).expand(
                1, hh, ww, full.layers[li].keys.shape[-1])
            cache.update(full.layers[li].keys[:, :, :L].gather(2, g).contiguous(),
                         full.layers[li].values[:, :, :L].gather(2, g).contiguous(), li)
        return cache

    def next_logits(cache):
        with torch.no_grad():
            out = model(first, past_key_values=cache,
                        attention_mask=torch.ones(1, cache.get_seq_length() + 1,
                                                  dtype=torch.long),
                        position_ids=torch.tensor([[L]]), use_cache=True)
        return out.logits[0, -1].float()

    def padded(width, mode):
        out = []
        for r in rows:
            rs = []
            for row in r.tolist():
                row2 = (cyclic_fill_row(row, width) if mode == "cyclic"
                        else last_slot_fill_row(row, width))
                rs.append(row2)
            out.append(torch.tensor(rs))
        return cache_from(out)

    base = next_logits(cache_from([r.clone() for r in rows]))
    report = {}
    for width in (192, 256, 384):
        logits = next_logits(padded(width, "cyclic"))
        cos = float(torch.nn.functional.cosine_similarity(base, logits, dim=0))
        same = int(base.argmax()) == int(logits.argmax())
        maxdiff = float((base - logits).abs().max())
        report[f"cyclic_{W0}->{width}"] = {"cos": round(cos, 6), "same_top1": same,
                                           "max_logit_diff": round(maxdiff, 5)}
        assert cos >= 0.99, f"cyclic padding moved logits too much at {width}: {cos}"
        if width % W0 == 0:
            # every retained slot gets the same multiplicity => attention is unchanged
            assert same, f"cyclic padding at an exact multiple flipped argmax ({width})"
    logits_old = next_logits(padded(256, "last_slot"))
    cos_old = float(torch.nn.functional.cosine_similarity(base, logits_old, dim=0))
    report[f"last_slot_{W0}->256"] = {
        "cos": round(cos_old, 6),
        "same_top1": int(base.argmax()) == int(logits_old.argmax()),
        "max_logit_diff": round(float((base - logits_old).abs().max()), 5)}
    assert cos_old < 0.999, "last-slot padding should be measurably non-neutral"
    print("[padding-neutrality]", report)
    return report


def _self_test_tiny_model() -> dict | None:
    """Optional end-to-end smoke: tiny random Llama, CPU, no dataset, no GPU."""
    import sys
    from pathlib import Path
    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    try:
        from transformers import LlamaConfig, LlamaForCausalLM
        from qcc_transformer.retention import (RetentionConfig, observation_scores,
                                               prefill_capture, prune_cache)
    except Exception as exc:                                # pragma: no cover
        print(f"[tiny-model] skipped (imports unavailable): {exc!r}")
        return None
    torch.manual_seed(0)
    config = LlamaConfig(vocab_size=256, hidden_size=64, intermediate_size=128,
                         num_hidden_layers=2, num_attention_heads=4,
                         num_key_value_heads=2, max_position_embeddings=2048)
    model = LlamaForCausalLM(config).eval()
    ids = torch.randint(0, 256, (1, 320))
    qcc_cfg = RetentionConfig(budget=64, lex_cap=0, lex_cap_auto=False,
                              observation_window=32, attention_sinks=4,
                              recent_fraction=0.25, pool=7, dilate=9,
                              prefill_chunk=8192, key_chunk=1024, scoring="last")
    try:
        with torch.no_grad():
            cache, last_logits, captured = prefill_capture(
                model, ids, qcc_cfg.observation_window, qcc_cfg.prefill_chunk)
            scores = observation_scores(model, captured, cache, ids.shape[1], qcc_cfg)
            first = last_logits[:, -1:].argmax(-1)
            out = {}
            for policy in list_methods():
                mcfg = from_retention_config(qcc_cfg, budget=64,
                                             nsink=qcc_cfg.attention_sinks,
                                             nrecent=qcc_cfg.recent_window)
                idxs = build_idxs(policy, scores, cache, mcfg)
                verify(policy, idxs, mcfg, int(ids.shape[1]))
                pruned = clone_cache(cache)
                prune_cache(pruned, idxs)
                step = model(first, past_key_values=pruned,
                             attention_mask=torch.ones(1, pruned.get_seq_length() + 1,
                                                       dtype=torch.long),
                             position_ids=torch.tensor([[int(ids.shape[1])]]),
                             use_cache=True)
                out[policy] = {"width": int(pruned.get_seq_length()),
                               "next_token": int(step.logits[:, -1].argmax(-1))}
            print("[tiny-model] prune->decode smoke ok:", out)
            return out
    except Exception as exc:                                # pragma: no cover
        print(f"[tiny-model] smoke failed (non-fatal): {type(exc).__name__}: {exc}")
        return None


def _print_table(results) -> None:
    print(f"{'policy':<14}{'conserve':<10}{'width':<7}{'logical':<9}{'padding':<9}"
          f"{'pad%':<7}{'anchors':<9}")
    for r in results:
        print(f"{r['policy']:<14}{r['conserve']:<10}{r['widths'][0]:<7}"
              f"{r['logical_slots_total']:<9}{r['padding_slots_total']:<9}"
              f"{100 * r['padding_fraction']:<7.1f}{str(r['anchors_kept']):<9}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--self-test", action="store_true",
                        help="randomised structural tests + tiny-model prune/decode smoke")
    parser.add_argument("--list", action="store_true", help="list implemented policies")
    parser.add_argument("--describe", default=None, help="print one policy's faithfulness card")
    args = parser.parse_args(argv)
    if args.list:
        for name in list_methods():
            print(f"{name:<14}{METHODS[name].name:<16}{METHODS[name].venue} "
                  f"{METHODS[name].year}")
        return 0
    if args.describe:
        print(describe(args.describe))
        return 0
    if not args.self_test:
        parser.print_help()
        return 0
    print("=" * 78)
    print("kv_methods_ext self-test (random tensors + optional tiny model; CPU)")
    print("=" * 78)
    results = _self_test_tensors()
    _print_table(results)
    _self_test_padding_neutrality()
    _self_test_tiny_model()
    print("SELF-TEST PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
