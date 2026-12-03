#!/usr/bin/env python3
"""CurDKV (NeurIPS 2025) CPU reference: value-guided leverage-score KV selection.

CurDKV replaces the usual "rank tokens by attention score" heuristic with a
**value-guided CUR/leverage score**.  The method targets reconstruction of the
attention *output* ``softmax(Q K^T) V`` instead of reconstruction of the
attention map, so a token can be worth keeping even when the current query
barely attends to it, as long as its value vector carries a lot of the output.

Paper
-----
Ayan Sengupta, Siddhant Chaudhary, Tanmoy Chakraborty.
"Value-Guided KV Compression for LLMs via Approximated CUR Decomposition".
NeurIPS 2025 (poster).  https://arxiv.org/abs/2509.15038
No official public code repository was located on 2026-11-03 (the paper says
the code was uploaded as supplementary material and will be released upon
acceptance); this module is written from Algorithm 1 / Section 3.2 only.

Algorithm 1 (what this module implements), per GQA group (KV head) i
--------------------------------------------------------------------
1. sample ``G in R^{d x r}`` with ``G_ij ~ N(0, 1/r)`` (paper: r = 20);
2. project ``Ki <- Ki G``, ``Vi <- Vi G``;
3. leverage proxies ``l_j^(K) = ||Ki[j]||_2^2`` and ``l_j^(V) = ||Vi[j]||_2^2``;
4. combine ``l_j^(KV) = l_j^(K) * l_j^(V)``;
5. normalise ``l~_j = l_j / sum_j l_j``;
6. keep the first ``s`` tokens as attention sinks (paper: s = 4);
7. select the top ``(k - s)`` positions from ``l~[s:]``;
8. gather ``Ki' = Ki[S]``, ``Vi' = Vi[S]``.

No query, key-score or attention mass enters the selection: the selector is
query-agnostic, exactly like the paper's compression phase.  The optional
``AdaCurDKV`` variant reallocates one layer-wide budget across heads with a
per-head floor ``alpha`` (paper: 0.20), mirroring the adaptive scheme the paper
adopts from Ada-KV.

What is faithful
----------------
* Value-guided selection: the score is leverage of K/V, not attention.
* The combined K*V leverage product, normalised, top-(k-s) after the first s
  sinks (Algorithm 1 lines 3-11).
* The random-projection approximation of leverage (``score_approx="gaussian"``,
  ``projection_dim=20``, ``N(0, 1/r)``), which is the paper's implementation
  choice (Section 3.2) rather than the exact SVD of Eqs. 4-5.
* Per-KV-head (GQA group) budgets with ``s = 4`` sinks.
* A query-agnostic compile-time pass: no question tokens are used.
* Token granularity: Algorithm 1 selects individual K/V rows (top-k).  CurDKV
  has no page stage; page-level selection belongs to Quest/RocketKV, so no
  ``page_size`` knob is exposed.  The value half of the leverage product is what
  makes the score output-reconstruction-oriented; ``value_only=True`` isolates
  it (ablation, not the paper's default).

What is approximated / not faithful (state this in any write-up)
--------------------------------------------------------------
* **No official code to diff against.**  The paper's repository was not public
  when this reference was written, so bit-exact agreement is not claimed.
* **Projection randomness.**  The paper samples a fresh Gaussian matrix per
  group; this module derives each projection from ``config.seed`` (stable
  per layer/head) so results are reproducible.  Same distribution, different
  sample: scores are close but not identical to the paper's run.
* **Compile-time only.**  The paper applies CurDKV during prefill *and* during
  generation (incremental eviction/gather).  Here the cache is pruned once,
  after prefill; there is no decode-time refresh.
* **AdaCurDKV allocation is approximate.**  The paper adopts Ada-KV's
  head-adaptive logic with ``alpha=0.20`` and selects the top-``k`` vectors
  across heads; the exact released allocation code was unavailable.  This
  module uses proportional allocation of the layer-wide budget by head leverage
  mass with the same per-head floor (largest-remainder rounding); a dominant
  head may exceed the nominal per-head width, capped by the remaining budget
  after the other heads' floors and by the prompt length.  Marked
  ``adaptive=True``; the rectangular cache then carries cyclic filler, and the
  reported ``padding_fraction`` can be large (~44% in the self-test).
* **Rectangularisation is a repo convention, not the paper.**  Like
  ``benchmarks/kv_methods_ext.py``, unequal head widths are padded to one
  rectangular cache by repeating each row cyclically (near-neutral for an
  all-ones decode mask; exact only when the width is an integer multiple of the
  row length).  With the default non-adaptive selector every head has exactly
  ``budget`` distinct slots, so there is *no* padding at all.
* **No kernel / no speed claims.**  This is a selection reference for CPU
  quality comparisons; it does not implement paged attention, FlashAttention
  integration or any latency optimisation, and it produces no speed numbers.
* **No model or benchmark data.**  The unit tests only check the mechanism on
  synthetic tensors; they are not a reproduction of the paper's LongBench /
  RULER results.

Interface
---------
``select_positions(keys, values, config) -> list[torch.LongTensor]``

* ``keys`` / ``values``: either one tensor ``[n_layers, n_kv_heads, length,
  head_dim]`` (the first batch element of a ``DynamicCache``) or a list of
  per-layer tensors ``[n_kv_heads, length, head_dim]``.
* Returns one ``LongTensor[n_kv_heads, width]`` per layer, the same contract as
  ``benchmarks/kv_methods_ext.py``: all rows inside a layer have one width, and
  by default every layer shares one global width, so the result can be handed
  to ``qcc_transformer.retention.prune_cache`` and decoded with the stock
  harness greedy loop.
* ``leverage_scores(keys, values, config)`` exposes the per-(layer, head)
  scores for auditing/tests.

Deterministic, CPU-only, no downloads::

    python3 -m benchmarks.curdkv_reference --self-test
    python3 -m benchmarks.curdkv_reference --describe
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass

import torch

__all__ = [
    "CurDKVConfig",
    "leverage_scores",
    "select_positions",
    "select_from_cache",
    "real_slots",
    "total_slots",
    "total_bytes",
    "selection_summary",
    "verify",
    "describe",
]

#: Paper's default number of preserved attention sinks.
DEFAULT_NSINK = 4
#: Paper's default Gaussian projection dimension (Section 3.2).
DEFAULT_PROJECTION_DIM = 20
#: Paper's default AdaCurDKV safeguard floor.
DEFAULT_ALPHA = 0.20


@dataclass
class CurDKVConfig:
    """Selector configuration (paper defaults are the dataclass defaults)."""

    #: Per-(layer, KV-head) number of retained positions *including* the sinks.
    #: The paper calls this the group budget ``k``.
    budget: int = 768
    #: Number of initial attention sinks kept unconditionally (paper: s = 4).
    nsink: int = DEFAULT_NSINK
    #: Gaussian projection dimension ``r`` (paper: 20).
    projection_dim: int = DEFAULT_PROJECTION_DIM
    #: Base seed for the per-(layer, head) Gaussian projections.  Deterministic
    #: across calls and independent of the global torch RNG state.
    seed: int = 1234
    #: ``"gaussian"``: the paper's random-projection leverage proxy.
    #: ``"svd"``: exact leverage from the SVD (Eqs. 4-5), reference/ablation
    #: only - it is what the paper approximates, not what it runs.
    score_approx: str = "gaussian"
    #: Use only the value leverage instead of the K*V product.  Ablation only:
    #: the paper's Algorithm 1 multiplies key and value leverage.
    value_only: bool = False
    #: AdaCurDKV: reallocate one layer-wide budget across heads with a floor.
    adaptive: bool = False
    #: AdaCurDKV per-head floor, as a fraction of ``budget`` (paper: 0.20).
    alpha: float = DEFAULT_ALPHA
    #: ``"cyclic"`` (default) pads unequal head widths by repeating each row
    #: cyclically; ``"ragged"`` keeps per-layer widths (q=1 only).
    padding_mode: str = "cyclic"
    #: Pad every layer to one global width (needed for a single 2-D mask).
    pad_globally: bool = True

    def __post_init__(self) -> None:
        if int(self.budget) <= 0:
            raise ValueError("budget must be positive")
        if not 0 <= int(self.nsink) < int(self.budget):
            raise ValueError("nsink must satisfy 0 <= nsink < budget")
        if int(self.projection_dim) <= 0:
            raise ValueError("projection_dim must be positive")
        if self.score_approx not in ("gaussian", "svd"):
            raise ValueError(f"unknown score_approx {self.score_approx!r}")
        if self.padding_mode not in ("cyclic", "ragged"):
            raise ValueError(f"unknown padding_mode {self.padding_mode!r}")
        if self.adaptive and not 0.0 <= float(self.alpha) <= 1.0:
            raise ValueError("alpha must be in [0, 1]")


# ---------------------------------------------------------------------------
# validation / score helpers
# ---------------------------------------------------------------------------
def _check_kv(keys: torch.Tensor, values: torch.Tensor) -> None:
    if not torch.is_tensor(keys) or not torch.is_tensor(values):
        raise TypeError("keys/values must be torch tensors")
    if keys.dim() != 3 or values.dim() != 3:
        raise ValueError(f"keys/values must be [heads, length, head_dim], got "
                         f"{tuple(keys.shape)} / {tuple(values.shape)}")
    if keys.shape != values.shape:
        raise ValueError("keys and values must have identical shapes")
    if not keys.is_floating_point() or not values.is_floating_point():
        raise TypeError("keys/values must be floating point")
    if keys.numel() == 0:
        raise ValueError("empty KV tensors")
    if not torch.isfinite(keys).all() or not torch.isfinite(values).all():
        raise ValueError("keys/values contain NaN or Inf")


def _seed_for(config: CurDKVConfig, layer: int, head: int) -> int:
    """Stable per-(layer, head) seed; independent of call order and global RNG."""
    raw = (int(config.seed) + 0x9E3779B1 * (int(layer) + 1) + 7919 * int(head))
    return raw % (2 ** 63 - 1)


def _gaussian_projection(head_dim: int, rank: int, seed: int,
                         device, dtype) -> torch.Tensor:
    """``G in R^{d x r}`` with ``N(0, 1/r)`` entries (Algorithm 1 line 2)."""
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    g = torch.randn(head_dim, rank, generator=generator, dtype=torch.float32)
    g = g / math.sqrt(rank)
    return g.to(device=device, dtype=dtype)


def _svd_leverage(matrix: torch.Tensor) -> torch.Tensor:
    """Exact row leverage ``||U[j, :]||_2^2`` of ``matrix`` (Eq. 4).

    Only directions with a numerically non-zero singular value count, so a zero
    matrix gets zero leverage (not the arbitrary orthonormal basis of ``U``).
    """
    work = matrix.float() if matrix.dtype in (torch.float16, torch.bfloat16) else matrix
    u, s, _ = torch.linalg.svd(work, full_matrices=False)
    if s.numel() == 0:
        return torch.zeros(matrix.shape[0], device=matrix.device, dtype=matrix.dtype)
    tol = float(s.max()) * max(matrix.shape) * torch.finfo(s.dtype).eps
    rank = int((s > tol).sum())
    if rank == 0:
        return torch.zeros(matrix.shape[0], device=matrix.device, dtype=matrix.dtype)
    return (u[:, :rank] * u[:, :rank]).sum(dim=-1)


def _raw_scores(keys: torch.Tensor, values: torch.Tensor,
                config: CurDKVConfig) -> torch.Tensor:
    """Un-normalised combined leverage ``l_j^(K) * l_j^(V)``: ``[H, L]``.

    Kept un-normalised because AdaCurDKV compares heads by their total leverage
    mass; normalising per head first would erase the head-level scale.
    """
    n_heads, length, head_dim = keys.shape
    scores = []
    for head in range(n_heads):
        seed = _seed_for(config, 0, head)
        if config.score_approx == "gaussian":
            # the paper uses r = 20; cap it for head_dim < 20 test tensors
            rank = min(int(config.projection_dim), int(head_dim))
            g = _gaussian_projection(head_dim, rank, seed, keys.device, keys.dtype)
            key_lev = (keys[head] @ g).square().sum(dim=-1)
            val_lev = (values[head] @ g).square().sum(dim=-1)
        else:
            key_lev = _svd_leverage(keys[head])
            val_lev = _svd_leverage(values[head])
        combined = val_lev if config.value_only else key_lev * val_lev
        combined = torch.nan_to_num(combined, nan=0.0, posinf=0.0, neginf=0.0)
        scores.append(combined.clamp_min(0.0))
    return torch.stack(scores, dim=0)


def _normalised_scores(raw: torch.Tensor) -> torch.Tensor:
    """Per-head normalisation (Algorithm 1 line 6) with a uniform fallback."""
    length = int(raw.shape[-1])
    total = raw.sum(dim=-1, keepdim=True)
    good = torch.isfinite(total) & (total > 0.0)
    uniform = torch.full_like(raw, 1.0 / float(length))
    return torch.where(good, raw / total.clamp_min(torch.finfo(raw.dtype).tiny),
                       uniform)


@torch.no_grad()
def leverage_scores(keys: torch.Tensor, values: torch.Tensor,
                    config: CurDKVConfig | None = None) -> torch.Tensor:
    """Normalised combined leverage scores for **one layer**: ``[H, L]``.

    ``keys`` / ``values`` are ``[n_kv_heads, length, head_dim]``.  The score is

        ``s_j = normalize(l_j^(K) * l_j^(V))``

    where each leverage is either the paper's Gaussian-projection proxy
    (``score_approx="gaussian"``, default) or the exact SVD leverage
    (``score_approx="svd"``).  Degenerate inputs (all-zero or constant K/V)
    fall back to a uniform distribution, so the output is always finite and
    sums to 1 over ``length``.
    """
    config = config or CurDKVConfig()
    _check_kv(keys, values)
    if int(keys.shape[-2]) < int(config.budget):
        raise ValueError(f"length={keys.shape[-2]} < budget={config.budget}: cannot "
                         f"retain {config.budget} distinct positions")
    return _normalised_scores(_raw_scores(keys, values, config))


def _largest_remainder(total: int, weights: torch.Tensor, floors: list[int],
                       ceils: list[int]) -> list[int]:
    """Integer allocation proportional to ``weights`` within ``floors``/``ceils``."""
    n = len(weights)
    if any(f > c for f, c in zip(floors, ceils)):
        raise ValueError("infeasible allocation bounds")
    if total < sum(floors) or total > sum(ceils):
        raise ValueError("infeasible allocation total")
    w = weights.detach().float().cpu().clamp_min(0.0)
    if float(w.sum()) <= 0.0:
        w = torch.ones(n)
    target = w / w.sum() * float(total)
    frac = target - torch.floor(target)
    out = [int(min(max(int(math.floor(float(t))), floors[i]), ceils[i]))
           for i, t in enumerate(target)]
    while sum(out) > total:
        slack = [out[i] - floors[i] for i in range(n)]
        candidates = [i for i in range(n) if slack[i] > 0]
        if not candidates:
            raise ValueError("cannot reduce allocation")
        i = min(candidates, key=lambda k: (float(frac[k]), -slack[k]))
        out[i] -= 1
    while sum(out) < total:
        candidates = [i for i in range(n) if out[i] < ceils[i]]
        if not candidates:
            raise ValueError("cannot raise allocation")
        i = max(candidates, key=lambda k: float(frac[k]))
        out[i] += 1
        frac[i] = -1.0
    return out


def _adaptive_budgets(raw_scores: torch.Tensor, config: CurDKVConfig) -> list[int]:
    """AdaCurDKV: layer-wide budget split by head leverage mass with a floor.

    The paper adopts Ada-KV's head-adaptive logic: the top-``k`` vectors are
    chosen *across* heads in a layer, with a per-head floor ``alpha``.  A head
    that dominates may therefore exceed the nominal per-head width; the ceiling
    is what is left after every other head gets its floor (capped by the prompt
    length).  The exact released allocation code is unavailable, so this is an
    approximation of the description, not a bit-exact reimplementation.
    """
    n_heads, length = raw_scores.shape
    total = n_heads * int(config.budget)
    floor = min(int(config.budget),
                max(int(config.nsink) + 1, int(math.ceil(float(config.alpha)
                                                         * int(config.budget)))))
    if floor * n_heads > total:
        floor = max(1, total // n_heads)
    ceil = min(int(length), total - floor * (n_heads - 1))
    ceil = max(ceil, floor)
    importance = raw_scores[:, int(config.nsink):].sum(dim=-1)
    return _largest_remainder(total, importance, [floor] * n_heads,
                              [ceil] * n_heads)


def _select_layer(keys: torch.Tensor, values: torch.Tensor,
                  config: CurDKVConfig) -> list[list[int]]:
    """Per-head retained position lists for one layer."""
    raw = _raw_scores(keys, values, config)
    scores = _normalised_scores(raw)
    n_heads, length = scores.shape
    sink = min(int(config.nsink), length)
    if config.adaptive:
        budgets = _adaptive_budgets(raw, config)
    else:
        budgets = [int(config.budget)] * n_heads
    rows: list[list[int]] = []
    for head in range(n_heads):
        keep = list(range(sink))
        take = int(budgets[head]) - sink
        if take > 0:
            # descending, ties broken by the lower position (stable sort)
            order = torch.argsort(scores[head, sink:], descending=True,
                                  stable=True).tolist()
            keep.extend(sink + int(p) for p in order[:take])
        rows.append(sorted(set(keep)))
    return rows


def _cyclic_fill(row: list[int], width: int) -> list[int]:
    """Pad a row to ``width`` by repeating it cyclically (repo convention)."""
    if not row:
        raise ValueError("empty selection row")
    if width < len(row):
        raise ValueError(f"width={width} < row length={len(row)}")
    reps = width // len(row) + 1
    return (list(row) * reps)[:width]


def _rectangularize(rows: list[list[int]], config: CurDKVConfig,
                    global_width: int | None = None) -> torch.Tensor:
    width = max(len(r) for r in rows) if global_width is None else int(global_width)
    if config.padding_mode == "ragged":
        if len({len(r) for r in rows}) != 1:
            raise ValueError("ragged padding requires equal per-head widths")
        return torch.tensor(rows, dtype=torch.long)
    return torch.tensor([_cyclic_fill(r, width) for r in rows], dtype=torch.long)


# ---------------------------------------------------------------------------
# public selector
# ---------------------------------------------------------------------------
def _normalise_layers(keys, values):
    """Accept a 4-D tensor or a list of 3-D per-layer tensors."""
    if torch.is_tensor(keys) and torch.is_tensor(values):
        if keys.dim() != 4 or values.dim() != 4:
            raise ValueError("4-D inputs must be [layers, heads, length, head_dim]")
        if keys.shape != values.shape:
            raise ValueError("keys and values must have identical shapes")
        return list(keys), list(values)
    if isinstance(keys, (list, tuple)) and isinstance(values, (list, tuple)):
        if len(keys) != len(values) or not keys:
            raise ValueError("keys/values must be non-empty lists of equal length")
        return list(keys), list(values)
    raise TypeError("keys/values must both be 4-D tensors or both be lists")


@torch.no_grad()
def select_positions(keys, values, config: CurDKVConfig | None = None
                     ) -> list[torch.Tensor]:
    """CurDKV retained positions, one ``LongTensor[n_heads, width]`` per layer.

    See the module docstring for the exact contract and the faithful/approximate
    split.  The result matches the shape convention of
    ``benchmarks/kv_methods_ext.build_idxs`` so it can be pruned with
    ``qcc_transformer.retention.prune_cache``.
    """
    config = config or CurDKVConfig()
    layers_k, layers_v = _normalise_layers(keys, values)
    rows_per_layer = []
    for layer, (k, v) in enumerate(zip(layers_k, layers_v)):
        _check_kv(k, v)
        if int(k.shape[-2]) < int(config.budget):
            raise ValueError(f"layer {layer}: length {k.shape[-2]} < budget "
                             f"{config.budget}")
        # per-layer seed offset keeps the projections independent across layers
        layer_cfg = CurDKVConfig(**{**config.__dict__, "seed": _seed_for(config, layer, 0)})
        rows_per_layer.append(_select_layer(k, v, layer_cfg))
    global_width = max(max(len(r) for r in rows) for rows in rows_per_layer)
    out = []
    for rows in rows_per_layer:
        width = global_width if config.pad_globally else None
        out.append(_rectangularize(rows, config, width))
    return out


@torch.no_grad()
def select_from_cache(cache, config: CurDKVConfig | None = None) -> list[torch.Tensor]:
    """Convenience wrapper: read one request's K/V from a ``DynamicCache``.

    Only the first batch row is supported (the single-request evaluation regime
    of this repository).  No model, tokenizer or download is involved.
    """
    layers = getattr(cache, "layers", None)
    if layers is None or len(layers) == 0:
        raise ValueError("cache must expose a non-empty .layers sequence")
    keys, values = [], []
    for layer in layers:
        k, v = layer.keys, layer.values
        if k.shape[0] != 1:
            raise ValueError("CurDKV reference supports a single-request cache only")
        keys.append(k[0])
        values.append(v[0])
    return select_positions(keys, values, config)


# ---------------------------------------------------------------------------
# accounting (same vocabulary as benchmarks/kv_methods_ext.py)
# ---------------------------------------------------------------------------
def real_slots(idxs) -> list[list[int]]:
    """Distinct retained positions per (layer, head); padding is not charged."""
    return [[len(set(int(p) for p in row)) for row in idx.tolist()] for idx in idxs]


def total_slots(idxs) -> int:
    return sum(sum(row) for row in real_slots(idxs))


def total_bytes(idxs, head_dim: int, dtype_bytes: int = 2) -> int:
    """Resident KV bytes: ``2 (K and V) * distinct_slots * head_dim * bytes``."""
    return 2 * total_slots(idxs) * int(head_dim) * int(dtype_bytes)


def _row_multiplicities(idxs) -> list[list[int]]:
    out = []
    for idx in idxs:
        per_layer = []
        for row in idx.tolist():
            counts: dict[int, int] = {}
            for p in row:
                counts[p] = counts.get(p, 0) + 1
            per_layer.append(max(counts.values()) if counts else 0)
        out.append(per_layer)
    return out


def _padding_stats(idxs) -> dict:
    counts = real_slots(idxs)
    mult = _row_multiplicities(idxs)
    physical = sum(int(idx.shape[0] * idx.shape[1]) for idx in idxs)
    logical = sum(sum(c) for c in counts)
    widths = [int(idx.shape[1]) for idx in idxs]
    return {
        "widths": widths,
        "uniform_width": len(set(widths)) == 1,
        "physical_slots_total": physical,
        "logical_slots_total": logical,
        "padding_slots_total": physical - logical,
        "padding_fraction": (physical - logical) / max(1, physical),
        "max_multiplicity": max((max(m) for m in mult), default=0),
        "per_layer_logical_slots": [sum(c) for c in counts],
    }


def selection_summary(idxs, config: CurDKVConfig | None = None, head_dim: int = 64,
                      dtype_bytes: int = 2) -> dict:
    """One JSON-friendly dict per (record, method), keyed like kv_methods_ext."""
    config = config or CurDKVConfig()
    pad = _padding_stats(idxs)
    name = "AdaCurDKV" if config.adaptive else "CurDKV"
    return {
        "method": "adacurdkv" if config.adaptive else "curdkv",
        "method_name": name,
        "venue": "NeurIPS 2025",
        "level": "cpu_reference",
        "conserve": "global" if config.adaptive else "layer",
        "nominal_per_head": int(config.budget),
        "padding_mode": str(config.padding_mode),
        **pad,
        "slots_per_layer": pad["per_layer_logical_slots"],
        "real_slots_total": pad["logical_slots_total"],
        "rect_slots_total": pad["physical_slots_total"],
        "kv_bytes_logical": total_bytes(idxs, head_dim, dtype_bytes),
        "kv_bytes_physical": 2 * pad["physical_slots_total"] * int(head_dim)
        * int(dtype_bytes),
    }


def verify(idxs, config: CurDKVConfig | None = None, length: int | None = None,
           anchors=None) -> dict:
    """Structural checks; raises on violation and returns a summary dict.

    Checks: 2-D ``[heads, width]`` LongTensors, in-range positions, one global
    width when ``pad_globally`` is on, the first ``nsink`` positions present in
    every head, and integer-exact slot conservation (``heads * budget`` per
    layer for CurDKV, ``layers * heads * budget`` for AdaCurDKV).
    """
    config = config or CurDKVConfig()
    if anchors:
        raise ValueError("CurDKV is query-agnostic and does not consume lexical anchors")
    if not idxs:
        raise ValueError("empty selection")
    n_heads = int(idxs[0].shape[0])
    pad = _padding_stats(idxs)
    if config.pad_globally and not pad["uniform_width"]:
        raise AssertionError(f"expected one global width, got {sorted(set(pad['widths']))}")
    for li, idx in enumerate(idxs):
        if idx.dtype != torch.long or idx.dim() != 2 or int(idx.shape[0]) != n_heads:
            raise AssertionError(f"layer {li}: expected LongTensor [heads, width]")
        if int(idx.min()) < 0:
            raise AssertionError(f"layer {li}: negative position")
        if length is not None and int(idx.max()) >= int(length):
            raise AssertionError(f"layer {li}: position >= length")
        for head, row in enumerate(idx.tolist()):
            if not set(range(min(int(config.nsink), int(idx.shape[1])))).issubset(set(row)):
                raise AssertionError(f"layer {li} head {head}: missing sinks")
    counts = real_slots(idxs)
    if config.adaptive:
        expected = len(idxs) * n_heads * int(config.budget)
        if sum(sum(c) for c in counts) != expected:
            raise AssertionError(f"AdaCurDKV conservation failed: "
                                 f"{sum(sum(c) for c in counts)} != {expected}")
    else:
        for li, row in enumerate(counts):
            if any(c != int(config.budget) for c in row):
                raise AssertionError(f"layer {li}: per-head budget not exact: {row}")
    if length is not None:
        for li, idx in enumerate(idxs):
            if int(idx.shape[1]) > int(length):
                raise AssertionError(f"layer {li}: width exceeds length")
    return {"layers": len(idxs), "heads": n_heads,
            "conservation": "global" if config.adaptive else "layer",
            "logical_slots_total": pad["logical_slots_total"],
            "physical_slots_total": pad["physical_slots_total"],
            "padding_slots_total": pad["padding_slots_total"],
            "uniform_width": pad["uniform_width"]}


def describe() -> str:
    return "\n".join([
        "CurDKV (NeurIPS 2025) - value-guided CUR/leverage KV selection",
        "  faithful   : K*V leverage product, Gaussian projection (r=20, N(0,1/r)),",
        "               s=4 sinks, top-(k-s) tokens per KV head, query-agnostic",
        "  approximated: no official code to diff against; fixed-seed projection;",
        "               compile-time only (no decode-time refresh); AdaCurDKV",
        "               allocation reimplemented from the paper description",
        "  not included: kernels, paged/FlashAttention integration, latency numbers",
        "  reference  : https://arxiv.org/abs/2509.15038 (NeurIPS 2025 poster)",
    ])


# ---------------------------------------------------------------------------
# self-test / CLI
# ---------------------------------------------------------------------------
def _self_test() -> None:
    torch.manual_seed(0)
    n_layers, n_heads, length, head_dim, budget = 4, 2, 512, 64, 128
    keys = torch.randn(n_layers, n_heads, length, head_dim)
    values = torch.randn(n_layers, n_heads, length, head_dim)
    # skew one head so AdaCurDKV reallocates (and the rectangular filler shows)
    values[:, 0] *= 20.0
    for adaptive in (False, True):
        cfg = CurDKVConfig(budget=budget, nsink=4, adaptive=adaptive)
        idxs = select_positions(keys, values, cfg)
        info = verify(idxs, cfg, length=length)
        summary = selection_summary(idxs, cfg, head_dim=head_dim)
        print(f"[{'AdaCurDKV' if adaptive else 'CurDKV'}] conserve={info['conservation']} "
              f"width={sorted(set(summary['widths']))} "
              f"per-head={sorted(set(real_slots(idxs)[0]))} "
              f"logical={info['logical_slots_total']} "
              f"physical={info['physical_slots_total']} "
              f"pad={summary['padding_fraction']:.2f} "
              f"bytes={summary['kv_bytes_logical']}")
    print("[curdkv-reference] self-test PASSED")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--describe", action="store_true")
    args = parser.parse_args(argv)
    if args.describe:
        print(describe())
        return 0
    if args.self_test:
        _self_test()
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
