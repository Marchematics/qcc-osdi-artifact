from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import math

import torch
import torch.nn.functional as F

from runtime._support import MIB
from runtime._compiler import (
    Cursor, _clone_winner, _gather, _layout_digest, _now, _prefill,
    _reference, _replay_rank, _verify, advance, compile_cursor as compile_baseline, live_bytes,
)
from runtime.lookahead import capture_queries
from experiments.residual_estimate import Estimate, ForwardStatistics
from experiments.aligned_g1_g2_v15 import score_residual_steps


REFERENCE_ARMS = frozenset({"refbase", "fullref_attn", "residual", "replay"})


@dataclass(frozen=True)
class Config:
    alpha_ref: float = 0.50
    beta: float = 0.50
    gamma: float = 0.50
    rho_lex: float = 0.04
    obs: int = 8
    tau: float = 0.01
    long_horizon: int = 8

    def __post_init__(self):
        if not (0 <= self.alpha_ref <= 1 and 0 <= self.beta <= 1 and 0 <= self.gamma <= 1
                and 0 <= self.rho_lex <= .08 and self.obs in (8, 16)
                and math.isfinite(self.tau) and self.tau > 0 and self.long_horizon in (8, 16, 24)):
            raise ValueError("invalid compiler calibration parameters")

    def horizon(self, cap, step_matched):
        return min(cap, self.long_horizon if cap >= 128 and not step_matched else 8)


def _mass(q, k, positions, scale, *, logits=False):
    n, length, dim = k.shape
    grouped = q.reshape(n, q.shape[0] // n, q.shape[1], dim)
    x = torch.einsum("hgtd,hld->hgtl", grouped.float(), k.float()) * scale
    x.masked_fill_(torch.arange(length, device=k.device)[None, :] > positions[:, None], -torch.inf)
    if logits:
        return x.amax((1, 2))
    return x.softmax(-1).mean(1)


def _features(g, model, dense, obs, qref, length):
    for i, (layer, saved) in enumerate(zip(model.model.layers, dense.layers)):
        attn = layer.self_attn
        keys = saved.keys[0, :, :dense.get_seq_length()]
        hidden = obs[i]
        pos = torch.arange(length - hidden.shape[1], length, device=keys.device)
        q = g.snapkv_ref._query_states(attn, hidden[0], model.config.num_attention_heads, keys.shape[-1])
        q = g.snapkv_ref._apply_rope(q, *g.snapkv_ref._cos_sin(model, attn, hidden, pos))
        prompt = _mass(q, keys[:, :length], pos, attn.scaling)
        if qref[i]:
            q = torch.stack(qref[i], dim=1)
            pos_ref = torch.arange(length, length + q.shape[1], device=keys.device)
            response = _mass(q, keys, pos_ref, attn.scaling)[..., :length]
        else:
            response = prompt[:, :0]
        value = torch.linalg.vector_norm(saved.values[0, :, :length].float(), dim=-1)
        value = value / value.mean(-1, keepdim=True).clamp_min(1e-12)
        yield prompt, response, value, _mass(
            g.snapkv_ref._apply_rope(
                g.snapkv_ref._query_states(attn, hidden[0, -1:], model.config.num_attention_heads, keys.shape[-1]),
                *g.snapkv_ref._cos_sin(model, attn, hidden[:, -1:], pos[-1:])),
            keys[:, :length], pos[-1:], attn.scaling, logits=True)


def _combined(prompt, response, value, config):
    p = prompt[:, -config.obs:].mean(1)
    if response.shape[1]:
        # Scale the concave term back to probability units before blending.
        ref = config.beta * response.amax(1) + (1 - config.beta) * config.tau * (
            response / config.tau).log1p().mean(1)
        p = (1 - config.alpha_ref) * p + config.alpha_ref * ref
    return p * value.pow(config.gamma)


def _lexical(case, tokenizer, ref):
    prompt = case["ctx"]["ids"][0].tolist()
    count = Counter(prompt)
    special = set(tokenizer.all_special_ids)
    query = set(tokenizer.encode(case["record"]["input"], add_special_tokens=False)) - special
    bridge = set(ref) - special
    # Document-local rarity needs no corpus statistics or reference answer.
    eligible = lambda i, terms: prompt[i] in terms and count[prompt[i]] <= 16
    order = lambda i: (count[prompt[i]], i)
    return (sorted((i for i in range(len(prompt)) if eligible(i, query)), key=order),
            sorted((i for i in range(len(prompt)) if eligible(i, bridge)), key=order))


def _pins(length, width, lex=(), span=()):
    fixed = {*range(min(4, length)), *range(max(0, length - 32), length)}
    if len(fixed) > width:
        raise ValueError("protected sink/tail exceed native cache width")
    extra = list(dict.fromkeys(i for i in (*span, *lex) if i not in fixed))
    return sorted(fixed | set(extra[:width - len(fixed)]))


def _pooled(scores, kernel):
    if kernel == 1:
        return scores
    return F.avg_pool1d(scores[:, None], kernel, stride=1, padding=kernel // 2)[:, 0]


def _select(scores, width, pins):
    n, length = scores.shape
    if len(pins) > width or width > length:
        raise ValueError("invalid candidate width")
    index = torch.as_tensor(pins, device=scores.device, dtype=torch.long)
    working = scores.index_fill(-1, index, -torch.inf)
    top = working.topk(width - index.numel(), dim=-1).indices
    return torch.cat((top, index.expand(n, -1)), dim=-1).sort(-1).values


def _ranked_lex(question, bridge):
    # Interleave the two channels so a question with many rare terms leaves
    # capacity for reference terms.
    return list(dict.fromkeys(x for i in range(max(len(question), len(bridge)))
                              for seq in (question, bridge) for x in seq[i:i + 1]))


def _span_centers(length, features, question, bridge, base):
    # Accumulate peaks outside each head's base set. A token can contribute
    # on heads that missed it even when another head retained it.
    peaks = torch.zeros(length, device=features[0][0].device)
    for (prompt, response, value, _), selected in zip(features, base):
        mass = (response.amax(1) if response.shape[1] else prompt.mean(1)) * value.sqrt()
        peaks += mass.scatter(1, selected, 0.).sum(0)
    candidates = peaks.topk(min(64, length)).indices.tolist()
    stratified = [(2 * j + 1) * length // 28 for j in range(14)]

    def spaced(primary):
        selected = []
        for p in (*primary, *candidates, *stratified):
            if all(abs(p - q) >= 8 for q in selected):
                selected.append(p)
            if len(selected) == 14:
                break
        return (selected + stratified)[:14]

    return (*spaced(bridge), *spaced(question), *spaced(candidates), *stratified)


def _propose(features, base, base_scores, length, width, question, bridge, config, snapkv):
    lex = _ranked_lex(question, bridge)
    centers = _span_centers(length, features, question, bridge, base)
    span_pins = []
    for i, center in enumerate(centers):
        span = (16, 32, 64)[i % 3]
        start = min(max(0, center - span // 2), max(0, length - span))
        span_pins.append(_pins(length, width, lex[:int(config.rho_lex * width)],
                               tuple(range(start, min(start + span, length)))))
    result = []
    for (prompt, ref, value, raw), base_score, native_snap in zip(features, base_scores, snapkv):
        obs = prompt[:, -8:].mean(1)
        linear = ref.mean(1) if ref.shape[1] else obs
        cov = ref.amax(1) if ref.shape[1] else obs
        equal = (obs + linear) * .5
        native_scores = (
            _pooled(equal, 5),
            _pooled((obs * .25 + cov * .75) * value.sqrt(), 5),
            _pooled(equal * value, 5),
            equal * value.sqrt(),
            _pooled(equal * value.sqrt(), 13),
            _pooled(equal, 5),
            F.max_pool1d(raw[:, None], 5, stride=1, padding=2)[:, 0],
        )
        layouts = [native_snap] + [
            _select(score, width, _pins(length, width, lex[:int(width * frac)]))
            for score, frac in zip(native_scores, (0, 0, 0, 0, 0, .12, .16))]
        layouts += [_select(base_score, width, pins) for pins in span_pins]
        result.append(torch.stack(layouts))
    if len(span_pins) != 56 or any(x.shape[0] != 64 for x in result):
        raise RuntimeError("invalid proposal count")
    return result


@torch.inference_mode()
def compile_cursor(g, model, tokenizer, case, args, cfg, mode, width, eos, *,
                   config=None, step_matched=False, cap=None, on_first=None, nvml=None):
    if mode not in REFERENCE_ARMS:
        return compile_baseline(g, model, tokenizer, case, args, cfg,
                                mode, width, eos, cap=cap, on_first=on_first, nvml=nvml)
    if config is None:
        raise ValueError("Reference-Compiled QCC requires explicit configuration")
    cap = case["cap"] if cap is None else cap
    h = config.horizon(cap, step_matched)
    ids = case["ctx"]["ids"].to(model.device)
    length = ids.shape[1]
    target = min(length, width)
    stats = dict(prefill_s=0., ref_or_draft_s=0., select_s=0., rank_s=0., verify_s=0.,
                 static_prefix_s=0., proposal_s=0., search_invoked=False, accepted=False,
                 base_matches=None, win_matches=None, reference_appended=0,
                 layout_digest_checks_executed=0, layout_digest_checks_passed=0, layout_digest_ok=None,
                 winner_storage_exclusive_ok=None, rank_peak_mib=None, verify_peak_mib=None,
                 compiler=asdict(config), reference_horizon=h, step_matched=step_matched)
    started = _now()
    torch.cuda.reset_peak_memory_stats()
    stats["model_idle_mib"] = torch.cuda.memory_allocated() / MIB
    if nvml is not None:
        nvml.reset_peak()
    fstats = ForwardStatistics(model).start() if mode == "residual" and target < length and h > 1 else None
    try:
        dense, first, obs = _prefill(model, ids, 32, cfg.prefill_chunk, h - 1 if target < length else 0,
                                    target < length)
        first_token = int(first.argmax())
        at = _now()
        if on_first is not None:
            on_first(first_token, at)
        stats.update(prefill_s=at - started, after_prefill_mib=torch.cuda.memory_allocated() / MIB,
                     prefill_peak_mib=torch.cuda.max_memory_allocated() / MIB)
        if target == length:
            return _finish(dense, [first_token], length, target, stats, started, nvml)
        original_storage = tuple((x.keys.data_ptr(), x.values.data_ptr()) for x in dense.layers)
        if fstats is not None:
            fstats.phase = "reference"
        with capture_queries(model) as qref:
            ref, logits = _reference(model, dense, first, length, h, eos)
        if fstats is not None:
            fstats.stop()
        if original_storage != tuple((x.keys.data_ptr(), x.values.data_ptr()) for x in dense.layers):
            raise RuntimeError("Full reference reallocated prompt storage")
        stamp = _now()
        stats.update(reference_appended=len(ref) - 1, ref_or_draft_s=stamp - at,
                     reference_peak_mib=torch.cuda.max_memory_allocated() / MIB,
                     after_ref_inplace_mib=torch.cuda.memory_allocated() / MIB)
        # Build the fast-path score one layer at a time; retaining all per-step
        # features would keep O(layers * heads * horizon * length) scratch live.
        question, bridge = _lexical(case, tokenizer, ref)
        pins = _pins(length, target, _ranked_lex(question, bridge)[:int(target * config.rho_lex)])
        base_scores = [_pooled(_combined(p, r, v, config), 5)
                       for p, r, v, _ in _features(g, model, dense, obs, qref, length)]
        base = [_select(s, target, pins) for s in base_scores]
        cache = _gather(dense, [x[None] for x in base], length)
        at = _now()
        stats["select_s"] = at - stamp
        cursor = Cursor(cache, [first_token], length, {})
        advance(model, cursor, len(ref), eos)
        tokens = cursor.tokens
        agrees, total = g.c1lib.prefix_agreement(tokens, ref)
        stamp = _now()
        stats.update(base_matches=agrees, win_matches=agrees, static_prefix_s=stamp - at)
        if agrees < total and mode != "refbase":
            stats["search_invoked"] = True
            features = list(_features(g, model, dense, obs, qref, length))
            anchor = g.snapkv_gqa_indices(model, obs, dense, length, capacity=target,
                                           window=32, kernel=args.snapkv_kernel,
                                           pooling=args.snapkv_pooling, aggregate=args.snapkv_gqa_aggregate)
            layouts = _propose(features, base, base_scores, length, target, question, bridge, config, anchor)
            if mode == "fullref_attn":
                device = layouts[0].device
                attn_ranks = torch.zeros(64, device=device)
                for (_, ref_mass, _, _), idx in zip(features, layouts):
                    mass = ref_mass.mean(1)
                    attn_ranks -= mass.expand(64, -1, -1).gather(-1, idx).sum((1, 2))
                ranks = attn_ranks.tolist()
            del features, base_scores
            at = _now()
            stats["proposal_s"] = at - stamp
            stats["selection_peak_mib"] = max(stats.get("selection_peak_mib", 0.0), torch.cuda.max_memory_allocated() / MIB)
            torch.cuda.reset_peak_memory_stats()
            if mode == "residual":
                estimate = Estimate(g, model, dense, fstats, logits, length)
                ranks = score_residual_steps(estimate, layouts, skip_step0=True)
                del estimate
            elif mode == "replay":
                ranks = _replay_rank(model, dense, layouts, ref, logits, length, chunk=32)
            if len(ranks) != 64 or any(not math.isfinite(s) for s in ranks):
                raise RuntimeError("missing or non-finite candidate scores")
            chosen = sorted(range(64), key=lambda i: (ranks[i], i))[:4]
            scored_hashes = [_layout_digest([x[i] for x in layouts]) for i in chosen]
            stamp = _now()
            stats.update(rank_s=stamp - at, rank_peak_mib=torch.cuda.max_memory_allocated() / MIB)
            stats["selection_peak_mib"] = max(stats.get("selection_peak_mib", 0.0), torch.cuda.max_memory_allocated() / MIB)
            torch.cuda.reset_peak_memory_stats()
            verify = [x[chosen].contiguous() for x in layouts]
            if scored_hashes != [_layout_digest([x[i] for x in verify]) for i in range(4)]:
                raise RuntimeError("ranked and verified layouts differ")
            batched, candidate_tokens, winner, better = _verify(
                g, model, dense, verify, first_token, length, len(ref), eos, ref)
            stats.update(layout_digest_checks_executed=4, layout_digest_checks_passed=4, layout_digest_ok=True)
            if better > agrees:
                cache = batched
                tokens = candidate_tokens
                index = winner
                stats.update(accepted=True, win_matches=better)
            else:
                index = 0
            committed = _clone_winner(cache, dense, index, target + len(tokens) - 1)
            del batched, layouts, verify
            stats.update(verify_s=_now() - stamp, verify_peak_mib=torch.cuda.max_memory_allocated() / MIB)
        else:
            committed = _clone_winner(cache, dense, 0, target + len(tokens) - 1)
            stats["handoff_s"] = _now() - stamp
        stats["winner_storage_exclusive_ok"] = True
        if committed.get_seq_length() != target + len(tokens) - 1:
            raise RuntimeError("width-B cursor ownership does not preserve context and continuation lengths")
    finally:
        if fstats is not None:
            fstats.stop()
    del cursor, dense, cache, obs, qref, logits, fstats
    return _finish(committed, tokens, length, target, stats, started, nvml)


def _finish(cache, tokens, length, width, stats, started, nvml):
    stats["completion_peak_mib"] = torch.cuda.max_memory_allocated() / MIB
    stats.update(after_release_mib=torch.cuda.memory_allocated() / MIB,
                 prompt_kv_bytes=live_bytes(cache, width),
                 committed_cursor_mib=live_bytes(cache, cache.get_seq_length()) / MIB,
                 compile_s=_now() - started)
    if nvml is not None:
        stats["compile_nvml_peak_mib"] = nvml.peak_bytes / MIB
    return Cursor(cache, tokens, length, stats)
