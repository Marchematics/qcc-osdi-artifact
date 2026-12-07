from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import hashlib
import random
import time
from types import SimpleNamespace

import torch
from transformers import DynamicCache

from runtime._support import MIB
from runtime.lookahead import capture_queries, full_reference_scores, laq_indices
from qcc.preallocated_cache import preallocated_cache_for
from experiments.residual_estimate import Estimate, ForwardStatistics
from experiments.aligned_g1_g2_v15 import score_residual_steps
from experiments.vector_selection import transform

REPLAY_ARMS = {"fullref_attn", "residual", "replay"}
REFERENCE_PROMPT_TAIL = 7


@dataclass
class Cursor:
    cache: object
    tokens: list[int]
    length: int
    stats: dict

    @property
    def next_position(self):
        return self.length + len(self.tokens) - 1


def _now():
    torch.cuda.synchronize()
    return time.perf_counter()


def live_bytes(cache, length=None):
    return sum((x.keys[:, :, :length].numel() + x.values[:, :, :length].numel())
               * x.keys.element_size() for x in cache.layers)


def _gather(dense, rank_layout, length):
    out = DynamicCache()
    for i, (layer, idx) in enumerate(zip(dense.layers, rank_layout)):
        src = layer.keys[:, :, :length]
        v = layer.values[:, :, :length]
        n = idx.shape[0]
        # The expanded sources are zero-copy prompt views.
        gather = idx[..., None].expand(-1, -1, -1, src.shape[-1])
        out.update(src.expand(n, -1, -1, -1).gather(2, gather),
                   v.expand(n, -1, -1, -1).gather(2, gather), i)
    return out


def _prefill(model, ids, obs_size, chunk, reserve, capture_observation):
    length = ids.shape[1]
    cache = preallocated_cache_for(model, length + reserve)
    obs = {}
    hooks = []

    def capture(index):
        def hook(module, args, kw):
            hidden = kw.get("hidden_states", args[0] if args else None)
            combined = hidden if index not in obs else torch.cat((obs[index], hidden), dim=1)
            obs[index] = combined[:, -obs_size:].clone()
        return hook

    if capture_observation:
        for i, layer in enumerate(model.model.layers):
            hooks.append(layer.self_attn.register_forward_pre_hook(capture(i), with_kwargs=True))
    try:
        for start in range(0, length, chunk):
            end = min(length, start + chunk)
            pos = torch.arange(start, end, device=model.device)
            out = model(ids[:, start:end], past_key_values=cache, position_ids=pos[None],
                        logits_to_keep=1, use_cache=True)
        first = out.logits[0, -1].clone()
    finally:
        for hook in hooks:
            hook.remove()
    if cache.get_seq_length() != length or cache.overflowed:
        raise RuntimeError("in-place prefill capacity invariant failed")
    return cache, first, obs


def _step(model, cache, token, position):
    ids = torch.tensor(token, device=model.device, dtype=torch.long).view(-1, 1)
    pos = torch.full_like(ids, position)
    return model(ids, past_key_values=cache, position_ids=pos,
                 logits_to_keep=1, use_cache=True).logits[:, -1]


def advance(model, cursor, cap, eos):
    while len(cursor.tokens) < cap and cursor.tokens[-1] not in eos:
        logits = _step(model, cursor.cache, [cursor.tokens[-1]], cursor.next_position)
        cursor.tokens.append(int(logits.argmax()))
    return cursor.tokens


def _reference(model, dense, first, length, h, eos):
    toks = [int(first.argmax())]
    logits = [first]
    for step in range(h - 1):
        if toks[-1] in eos:
            break
        f = _step(model, dense, [toks[-1]], length + step)[0]
        toks.append(int(f.argmax()))
        logits.append(f)
    if dense.overflowed or dense.get_seq_length() != length + len(toks) - 1:
        raise RuntimeError("reference escaped the preallocated prompt/tail")
    return toks, logits


def _layout_digest(layers):
    data = torch.stack(layers).to(device="cpu", dtype=torch.int32).contiguous().numpy()
    return hashlib.sha256(data.astype("<i4", copy=False).tobytes()).hexdigest()


def _verify(g, model, dense, layouts, first, length, h, eos, ref):
    cache = _gather(dense, layouts, length)
    k = layouts[0].shape[0]
    tokens = [[first] for _ in range(k)]
    alive = [first not in eos] * k
    for step in range(h - 1):
        if not any(alive):
            break
        new = _step(model, cache, [t[-1] for t in tokens], length + step).argmax(-1).tolist()
        for i, tok in enumerate(new):
            if alive[i]:
                tokens[i].append(tok)
                alive[i] = tok not in eos
    matches = [g.c1lib.prefix_agreement(t, ref)[0] for t in tokens]
    winner = max(range(k), key=matches.__getitem__)
    return cache, tokens[winner], winner, matches[winner]


def _clone_winner(cache, dense, winner, width):
    out = DynamicCache()
    for i, (source, full) in enumerate(zip(cache.layers, dense.layers)):
        k = source.keys[winner:winner + 1, :, :width].clone(memory_format=torch.contiguous_format)
        v = source.values[winner:winner + 1, :, :width].clone(memory_format=torch.contiguous_format)
        if (k.untyped_storage().data_ptr() in {source.keys.untyped_storage().data_ptr(), full.keys.untyped_storage().data_ptr()}
                or v.untyped_storage().data_ptr() in {source.values.untyped_storage().data_ptr(), full.values.untyped_storage().data_ptr()}):
            raise RuntimeError("winner aliases dense or batched candidates")
        if k.untyped_storage().nbytes() + v.untyped_storage().nbytes() != (k.numel() + v.numel()) * k.element_size():
            raise RuntimeError("winner storage is wider than its live view")
        out.update(k, v, i)
    return out


def _replay_rank(model, dense, selections, ref, logits, length, chunk=32):
    n = len(ref) - 1
    logits = torch.stack(logits[1:]).float()
    f, support = logits.topk(min(128, logits.shape[-1]), dim=-1)
    log_p = f.log_softmax(-1)
    p = log_p.exp()
    ids = torch.tensor(ref[:n], device=model.device).view(1, n)
    pos = torch.arange(length, length + n, device=model.device).view(1, n)
    rank = []
    for a in range(0, len(selections[0]), chunk):
        cache = _gather(dense, [x[a:a + chunk] for x in selections], length)
        b = len(selections[0][a:a + chunk])
        out = model(ids.expand(b, -1), position_ids=pos.expand(b, -1),
                    past_key_values=cache, use_cache=False).logits
        lp = out.gather(-1, support.expand(b, -1, -1)).float().log_softmax(-1)
        rank.extend((p * (log_p - lp)).sum(-1).clamp_min(0).mean(-1).tolist())
        del out, lp, cache
    return rank


def _propose(g, model, tokenizer, case, ids, width, args, cfg, scores, transformed, static, anchors, forced):
    length = ids.shape[1]
    pins = g.c1lib.pinned_context(anchors, forced, length, width)
    room = max(0, width - len(pins))
    sizes = [int(x) for x in args.plan_page_sizes if 0 < int(x) <= room] or [max(1, min(16, room))]
    c1 = SimpleNamespace(plans=64, replay_suffix=args.replay_suffix,
                         page_score_quantum=args.page_score_quantum, plan_page_sizes=sizes)
    seed = int.from_bytes(hashlib.sha256(
        f"{args.seed}|{case['task']}|{case['record']['_id']}".encode()).digest()[:8], "big")
    base_union = torch.zeros(length, device=model.device, dtype=torch.bool)
    for row in static:
        base_union[row.flatten()] = True
    proposals = g.c1lib.build_plan_pages(
        case["ctx"]["prompt_text"], ids, scores, tokenizer, cfg, c1, random.Random(seed),
        anchors, forced, base_union, page_sizes=sizes)
    extras = [p["positions"] for p in proposals]
    tops = [torch.topk(x, width, dim=-1).indices for x in transformed]
    candidates, _, _, _, dropped = g.c1lib.fast_reselect_batch(
        transformed, tops, width, length, anchors, extras, model.device, forced=forced)
    if len(proposals) != 64 or any(dropped):
        raise RuntimeError("invalid paired proposal pool")
    return candidates


@torch.inference_mode()
def compile_cursor(g, model, tokenizer, case, args, cfg, mode, width, eos, *,
                   cap=None, on_first=None, nvml=None, offline_dense_cap=False):
    cap = case["cap"] if cap is None else cap
    use_ref = mode in REPLAY_ARMS
    h = min(8, cap)
    ids = case["ctx"]["ids"].to(model.device)
    length = ids.shape[1]
    target = length if mode == "full" else min(length, width)
    can_ref = use_ref and length > args.replay_suffix and 1 < h and target < length
    stats = dict(prefill_s=0.0, ref_or_draft_s=0.0, select_s=0.0, rank_s=0.0, verify_s=0.0,
                 static_prefix_s=0.0, proposal_s=0.0, search_invoked=False, accepted=False,
                 base_matches=None, win_matches=None, layout_digest_checks_executed=0,
                 layout_digest_checks_passed=0, layout_digest_ok=None,
                 winner_storage_exclusive_ok=None, reference_appended=0,
                 rank_peak_mib=None, verify_peak_mib=None)
    t0 = _now()
    torch.cuda.reset_peak_memory_stats()
    stats["model_idle_mib"] = torch.cuda.memory_allocated() / MIB
    if nvml is not None:
        nvml.reset_peak()
    fstats = ForwardStatistics(model).start() if can_ref and mode == "residual" else None
    try:
        dense, first, obs = _prefill(
            model, ids, cfg.observation_window, cfg.prefill_chunk,
            (cap - 1 if offline_dense_cap and mode == "full" else
             min(REFERENCE_PROMPT_TAIL, h - 1) if can_ref else 0), mode != "full")
        first_token = int(first.argmax())
        tp = _now()
        if on_first is not None:
            on_first(first_token, tp)
        stats["prefill_s"] = tp - t0
        stats["after_prefill_mib"] = torch.cuda.memory_allocated() / MIB
        stats["prefill_peak_mib"] = torch.cuda.max_memory_allocated() / MIB
        tok = [first_token]
        if mode == "full":
            cache = dense
        elif mode in {"snapkv", "laqpp"}:
            index = g.snapkv_gqa_indices(model, obs, dense, length, capacity=target,
                                         window=args.snapkv_window, kernel=args.snapkv_kernel,
                                         pooling=args.snapkv_pooling, aggregate=args.snapkv_gqa_aggregate)
            cache = _gather(dense, [x[None] for x in index], length)
            stage = _now()
            stats["select_s"] = stage - tp
            stats["stage1_snap_s"] = stage - tp
            if mode == "laqpp" and target < length:
                draft = Cursor(cache, tok.copy(), length, {})
                with capture_queries(model) as query:
                    # Eight query-producing decode steps. Stop before processing EOS.
                    advance(model, draft, min(8, cap) + 1, eos)
                del draft, cache
                ts = _now()
                stats["ref_or_draft_s"] = ts - stage
                stats["pseudo_gen_s"] = ts - stage
                index = laq_indices(g, model, dense, obs, query, length, target)
                cache = _gather(dense, [x[None] for x in index], length)
                stats["laq_rescore_gather_s"] = _now() - ts
                stats["select_s"] += stats["laq_rescore_gather_s"]
        elif mode == "static" or use_ref:
            if fstats is not None:
                fstats.phase = None
            scores = g.observation_scores(model, obs, dense, length, cfg)
            anchors = g.lexical_anchors(tokenizer, case["ctx"]["prompt_text"], cfg)
            forced = g._forced_positions(length, cfg)
            approx = [transform(x, length, cfg) for x in scores]
            from experiments.g1_g2_mechanism_frontier_v14 import select_uniform_indices
            static = select_uniform_indices(approx, target, anchors, forced)
            cache = _gather(dense, [x[None] for x in static], length)
            ts = _now()
            stats["select_s"] = ts - tp
            if can_ref:
                key_addresses = [(x.keys.data_ptr(), x.values.data_ptr()) for x in dense.layers]
                if fstats is not None:
                    fstats.phase = "reference"
                with capture_queries(model) if mode == "fullref_attn" else nullcontext() as qref:
                    ref, ref_logits = _reference(model, dense, first, length, h, eos)
                if fstats is not None:
                    fstats.stop()
                if key_addresses != [(x.keys.data_ptr(), x.values.data_ptr()) for x in dense.layers]:
                    raise RuntimeError("reference reallocated prompt KV")
                stats["reference_appended"] = len(ref) - 1
                tr = _now()
                stats["ref_or_draft_s"] = tr - ts
                stats["after_ref_inplace_mib"] = torch.cuda.memory_allocated() / MIB
                stats["reference_peak_mib"] = torch.cuda.max_memory_allocated() / MIB
                base = Cursor(cache, tok, length, {})
                advance(model, base, h, eos)
                base_m, ref_n = g.c1lib.prefix_agreement(tok, ref)
                tb = _now()
                stats["static_prefix_s"] = tb - tr
                stats["base_matches"] = stats["win_matches"] = base_m
                if base_m < ref_n:
                    stats["search_invoked"] = True
                    layout = _propose(g, model, tokenizer, case, ids, target, args, cfg,
                                      scores, approx, static, anchors, forced)
                    tprop = _now()
                    stats["proposal_s"] = tprop - tb
                    stats["selection_peak_mib"] = max(stats.get("selection_peak_mib", 0.0), torch.cuda.max_memory_allocated() / MIB)
                    torch.cuda.reset_peak_memory_stats()
                    if mode == "replay":
                        rank = _replay_rank(model, dense, layout, ref, ref_logits, length)
                    elif mode == "residual":
                        est = Estimate(g, model, dense, fstats, ref_logits, length)
                        rank = score_residual_steps(est, layout, skip_step0=True)
                        del est
                    else:
                        rank = full_reference_scores(model, dense, qref, layout, length)
                    sorted_ids = sorted(range(len(rank)), key=lambda i: (rank[i], i))[:4]
                    digests = [_layout_digest([x[idx] for x in layout]) for idx in sorted_ids]
                    tk = _now()
                    stats["rank_s"] = tk - tprop
                    stats["rank_peak_mib"] = torch.cuda.max_memory_allocated() / MIB
                    stats["selection_peak_mib"] = max(stats.get("selection_peak_mib", 0.0), torch.cuda.max_memory_allocated() / MIB)
                    torch.cuda.reset_peak_memory_stats()
                    # Materialize the verification layout independently of the scorer's gather.
                    stacked = [x[sorted_ids].contiguous() for x in layout]
                    verify_digests = [_layout_digest([x[j] for x in stacked]) for j in range(len(sorted_ids))]
                    if digests != verify_digests:
                        raise RuntimeError("ranking and verification index digest differed")
                    stats.update(layout_digest_checks_executed=len(sorted_ids),
                                 layout_digest_checks_passed=len(sorted_ids), layout_digest_ok=True)
                    batched, toks, winner, matches = _verify(
                        g, model, dense, stacked, first_token, length, h, eos, ref)
                    if matches > base_m:
                        cache = _clone_winner(batched, dense, winner, target + len(toks) - 1)
                        tok = toks
                        stats.update(accepted=True, win_matches=matches, winner_storage_exclusive_ok=True)
                    del batched, stacked, layout
                    del base
                    stats["verify_s"] = _now() - tk
                    stats["verify_peak_mib"] = torch.cuda.max_memory_allocated() / MIB
        else:
            raise ValueError(mode)
    finally:
        if fstats is not None:
            fstats.stop()
    del dense, obs
    stats["completion_peak_mib"] = torch.cuda.max_memory_allocated() / MIB
    stats["after_release_mib"] = torch.cuda.memory_allocated() / MIB
    stats["prompt_kv_bytes"] = live_bytes(cache, target)
    stats["committed_cursor_mib"] = live_bytes(cache, cache.get_seq_length()) / MIB
    if nvml is not None:
        stats["compile_nvml_peak_mib"] = nvml.peak_bytes / MIB
    stats["compile_s"] = _now() - t0
    return Cursor(cache, tok, length, stats)
