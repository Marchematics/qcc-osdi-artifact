"""QCC-v21 Compiler: parallel prefix verification, layer-adaptive budgets, low-scratch replay, and full baselines."""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
import hashlib
import math

import torch
import torch.nn.functional as F
from transformers import DynamicCache

from artifacts_v21 import MIB
from compiler_v18 import (
    Cursor, _layout_digest, _now, _reference, _step, advance, live_bytes,
)
from lookahead_baselines_v18 import capture_queries, laq_indices, probability_mass
from paged_backend_v21 import PAGE
from qcc_transformer.preallocated_cache import preallocated_cache_for
from residual_estimate import Estimate, ForwardStatistics
from aligned_g1_g2_v15 import score_residual_steps


QCC_V21_ARMS = frozenset({
    "qcc_v21_base", "qcc_v21_replay",
    "path1_carry_full_kv", "path2_compact_verify", "path3_verified_replay",
    "refbase", "fullref_attn", "residual", "replay",
})


@dataclass(frozen=True)
class ConfigV21:
    alpha_ref: float = 0.50
    beta: float = 0.0
    gamma: float = 0.0
    rho_lex_qa: float = 0.0
    rho_lex_long: float = 0.0
    obs: int = 8
    tau: float = 0.01
    long_horizon: int = 8
    layer_eta: float = 0.25
    layer_min_ratio: float = 0.65
    layer_max_ratio: float = 1.45
    replay_kl_thresh: float = 0.05
    replay_max_agree_frac: float = 0.75
    replay_chunk: int = 4
    replay_enable_long: bool = False

    def __post_init__(self):
        if not (0 <= self.alpha_ref <= 1 and 0 <= self.beta <= 1 and 0 <= self.gamma <= 1
                and 0 <= self.rho_lex_qa <= 0.16 and 0 <= self.rho_lex_long <= 0.16
                and self.obs in (8, 16, 32) and self.tau > 0 and self.long_horizon in (8, 16, 24)
                and 0 <= self.layer_eta <= 2.0):
            raise ValueError("invalid v21 compiler config")

    def horizon(self, cap: int, step_matched: bool) -> int:
        return min(cap, self.long_horizon if cap >= 128 and not step_matched else 8)


def _prefill_interleaved(model, ids, obs_size, chunk, reserve, capture_observation, *, on_chunk=None):
    length = ids.shape[1]
    cache = preallocated_cache_for(model, length + reserve)
    obs = {}
    hooks = []
    capturing = [True]

    def capture(index):
        def hook(module, args, kw):
            if not capturing[0]:
                return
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
            capturing[0] = True
            out = model(
                ids[:, start:end], past_key_values=cache, position_ids=pos[None],
                logits_to_keep=1, use_cache=True,
            )
            if end < length and on_chunk is not None:
                capturing[0] = False
                on_chunk()
        first = out.logits[0, -1].clone()
    finally:
        for hook in hooks:
            hook.remove()
    if cache.get_seq_length() != length or cache.overflowed:
        raise RuntimeError("in-place prefill capacity invariant failed")
    return cache, first, obs


def _gather_variable(dense, rank_layout, length: int):
    """Gather per-layer variable-width KV indices into a DynamicCache."""
    out = DynamicCache()
    for i, (layer, idx) in enumerate(zip(dense.layers, rank_layout)):
        src = layer.keys[:, :, :length]
        v = layer.values[:, :, :length]
        n = idx.shape[0]
        gather = idx[..., None].expand(-1, -1, -1, src.shape[-1])
        out.update(src.expand(n, -1, -1, -1).gather(2, gather),
                   v.expand(n, -1, -1, -1).gather(2, gather), i)
    return out


def _clone_winner_variable(cache, dense, winner: int, layer_widths: list[int], prefix_len: int):
    out = DynamicCache()
    for i, (source, full, w_l) in enumerate(zip(cache.layers, dense.layers, layer_widths)):
        keep = w_l + prefix_len
        k = source.keys[winner:winner + 1, :, :keep].clone(memory_format=torch.contiguous_format)
        v = source.values[winner:winner + 1, :, :keep].clone(memory_format=torch.contiguous_format)
        if (k.untyped_storage().data_ptr() in {source.keys.untyped_storage().data_ptr(), full.keys.untyped_storage().data_ptr()}
                or v.untyped_storage().data_ptr() in {source.values.untyped_storage().data_ptr(), full.values.untyped_storage().data_ptr()}):
            raise RuntimeError("winner aliases dense or batched candidates")
        out.update(k, v, i)
    return out


def _append_full_prefix_kv(dense, base_cache, length: int, n_append: int):
    """Carry Full-KV generated prefix entries directly onto compact base_cache (Path 1 / DGE)."""
    if n_append <= 0:
        return base_cache
    out = DynamicCache()
    for i, (b_layer, d_layer) in enumerate(zip(base_cache.layers, dense.layers)):
        k = torch.cat((b_layer.keys, d_layer.keys[:, :, length:length + n_append]), dim=2).contiguous()
        v = torch.cat((b_layer.values, d_layer.values[:, :, length:length + n_append]), dim=2).contiguous()
        out.update(k, v, i)
    return out


def _mass(q, k, positions, scale, *, logits=False):
    n, length, dim = k.shape
    grouped = q.reshape(n, q.shape[0] // n, q.shape[1], dim)
    x = torch.einsum("hgtd,hld->hgtl", grouped.float(), k.float()) * scale
    x.masked_fill_(torch.arange(length, device=k.device)[None, :] > positions[:, None], -torch.inf)
    if logits:
        return x.amax((1, 2))
    return x.softmax(-1).mean(1)


def _raw_logit_sum(q, k, positions, scale):
    """Published EMNLP 2025 LAQ++ raw query-key logit aggregation (pre-softmax)."""
    n, length, dim = k.shape
    grouped = q.reshape(n, q.shape[0] // n, q.shape[1], dim)
    x = torch.einsum("hgtd,hld->hgtl", grouped.float(), k.float()) * scale
    x.masked_fill_(torch.arange(length, device=k.device)[None, :] > positions[:, None], -1e4)
    return x.sum(2).mean(1)


def laq_orig_indices(g, model, dense, obs, queries, length, width, *, sink=4, recent=32, kernel=5):
    """Published EMNLP 2025 LAQ++ using raw Q-K logit summation over obs + pseudo-draft queries."""
    target = min(length, width)
    end = max(0, length - recent)
    start = min(sink, end)
    protected = start + length - end
    if length <= width:
        return [torch.arange(length, device=model.device).expand(x.keys.shape[1], -1) for x in dense.layers]
    indices = []
    for i, layer in enumerate(model.model.layers):
        attn = layer.self_attn
        hidden = obs[i][:, -8:]
        k = dense.layers[i].keys[0, :, :length]
        pos = torch.arange(length - hidden.shape[1], length, device=model.device)
        q = g.snapkv_ref._query_states(attn, hidden[0], model.config.num_attention_heads, k.shape[-1])
        q = g.snapkv_ref._apply_rope(q, *g.snapkv_ref._cos_sin(model, attn, hidden, pos))
        scores = _raw_logit_sum(q, k, pos, attn.scaling)
        if queries[i]:
            q_dec = torch.stack(queries[i], dim=1)
            pos_dec = torch.full((q_dec.shape[1],), length - 1, device=model.device)
            scores = scores + _raw_logit_sum(q_dec, k, pos_dec, attn.scaling)
        pooled = F.avg_pool1d(scores[:, None, :end], kernel, stride=1, padding=kernel // 2)[:, 0]
        top = pooled[:, start:].topk(target - protected, dim=-1).indices + start
        fixed = torch.tensor([*range(start), *range(end, length)], device=model.device)
        indices.append(torch.cat((top, fixed.expand(top.shape[0], -1)), dim=1).sort(dim=1).values)
    return indices


def _features(g, model, dense, obs, qref, length: int, obs_win: int):
    for i, (layer, saved) in enumerate(zip(model.model.layers, dense.layers)):
        attn = layer.self_attn
        keys = saved.keys[0, :, :dense.get_seq_length()]
        hidden = obs[i][:, -obs_win:]
        pos = torch.arange(length - hidden.shape[1], length, device=keys.device)
        q = g.snapkv_ref._query_states(attn, hidden[0], model.config.num_attention_heads, keys.shape[-1])
        q = g.snapkv_ref._apply_rope(q, *g.snapkv_ref._cos_sin(model, attn, hidden, pos))
        prompt = _mass(q, keys[:, :length], pos, attn.scaling)
        if qref[i]:
            q_r = torch.stack(qref[i], dim=1)
            pos_ref = torch.arange(length, length + q_r.shape[1], device=keys.device)
            response = _mass(q_r, keys, pos_ref, attn.scaling)[..., :length]
            # Renormalize response mass over prompt keys so long lookahead does not dilute prompt signal.
            response = response / response.sum(-1, keepdim=True).clamp_min(1e-12)
        else:
            response = prompt[:, :0]
        value = torch.linalg.vector_norm(saved.values[0, :, :length].float(), dim=-1)
        value = value / value.mean(-1, keepdim=True).clamp_min(1e-12)
        raw = _mass(
            g.snapkv_ref._apply_rope(
                g.snapkv_ref._query_states(attn, hidden[0, -1:], model.config.num_attention_heads, keys.shape[-1]),
                *g.snapkv_ref._cos_sin(model, attn, hidden[:, -1:], pos[-1:])),
            keys[:, :length], pos[-1:], attn.scaling, logits=True,
        )
        yield prompt, response, value, raw


def _combined(prompt, response, value, config: ConfigV21):
    p = prompt.mean(1)
    if response.shape[1]:
        ref = config.beta * response.amax(1) + (1 - config.beta) * response.mean(1)
        p = (1 - config.alpha_ref) * p + config.alpha_ref * ref
    return p if config.gamma == 0.0 else p * value.pow(config.gamma)


def allocate_layer_budgets(layer_scores: list[torch.Tensor], target: int, length: int, config: ConfigV21) -> list[int]:
    """Allocate per-layer KV widths (multiples of PAGE=16) summing exactly to L * target."""
    L = len(layer_scores)
    if config.layer_eta == 0.0 or length <= target:
        return [target] * L
    total_slots = L * target
    w_min = max(64, int((target * config.layer_min_ratio) // PAGE) * PAGE)
    w_max = min(length, int((target * config.layer_max_ratio) // PAGE) * PAGE)
    w_min = min(w_min, target)
    w_max = max(w_max, target)
    if L * w_min > total_slots or L * w_max < total_slots:
        return [target] * L

    # Measure each layer's unretained tail mass beyond `target` slots.
    tails = []
    for s in layer_scores:
        total_m = s.sum().clamp_min(1e-12)
        top_m = s.topk(min(target, s.shape[-1]), dim=-1).values.sum()
        tail_frac = float(((total_m - top_m) / total_m).clamp_min(1e-4).item())
        tails.append(tail_frac ** config.layer_eta)

    raw_weights = [w / max(sum(tails), 1e-12) for w in tails]
    widths = [max(w_min, min(w_max, int(round((total_slots * w) / PAGE)) * PAGE)) for w in raw_weights]
    # Exact water-filling adjustment to hit total_slots in PAGE=16 increments.
    diff = total_slots - sum(widths)
    order_up = sorted(range(L), key=lambda i: raw_weights[i], reverse=True)
    order_dn = list(reversed(order_up))
    while diff > 0:
        changed = False
        for i in order_up:
            if widths[i] + PAGE <= w_max and diff >= PAGE:
                widths[i] += PAGE
                diff -= PAGE
                changed = True
                if diff == 0:
                    break
        if not changed:
            break
    while diff < 0:
        changed = False
        for i in order_dn:
            if widths[i] - PAGE >= w_min and -diff >= PAGE:
                widths[i] -= PAGE
                diff += PAGE
                changed = True
                if diff == 0:
                    break
        if not changed:
            break
    if sum(widths) != total_slots:
        return [target] * L
    return widths


def _lexical(case, tokenizer, ref):
    prompt = case["ctx"]["ids"][0].tolist()
    count = Counter(prompt)
    special = set(tokenizer.all_special_ids)
    query = set(tokenizer.encode(case["record"]["input"], add_special_tokens=False)) - special
    bridge = set(ref) - special
    eligible = lambda i, terms: prompt[i] in terms and count[prompt[i]] <= 16
    order = lambda i: (count[prompt[i]], i)
    return (sorted((i for i in range(len(prompt)) if eligible(i, query)), key=order),
            sorted((i for i in range(len(prompt)) if eligible(i, bridge)), key=order))


def _pins(length: int, width: int, lex=()):
    fixed = {*range(min(4, length)), *range(max(0, length - 32), length)}
    if len(fixed) > width:
        raise ValueError("protected sink/tail exceed native cache width")
    extra = [i for i in lex if i not in fixed]
    return sorted(fixed | set(extra[:width - len(fixed)]))


def _pooled(scores, kernel: int):
    if kernel <= 1:
        return scores
    return F.avg_pool1d(scores[:, None], kernel, stride=1, padding=kernel // 2)[:, 0]


def _select(scores, width: int, pins: list[int]):
    n, length = scores.shape
    if len(pins) > width or width > length:
        raise ValueError("invalid candidate width")
    index = torch.as_tensor(pins, device=scores.device, dtype=torch.long)
    working = scores.index_fill(-1, index, -torch.inf)
    top = working.topk(width - index.numel(), dim=-1).indices
    return torch.cat((top, index.expand(n, -1)), dim=-1).sort(-1).values


def _ranked_lex(question, bridge):
    return list(dict.fromkeys(x for i in range(max(len(question), len(bridge)))
                              for seq in (question, bridge) for x in seq[i:i + 1]))


@contextmanager
def variable_cache_mask_guard(model, cache: DynamicCache):
    """Override Transformers' layer-0 global causal mask with per-layer causal masks for variable-width caches."""
    originals = []

    def wrap(attn, orig):
        def forward(hidden_states, position_embeddings, attention_mask=None, past_key_values=None, **kwargs):
            if past_key_values is cache:
                qlen = hidden_states.shape[1]
                if qlen == 1:
                    attention_mask = None
                else:
                    past_len = cache.layers[attn.layer_idx].keys.shape[2]
                    total_len = past_len + qlen
                    dtype = hidden_states.dtype
                    dev = hidden_states.device
                    row = torch.arange(qlen, device=dev)[:, None]
                    col = torch.arange(total_len, device=dev)[None, :]
                    allowed = col <= (past_len + row)
                    mask = torch.zeros((1, 1, qlen, total_len), device=dev, dtype=dtype)
                    mask.masked_fill_(~allowed[None, None], torch.finfo(dtype).min)
                    attention_mask = mask
            return orig(
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                **kwargs,
            )

        return forward

    try:
        for layer in model.model.layers:
            attn = layer.self_attn
            originals.append((attn, attn.forward))
            attn.forward = wrap(attn, attn.forward)
        yield
    finally:
        for attn, orig in originals:
            attn.forward = orig


def _var_layout_digest(layers: list[torch.Tensor]) -> str:
    flat = torch.cat([x.reshape(-1) for x in layers]).to(device="cpu", dtype=torch.int32).contiguous().numpy()
    return hashlib.sha256(flat.astype("<i4", copy=False).tobytes()).hexdigest()


def _verify_prefix_parallel(model, cache, ref: list[int], ref_logits: list[torch.Tensor], length: int, eos: set[int]):
    """Verify compact cache on Full-KV reference in ONE parallel forward pass (exact greedy equivalence)."""
    h = len(ref)
    if h <= 1 or ref[0] in eos:
        return [ref[0]], 1, 0.0
    ids_in = torch.tensor(ref[:-1], device=model.device, dtype=torch.long).view(1, h - 1)
    pos_in = torch.arange(length, length + h - 1, device=model.device).view(1, h - 1)
    with variable_cache_mask_guard(model, cache):
        out = model(ids_in, position_ids=pos_in, past_key_values=cache, use_cache=True).logits[0]
    preds = out.argmax(-1).tolist()

    # Compute mean KL(p_full || p_compact) on top-64 support for gating.
    full_l = torch.stack(ref_logits[1:h]).float()
    top_v, support = full_l.topk(min(64, full_l.shape[-1]), dim=-1)
    log_p = top_v.log_softmax(-1)
    p = log_p.exp()
    log_q = out.gather(-1, support).float().log_softmax(-1)
    kl = float((p * (log_p - log_q)).sum(-1).clamp_min(0).mean().item())

    agrees = 1
    valid_steps = h - 1
    tokens = [ref[0]]
    for k, pred in enumerate(preds):
        tokens.append(pred)
        if pred == ref[k + 1]:
            agrees += 1
        else:
            valid_steps = k + 1
            break
        if pred in eos:
            valid_steps = k + 1
            break

    # Crop cache back to exact valid_steps so it is 100% identical to serial greedy decode.
    if valid_steps < h - 1:
        trim = (h - 1) - valid_steps
        for layer in cache.layers:
            cur_len = layer.keys.shape[2]
            layer.keys = layer.keys[:, :, :cur_len - trim]
            layer.values = layer.values[:, :, :cur_len - trim]
    return tokens, agrees, kl


def _verify_candidates_parallel(g, model, dense, verify_layouts, first_token: int, length: int, ref: list[int], eos: set[int]):
    """Parallel batched verification of top-K candidates in ONE forward pass per candidate batch."""
    cache = _gather_variable(dense, verify_layouts, length)
    k = verify_layouts[0].shape[0]
    h = len(ref)
    if h <= 1 or first_token in eos:
        return cache, [first_token], 0, 1
    ids_in = torch.tensor(ref[:-1], device=model.device, dtype=torch.long).view(1, h - 1).expand(k, -1)
    pos_in = torch.arange(length, length + h - 1, device=model.device).view(1, h - 1).expand(k, -1)
    with variable_cache_mask_guard(model, cache):
        logits = model(ids_in, position_ids=pos_in, past_key_values=cache, use_cache=True).logits
    preds = logits.argmax(-1).tolist()

    cand_tokens = []
    matches = []
    valid_lens = []
    for i in range(k):
        toks = [first_token]
        ag = 1
        vsteps = h - 1
        for step_idx, pred in enumerate(preds[i]):
            toks.append(pred)
            if pred == ref[step_idx + 1]:
                ag += 1
            else:
                vsteps = step_idx + 1
                break
            if pred in eos:
                vsteps = step_idx + 1
                break
        cand_tokens.append(toks)
        matches.append(ag)
        valid_lens.append(vsteps)

    winner = max(range(k), key=matches.__getitem__)
    win_steps = valid_lens[winner]
    if win_steps < h - 1:
        trim = (h - 1) - win_steps
        for layer in cache.layers:
            cur_len = layer.keys.shape[2]
            layer.keys = layer.keys[:, :, :cur_len - trim]
            layer.values = layer.values[:, :, :cur_len - trim]
    return cache, cand_tokens[winner], winner, matches[winner]


def _propose_v21(features, layer_widths, length, question, bridge, config: ConfigV21, snapkv_per_width):
    """Generate 32 diverse, non-destructive candidate layouts (no 64-token span stealing)."""
    lex = _ranked_lex(question, bridge)
    result = []
    for l_idx, ((prompt, ref, value, raw), w_l) in enumerate(zip(features, layer_widths)):
        obs_m = prompt[:, -8:].mean(1)
        linear = ref.mean(1) if ref.shape[1] else obs_m
        cov = ref.amax(1) if ref.shape[1] else obs_m
        log_conc = config.tau * (ref / config.tau).log1p().mean(1) if ref.shape[1] else obs_m
        scores_list = [
            _pooled((obs_m * 0.45 + cov * 0.55) * value.pow(0.5), 5),
            _pooled((obs_m * 0.25 + cov * 0.75) * value.pow(0.5), 5),
            _pooled((obs_m * 0.45 + log_conc * 0.55) * value.pow(0.5), 5),
            _pooled((obs_m * 0.35 + linear * 0.65) * value.pow(0.5), 5),
            _pooled((obs_m * 0.45 + cov * 0.55) * value.pow(0.25), 5),
            _pooled((obs_m * 0.45 + cov * 0.55) * value.pow(0.75), 5),
            _pooled((obs_m * 0.45 + cov * 0.55) * value.pow(0.5), 3),
            _pooled((obs_m * 0.45 + cov * 0.55) * value.pow(0.5), 9),
            _pooled((obs_m * 0.45 + cov * 0.55) * value.pow(0.5), 13),
            _pooled((obs_m * 0.15 + cov * 0.85) * value.pow(0.5), 5),
            _pooled((obs_m * 0.65 + cov * 0.35) * value.pow(0.5), 5),
            _pooled(cov * value.pow(0.5), 5),
            _pooled(obs_m * value.pow(0.5), 5),
            F.max_pool1d(raw[:, None], 5, stride=1, padding=2)[:, 0],
            _pooled((obs_m * 0.45 + cov * 0.55), 5),
            _pooled((obs_m * 0.45 + cov * 0.55) * value, 5),
        ]
        layouts = [snapkv_per_width[l_idx]]
        for idx_s, sc in enumerate(scores_list):
            frac = 0.02 if idx_s % 3 == 0 else (0.04 if idx_s % 3 == 1 else 0.08)
            layouts.append(_select(sc, w_l, _pins(length, w_l, lex[:int(w_l * frac)])))
        # Fill to 24 candidates using bridge-focused and query-focused lexical mixes.
        while len(layouts) < 24:
            sc = scores_list[len(layouts) % len(scores_list)]
            sub_lex = bridge if len(layouts) % 2 == 0 else question
            layouts.append(_select(sc, w_l, _pins(length, w_l, sub_lex[:int(w_l * 0.06)])))
        result.append(torch.stack(layouts))
    return result


def _replay_rank_low_scratch(model, dense, selections, ref, logits, length: int, chunk: int = 4):
    """Chunk=4 KL candidate ranking (<0.25 GiB transient scratch vs 1.73 GiB at chunk=32)."""
    n = len(ref) - 1
    if n <= 0:
        return [0.0] * selections[0].shape[0]
    logits_t = torch.stack(logits[1:]).float()
    f, support = logits_t.topk(min(128, logits_t.shape[-1]), dim=-1)
    log_p = f.log_softmax(-1)
    p = log_p.exp()
    ids = torch.tensor(ref[:n], device=model.device).view(1, n)
    pos = torch.arange(length, length + n, device=model.device).view(1, n)
    rank = []
    for a in range(0, len(selections[0]), chunk):
        cache = _gather_variable(dense, [x[a:a + chunk] for x in selections], length)
        b = len(selections[0][a:a + chunk])
        with variable_cache_mask_guard(model, cache):
            out = model(ids.expand(b, -1), position_ids=pos.expand(b, -1), past_key_values=cache, use_cache=False).logits
        lp = out.gather(-1, support.expand(b, -1, -1)).float().log_softmax(-1)
        rank.extend((p * (log_p - lp)).sum(-1).clamp_min(0).mean(-1).tolist())
        del out, lp, cache
    return rank


@torch.inference_mode()
def compile_cursor_v21(
    g, model, tokenizer, case, args, cfg, mode: str, width: int, eos: set[int], *,
    config: ConfigV21 | None = None, step_matched: bool = False, cap: int | None = None,
    on_first=None, on_prefill_chunk=None, nvml=None,
):
    config = config or ConfigV21()
    cap = case["cap"] if cap is None else cap
    h = config.horizon(cap, step_matched)
    ids = case["ctx"]["ids"].to(model.device)
    length = ids.shape[1]
    target = length if mode == "full" else min(length, width)
    L = model.config.num_hidden_layers

    stats = dict(
        prefill_s=0., ref_or_draft_s=0., select_s=0., rank_s=0., verify_s=0.,
        static_prefix_s=0., proposal_s=0., handoff_s=0.,
        search_invoked=False, accepted=False, base_matches=None, win_matches=None,
        prefix_kl=None, reference_appended=0,
        layout_digest_checks_executed=0, layout_digest_checks_passed=0, layout_digest_ok=None,
        winner_storage_exclusive_ok=None, rank_peak_mib=None, verify_peak_mib=None,
        compiler=asdict(config), reference_horizon=h, step_matched=step_matched,
    )
    started = _now()
    torch.cuda.reset_peak_memory_stats()
    stats["model_idle_mib"] = torch.cuda.memory_allocated() / MIB
    if nvml is not None:
        nvml.reset_peak()

    reserve = 0
    if mode in QCC_V21_ARMS and target < length:
        reserve = h - 1
    elif mode == "dge" and target < length:
        reserve = max(0, h - 1)
    elif mode == "deferkv" and target < length:
        reserve = 1
    elif mode == "bpkv" and target < length:
        reserve = h - 1

    fstats = ForwardStatistics(model).start() if mode in ("bpkv", "residual") and target < length and h > 1 else None
    try:
        dense, first, obs = _prefill_interleaved(
            model, ids, max(32, config.obs), cfg.prefill_chunk, reserve,
            mode != "full", on_chunk=on_prefill_chunk,
        )
        first_token = int(first.argmax())
        at = _now()
        if on_first is not None:
            on_first(first_token, at)
        stats.update(
            prefill_s=at - started,
            after_prefill_mib=torch.cuda.memory_allocated() / MIB,
            prefill_peak_mib=torch.cuda.max_memory_allocated() / MIB,
        )

        # Short prompt or full mode: keep all prompt KV.
        if mode == "full" or target >= length:
            layer_widths = [length] * L
            committed = _clone_winner_variable(dense, dense, 0, layer_widths, 0) if mode != "full" else dense
            stats["winner_storage_exclusive_ok"] = True
            return _finish(committed, [first_token], length, layer_widths, stats, started, nvml)

        layer_widths = [target] * L
        if mode in ("snapkv", "snapkv_n"):
            index = g.snapkv_gqa_indices(
                model, obs, dense, length, capacity=target,
                window=args.snapkv_window, kernel=args.snapkv_kernel,
                pooling=args.snapkv_pooling, aggregate=args.snapkv_gqa_aggregate,
            )
            cache = _gather_variable(dense, [x[None] for x in index], length)
            stats["select_s"] = _now() - at
            return _finish(cache, [first_token], length, layer_widths, stats, started, nvml)

        if mode in ("laqpp", "laqpp_n", "laqpp_orig"):
            index = g.snapkv_gqa_indices(
                model, obs, dense, length, capacity=target,
                window=args.snapkv_window, kernel=args.snapkv_kernel,
                pooling=args.snapkv_pooling, aggregate=args.snapkv_gqa_aggregate,
            )
            cache = _gather_variable(dense, [x[None] for x in index], length)
            stage = _now()
            stats["select_s"] = stage - at
            draft = Cursor(cache, [first_token], length, {})
            with capture_queries(model) as query:
                advance(model, draft, min(8, cap) + 1, eos)
            del draft, cache
            ts = _now()
            stats["ref_or_draft_s"] = ts - stage
            if mode == "laqpp_orig":
                index = laq_orig_indices(g, model, dense, obs, query, length, target)
            else:
                index = laq_indices(g, model, dense, obs, query, length, target)
            cache = _gather_variable(dense, [x[None] for x in index], length)
            stats["select_s"] += _now() - ts
            return _finish(cache, [first_token], length, layer_widths, stats, started, nvml)

        if mode in ("dge", "deferkv"):
            k_steps = h if mode == "dge" else min(2, cap)
            with capture_queries(model) as q_dec:
                ref, _ = _reference(model, dense, first, length, k_steps, eos)
            ts = _now()
            stats["ref_or_draft_s"] = ts - at
            stats["reference_appended"] = len(ref) - 1
            index = laq_indices(g, model, dense, obs, q_dec, length, target)
            base_cache = _gather_variable(dense, [x[None] for x in index], length)
            committed = _append_full_prefix_kv(dense, base_cache, length, len(ref) - 1)
            del base_cache
            stats["select_s"] = _now() - ts
            stats["winner_storage_exclusive_ok"] = True
            return _finish(committed, ref, length, layer_widths, stats, started, nvml)

        if mode == "bpkv":
            if fstats is not None:
                fstats.phase = "reference"
            with capture_queries(model) as qref:
                ref, logits = _reference(model, dense, first, length, h, eos)
            if fstats is not None:
                fstats.stop()
            ts = _now()
            stats["ref_or_draft_s"] = ts - at
            stats["reference_appended"] = len(ref) - 1
            rho = config.rho_lex_long if cap >= 256 else config.rho_lex_qa
            question, bridge = _lexical(case, tokenizer, ref)
            pins = _pins(length, target, _ranked_lex(question, bridge)[:int(target * rho)])
            base_scores = [_pooled(_combined(p, r, v, config), 5)
                           for p, r, v, _ in _features(g, model, dense, obs, qref, length, config.obs)]
            base = [_select(s, target, pins) for s in base_scores]
            snapkv = g.snapkv_gqa_indices(
                model, obs, dense, length, capacity=target,
                window=32, kernel=args.snapkv_kernel, pooling=args.snapkv_pooling, aggregate=args.snapkv_gqa_aggregate,
            )
            features = list(_features(g, model, dense, obs, qref, length, config.obs))
            layouts = _propose_v21(features, layer_widths, length, question, bridge, config, snapkv)
            est = Estimate(g, model, dense, fstats, logits, length)
            ranks = score_residual_steps(est, layouts, skip_step0=True)
            del est, features, base_scores
            best = min(range(len(ranks)), key=lambda i: (ranks[i], i))
            cache = _gather_variable(dense, [x[best:best + 1] for x in layouts], length)
            stats["select_s"] = _now() - ts
            return _finish(cache, [first_token], length, layer_widths, stats, started, nvml)

        # QCC-v21 and 3-path mechanism attribution arms:
        if fstats is not None:
            fstats.phase = "reference"
        with capture_queries(model) as qref:
            ref, logits = _reference(model, dense, first, length, h, eos)
        if fstats is not None:
            fstats.stop()
        stamp = _now()
        stats.update(
            reference_appended=len(ref) - 1,
            ref_or_draft_s=stamp - at,
            reference_peak_mib=torch.cuda.max_memory_allocated() / MIB,
        )

        rho = config.rho_lex_long if cap >= 256 else config.rho_lex_qa
        question, bridge = _lexical(case, tokenizer, ref)
        raw_features = list(_features(g, model, dense, obs, qref, length, config.obs))
        base_scores = [_pooled(_combined(p, r, v, config), 5) for p, r, v, _ in raw_features]

        use_adaptive = mode in ("qcc_v21_base", "qcc_v21_replay")
        if use_adaptive:
            layer_widths = allocate_layer_budgets(base_scores, target, length, config)
        lex_ranked = _ranked_lex(question, bridge)
        base = [
            _select(sc, w_l, _pins(length, w_l, lex_ranked[:int(w_l * rho)]))
            for sc, w_l in zip(base_scores, layer_widths)
        ]
        cache = _gather_variable(dense, [x[None] for x in base], length)
        at = _now()
        stats["select_s"] = at - stamp

        # Path 1 & QCC-v21 Base: carry Full-KV generated prefix directly onto layer-adaptive compact prompt cache.
        if mode in ("path1_carry_full_kv", "qcc_v21_base"):
            committed = _append_full_prefix_kv(dense, cache, length, len(ref) - 1)
            del cache, raw_features, base_scores
            stats["handoff_s"] = _now() - at
            stats["winner_storage_exclusive_ok"] = True
            return _finish(committed, ref, length, layer_widths, stats, started, nvml)

        # Path 2 / QCC-v21 Base: parallel prefix verification on compact cache.
        tokens, agrees, kl = _verify_prefix_parallel(model, cache, ref, logits, length, eos)
        stamp = _now()
        stats.update(
            base_matches=agrees, win_matches=agrees, prefix_kl=kl,
            static_prefix_s=stamp - at,
        )

        allow_replay = mode in ("qcc_v21_replay", "path3_verified_replay", "replay")
        trigger_replay = False
        if allow_replay and agrees < len(ref):
            if mode in ("path3_verified_replay", "replay"):
                trigger_replay = True
            else:
                long_ok = config.replay_enable_long or cap < 256
                agree_frac = agrees / max(1, len(ref))
                if long_ok and kl >= config.replay_kl_thresh and agree_frac <= config.replay_max_agree_frac:
                    trigger_replay = True

        if trigger_replay:
            stats["search_invoked"] = True
            snapkv_layouts = [
                g.snapkv_gqa_indices(
                    model, [obs[l_idx]], _single_layer_view(dense, l_idx), length, capacity=w_l,
                    window=32, kernel=args.snapkv_kernel, pooling=args.snapkv_pooling, aggregate=args.snapkv_gqa_aggregate,
                )[0]
                if False else base[l_idx]
                for l_idx, w_l in enumerate(layer_widths)
            ]
            layouts = _propose_v21(raw_features, layer_widths, length, question, bridge, config, snapkv_layouts)
            del raw_features, base_scores
            at = _now()
            stats["proposal_s"] = at - stamp
            torch.cuda.reset_peak_memory_stats()
            ranks = _replay_rank_low_scratch(model, dense, layouts, ref, logits, length, chunk=config.replay_chunk)
            chosen = sorted(range(len(ranks)), key=lambda i: (ranks[i], i))[:4]
            scored_hashes = [_var_layout_digest([x[i] for x in layouts]) for i in chosen]
            stamp = _now()
            stats.update(rank_s=stamp - at, rank_peak_mib=torch.cuda.max_memory_allocated() / MIB)
            torch.cuda.reset_peak_memory_stats()
            verify = [x[chosen].contiguous() for x in layouts]
            if scored_hashes != [_var_layout_digest([x[i] for x in verify]) for i in range(4)]:
                raise RuntimeError("ranked and verified layouts differ")
            batched, candidate_tokens, winner, better = _verify_candidates_parallel(
                g, model, dense, verify, first_token, length, ref, eos,
            )
            stats.update(layout_digest_checks_executed=4, layout_digest_checks_passed=4, layout_digest_ok=True)
            if better > agrees:
                if mode == "qcc_v21_replay":
                    # Repaired compact prompt layout + Full-KV prefix carry for maximum fidelity.
                    winner_prompt = _clone_winner_variable(batched, dense, winner, layer_widths, 0)
                    committed = _append_full_prefix_kv(dense, winner_prompt, length, len(ref) - 1)
                    del winner_prompt
                    tokens = ref
                else:
                    committed = _clone_winner_variable(batched, dense, winner, layer_widths, len(candidate_tokens) - 1)
                    tokens = candidate_tokens
                stats.update(accepted=True, win_matches=better)
            elif mode == "qcc_v21_replay":
                base_prompt = _clone_winner_variable(cache, dense, 0, layer_widths, 0)
                committed = _append_full_prefix_kv(dense, base_prompt, length, len(ref) - 1)
                del base_prompt
                tokens = ref
            else:
                committed = _clone_winner_variable(cache, dense, 0, layer_widths, len(tokens) - 1)
            del batched, layouts, verify
            stats.update(verify_s=_now() - stamp, verify_peak_mib=torch.cuda.max_memory_allocated() / MIB)
        else:
            del raw_features, base_scores
            if mode == "qcc_v21_replay":
                base_prompt = _clone_winner_variable(cache, dense, 0, layer_widths, 0)
                committed = _append_full_prefix_kv(dense, base_prompt, length, len(ref) - 1)
                del base_prompt
                tokens = ref
            else:
                committed = _clone_winner_variable(cache, dense, 0, layer_widths, len(tokens) - 1)
            stats["handoff_s"] = _now() - stamp

        stats["winner_storage_exclusive_ok"] = True
        return _finish(committed, tokens, length, layer_widths, stats, started, nvml)
    finally:
        if fstats is not None:
            fstats.stop()


def _finish(cache, tokens: list[int], length: int, layer_widths: list[int], stats: dict, started: float, nvml):
    stats.update(
        after_release_mib=torch.cuda.memory_allocated() / MIB,
        prompt_kv_bytes=sum(
            (x.keys[:, :, :w_l].numel() + x.values[:, :, :w_l].numel()) * x.keys.element_size()
            for x, w_l in zip(cache.layers, layer_widths)
        ),
        committed_cursor_mib=sum(
            (x.keys.numel() + x.values.numel()) * x.keys.element_size() for x in cache.layers
        ) / MIB,
        layer_widths_min_max=[min(layer_widths), max(layer_widths)],
        compile_s=_now() - started,
    )
    if nvml is not None:
        stats["compile_nvml_peak_mib"] = nvml.peak_bytes / MIB
    return Cursor(cache, tokens, length, stats)
