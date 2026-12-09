"""Response-side selectors at a matched native-GQA width."""
from __future__ import annotations

from contextlib import contextmanager
from functools import partial
from importlib import import_module

import torch
import torch.nn.functional as F


@contextmanager
def capture_queries(model):
    """Save the actual post-RoPE queries of each single-token forward."""
    rope = import_module(
        f"transformers.models.{model.config.model_type}.modeling_{model.config.model_type}"
    ).apply_rotary_pos_emb
    queries = [[] for _ in model.model.layers]
    handles = []

    def save(index, attn, args, kwargs):
        hidden = kwargs.get("hidden_states", args[0] if args else None)
        cos, sin = kwargs["position_embeddings"]
        q = attn.q_proj(hidden).view(1, 1, -1, attn.head_dim).transpose(1, 2)
        rotated, _ = rope(q, q, cos, sin)
        queries[index].append(rotated[0, :, 0].contiguous())

    try:
        for i, layer in enumerate(model.model.layers):
            handles.append(layer.self_attn.register_forward_pre_hook(partial(save, i), with_kwargs=True))
        yield queries
    finally:
        for handle in handles:
            handle.remove()


def probability_mass(q, keys, scale, positions=None):
    native, length, dim = keys.shape
    q = q.reshape(native, q.shape[0] // native, -1, dim)
    logits = torch.einsum("hgtd,hld->hgtl", q.float(), keys.float()) * scale
    if positions is not None:
        valid = torch.arange(length, device=keys.device)[None, :] <= positions[:, None]
        logits.masked_fill_(~valid[None, None], -torch.inf)
    return logits.softmax(-1).sum(2).mean(1)


def full_reference_scores(model, dense, queries, selections, prompt_len):
    count = selections[0].shape[0]
    result = torch.zeros(count, device=model.device)
    for i, (layer, idx) in enumerate(zip(model.model.layers, selections)):
        q = torch.stack(queries[i], dim=1)
        positions = torch.arange(prompt_len, prompt_len + q.shape[1], device=model.device)
        keys = dense.layers[i].keys[0, :, :dense.get_seq_length()]
        mass = probability_mass(q, keys, layer.self_attn.scaling, positions)
        selected = mass[None, :, :prompt_len].expand(count, -1, -1).gather(2, idx)
        result -= selected.sum((1, 2)) / q.shape[1]
    return result.tolist()


def laq_indices(g, model, dense, obs, queries, length, width, *, sink=4, recent=32, kernel=5):
    """LAQ++ 8+8 query windows, adapted to a native-GQA uniform layout."""
    target = min(length, width)
    end = max(0, length - recent)
    start = min(sink, end)
    protected = start + length - end
    if length <= width:
        return [torch.arange(length, device=model.device).expand(x.keys.shape[1], -1)
                for x in dense.layers]
    if protected > target:
        raise ValueError("LAQ++ sink and recent windows exceed width")
    indices = []
    for i, layer in enumerate(model.model.layers):
        attn = layer.self_attn
        hidden = obs[i][:, -8:]
        k = dense.layers[i].keys[0, :, :length]
        pos = torch.arange(length - hidden.shape[1], length, device=model.device)
        q = g.snapkv_ref._query_states(attn, hidden[0], model.config.num_attention_heads, k.shape[-1])
        q = g.snapkv_ref._apply_rope(q, *g.snapkv_ref._cos_sin(model, attn, hidden, pos))
        scores = probability_mass(q, k, attn.scaling, pos)
        if queries[i]:
            scores += probability_mass(torch.stack(queries[i], dim=1), k, attn.scaling)
        pooled = F.avg_pool1d(scores[:, None, :end], kernel, stride=1, padding=kernel // 2)[:, 0]
        top = pooled[:, start:].topk(target - protected, dim=-1).indices + start
        fixed = torch.tensor([*range(start), *range(end, length)], device=model.device)
        indices.append(torch.cat((top, fixed.expand(top.shape[0], -1)), dim=1).sort(dim=1).values)
    return indices
