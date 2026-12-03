"""Source-aligned SnapKV prompt compilation for single-request HF evaluation.

References pinned at commit e216ddc84c5bd210378cbdbbba12ba02102aa640:
https://github.com/FasterDecoding/SnapKV/blob/e216ddc84c5bd210378cbdbbba12ba02102aa640/snapkv/monkeypatch/snapkv_utils.py
https://github.com/FasterDecoding/SnapKV/blob/e216ddc84c5bd210378cbdbbba12ba02102aa640/snapkv/monkeypatch/llama_hijack_4_37.py
https://arxiv.org/abs/2404.14469 (section 4, listing 1).

The original GQA integration expands K/V to query heads before independently
selecting each head's prefix. We preserve that physical layout and charge its
duplicated tensors, rather than averaging query heads into a cheaper KV-head
selector. This is an HF quality reference, not the upstream native backend or
a serving-speed implementation. Only unpadded, single-request Llama/Qwen2 text
models with eager/SDPA attention and non-sliding DynamicCache are supported.
"""

from __future__ import annotations

from contextlib import contextmanager
import math

import torch
from transformers import DynamicCache

from benchmarks._snapkv_upstream import SnapKVCluster

from qcc_transformer.retention import (
    _apply_rope, _cos_sin, _decoder_layers, _head_dim, _query_states,
    _text_config, prefill_capture,
)


UPSTREAM_COMMIT = "e216ddc84c5bd210378cbdbbba12ba02102aa640"
UPSTREAM_SELECTOR_BLOB = "d49145da0ee6ab0cb8745d8b01878a4c90e6e3de"
UPSTREAM_SOURCES = [
    f"https://github.com/FasterDecoding/SnapKV/blob/{UPSTREAM_COMMIT}/snapkv/monkeypatch/snapkv_utils.py",
    f"https://github.com/FasterDecoding/SnapKV/blob/{UPSTREAM_COMMIT}/snapkv/monkeypatch/llama_hijack_4_37.py",
    "https://arxiv.org/abs/2404.14469v2",
]


def validate_parameters(capacity: int, window: int, kernel: int, pooling: str) -> None:
    if capacity <= window or window <= 0:
        raise ValueError("SnapKV total capacity must be greater than its positive observation window")
    if kernel <= 0 or kernel % 2 != 1:
        raise ValueError("SnapKV pooling kernel must be a positive odd integer")
    if pooling not in ("avgpool", "maxpool"):
        raise ValueError(f"unsupported SnapKV pooling: {pooling!r}")


def _supported_model(model):
    config = _text_config(model)
    allowed = {"llama": "LlamaAttention", "qwen2": "Qwen2Attention"}
    expected = allowed.get(getattr(config, "model_type", None))
    if expected is None:
        raise ValueError("SnapKV reference supports only standard Llama/Qwen2 text attention")
    layers = _decoder_layers(model)
    for layer in layers:
        attn = layer.self_attn
        if (type(attn).__name__ != expected
                or not type(attn).__module__.startswith("transformers.models.")):
            raise ValueError("unsupported/custom SnapKV attention implementation")
        if getattr(attn.config, "_attn_implementation", None) not in ("eager", "sdpa"):
            raise ValueError("SnapKV reference requires eager or sdpa attention")
        if not hasattr(attn, "num_key_value_groups"):
            raise ValueError("SnapKV reference requires explicit num_key_value_groups")
        if getattr(attn, "sliding_window", None) is not None:
            raise ValueError("sliding-window attention is unsupported by the SnapKV reference")
        dim = _head_dim(model, attn)
        if not math.isclose(float(attn.scaling), dim ** -0.5, rel_tol=1e-7):
            raise ValueError("nonstandard attention scaling is unsupported by the SnapKV reference")
    return config, layers


def _cluster_layer(query, keys, values, *, capacity, window, kernel, pooling):
    """Call the vendored selector on GQA groups without materializing full repeats."""
    validate_parameters(capacity, window, kernel, pooling)
    if (query.ndim != 3 or keys.ndim != 3 or query.shape[-1] != keys.shape[-1]
            or values.shape != keys.shape):
        raise ValueError("SnapKV expects [heads, tokens, dim] query/key tensors")
    hq, n_obs, _ = query.shape
    hkv, length, _ = keys.shape
    if not hkv or not hq or hq % hkv or not length:
        raise ValueError("SnapKV query heads must be a positive multiple of KV heads")
    if (query.dtype != keys.dtype or values.dtype != keys.dtype
            or query.device != keys.device or values.device != keys.device):
        raise ValueError("SnapKV queries and keys must have the same dtype and device")
    if not query.is_floating_point() or not keys.is_floating_point():
        raise ValueError("SnapKV requires floating-point, unquantized KV tensors")
    if length >= capacity and n_obs != window:
        raise ValueError("SnapKV scoring requires the complete final observation window")
    groups = hq // hkv
    kept_keys, kept_values, selected = [], [], []
    for head in range(hkv):
        cluster = SnapKVCluster(window, capacity, kernel, pooling)
        k = keys[head:head + 1].unsqueeze(0).expand(1, groups, -1, -1)
        v = values[head:head + 1].unsqueeze(0).expand(1, groups, -1, -1)
        q = query[head * groups:(head + 1) * groups].unsqueeze(0)
        kk, vv = cluster.update_kv(k, q, v, None, groups)
        kept_keys.append(kk)
        kept_values.append(vv)
        selected.append(cluster.selected_indices)
    # These copies are real per-query-head resident state, exactly as charged
    # in cache_stats; the full-prefix expanded inputs above are temporary views.
    return (torch.cat(kept_keys, dim=1), torch.cat(kept_values, dim=1),
            torch.cat(selected, dim=1)[0])


@torch.no_grad()
def select_positions(query: torch.Tensor, keys: torch.Tensor, *, capacity: int,
                     window: int = 32, kernel: int = 5,
                     pooling: str = "avgpool") -> torch.Tensor:
    """Expose the vendored selector's positions for formula/width regression tests."""
    return _cluster_layer(query, keys, keys, capacity=capacity, window=window,
                          kernel=kernel, pooling=pooling)[2]


class SnapKVCache(DynamicCache):
    """Per-query-head cache; new native-GQA K/V are repeated on decode only."""

    def __init__(self, native_heads: list[int], query_heads: int):
        super().__init__()
        self.native_heads = native_heads
        self.query_heads = query_heads
        self.selected_positions: list[torch.Tensor] = []
        self._snapkv_decode_active = False

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        if not self._snapkv_decode_active:
            raise RuntimeError("SnapKVCache decode requires snapkv_decode_context")
        if (key_states.shape != value_states.shape or key_states.shape[0] != 1
                or key_states.shape[1] != self.native_heads[layer_idx]
                or key_states.shape[-2] != 1):
            raise ValueError("SnapKV decode requires one new native-GQA token per layer")
        groups = self.query_heads // self.native_heads[layer_idx]
        return super().update(key_states.repeat_interleave(groups, dim=1),
                              value_states.repeat_interleave(groups, dim=1),
                              layer_idx, cache_kwargs)


@contextmanager
def snapkv_decode_context(model, cache: SnapKVCache):
    """Consume expanded K/V without changing projections; always restore GQA."""
    if not isinstance(cache, SnapKVCache):
        raise TypeError("SnapKV decode requires a SnapKVCache")
    _, layers = _supported_model(model)
    if cache._snapkv_decode_active or len(layers) != len(cache.native_heads):
        raise ValueError("SnapKV decode context is nested or model/cache layouts differ")
    groups = [layer.self_attn.num_key_value_groups for layer in layers]
    if groups != [cache.query_heads // h for h in cache.native_heads]:
        raise ValueError("SnapKV model GQA groups no longer match the compiled cache")
    try:
        for layer in layers:
            layer.self_attn.num_key_value_groups = 1
        cache._snapkv_decode_active = True
        yield
    finally:
        cache._snapkv_decode_active = False
        for layer, group in zip(layers, groups):
            layer.self_attn.num_key_value_groups = group


def cache_stats(cache: SnapKVCache) -> dict:
    """Charge duplicated K/V and retained index tensors, not allocator capacity."""
    entries = []
    for layer in cache.layers:
        entries.append({
            "heads": int(layer.keys.shape[1]), "slots_per_head": int(layer.keys.shape[2]),
            "key_dtype": str(layer.keys.dtype), "value_dtype": str(layer.values.dtype),
            "kv_tensor_bytes": sum(t.numel() * t.element_size()
                                   for t in (layer.keys, layer.values)),
        })
    kv_bytes = sum(e["kv_tensor_bytes"] for e in entries)
    index_bytes = sum(t.numel() * t.element_size() for t in cache.selected_positions)
    return {"layout": "per_query_head_expanded_gqa", "layers": entries,
            "native_kv_heads": list(cache.native_heads),
            "kv_tensor_bytes": kv_bytes, "index_tensor_bytes": index_bytes,
            "retained_tensor_bytes": kv_bytes + index_bytes,
            "scope": "live_tensor_payload_not_allocator_release_or_serving_capacity"}


@torch.no_grad()
def compile_snapkv_cache(model, input_ids: torch.Tensor, *, capacity: int,
                         window: int = 32, kernel: int = 5,
                         pooling: str = "avgpool", prefill_chunk: int = 8192):
    """Exact native-GQA prefill followed by upstream-style per-query-head gather."""
    validate_parameters(capacity, window, kernel, pooling)
    config, layers = _supported_model(model)
    if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] == 0:
        raise ValueError("SnapKV reference requires one nonempty, unpadded input row")
    if prefill_chunk <= 0:
        raise ValueError("SnapKV prefill_chunk must be positive")
    length = input_ids.shape[1]
    native, logits, captured = prefill_capture(model, input_ids, window, prefill_chunk)
    hq = config.num_attention_heads
    cache = SnapKVCache([int(layer.keys.shape[1]) for layer in native.layers], hq)
    for li, (layer, native_layer) in enumerate(zip(layers, native.layers)):
        if hq % cache.native_heads[li]:
            raise ValueError("unsupported SnapKV GQA head layout")
        hidden = captured[li][:, -min(window, length):]
        attn = layer.self_attn
        query = _query_states(attn, hidden[0], hq, _head_dim(model, attn))
        positions = torch.arange(length - hidden.shape[1], length, device=input_ids.device)
        cos, sin = _cos_sin(model, attn, hidden, positions)
        query = _apply_rope(query, cos, sin)
        keys, values, selected = _cluster_layer(
            query, native_layer.keys[0], native_layer.values[0], capacity=capacity,
            window=window, kernel=kernel, pooling=pooling)
        # Initial compressed tensors are already expanded; only future native
        # projections pass through the repeating update override.
        DynamicCache.update(cache, keys, values, li)
        cache.selected_positions.append(selected)
    metadata = cache_stats(cache)
    metadata.update({"capacity_per_query_head": capacity, "window_size": window,
                     "kernel_size": kernel, "pooling": pooling,
                     "scoring": "causal_softmax_sum_over_observation_queries",
                     "recent_inside_capacity": True, "anchors": False,
                     "upstream_sources": UPSTREAM_SOURCES,
                     "upstream_commit": UPSTREAM_COMMIT,
                     "upstream_selector_blob": UPSTREAM_SELECTOR_BLOB,
                     "upstream_license": "Apache-2.0; benchmarks/licenses/SnapKV-LICENSE",
                     "upstream_checked_date": "2026-10-22",
                     "implementation": "hf_reference_not_upstream_native_backend"})
    return cache, logits, metadata
