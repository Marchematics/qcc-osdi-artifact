"""Batched-head implementation of the existing max/pool selection operations.

Only head-independent max operations and host transfers are combined. Ranking,
tie behavior, anchors and output ordering follow retention.select_indices.
"""
import torch
import torch.nn.functional as F
from qcc_transformer.retention import _forced_positions, select_indices


def transform(scores, length, config):
    result = scores.clone().float()
    if config.dilate > 1:
        kernel = config.dilate if config.dilate % 2 else config.dilate + 1
        result = F.max_pool1d(F.pad(result[:, None],
            (kernel // 2, kernel // 2), value=float("-inf")), kernel, stride=1)[:, 0, :length]
    if config.pool > 1:
        padding = (-length) % config.pool
        if padding:
            result = F.pad(result, (0, padding), value=float("-inf"))
        heads, width = result.shape
        result = result.view(heads, width // config.pool, config.pool).amax(
            dim=2, keepdim=True).expand(-1, -1, config.pool).reshape(heads, -1)[:, :length]
    forced = _forced_positions(length, config)
    if forced:
        result[:, torch.tensor(forced, device=result.device)] = float("inf")
    return result


def select(scores, cache, length, config, anchors=None):
    if int(getattr(config, "select_block", 0) or 0) > 1:
        return select_indices(scores, cache, length, config, anchors)
    target = min(config.target_slots, length)
    anchor_list = [p for p in (anchors or []) if p < length][:target]
    anchor_set = set(anchor_list)
    output = []
    for layer_scores in scores:
        value = transform(layer_scores, length, config)
        # One device-to-host dependency for all heads of this layer.
        top = torch.topk(value, target, dim=-1).indices.tolist()
        rows = []
        for head in top:
            chosen = list(anchor_list)
            for position in head:
                if len(chosen) >= target:
                    break
                if position not in anchor_set:
                    chosen.append(position)
            rows.append(sorted(chosen[:target]))
        output.append(torch.tensor(rows, device=value.device, dtype=torch.long))
    return output
