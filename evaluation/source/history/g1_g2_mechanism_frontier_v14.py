"""Uniform-width selection helper."""
import torch

def select_uniform_indices(
    transformed: list[torch.Tensor],
    target: int,
    anchors: list[int],
    forced: list[int],
    extras: list[int] | None = None,
) -> list[torch.Tensor]:
    """Select exact uniform-width [H_kv, target] indices pinning anchors + forced + extras.
    Matches fast_reselect_batch ordering so ranking and commit see the EXACT SAME cache!
    """
    pins: list[int] = []
    seen: set[int] = set()
    for seq in (anchors, forced, extras or []):
        for p in seq:
            if p not in seen:
                pins.append(p)
                seen.add(p)
    out = []
    for t in transformed:
        L = t.shape[-1]
        b = min(target, L)
        valid_pins = [p for p in pins if p < L][:b]
        pin_set = set(valid_pins)
        top = torch.topk(t, b, dim=-1).indices.tolist()
        rows = []
        for head in top:
            chosen = list(valid_pins)
            for pos in head:
                if len(chosen) >= b:
                    break
                if pos not in pin_set:
                    chosen.append(pos)
            rows.append(sorted(chosen[:b]))
        out.append(torch.tensor(rows, device=t.device, dtype=torch.long))
    return out
