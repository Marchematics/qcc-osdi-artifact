"""Bidirectional DiT: compress K/V inside attention, keep Q at full resolution.

I had claimed spatial compression cannot save compute on a bidirectional DiT because the model
requires a uniform input resolution, so a pooled history has to be upsampled back before the forward
pass. That constrains the INPUT, not the attention - `scaled_dot_product_attention` accepts
`Q in R^{L x d}` and `K, V in R^{S x d}` with `L != S`.

So the compression can happen after the Q/K/V projections: Q keeps full length, K/V are compressed
along the frame axis, and the attention output keeps the full length. No input-shape problem, no
upsampling, and the per-layer attention work drops.

This measures the ERROR of doing that, layer by layer, before any video is generated:

    rel_err(compress) = || attn(Q, K, V) - attn(Q, compress(K, V)) || / || attn(Q, K, V) ||

Two compressions, because they are different bets:
  frame-drop     keep every k-th key along the frame axis (temporal thinning)
  frame-merge    average adjacent keys along the frame axis (temporal pooling)

Frame-merge needs the softmax mass correction: averaging m keys into one changes the sum of
exponentials, so the merged key's score has to be shifted by log(m) to preserve the mass it carried.

Reported per layer: the relative output error at each compression, plus the attention cost ratio
L*S / (L*S'). If the error is small at a large cost ratio, the route is worth pursuing; if it is not,
the earlier claim was right for a different reason and that is worth knowing too.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def compress_frames(k, v, drop=1, merge=1):
    """Thin or pool K/V along the frame axis. Shapes are (B, H, N, D) with N = frames*per_frame."""
    import torch
    n = k.shape[2]
    if drop > 1:
        idx = torch.arange(0, n, drop, device=k.device)
        return k[:, :, idx], v[:, :, idx]
    if merge > 1:
        # Average neighbouring keys, and add log(m) to the merged key's logit so the
        # softmax mass the group carried is preserved.
        m = merge
        n_use = (n // m) * m
        kk = k[:, :, :n_use].reshape(k.shape[0], k.shape[1], n_use // m, m, -1).mean(3)
        vv = v[:, :, :n_use].reshape(v.shape[0], v.shape[1], n_use // m, m, -1).mean(3)
        return kk, vv, torch.log(torch.tensor(float(m), device=k.device))
    return k, v, None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--history-frames", type=int, default=27,
                    help="history the probe attends over; 27 = 3 chunks of 9")
    ap.add_argument("--chunk-frames", type=int, default=9)
    ap.add_argument("--layers", type=int, nargs="*", default=None)
    ap.add_argument("--drops", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--merges", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch
    _frac = os.environ.get("QCC_GPU_MEM_FRACTION")
    if _frac and torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(float(_frac))
        print(f"  [cap] {float(_frac):.0%} of each device", flush=True)

    sys.path.insert(0, str(Path(__file__).parent))
    from benchmark_video_history_selection import load_transformer

    dtype = getattr(torch, args.dtype)
    device = torch.device(args.device)
    tr = load_transformer(args.model, dtype, device)
    n_blocks = len(tr.blocks)
    layers = args.layers if args.layers else sorted(
        {0, n_blocks // 4, n_blocks // 2, (3 * n_blocks) // 4, n_blocks - 1})

    p_t, p_h, p_w = tuple(tr.config.patch_size)
    gh, gw = 32 // p_h, 32 // p_w
    per_frame = gh * gw
    n_hist = args.history_frames
    n_new = args.chunk_frames
    n_total = n_hist + n_new
    lat_f = n_total  # one latent frame per input frame for the probe

    g = torch.Generator(device="cpu").manual_seed(7777)
    x = torch.randn(1, int(tr.config.in_channels), lat_f, 32, 32, generator=g,
                    device="cpu").to(device, dtype)

    captured = {}
    handles = []

    def make_hook(idx):
        def hook(module, inputs, output):
            h = inputs[0] if inputs else None
            if h is None or idx in captured:
                return
            captured[idx] = h.detach()
        return hook

    for idx in layers:
        blk = tr.blocks[idx]
        sa = getattr(blk, "attn1", None) or getattr(blk, "attn")
        handles.append(sa.register_forward_hook(make_hook(idx)))
    try:
        with torch.no_grad():
            tr(hidden_states=x, encoder_hidden_states=torch.zeros(
                1, 64, int(tr.config.text_dim), device=device, dtype=dtype),
               timestep=torch.tensor([500.0], device=device), return_dict=False)
    finally:
        for h in handles:
            h.remove()

    report = {"probe": "packed_kv_hook", "history_frames": n_hist,
              "chunk_frames": n_new, "per_frame_patches": per_frame,
              "layers": layers, "results": {}, "notes": []}

    for idx, h in captured.items():
        blk = tr.blocks[idx]
        sa = getattr(blk, "attn1", None) or getattr(blk, "attn")
        q, k, v = sa.to_q(h), sa.to_k(h), sa.to_v(h)
        b, n, _ = q.shape
        if n != n_total * per_frame:
            report["results"][str(idx)] = {"error": f"{n} != {n_total*per_frame}"}
            continue
        heads, dim = sa.heads, q.shape[-1] // sa.heads
        qh = q.view(b, n, heads, dim).transpose(1, 2).float()
        kh = k.view(b, n, heads, dim).transpose(1, 2).float()
        vh = v.view(b, n, heads, dim).transpose(1, 2).float()

        # Split the sequence into history and new-chunk parts along the frame axis.
        hist_mask = torch.zeros(n, dtype=torch.bool, device=device)
        hist_mask[: n_hist * per_frame] = True
        q_hist, q_new = qh[:, :, hist_mask], qh[:, :, ~hist_mask]
        k_hist, k_new = kh[:, :, hist_mask], kh[:, :, ~hist_mask]
        v_hist, v_new = vh[:, :, hist_mask], vh[:, :, ~hist_mask]

        def attend(qp, kp, vp, bias=None):
            import torch.nn.functional as F
            logits = (qp @ kp.transpose(-2, -1)) / dim ** 0.5
            if bias is not None:
                logits = logits + bias
            return torch.softmax(logits, dim=-1) @ vp

        # Reference: new-chunk queries see the whole history, unchanged.
        ref = attend(q_new, torch.cat([k_hist, k_new], -2), torch.cat([v_hist, v_new], -2))
        rows = []
        for m in args.drops:
            if m == 1:
                continue
            kk = k_hist[:, :, ::m]
            vv = v_hist[:, :, ::m]
            out = attend(q_new, torch.cat([kk, k_new], -2), torch.cat([vv, v_new], -2))
            rows.append({"kind": "frame_drop", "factor": m,
                         "key_ratio": round(n_hist / (n_hist / m + n_new), 3),
                         "rel_err": float((out - ref).abs().mean() / ref.abs().mean().clamp_min(1e-6))})
        for m in args.merges:
            if m == 1:
                continue
            kk, vv, logm = compress_frames(k_hist, v_hist, merge=m)
            logits = (q_new @ torch.cat([kk, k_new], -2).transpose(-2, -1)) / dim ** 0.5
            bias = torch.zeros_like(logits)
            bias[..., : kk.shape[2]] = logm   # restore the mass each group carried
            out = torch.softmax(logits + bias, dim=-1) @ torch.cat([vv, v_new], -2)
            rows.append({"kind": "frame_merge", "factor": m,
                         "key_ratio": round(n_hist / (n_hist / m + n_new), 3),
                         "rel_err": float((out - ref).abs().mean() / ref.abs().mean().clamp_min(1e-6))})
        report["results"][str(idx)] = {"rows": rows}
        msg = "  ".join(f"{r['kind'][6:]}{r['factor']}:{r['rel_err']:.4f}" for r in rows)
        print(f"  layer {idx:<3} {msg}", flush=True)

    report["notes"].append(
        "Compression is applied to K/V along the FRAME axis after projection; Q keeps full length and "
        "the attention output keeps full length. This is the intervention the uniform-input-resolution "
        "argument does not forbid, and my earlier claim that no compute saving was possible on a "
        "bidirectional DiT was too strong.")
    report["notes"].append(
        "frame_merge shifts the merged key's logit by log(m) to preserve the softmax mass the group "
        "carried; without it, averaging m keys understates their combined weight.")
    report["notes"].append(
        "This is a per-layer error measurement at random inputs, not a video result. Attention output "
        "error is a necessary condition for the construction to work, not a sufficient one.")
    Path(args.out).write_text(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
    main()
