"""ST-QCC first question: can spatial compression carry what the temporal budget cannot?

Measured so far, temporal compression alone is capped at F/B trivially - at 108 frames and B=9 that
is 12x, and the measured quality-preserving budget is B*~50, which is ~2x. The 227.6x target cannot
come from the temporal axis at all. It has to come from the spatial and precision axes.

This probe tests the spatial axis on its own, with no training and no new parameters: keep the same
number of history FRAMES but store each one at reduced spatial resolution, and ask whether the next
chunk still comes out the same.

    frames kept     B          (temporal axis, already measured)
    spatial factor  s          avg-pool each retained latent frame by s x s
    combined        B/s^2      effective spatial-temporal slots

The decoded comparison is against the same trajectory's own continuation, so the seed cancels.

## Why averaging and not selection

Selection needs a score for which patches matter, and the earlier work established that scores
available before the future exist (attention from a zero placeholder) are uninformative; attention
from a real chunk is the only one that worked and it costs a forward pass. Mean-pooling needs no
score, adds no parameters and is exactly what a "compile to a smaller state" step can do
deterministically. If averaging already preserves most of the response, selection has little room; if
it destroys it, a scored merge is the next thing to try.

## What is reported

cos of the continuation against the untruncated one, at each (B, s), plus the effective slot count.
That is the trade-off curve the spatial axis needs before any 227x claim can be made.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def spatial_pool(frames, factor):
    """Average-pool the spatial dims of a latent history (1,C,F,H,W) by `factor`."""
    import torch
    if factor <= 1:
        return frames
    return torch.nn.functional.avg_pool3d(
        frames, kernel_size=(1, factor, factor), stride=(1, factor, factor))


def spatial_upsample(frames, size):
    """Put a pooled history back to the working resolution, so the model sees its own shape.

    `frames` is 5-D (N, C, F, H, W), so interpolate treats it as three spatial dims
    and needs all three in `size`.  Passing (H, W) alone raises "Input and output
    must have the same number of spatial dimensions".
    """
    import torch
    F = int(frames.shape[2])
    return torch.nn.functional.interpolate(
        frames, size=(F, int(size[0]), int(size[1])), mode="nearest")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt", default="a red ball rolling across a wooden table, cinematic lighting")
    ap.add_argument("--chunk-frames", type=int, default=9)
    ap.add_argument("--chunks", type=int, default=12)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--budget", type=int, nargs="+", default=[9, 18, 36, 54])
    ap.add_argument("--spatial", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--truncate-at", type=int, default=8)
    ap.add_argument("--seed", type=int, default=7777)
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
    from benchmark_video_history_selection import denoise_chunk, choose, load_transformer
    from benchmark_video_prompted import encode_prompt

    dtype = getattr(torch, args.dtype)
    device = torch.device(args.device)

    ctx, neg = encode_prompt(args.model, args.prompt, device)
    print(f"  prompt encoded: {tuple(ctx.shape)}", flush=True)
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    tr = load_transformer(args.model, dtype, device)

    # One full trajectory, keeping every chunk, and the continuation to compare against.
    chunks = []
    past = None
    for c in range(args.chunks):
        new, _ = denoise_chunk(tr, past, args.chunk_frames, args.steps, device, dtype,
                               args.seed + c, ctx=ctx, guidance=5.0, neg_ctx=neg)
        chunks.append(new.detach())
        past = new if past is None else torch.cat([past, new], dim=2)
    print(f"  full trajectory done: {len(chunks)} chunks", flush=True)

    c = args.truncate_at
    history = torch.cat(chunks[: c + 1], dim=2).to(device)
    target = chunks[c + 1]
    H = int(history.shape[-2])
    report = {"probe": "st_qcc", "prompt": args.prompt, "truncate_at": c,
              "history_frames": int(history.shape[2]), "latent_hw": [H, H],
              "rows": [], "notes": []}

    for B in args.budget:
        for s in args.spatial:
            if B >= history.shape[2]:
                idx = list(range(history.shape[2]))
            else:
                idx = choose(history.shape[2], B, "recent")
            trunc = history[:, :, idx].contiguous()
            # Spatial compression happens on the STORED history, then it is put back
            # to the working resolution because the model has one input shape.
            pooled = spatial_pool(trunc, s)
            restored = spatial_upsample(pooled, (H, H))
            new, _ = denoise_chunk(tr, restored, args.chunk_frames, args.steps, device,
                                   dtype, args.seed + c + 1,
                                   ctx=ctx, guidance=5.0, neg_ctx=neg)
            cos = float(torch.nn.functional.cosine_similarity(
                new.flatten().float(), target.flatten().float().to(new.device), dim=0))
            slots = int(pooled.shape[2] * (H // s) * (H // s))
            row = {"budget_frames": B, "spatial_factor": s,
                   "effective_slots": slots, "cos": cos,
                   "compression_vs_history": round(
                       float(history.shape[2] * H * H) / max(1, slots), 2)}
            report["rows"].append(row)
            print(f"  B={B:<3} s={s:<2} slots={slots:<7} cos={cos:.5f} "
                  f"compression={row['compression_vs_history']:.1f}x", flush=True)

    report["notes"].append(
        "Temporal budget alone is capped at F/B. At 108 frames with B=9 that is 12x, and the measured "
        "quality-preserving budget is B*=50, about 2x. So the compression target has to come from the "
        "spatial and precision axes; this measures the spatial one in isolation.")
    report["notes"].append(
        "Mean pooling, not selection: selection needs a patch score, and the scores available before "
        "the future exists were shown to be uninformative. If averaging already preserves the "
        "response, a scored merge has little room.")
    report["notes"].append(
        "Compression counts STORED history slots. The working chunk and the model weights are not "
        "included, so peak-card reduction will be smaller than this ratio - the same caveat the "
        "objective statement already carries.")
    Path(args.out).write_text(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
    main()
