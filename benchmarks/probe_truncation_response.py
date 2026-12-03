"""Does the budget a chunk needs grow with how far into the video it is?

This is the decisive question for "O(1) with quality unchanged", asked far more cheaply than by
running a full trajectory per budget.

## The question

`B` is the number of past frames the compiled state keeps. If quality is to be unchanged at a FIXED
`B` while the video grows, then the `B` needed at truncation point c must not grow with c:

    B*(c) flat in c   -> O(1) state is compatible with quality unchanged
    B*(c) grows in c  -> it is not, and the growth rate is the answer

## Why this design

A full budget sweep re-generates the whole video for every `B`, at ~760 s per arm for 16 chunks. The
question is local: at one truncation point, how much history does the next chunk need? So:

  1. generate ONE full-history trajectory, keeping every chunk.  (~420 s)
  2. at several truncation points c, for several budgets B: keep `B` frames of the history, denoise
     ONE chunk from it, and compare that chunk against the trajectory's own chunk c+1.  (~26 s each)

The reference for a truncation at c is the same trajectory's next chunk, so the comparison is
within-trajectory and the seed cancels - only the truncation differs.

## What is reported

  `cos(B, c)`     agreement of the continuation with the untruncated one
  `B*(c)`         smallest B whose cos clears a tolerance, by linear interpolation between points

`B*(c)` is the object of interest. A flat column means bounded state; a rising column means the
state has to grow with the video, and no selection rule changes that.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--chunk-frames", type=int, default=9)
    ap.add_argument("--chunks", type=int, default=16)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--truncate-at", type=int, nargs="+", default=[3, 7, 11, 14],
                    help="chunk indices at which to test truncation")
    ap.add_argument("--budgets", type=int, nargs="+", default=[9, 18, 27, 36, 54])
    ap.add_argument("--rule", default="recent")
    ap.add_argument("--tolerance", type=float, default=0.99)
    ap.add_argument("--seed", type=int, default=7777)
    ap.add_argument("--prompt", default=None,
                    help="real text conditioning.  Without it the model generates texture and "
                         "the truncation response measured here describes texture, not content.")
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

    dtype = getattr(torch, args.dtype)
    device = torch.device(args.device)
    ctx = None
    neg = None
    if args.prompt:
        from benchmark_video_prompted import encode_prompt
        ctx, neg = encode_prompt(args.model, args.prompt, device)
        print(f"  prompt encoded: {tuple(ctx.shape)}", flush=True)
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    tr = load_transformer(args.model, dtype, device)

    # 1. One full trajectory, every chunk kept, and the next chunk from every point
    #    so a truncation can be compared against the untruncated continuation.
    chunks = []
    past = None
    for c in range(args.chunks):
        new, _ = denoise_chunk(tr, past, args.chunk_frames, args.steps, device, dtype,
                               args.seed + c, ctx=ctx, guidance=5.0, neg_ctx=neg)
        # Keep them on the device: they are concatenated into the history that
        # gets denoised again, and a CPU history passed to a CUDA model is a
        # device mismatch, not a slow path.
        chunks.append(new.detach())
        past = new if past is None else torch.cat([past, new], dim=2)
    print(f"  full trajectory done: {len(chunks)} chunks", flush=True)

    # The untruncated continuation at each point is just the next chunk of this
    # trajectory; it does not need re-generating.
    report = {"probe": "truncation_response", "model": args.model,
              "seed": args.seed, "chunks": args.chunks, "rule": args.rule,
              "budgets": args.budgets, "tolerance": args.tolerance,
              "points": {}, "notes": []}

    for c in args.truncate_at:
        if c + 1 >= args.chunks:
            continue
        history = torch.cat(chunks[: c + 1], dim=2).to(device)   # (1,C,(c+1)*F,H,W)
        target = chunks[c + 1]
        row = {}
        for B in args.budgets:
            if B >= history.shape[2]:
                idx = list(range(history.shape[2]))
            else:
                idx = choose(history.shape[2], B, args.rule)
            trunc = history[:, :, idx].contiguous().to(device)
            # Regenerate the NEXT chunk — that is the continuation the truncation
            # has to support.  Iterate from the same noise the full run used.
            g = torch.Generator(device="cpu").manual_seed(args.seed + c + 1)
            new, _ = denoise_chunk(tr, trunc, args.chunk_frames, args.steps,
                                   device, dtype, args.seed + c + 1,
                                   ctx=ctx, guidance=5.0, neg_ctx=neg)
            cos = float(torch.nn.functional.cosine_similarity(
                new.flatten().float(), target.flatten().float().to(new.device), dim=0))
            row[str(B)] = cos
            print(f"  c={c:<3} B={B:<4} cos={cos:.5f}", flush=True)
        report["points"][str(c)] = {"history_frames": int(history.shape[2]), "cos": row}

    # B* by linear interpolation, and reported as None when the tolerance is never
    # reached within the swept range - which is itself a result, not a failure.
    for c, rec in report["points"].items():
        bs = sorted(int(b) for b in rec["cos"])
        cs = [rec["cos"][str(b)] for b in bs]
        bstar = None
        for i in range(len(bs)):
            if cs[i] >= args.tolerance:
                if i == 0:
                    bstar = float(bs[0])
                else:
                    x0, x1 = bs[i - 1], bs[i]
                    y0, y1 = cs[i - 1], cs[i]
                    bstar = float(x0 + (x1 - x0) * (args.tolerance - y0) / max(1e-9, y1 - y0))
                break
        rec["B_star"] = bstar

    histogram = [(int(c), rec["history_frames"], rec["B_star"])
                 for c, rec in report["points"].items()]
    report["B_star_by_point"] = histogram
    report["notes"].append(
        "Reference for a truncation at c is the SAME trajectory's chunk c+1, so the seed cancels "
        "and only the truncation differs. This is within-trajectory, not across runs.")
    report["notes"].append(
        "B_star is the smallest budget clearing the tolerance, interpolated between swept points. "
        "None means the tolerance was not reached at any swept budget - a result, not a failure.")
    report["notes"].append(
        "The claim under test: B_star flat in c supports O(1) state with unchanged quality; B_star "
        "rising with c refutes it, and the slope is the answer.")
    out = Path(args.out)
    out.write_text(json.dumps(report, indent=1, default=str))

    print()
    print("  chunk  history_frames  B*")
    for c, hf, bs in histogram:
        print(f"  {c:<6} {hf:<15} {bs if bs is not None else '>max'}")


if __name__ == "__main__":
    main()
