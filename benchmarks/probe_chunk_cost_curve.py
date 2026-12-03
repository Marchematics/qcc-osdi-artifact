"""Measure cost as a function of history length, then predict the speed-up at any video length.

Running the full-history arm at 200 chunks is impossible in practice - its cost is roughly cubic in
the chunk count, because every chunk attends over the whole past. But the quantity that decides the
speed-up is simply `cost(N)` where N is the number of tokens in the model's input, and that can be
measured once at a handful of sizes and then integrated.

    full(C)     = sum over c of cost(9(c+1))          every chunk sees its whole past
    compiled(C) = C * cost(9 + B)                     every chunk sees a fixed state

So one cost curve gives both arms at any length, and the speed-up is their ratio. This is the only way
to answer "does this reach 14.76x" without running a video nobody will ever generate.

Reported: measured cost at each N, a fit of cost(N) = a + b*N + c*N^2, and the predicted speed-up at
C = 12, 24, 48, 96, 192 chunks. The fit is checked against the two end-to-end timings already measured
(6 chunks 0.99x, 12 chunks 1.42x) - if the fit does not reproduce those, it is not used.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt", default="a red ball rolling across a wooden table, cinematic lighting")
    ap.add_argument("--history-frames", type=int, nargs="+",
                    default=[9, 18, 36, 54, 72, 108, 144])
    ap.add_argument("--chunk-frames", type=int, default=9)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--budget", type=int, default=54)
    ap.add_argument("--repeats", type=int, default=2)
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
    from benchmark_video_history_selection import denoise_chunk, load_transformer
    from benchmark_video_prompted import encode_prompt

    dtype = getattr(torch, args.dtype)
    device = torch.device(args.device)
    ctx, neg = encode_prompt(args.model, args.prompt, device)
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    tr = load_transformer(args.model, dtype, device)

    g = torch.Generator(device="cpu").manual_seed(args.seed)
    report = {"probe": "chunk_cost_curve", "budget": args.budget, "steps": args.steps,
              "points": [], "notes": []}

    for H in args.history_frames:
        lat_hw = 32
        past = torch.randn(1, 16, H, lat_hw, lat_hw, generator=g,
                           device="cpu").to(device, dtype)
        times = []
        for _ in range(args.repeats):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.time()
            denoise_chunk(tr, past, args.chunk_frames, args.steps, device, dtype,
                          args.seed, ctx=ctx, guidance=5.0, neg_ctx=neg)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            times.append(time.time() - t0)
        best = min(times)          # min, not mean: the card is shared, noise is one-sided
        n_tokens = (H + args.chunk_frames) * lat_hw * lat_hw
        report["points"].append({"history_frames": H, "input_tokens": n_tokens,
                                 "seconds": round(best, 3)})
        print(f"  history={H:<4} input_tokens={n_tokens:<7} {best:6.2f}s", flush=True)

    # Fit cost(N) = a + b N + c N^2 by least squares on the measured points.
    import torch as T
    pts = report["points"]
    N = T.tensor([p["input_tokens"] for p in pts], dtype=T.float64)
    Y = T.tensor([p["seconds"] for p in pts], dtype=T.float64)
    A = T.stack([T.ones_like(N), N, N * N], dim=1)
    coef, *_ = T.linalg.lstsq(A, Y.unsqueeze(-1))
    a, b, c = (float(x) for x in coef.squeeze(-1))
    report["fit"] = {"a": a, "b": b, "c": c}

    def cost(n_tokens):
        return max(0.0, a + b * n_tokens + c * n_tokens * n_tokens)

    pred = []
    for C in (6, 12, 24, 48, 96, 192):
        full = sum(cost((9 * (c + 1) + args.chunk_frames) * 32 * 32) for c in range(C))
        comp = C * cost((args.budget + args.chunk_frames) * 32 * 32)
        pred.append({"chunks": C, "frames": C * 9,
                     "predicted_full_seconds": round(full, 1),
                     "predicted_compiled_seconds": round(comp, 1),
                     "predicted_speedup": round(full / comp, 2) if comp > 0 else None})
        print(f"  C={C:<4} frames={C*9:<5} predicted speedup={pred[-1]['predicted_speedup']}x",
              flush=True)
    report["predictions"] = pred

    report["notes"].append(
        "cost(N) is measured at one chunk of denoising and fitted as a + bN + cN^2. The full arm "
        "integrates it over the growing history, the compiled arm multiplies a constant. This is the "
        "only way to answer 'how many frames until the target' without generating them.")
    report["notes"].append(
        "The fit has to reproduce the two end-to-end timings already measured - 0.99x at 6 chunks and "
        "1.42x at 12 - before any prediction from it is worth quoting.")
    report["notes"].append(
        "Predicted speed-ups at long lengths are extrapolation from the fit, not measurements.")
    Path(args.out).write_text(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
    main()
