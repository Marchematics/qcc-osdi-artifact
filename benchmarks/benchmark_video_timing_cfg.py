"""What the acceleration actually is, at the budget that preserves quality.

Every timing on this branch was measured with ONE forward pass per denoising step. The correct
pipeline runs TWO - conditional and unconditional - because Wan needs classifier-free guidance at 5.0
and without it the output is texture, not video. So the existing speed-up numbers are ratios within a
baseline nobody would run.

This measures the two arms properly:

    full      the whole past latent, guidance on
    compiled  the last B frames, guidance on, B set to the measured B* rather than to 9

and reports wall-clock, the ratio, and the resident state of each arm. B is a parameter because the
interesting question is not "how fast is truncating to 9" (answer: fast, and the video is wrong) but
"how fast is truncating to whatever preserves quality".

## Why the ratio is the result

The absolute seconds move with whatever else is on the shared card. Both arms run in the same process
on the same device, so the ratio is the quantity that belongs to the method.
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
    ap.add_argument("--chunk-frames", type=int, default=9)
    ap.add_argument("--chunks", type=int, nargs="+", default=[6, 12, 18])
    ap.add_argument("--budget", type=int, default=54,
                    help="frames of history kept; the B* measured for the shortest tested length")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=7777)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch
    _frac = os.environ.get("QCC_GPU_MEM_FRACTION")
    if _frac and torch.cuda.is_available():
        torch.cuda.set_process_memory_fraction = torch.cuda.set_per_process_memory_fraction
        torch.cuda.set_per_process_memory_fraction(float(_frac))
        print(f"  [cap] {float(_frac):.0%} of each device", flush=True)

    sys.path.insert(0, str(Path(__file__).parent))
    from benchmark_video_history_selection import denoise_chunk, choose, load_transformer
    from benchmark_video_prompted import encode_prompt

    dtype = getattr(torch, args.dtype)
    device = torch.device(args.device)

    # Encode first, then free the text tower: T5 11.4 GB plus the transformer 5.3 GB
    # exceeds the cap, and the failure looks like a tiny allocation against a full card.
    ctx, neg = encode_prompt(args.model, args.prompt, device)
    print(f"  prompt encoded: {tuple(ctx.shape)}", flush=True)
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    tr = load_transformer(args.model, dtype, device)
    print(f"  transformer loaded, {torch.cuda.memory_allocated()/2**30:.1f} GB", flush=True)

    report = {"probe": "video_timing_cfg", "model": args.model, "prompt": args.prompt,
              "budget": args.budget, "steps": args.steps, "results": [], "notes": []}

    def run(chunks, rule):
        past = None
        max_state = 0
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.time()
        for c in range(chunks):
            new, _ = denoise_chunk(tr, past, args.chunk_frames, args.steps, device, dtype,
                                   args.seed + c, ctx=ctx, guidance=5.0, neg_ctx=neg)
            past = new if past is None else torch.cat([past, new], dim=2)
            max_state = max(max_state, int(past.shape[2]))
            if rule is not None and past.shape[2] > args.budget:
                idx = choose(past.shape[2], args.budget, rule)
                past = past[:, :, idx].contiguous()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return time.time() - t0, max_state, int(past.shape[2])

    for chunks in args.chunks:
        full_t, full_peak, full_end = run(chunks, None)
        comp_t, comp_peak, comp_end = run(chunks, "recent")
        row = {
            "chunks": chunks,
            "frames_generated": chunks * args.chunk_frames,
            "full_seconds": round(full_t, 2),
            "compiled_seconds": round(comp_t, 2),
            "speedup": round(full_t / comp_t, 3) if comp_t > 0 else None,
            "full_peak_state_frames": full_peak,
            "compiled_peak_state_frames": comp_peak,
            "state_cut_at_peak": round(full_peak / comp_peak, 2) if comp_peak else None,
            "budget": args.budget,
            "budget_fraction_of_final_history": round(args.budget / (chunks * args.chunk_frames), 3),
        }
        report["results"].append(row)
        print(f"  chunks={chunks:<3} full={full_t:8.2f}s compiled={comp_t:7.2f}s "
              f"speedup={row['speedup']:.2f}x  peak state {full_peak}->{comp_peak}",
              flush=True)

    report["notes"].append(
        "Both arms run with classifier-free guidance at 5.0, two forward passes per step. Earlier "
        "timings on this branch used one, so they are not comparable to these.")
    report["notes"].append(
        "The compiled arm keeps B frames, with B set to the measured B* rather than to 9: truncating "
        "to 9 is fast and the video is wrong, which is not an acceleration worth reporting.")
    report["notes"].append(
        "The ratio is the result; absolute seconds move with whatever else shares the card.")
    Path(args.out).write_text(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
    main()
