"""Is anything recognisable being generated at all? One chunk, prompted, at several scales.

Every quality number in this work has been measured at 256x256 with 9 frames per chunk. Wan2.1 is a
480p, 81-frame model, so that configuration is far from the distribution it was trained on, and if the
model produces texture rather than content there then a latent cosine or a PSNR between two textures
says nothing about whether a VIDEO was preserved.

This generates ONE chunk under a real prompt at several scales and writes the decoded frames, so the
question "is there content to preserve" is answered by looking rather than assumed. It is deliberately
cheap: one chunk, no rolling, no baseline.

Scales are chosen to bracket the model's native operating point:

    256x256 x  9    what every previous measurement used
    480x480 x 21   4x the tokens, closer to native
    832x480 x 81   the model's documented output shape

If content appears only at the larger scales, then the earlier quality axis was measuring texture and
has to be redone where the model actually works.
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
    ap.add_argument("--prompt", default="a red ball rolling across a wooden table, "
                                        "cinematic lighting, smooth motion")
    ap.add_argument("--shapes", nargs="+", default=["256x256x9", "480x480x21", "832x480x81"])
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=7777)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    import torch
    _frac = os.environ.get("QCC_GPU_MEM_FRACTION")
    if _frac and torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(float(_frac))
        print(f"  [cap] {float(_frac):.0%} of each device", flush=True)

    sys.path.insert(0, str(Path(__file__).parent))
    from benchmark_video_history_selection import denoise_chunk, load_transformer
    from benchmark_video_prompted import encode_prompt
    from benchmark_video_perceptual import load_vae, decode, to_png

    dtype = getattr(torch, args.dtype)
    device = torch.device(args.device)
    # Order matters: T5 (11.4 GB) + transformer (5.3 GB) + VAE (0.5 GB) exceeds a
    # 70% cap on a 23.5 GB card, and the failure surfaces as an 80 MiB allocation
    # against a full device.  Encode first, keep only the embeddings (a few MB),
    # free the text tower, then load the video model.
    ctx, neg = encode_prompt(args.model, args.prompt, device)
    print(f"  prompt encoded: {tuple(ctx.shape)} -> {tuple(neg.shape)}", flush=True)
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    tr = load_transformer(args.model, dtype, device)
    vae = load_vae(args.model, device)
    print(f"  models loaded, {torch.cuda.memory_allocated()/2**30:.1f} GB allocated", flush=True)

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    report = {"probe": "video_content_check", "prompt": args.prompt, "scales": {}}

    for spec in args.shapes:
        h, w, f = (int(x) for x in spec.split("x"))
        n_chunk = max(1, (f - 1) // 4 + 1)
        try:
            lat_f = n_chunk
            lat_h, lat_w = h // 8, w // 8
            # Same call the A/B used, which produces content: past=None and an
            # explicit spatial shape.  Passing a zero-frame history tensor gave
            # texture and I could not explain the difference by reading, so the code
            # path is made identical rather than argued to be equivalent.
            new, _ = denoise_chunk(tr, None, n_chunk, args.steps, device, dtype,
                                   args.seed, ctx=ctx, guidance=5.0, neg_ctx=neg,
                                   lat_shape=(lat_h, lat_w))
            # Hash the latent and the decoded frame: if the A/B and this script
            # disagree, the hash says whether they diverged in denoising or in
            # decoding.  Guessing between those two cost most of a session.
            import hashlib
            lat_hash = hashlib.md5(new.float().cpu().numpy().tobytes()).hexdigest()[:12]
            frames = decode(vae, new, device)
            f0_hash = hashlib.md5(
                frames[0, :, 0].permute(1, 2, 0).numpy().tobytes()).hexdigest()[:12]
            print(f"  {spec}: lat_hash={lat_hash} frame0_hash={f0_hash} "
                  f"lat_sum={float(new.sum()):.1f}", flush=True)
            to_png(frames, out / f"content_{spec}.png")
            report["scales"][spec] = {"tokens": int(lat_f * lat_h * lat_w),
                                      "ok": True}
            print(f"  {spec}: {lat_f}x{lat_h}x{lat_w} latent -> {out}/content_{spec}.png",
                  flush=True)
        except Exception as exc:
            report["scales"][spec] = {"error": f"{type(exc).__name__}: {exc}"[:200]}
            print(f"  {spec}: FAILED {type(exc).__name__}: {str(exc)[:120]}", flush=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    (out / "content_check.json").write_text(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
    main()
