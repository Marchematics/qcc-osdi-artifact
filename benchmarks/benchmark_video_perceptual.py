"""Decode both arms to pixels and measure what "quality unchanged" actually means.

Every quality number in this work so far is a **latent** cosine. That is a proxy, and a strict one:
two clips that look the same to a viewer can have latents that differ by 0.08, because the latent
encodes the full residual and the VAE's decoder discards most of what differs. Reporting 0.92 as
"quality 0.92" is not wrong, it is just not a statement about the video.

So this decodes both arms through the Wan VAE and reports, on the decoded frames:

    PSNR       pixel fidelity, higher is better, 30+ usually indistinguishable
    SSIM       structural agreement
    max |d|    worst single-pixel deviation
    and writes PNG contact sheets for both arms so the difference can be LOOKED at

It also writes the per-frame PSNR curve, because the interesting failure mode is not "uniformly a bit
off" but "the last chunk drifts", and a mean hides which one it is.

**What this does not do**: it does not compute FVD, which needs a video encoder and a reference
corpus. PSNR/SSIM against the full-history arm answer "did the compilation change the pixels", which
is the question; FVD would answer "is it a good video", which is a different one and is not claimed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


# The Wan VAE config, written out rather than fetched.  from_single_file with no
# `config` argument tries to pull a config from a default Hub repo, which fails
# offline and - worse - would silently pick up whatever that repo happened to
# contain if it were reachable.  These values are the ones the 1.3B checkpoint was
# released with.
VAE_CONFIG = {
    "_class_name": "AutoencoderKLWan",
    "base_dim": 96,
    "z_dim": 16,
    "dim_mult": [1, 2, 4, 4],
    "num_res_blocks": 2,
    "attn_scales": [],
    "temperal_downsample": [False, True, True],
    "dropout": 0.0,
    "latents_mean": [-0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
                     0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921],
    "latents_std": [2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
                    3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160],
}


def load_vae(model_dir: str, device):
    import json
    import torch
    from diffusers.models.autoencoders.autoencoder_kl_wan import AutoencoderKLWan
    root = Path(model_dir)
    p = root / "Wan2.1_VAE.pth"
    if not p.exists():
        raise SystemExit(f"{p} missing")
    cfg_dir = root / "diffusers" / "vae"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    cfg_file = cfg_dir / "config.json"
    if not cfg_file.exists():
        cfg_file.write_text(json.dumps(VAE_CONFIG, indent=2))
    vae = AutoencoderKLWan.from_single_file(
        str(p), config=str(cfg_dir), torch_dtype=torch.float32).to(device).eval()
    return vae


def decode(vae, latent, device):
    """latent (1,C,F,H,W) -> frames (1,C,F,H*8,W*8) in [0,1].

    The latents must be UN-NORMALISED before decoding.  The Wan pipeline does:

        latents = latents / latents_std + latents_mean

    with the per-channel constants the checkpoint was trained with.  Passing raw
    latents to decode() - which is what this did first - produces a plausible
    looking texture rather than an error, and that texture is what I had been
    scoring with PSNR and SSIM.  Every perceptual number before this fix is void.
    """
    import torch
    cfg = vae.config
    z = latent.to(device).float()
    if getattr(cfg, "latents_mean", None) is not None and cfg.latents_mean:
        mean = torch.tensor(cfg.latents_mean, device=device, dtype=z.dtype).view(1, -1, 1, 1, 1)
        std = torch.tensor(cfg.latents_std, device=device, dtype=z.dtype).view(1, -1, 1, 1, 1)
        z = z / std + mean
    with torch.no_grad():
        out = vae.decode(z).sample
    return ((out.clamp(-1, 1) + 1) / 2).cpu()


def psnr(a, b):
    import torch
    mse = ((a - b) ** 2).mean().clamp_min(1e-12)
    return float(10 * torch.log10(1.0 / mse))


def ssim_simple(a, b):
    """Global SSIM with the standard constants; good enough to separate 'same' from 'drifted'."""
    import torch
    a, b = a.flatten(), b.flatten()
    mu_a, mu_b = a.mean(), b.mean()
    va, vb = a.var(unbiased=False), b.var(unbiased=False)
    cov = ((a - mu_a) * (b - mu_b)).mean()
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return float(((2 * mu_a * mu_b + c1) * (2 * cov + c2))
                 / ((mu_a ** 2 + mu_b ** 2 + c1) * (va + vb + c2)))


def to_png(frames, path):
    """Contact sheet: tiles the temporal axis left to right.

    `frames` is (B, C, F, H, W).  The temporal axis is dim 2, not dim 0 after
    dropping the batch - iterating dim 0 of frames[0] walks the CHANNELS, which
    is what produced "Cannot handle this data type: (1, 1, 33)": three PIL images
    of shape (F, H, W) instead of F images of shape (H, W, 3).
    """
    from PIL import Image
    import torch
    f = frames[0].permute(1, 0, 2, 3)   # (F,3,H,W)
    f = (f * 255).clamp(0, 255).to(torch.uint8)
    imgs = [Image.fromarray(t.permute(1, 2, 0).numpy()) for t in f]
    w, h = imgs[0].size
    sheet = Image.new("RGB", (w * len(imgs), h))
    for i, im in enumerate(imgs):
        sheet.paste(im, (i * w, 0))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--chunk-frames", type=int, default=9)
    ap.add_argument("--chunks", type=int, default=16)
    ap.add_argument("--budget", type=int, default=9)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=7777,
                    help="7777 is the seed where the fixed rule is worst (cos 0.828); "
                         "a perceptual check on the worst case is the useful one")
    ap.add_argument("--rule", default="recent")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--prompt", default=None,
                    help="real text conditioning. WITHOUT this the model generates an "
                         "unstructured texture, and a PSNR or SSIM between two textures says "
                         "nothing about whether a VIDEO was preserved. The number is real, the "
                         "claim it supports is not.")
    args = ap.parse_args()

    import torch
    _frac = os.environ.get("QCC_GPU_MEM_FRACTION")
    if _frac and torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(float(_frac))
        print(f"  [cap] {float(_frac):.0%} of each device", flush=True)

    sys.path.insert(0, str(Path(__file__).parent))
    from benchmark_video_history_selection import (
        denoise_chunk, choose, load_transformer)

    dtype = getattr(torch, args.dtype)
    device = torch.device(args.device)
    tr = load_transformer(args.model, dtype, device)
    vae = load_vae(args.model, device)

    ctx = None
    if args.prompt:
        from benchmark_video_prompted import encode_prompt
        ctx, _ = encode_prompt(args.model, args.prompt, device)
        print(f"  prompt encoded: {tuple(ctx.shape)}", flush=True)

    def run(rule):
        past = None
        for c in range(args.chunks):
            new, _ = denoise_chunk(tr, past, args.chunk_frames, args.steps,
                                   device, dtype, args.seed + c, ctx=ctx)
            past = new if past is None else torch.cat([past, new], dim=2)
            if rule is not None and past.shape[2] > args.budget:
                idx = choose(past.shape[2], args.budget, rule)
                past = past[:, :, idx].contiguous()
        return past[:, :, -args.chunk_frames:].float().cpu()

    full = run(None)
    comp = run(args.rule)

    lat_cos = float(torch.nn.functional.cosine_similarity(
        full.flatten(), comp.flatten(), dim=0))
    d = (full - comp).abs()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    report = {
        "probe": "video_perceptual", "model": args.model, "seed": args.seed,
        "chunks": args.chunks, "budget": args.budget, "rule": args.rule,
        "latent_cosine": lat_cos,
        "latent_rel_l1": float(d.mean() / full.abs().mean().clamp_min(1e-6)),
        "latent_max_abs": float(d.max()),
        "prompt": args.prompt,
    }

    if vae is None:
        report["decoded"] = None
    else:
        fa = decode(vae, full, device)
        fb = decode(vae, comp, device)
        report["decoded"] = {
            "psnr": psnr(fa, fb),
            "ssim": ssim_simple(fa, fb),
            "max_abs": float((fa - fb).abs().max()),
            "per_frame_psnr": [psnr(fa[:, i], fb[:, i]) for i in range(fa.shape[1])],
            "frames": int(fa.shape[1]),
            "resolution": [int(fa.shape[-2]), int(fa.shape[-1])],
        }
        to_png(fa, out / "full.png")
        to_png(fb, out / f"compiled_{args.rule}_b{args.budget}.png")
    (out / "perceptual.json").write_text(json.dumps(report, indent=1, default=str))

    print(json.dumps({k: v for k, v in report.items() if k != "decoded"}, indent=1))
    if report.get("decoded"):
        dd = report["decoded"]
        print(f"  decoded {dd['resolution'][0]}x{dd['resolution'][1]} x {dd['frames']} frames")
        print(f"  PSNR {dd['psnr']:.2f} dB   SSIM {dd['ssim']:.4f}   max|d| {dd['max_abs']:.4f}")
        print(f"  per-frame PSNR: " + " ".join(f"{p:.1f}" for p in dd["per_frame_psnr"]))


if __name__ == "__main__":
    main()
