"""The paradigm, executable: generate long video from a COMPILED history.

QCC's claim, stripped of text specifics, is that the state which must stay resident across
generation steps is the request's working set rather than the input, at O(B) with B flat in the
input length, retaining exact values and positions. For video the analogue is:

    video length is not state - a clip of F frames does not require generation state that grows
    with F; what must persist is a compiled working set of past frames.

This makes that falsifiable on a checkpoint that exists, rather than waiting for an
autoregressive video model with a cacheable KV path.

Construction. A bidirectional DiT generates a clip from a latent prefix, which is exactly what
rolling generation uses to extend one. So a long video is produced chunk by chunk, each chunk
conditioned on some representation of everything before it:

  full      the whole past latent is carried  -> state grows linearly in the number of chunks
  compiled  a fixed B of past frames is kept, chosen and exact -> state is O(B) in the length

Both run at the SAME chunking, so the difference between them is the compilation and not the
out-of-distribution effect of chunked conditioning, which afflicts both equally. That control is
the point of the full arm.

Reported: the resident latent state per arm in frames and bytes, and quality as the relative L1
and cosine between the compiled run's final chunk and the full run's - plus, against the full
arm, whether that gap grows as the number of chunks grows, which is the actual claim.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path


def load_transformer(model_dir: str, dtype, device):
    import torch
    from diffusers.models.transformers.transformer_wan import WanTransformer3DModel
    layout = Path(model_dir) / "diffusers"
    if not (layout / "transformer" / "config.json").exists():
        raise SystemExit(f"{layout} missing; run experiments/make_wan_diffusers_layout.py")
    return WanTransformer3DModel.from_single_file(
        str(Path(model_dir) / "diffusion_pytorch_model.safetensors"),
        config=str(layout / "transformer"), torch_dtype=dtype).to(device).eval()


def denoise_chunk(tr, past_latents, n_new_frames, steps, device, dtype, seed):
    """Denoise `n_new_frames` frames conditioned on `past_latents` (may be None).

    The conditioning mechanism a rolling bidirectional model actually uses: the
    past frames are placed as leading latent frames of the input and held fixed,
    and the loss/velocity is taken over the new frames. That is the standard
    "extend the clip" construction and needs no retraining.
    """
    import torch
    from diffusers.schedulers.scheduling_flow_match_euler_discrete import (
        FlowMatchEulerDiscreteScheduler)

    z_dim = int(tr.config.in_channels)
    p_t, p_h, p_w = tuple(tr.config.patch_size)
    # Spatial size is taken from the past when there is one, so chunks line up.
    if past_latents is not None:
        _, _, _, lat_h, lat_w = past_latents.shape
    else:
        lat_h = lat_w = 32
    g = torch.Generator(device="cpu").manual_seed(seed)
    new = torch.randn(1, z_dim, n_new_frames, lat_h, lat_w, generator=g,
                      device="cpu").to(device=device, dtype=dtype)

    # Wan uses flow_shift 3.0 at 480p and 5.0 at 720p; the scheduler default
    # is 1.0.  With the wrong shift the denoising trajectory is wrong and the
    # model produces texture - which is exactly what every earlier video run
    # on this branch produced, and why the quality axis had to be rebuilt.
    _shift = float(os.environ.get("QCC_FLOW_SHIFT", "3.0"))
    sched = FlowMatchEulerDiscreteScheduler(shift=_shift)
    sched.set_timesteps(steps)
    embeds = torch.zeros(1, 64, int(tr.config.text_dim), device=device, dtype=dtype)

    with torch.no_grad():
        for t in sched.timesteps:
            if past_latents is None:
                x = new
                n_past = 0
            else:
                x = torch.cat([past_latents, new], dim=2)
                n_past = past_latents.shape[2]
            tt = t.expand(1).to(device)
            try:
                pred = tr(hidden_states=x, encoder_hidden_states=embeds,
                          timestep=tt, return_dict=False)[0]
            except TypeError:
                pred = tr(x, embeds, timestep=tt)[0]
            pred_new = pred[:, :, n_past:]
            new = sched.step(pred_new, t, new, return_dict=False)[0]
    return new


def compile_history(all_frames, budget, mode):
    """Reduce a latent history of F frames to at most `budget` frames.

    `recent` keeps the most recent `budget` frames, which is the natural
    fixed-state choice and the baseline a selection has to beat. The frames kept
    are exact - no merging, no resampling - which is the property QCC's guarantee
    is about.
    """
    F = all_frames.shape[2]
    if mode == "full" or F <= budget:
        return all_frames, F
    if mode == "recent":
        return all_frames[:, :, F - budget:].contiguous(), budget
    raise ValueError(mode)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--chunk-frames", type=int, default=9, help="frames generated per chunk")
    ap.add_argument("--chunks", type=int, nargs="+", default=[1, 2, 4, 8],
                    help="how many chunks, i.e. the video-length axis")
    ap.add_argument("--budget", type=int, default=9,
                    help="frames of past kept when compiling; the O(B) constant")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch
    _frac = os.environ.get("QCC_GPU_MEM_FRACTION")
    if _frac and torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(float(_frac))
        print(f"  [cap] {float(_frac):.0%} of each device", flush=True)

    dtype = getattr(torch, args.dtype)
    device = torch.device(args.device)
    tr = load_transformer(args.model, dtype, device)

    report = {"probe": "video_compiled_history", "model": args.model,
              "chunk_frames": args.chunk_frames, "budget": args.budget,
              "steps": args.steps, "results": {}, "notes": []}

    for n_chunks in args.chunks:
        for mode in ("full", "recent"):
            t0 = time.time()
            past = None
            for c in range(n_chunks):
                new = denoise_chunk(tr, past, args.chunk_frames, args.steps,
                                    device, dtype, args.seed + c)
                past = new if past is None else torch.cat([past, new], dim=2)
                past, kept = compile_history(past, args.budget, mode)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
            rec = report["results"].setdefault(str(n_chunks), {})
            rec[mode] = {
                "seconds": round(time.time() - t0, 3),
                "resident_frames": int(past.shape[2]),
                "resident_bytes": int(past.numel() * past.element_size()),
                "final_chunk": past[:, :, -args.chunk_frames:].float().cpu(),
            }
            # Tensor kept out of the JSON.
            rec[mode]["final_chunk"] = None
            rec.setdefault("_last", {})[mode] = past[:, :, -args.chunk_frames:].float().cpu()
            print(f"  chunks={n_chunks} mode={mode:7s} {time.time()-t0:7.2f}s "
                  f"resident={int(past.shape[2])} frames", flush=True)

    # Compare each compiled run with the full run at the same chunk count.
    for n_chunks, rec in report["results"].items():
        a = rec.get("_last", {}).get("full")
        b = rec.get("_last", {}).get("recent")
        if a is None or b is None:
            continue
        rec["recent"]["vs_full_rel_l1"] = float(
            (b - a).abs().mean() / a.abs().mean().clamp_min(1e-6))
        rec["recent"]["vs_full_cos"] = float(
            torch.nn.functional.cosine_similarity(b.flatten(), a.flatten(), dim=0))
    for rec in report["results"].values():
        rec.pop("_last", None)

    report["notes"].append(
        "Both arms use the same chunking, so the out-of-distribution cost of chunked conditioning "
        "is present in both and cancels in the comparison. A bidirectional DiT was not trained "
        "autoregressively; that is why the control exists.")
    report["notes"].append(
        "resident_frames is the actual latent history carried between chunks: it grows with the "
        "chunk count in the full arm and is pinned at the budget in the compiled arm. That is the "
        "O(B) claim in bytes, and vs_full_cos is whether it cost anything.")
    report["notes"].append(
        "The compiled arm uses `recent` - keep the most recent B frames - which is the natural "
        "fixed-state rule and the baseline a query-conditioned selection would have to beat. No "
        "text-conditioned selection is used, so this tests the paradigm's state claim, not a "
        "selection rule.")
    Path(args.out).write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report["results"], indent=1)[:2200])


if __name__ == "__main__":
    main()
