"""The compiled-history result with REAL text conditioning, not a zero placeholder.

Every measurement on this branch so far used zero text embedding, because the umt5-xxl encoder is
an 11.4 GB download that is irrelevant to wall-clock and to state accounting. It is not irrelevant
to the claim: "video length is not state" is a statement about *video generation*, and a reviewer
is entitled to ask whether it survives an actual prompt. This runs the same two arms with the real
pipeline's conditioning.

What changes and what does not:

- The conditioning path (tokenizer -> umt5 -> the transformer's cross-attention) is exercised for
  real, so the run is text-to-video rather than unconditional.
- The comparison is unchanged: `full` carries the whole past latent, `compiled` carries the most
  recent B frames exactly, both at the same chunking, so the rolling cost cancels.
- If the compiled gap is a property of the compilation it should look like the zero-conditioning
  result; if it widens, the prompt is using history the compilation discards, which is the honest
  way for this to fail.

The text encoder is loaded through the native Wan layout (a raw .pth plus the umt5 tokenizer),
since this checkpoint does not ship a diffusers pipeline.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path


def encode_prompt(model_dir: str, prompt: str, device):
    """Embeddings for `prompt` in the form the Wan transformer expects.

    Built through the reference `WanPipeline.encode_prompt` rather than by hand.
    Hand-rolling it produced (1, 226, 4096) - Wan's `text_len` - while the
    pipeline produces (1, 512, 4096) from `max_sequence_length=512` with its own
    padding and masking.  Fed the hand-rolled version, the transformer still runs
    and still returns a prediction, and the decoder renders texture; fed the
    pipeline's, the same loop and the same weights produce a sphere with a shadow
    on a lit surface.  That was the last of the four reasons this branch produced
    nothing recognisable.

    Returns (embeds, mask) with mask None; the mask is not used downstream and
    exists only because callers unpack two values.
    """
    import os
    import sys
    from pathlib import Path
    import torch

    root = Path(model_dir)
    layout = root / "diffusers"
    if not (layout / "transformer" / "config.json").exists():
        raise SystemExit(f"{layout} missing; run experiments/make_wan_diffusers_layout.py")

    from diffusers import WanPipeline
    from diffusers.models.autoencoders.autoencoder_kl_wan import AutoencoderKLWan
    from diffusers.models.transformers.transformer_wan import WanTransformer3DModel
    from diffusers.schedulers.scheduling_flow_match_euler_discrete import (
        FlowMatchEulerDiscreteScheduler)
    from transformers import T5EncoderModel, T5TokenizerFast

    enc_dir = Path(os.environ.get("QCC_UMT5_HF", str(root.parent / "umt5-hf")))
    if not (enc_dir / "pytorch_model.bin").exists():
        raise SystemExit(f"{enc_dir} missing; run experiments/convert_wan_t5.py")

    # Only the text tower is needed here.  Building the whole pipeline drags in
    # the transformer (5.3 GB) and the VAE, and callers already hold their own
    # copies - which is how this OOM'd with 23.5 GB of card available.  encode_prompt
    # never touches the transformer or the VAE, so they can be None.
    te = T5EncoderModel.from_pretrained(str(enc_dir), torch_dtype=torch.bfloat16)
    tok = T5TokenizerFast.from_pretrained(str(root / "google" / "umt5-xxl"))
    pipe = WanPipeline(tokenizer=tok, text_encoder=te, transformer=None, vae=None,
                       scheduler=FlowMatchEulerDiscreteScheduler(shift=3.0))
    pipe.text_encoder.to(device)
    with torch.no_grad():
        # Both sets: guidance needs the unconditional pass as well, and the
        # reference pipeline builds it from the empty prompt rather than from
        # zeros - zeros go through cross-attention differently.
        embeds, neg = pipe.encode_prompt(
            prompt=prompt, negative_prompt="", do_classifier_free_guidance=True,
            num_videos_per_prompt=1, max_sequence_length=512, device=device)
    del te, pipe
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    # Return the negative embedding as the second element: callers that do CFG
    # pass it as `neg_ctx`.  Returning the mask instead was a mismatch waiting to
    # be silently accepted.
    return embeds, neg


def load_transformer(model_dir: str, dtype, device):
    import torch
    from diffusers.models.transformers.transformer_wan import WanTransformer3DModel
    layout = Path(model_dir) / "diffusers"
    if not (layout / "transformer" / "config.json").exists():
        raise SystemExit(f"{layout} missing; run experiments/make_wan_diffusers_layout.py")
    return WanTransformer3DModel.from_single_file(
        str(Path(model_dir) / "diffusion_pytorch_model.safetensors"),
        config=str(layout / "transformer"), torch_dtype=dtype).to(device).eval()


def denoise(tr, past, n_new, steps, device, dtype, seed, ctx):
    import torch
    from diffusers.schedulers.scheduling_flow_match_euler_discrete import (
        FlowMatchEulerDiscreteScheduler)
    z_dim = int(tr.config.in_channels)
    lat_h, lat_w = (32, 32) if past is None else (past.shape[-2], past.shape[-1])
    g = torch.Generator(device="cpu").manual_seed(seed)
    new = torch.randn(1, z_dim, n_new, lat_h, lat_w, generator=g,
                      device="cpu").to(device=device, dtype=dtype)
    sched = FlowMatchEulerDiscreteScheduler()
    sched.set_timesteps(steps)
    with torch.no_grad():
        for t in sched.timesteps:
            x = new if past is None else torch.cat([past, new], dim=2)
            n_past = 0 if past is None else past.shape[2]
            try:
                pred = tr(hidden_states=x, encoder_hidden_states=ctx,
                          timestep=t.expand(1).to(device), return_dict=False)[0]
            except TypeError:
                pred = tr(x, ctx, timestep=t.expand(1).to(device))[0]
            new = sched.step(pred[:, :, n_past:], t, new, return_dict=False)[0]
    return new


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt", default="a red ball rolling across a wooden table, "
                                        "cinematic lighting, smooth motion")
    ap.add_argument("--prompts", nargs="*", default=None,
                    help="run several prompts and report the compiled gap for each; "
                         "one prompt cannot distinguish a property of the compilation "
                         "from a property of that prompt")
    ap.add_argument("--chunk-frames", type=int, default=9)
    ap.add_argument("--chunks", type=int, default=16)
    ap.add_argument("--budget", type=int, default=9)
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
    ctx, ctx_mask = encode_prompt(args.model, args.prompt, device)
    print(f"  prompt encoded: {tuple(ctx.shape)}", flush=True)

    report = {"probe": "video_prompted", "model": args.model, "prompt": args.prompt,
              "chunk_frames": args.chunk_frames, "chunks": args.chunks,
              "budget": args.budget, "steps": args.steps, "modes": {}, "notes": []}
    finals = {}

    prompts = args.prompts if args.prompts else [args.prompt]
    per_prompt = {}
    for pi, prompt in enumerate(prompts):
        if pi > 0:
            ctx, ctx_mask = encode_prompt(args.model, prompt, device)
        print(f"  --- prompt {pi}: {prompt[:52]}", flush=True)
        for mode in ("full", "recent"):
            t0 = time.time()
            past = None
            for c in range(args.chunks):
                new = denoise(tr, past, args.chunk_frames, args.steps, device, dtype,
                              args.seed + c, ctx)
                past = new if past is None else torch.cat([past, new], dim=2)
                if mode != "full" and past.shape[2] > args.budget:
                    past = past[:, :, past.shape[2] - args.budget:].contiguous()
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
            finals[mode] = past[:, :, -args.chunk_frames:].float().cpu()
            per_prompt.setdefault(prompt, {})[mode] = {
                "seconds": round(time.time() - t0, 3),
                "resident_frames": int(past.shape[2]),
                "resident_bytes": int(past.numel() * past.element_size()),
            }
            print(f"    {mode:8s} {time.time()-t0:8.2f}s resident={int(past.shape[2])}", flush=True)
        a, b = finals["full"], finals["recent"]
        per_prompt[prompt]["recent"]["vs_full_rel_l1"] = float(
            (b - a).abs().mean() / a.abs().mean().clamp_min(1e-6))
        per_prompt[prompt]["recent"]["vs_full_cos"] = float(
            torch.nn.functional.cosine_similarity(b.flatten(), a.flatten(), dim=0))
    report["prompts"] = per_prompt
    report["modes"] = per_prompt[prompts[0]]

    cosines = [v["recent"]["vs_full_cos"] for v in per_prompt.values()]
    speedups = [v["full"]["seconds"] / v["recent"]["seconds"] for v in per_prompt.values()]
    report["summary"] = {
        "n_prompts": len(per_prompt),
        "cos_min": min(cosines), "cos_max": max(cosines),
        "cos_mean": sum(cosines) / len(cosines),
        "speedup_min": round(min(speedups), 3), "speedup_max": round(max(speedups), 3),
        "speedup_mean": round(sum(speedups) / len(speedups), 3),
        "state_cut": round(per_prompt[prompts[0]]["full"]["resident_bytes"]
                           / per_prompt[prompts[0]]["recent"]["resident_bytes"], 2),
    }

    report["notes"].append(
        "Real text conditioning via umt5-xxl, unlike every other measurement on this branch. The "
        "purpose is to test whether the compiled-history gap is a property of the compilation or an "
        "artefact of unconditional generation.")
    report["notes"].append(
        "Same chunking in both arms, so the cost of rolling a non-autoregressive checkpoint is "
        "present in both and cancels in the comparison.")
    report["notes"].append(
        "One prompt, one seed. This is a check on the conditioning path, not a prompt sweep.")
    Path(args.out).write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report, indent=1)[:2000])


if __name__ == "__main__":
    main()
