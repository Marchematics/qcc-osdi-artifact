"""Measure a real training-free speedup on a video DiT, with the quality cost reported.

The lever this builds on is the one the two precondition probes left standing:

* attention is not bounded in the token count (the budget a layer needs grows with N), so
  sparse attention is not the route;
* the per-token step-to-step change is **uniform**, median ~= p90, so per-token selective reuse
  has no headroom beyond uniform skipping.

Uniform skipping is therefore the correct granularity, and its headroom is set by how much a
block's output moves per step. That is what this measures end to end.

Method: run the same prompt-free denoising trajectory twice.

  baseline   every step computes the whole stack
  cached     a suffix of the stack is computed every `--cache-every` steps and reused in
             between, which is the standard DeepCache-style pattern

Both are timed with CUDA synchronisation around the whole loop, and the outputs are compared as
relative L1 and cosine on the final latent. Speedup without a quality number is not a result, so
both are always reported together.

Three schedules are compared because the interesting regime is not "cache at a fixed step count"
but "spend more steps, cache harder": if per-step change falls with more steps, a 50-step cached
run can be both faster than a 20-step baseline and closer to the 50-step reference.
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


def run_trajectory(tr, latents0, embeds, steps, device, *, cache_from=None, cache_every=1):
    """One denoising trajectory. Returns (final_latents, seconds, blocks_computed)."""
    import torch
    from diffusers.schedulers.scheduling_flow_match_euler_discrete import (
        FlowMatchEulerDiscreteScheduler)

    # Wan uses flow_shift 3.0 at 480p and 5.0 at 720p; the scheduler default
    # is 1.0.  With the wrong shift the denoising trajectory is wrong and the
    # model produces texture - which is exactly what every earlier video run
    # on this branch produced, and why the quality axis had to be rebuilt.
    _shift = float(os.environ.get("QCC_FLOW_SHIFT", "3.0"))
    sched = FlowMatchEulerDiscreteScheduler(shift=_shift)
    sched.set_timesteps(steps)
    latents = latents0.clone()
    n_blocks = len(tr.blocks)

    cached: dict[int, torch.Tensor] = {}
    handles = []
    skip_now = {"v": False}
    computed = {"n": 0}

    if cache_from is not None:
        # Blocks at index >= cache_from are skipped on cached steps.  A
        # forward_pre_hook cannot skip a block, so the hook records the input and
        # the block is bypassed by patching its forward for the duration.
        originals = {}
        for idx in range(cache_from, n_blocks):
            blk = tr.blocks[idx]
            originals[idx] = blk.forward

            def make(idx_, orig):
                def fwd(*a, **kw):
                    if skip_now["v"] and idx_ in cached:
                        return cached[idx_]
                    out = orig(*a, **kw)
                    h = out[0] if isinstance(out, tuple) else out
                    cached[idx_] = h
                    computed["n"] += 1
                    return out
                return fwd
            blk.forward = make(idx, originals[idx])
        handles.append(originals)
    else:
        # Count the baseline's blocks too, so the two runs are comparable.
        for idx in range(n_blocks):
            blk = tr.blocks[idx]
            def make(orig):
                def fwd(*a, **kw):
                    computed["n"] += 1
                    return orig(*a, **kw)
                return fwd
            blk.forward = make(blk.forward)

    # A cached run patches only the suffix, so the counter alone under-reports its
    # total work. Track the whole-stack equivalent instead: every step computes the
    # prefix, and a skipped step computes none of the suffix.
    prefix_blocks = 0 if cache_from is None else cache_from

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    try:
        with torch.no_grad():
            for si, t in enumerate(sched.timesteps):
                skip_now["v"] = (cache_from is not None and cache_every > 1
                                 and si % cache_every != 0 and bool(cached))
                _skipped_steps = 0
                if cache_from is not None:
                    _skipped_steps = sum(
                        1 for _s in range(si + 1)
                        if cache_every > 1 and _s % cache_every != 0 and _s > 0)
                    computed["whole"] = computed.get("whole", 0) + (
                        n_blocks if not skip_now["v"] else cache_from)
                tt = t.expand(1).to(device)
                try:
                    pred = tr(hidden_states=latents, encoder_hidden_states=embeds,
                              timestep=tt, return_dict=False)[0]
                except TypeError:
                    pred = tr(latents, embeds, timestep=tt)[0]
                latents = sched.step(pred, t, latents, return_dict=False)[0]
    finally:
        if cache_from is not None:
            for idx, orig in handles[0].items():
                tr.blocks[idx].forward = orig
    if device.type == "cuda":
        torch.cuda.synchronize()
    return latents, time.time() - t0, computed["n"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--height", type=int, default=256)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--frames", type=int, default=9)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--warmup", type=int, default=1)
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
    n_blocks = len(tr.blocks)
    p_t, p_h, p_w = tuple(tr.config.patch_size)
    z_dim = int(tr.config.in_channels)
    lat_f = max(1, (args.frames - 1) // 4 + 1)
    lat_h, lat_w = args.height // 8, args.width // 8
    text_dim = int(tr.config.text_dim)

    g = torch.Generator(device="cpu").manual_seed(args.seed)
    lat0 = torch.randn(1, z_dim, lat_f, lat_h, lat_w, generator=g,
                       device="cpu").to(device=device, dtype=dtype)
    embeds = torch.zeros(1, 64, text_dim, device=device, dtype=dtype)

    # Schedules: (label, steps, cache_from, cache_every).  cache_from is the block
    # index the cache starts at; a deeper start caches less and costs less speedup.
    # The levers are (how far down the stack the cache starts) x (how often a step
    # recomputes it). Saving = (1 - cache_from/n_blocks) * (1 - 1/cache_every).
    # The earlier run only reached 0.25, i.e. 1.33x, which is why it looked like an
    # efficiency loss rather than an unexplored knob.
    third = n_blocks // 3
    schedules = [
        ("baseline_20", 20, None, 1),
        ("cache_from50_e2", 20, n_blocks // 2, 2),      # save .25 -> ~1.33x
        ("cache_from50_e3", 20, n_blocks // 2, 3),      # save .333 -> ~1.5x
        ("cache_from50_e4", 20, n_blocks // 2, 4),      # save .375 -> ~1.6x
        ("cache_from33_e3", 20, third, 3),              # save .444 -> ~1.8x
        ("cache_from33_e4", 20, third, 4),              # save .5   -> ~2.0x
        ("cache_from20_e3", 20, n_blocks // 5, 3),      # save .533 -> ~2.1x
        ("cache_from20_e4", 20, n_blocks // 5, 4),      # save .6   -> ~2.5x
        ("cache_from33_e8", 20, third, 8),              # save .583 -> ~2.4x
    ]

    for _ in range(args.warmup):
        run_trajectory(tr, lat0, embeds, 5, device)

    report = {"probe": "video_cache_speedup", "model": args.model, "n_blocks": n_blocks,
              "latent_shape": list(lat0.shape), "seed": args.seed, "runs": {},
              "notes": []}
    ref = {}
    for label, steps, cfrom, cevery in schedules:
        out, secs, nblk = run_trajectory(tr, lat0, embeds, steps, device,
                                         cache_from=cfrom, cache_every=cevery)
        rec = {"steps": steps, "cache_from": cfrom, "cache_every": cevery,
               "seconds": round(secs, 3), "blocks_computed": nblk}

        if label == "baseline_20":
            ref["20"] = out.clone()
        report["runs"][label] = rec
        print(f"  {label:22s} {secs:7.3f}s  blocks={nblk}", flush=True)

    base20 = report["runs"]["baseline_20"]["seconds"]
    base50 = None
    for label, rec in report["runs"].items():
        rec["speedup_vs_20"] = round(base20 / rec["seconds"], 3)
        rec["speedup_vs_50"] = round(base50 / rec["seconds"], 3) if base50 else None
        out, _, _ = run_trajectory(tr, lat0, embeds, rec["steps"], device,
                                   cache_from=rec["cache_from"], cache_every=rec["cache_every"])
        ref_out = ref["20"]
        rec["vs_baseline_same_steps_rel_l1"] = float(
            (out - ref_out).abs().mean() / ref_out.abs().mean().clamp_min(1e-6))
        rec["vs_baseline_same_steps_cos"] = float(
            torch.nn.functional.cosine_similarity(
                out.flatten(), ref_out.flatten(), dim=0))

    report["notes"].append(
        "Quality is reported against the same-step-count baseline, so a cached run is compared "
        "with what it is replacing, not with a different schedule. The 20- and 50-step baselines "
        "are themselves different outputs; that gap is the schedule's, not the cache's.")
    report["notes"].append(
        "No text encoder: conditioning is zeros. Wall-clock and the relative-change numbers are "
        "unaffected by that, but absolute sample quality is not meaningful here and is not "
        "reported.")
    Path(args.out).write_text(json.dumps(report, indent=1))
    print(json.dumps(report["runs"], indent=1)[:2000])


if __name__ == "__main__":
    main()
