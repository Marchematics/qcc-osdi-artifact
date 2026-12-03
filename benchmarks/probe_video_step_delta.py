"""How much of a video DiT's per-step work is redundant? Per-token step-to-step change.

This measures the headroom for the one QCC-shaped lever that mainstream video actually
supports. QCC's insight is not "attention is sparse" - the sparsity probe closed that, showing
the budget a layer needs grows with the token count - it is **compile once, reuse across many
steps, keeping the reused value exact**. A diffusion transformer has no KV to reuse, but it does
have something with the same structure: the intermediate features fn at step t are close to fn at
step t-1 because the latent moves only slightly.

Existing training-free methods exploit this uniformly - skip a whole block or a whole step -
which spends the budget the same way on a static background patch and on a moving object. The
QCC-shaped version would select per token: reuse the cached value where the token barely moves,
recompute exactly where it does.

**That is only worth building if the change is concentrated.** So this measures, for every
denoising step and every captured block:

  frac_below(e)   fraction of TOKENS whose relative change from the previous step is below e
  gini            inequality of the per-token change, so "a few tokens move a lot" is visible
                    rather than averaged away

If a large fraction of tokens sit below a small epsilon, a selective scheme skips most of the
work at most steps. If the change is uniform, uniform skipping is already optimal and this
direction is closed the way the sparsity one was.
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
    ap.add_argument("--height", type=int, default=256)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--frames", type=int, default=9)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--layers", type=int, nargs="*", default=None)
    ap.add_argument("--eps", type=float, nargs="+", default=[0.001, 0.01, 0.05, 0.1])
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

    from diffusers.models.transformers.transformer_wan import WanTransformer3DModel
    from diffusers.schedulers.scheduling_flow_match_euler_discrete import (
        FlowMatchEulerDiscreteScheduler)

    dtype = getattr(torch, args.dtype)
    cfg = json.loads((Path(args.model) / "config.json").read_text())
    layout = Path(args.model) / "diffusers"
    if not (layout / "transformer" / "config.json").exists():
        raise SystemExit(f"{layout} missing; run experiments/make_wan_diffusers_layout.py")
    tr = WanTransformer3DModel.from_single_file(
        str(Path(args.model) / "diffusion_pytorch_model.safetensors"),
        config=str(layout / "transformer"), torch_dtype=dtype).to(args.device).eval()

    n_blocks = len(tr.blocks)
    layers = args.layers if args.layers else sorted(
        {0, n_blocks // 4, n_blocks // 2, (3 * n_blocks) // 4, n_blocks - 1})

    p_t, p_h, p_w = tuple(tr.config.patch_size)
    z_dim = int(tr.config.in_channels)
    lat_f = max(1, (args.frames - 1) // 4 + 1)
    lat_h, lat_w = args.height // 8, args.width // 8
    n_tok = lat_f // p_t * (lat_h // p_h) * (lat_w // p_w)

    # Capture each selected block's OUTPUT at every step.  The block output is what
    # a caching scheme would reuse; capturing the input would only show the
    # previous block's output.
    step_out: dict[int, torch.Tensor] = {}
    handles = []

    def make_hook(idx: int):
        def hook(module, inputs, output):
            h = output[0] if isinstance(output, tuple) else output
            step_out[idx] = h.detach().float().cpu()
        return hook

    for idx in layers:
        handles.append(tr.blocks[idx].register_forward_hook(make_hook(idx)))

    sched = FlowMatchEulerDiscreteScheduler()
    sched.set_timesteps(args.steps)
    g = torch.Generator(device="cpu").manual_seed(args.seed)
    latents = torch.randn(1, z_dim, lat_f, lat_h, lat_w, generator=g,
                          device="cpu").to(device=args.device, dtype=dtype)
    text_dim = int(tr.config.text_dim)
    embeds = torch.zeros(1, 64, text_dim, device=args.device, dtype=dtype)

    # cur[i] holds the last captured output for layer i, so the first step has no
    # predecessor and is reported as null rather than as a change from nothing.
    prev: dict[int, torch.Tensor] = {}
    series: list[dict] = []
    try:
        with torch.no_grad():
            for si, t in enumerate(sched.timesteps):
                step_out.clear()
                tt = t.expand(1).to(args.device)
                try:
                    pred = tr(hidden_states=latents, encoder_hidden_states=embeds,
                              timestep=tt, return_dict=False)[0]
                except TypeError:
                    pred = tr(latents, embeds, timestep=tt)[0]
                latents = sched.step(pred, t, latents, return_dict=False)[0]

                entry = {"step": si, "per_layer": {}}
                for idx in layers:
                    cur = step_out.get(idx)
                    if cur is None:
                        continue
                    if idx not in prev:
                        entry["per_layer"][str(idx)] = {"first_step": True}
                        prev[idx] = cur
                        continue
                    a, b = prev[idx], cur
                    if a.shape != b.shape:
                        entry["per_layer"][str(idx)] = {"shape_changed": True}
                        prev[idx] = cur
                        continue
                    # Relative per-token L1 change, averaged over channels.
                    num = (b - a).abs().mean(dim=-1).reshape(-1)
                    den = a.abs().mean(dim=-1).reshape(-1).clamp_min(1e-6)
                    rel = (num / den)
                    entry["per_layer"][str(idx)] = {
                        "frac_below": {str(e): float((rel < e).float().mean()) for e in args.eps},
                        "median": float(rel.median()),
                        "mean": float(rel.mean()),
                        "p90": float(rel.quantile(0.9)),
                        "tokens": int(rel.numel()),
                    }
                    prev[idx] = cur
                series.append(entry)
    finally:
        for h in handles:
            h.remove()

    # Pool over steps: the fraction of tokens below eps, averaged across the
    # trajectory, is the number that says how much work a selective scheme skips.
    report = {"probe": "video_step_delta", "model": args.model, "steps": args.steps,
              "n_tokens": int(n_tok), "layers": layers, "eps": args.eps,
              "n_blocks": n_blocks, "seed": args.seed,
              "pooled": {}, "per_step": series, "notes": []}
    for idx in layers:
        rows = [s["per_layer"][str(idx)] for s in series
                if str(idx) in s["per_layer"] and "frac_below" in s["per_layer"][str(idx)]]
        if not rows:
            continue
        report["pooled"][str(idx)] = {
            "steps_measured": len(rows),
            "frac_below": {str(e): sum(r["frac_below"][str(e)] for r in rows) / len(rows)
                           for e in args.eps},
            "median_of_medians": float(torch.tensor([r["median"] for r in rows]).median()),
            "median_of_p90": float(torch.tensor([r["p90"] for r in rows]).median()),
        }

    report["notes"].append(
        "Transformer only, zero conditioning. The question is how much a block's output moves "
        "between adjacent denoising steps, which the step schedule drives more than the prompt "
        "does; a conditional run would be the follow-up, not the precondition.")
    report["notes"].append(
        "frac_below(e) is the share of tokens whose per-token relative change is under e, "
        "averaged across the measured trajectory. It is the fraction of per-token work a "
        "selective reuse scheme could skip at that tolerance.")
    Path(args.out).write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items()
                      if k not in ("notes", "per_step")}, indent=1)[:2500])


if __name__ == "__main__":
    main()
