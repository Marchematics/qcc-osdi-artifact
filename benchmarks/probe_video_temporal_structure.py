"""Is video length state? Decompose DiT attention by TEMPORAL distance.

A paradigm-level question, not an incremental one.

QCC's claim is that what must stay resident is the request's working set, not the context.
The video analogue is: **does the generation state have to grow with the number of frames?**
In a bidirectional DiT it does by construction - the latent is (F, H, W) and every patch attends
to every other. But "attends to" is architectural. The question that decides whether a compiled
temporal state is possible is:

    for a query at frame f, how is its attention mass distributed over frames?

* If it lands almost entirely on frame f and a few neighbours, a **temporal window is nearly
  lossless**, the dominant long-video cost - the part growing with F^2 - can be cut, and the
  framed claim "video length is not state" becomes measurable.
* If it spreads evenly over all frames, the temporal axis is genuinely all-to-all and the claim
  fails the way the spatial-sparsity one did.

Reported per layer and head-averaged:

  same_frame      mass on the query's own frame
  within_1/2/4    mass within +/- that many frames
  within_frac(F)  mass within +/- F/8, F/4, F/2 frames, so the profile is visible at any length
  uniform_ref     what within_k would be if attention were flat over frames, i.e. (2k+1)/F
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
    ap.add_argument("--frames", type=int, default=33)
    ap.add_argument("--layers", type=int, nargs="*", default=None)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--temporal-correlation", type=float, default=0.0,
                    help="0 = iid latents; >0 blends each latent frame toward the "
                         "previous one, which is what a real video latent looks like. "
                         "iid noise has no temporal structure, so a uniform temporal "
                         "attention profile on it may say more about the model's default "
                         "than about real video.")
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
    gh, gw = lat_h // p_h, lat_w // p_w
    gf = max(1, lat_f // p_t)
    n_tok = gf * gh * gw

    # Patch order in Wan is (f, h, w) flattened, so frame index = token // (gh*gw).
    frame_of = torch.arange(n_tok) // (gh * gw)

    captured: dict[int, torch.Tensor] = {}
    handles = []

    def make_hook(idx: int):
        def hook(module, inputs, output):
            if captured.get(idx) is not None:
                return
            h = inputs[0] if inputs else None
            if h is None:
                return
            try:
                q, k = module.to_q(h), module.to_k(h)
                b, n, _ = q.shape
                heads = module.heads
                dim = q.shape[-1] // heads
                q = q.view(b, n, heads, dim).transpose(1, 2).float()
                k = k.view(b, n, heads, dim).transpose(1, 2).float()
                probs = ((q @ k.transpose(-2, -1)) / dim ** 0.5).softmax(dim=-1)
                captured[idx] = probs.detach().cpu()
            except Exception as exc:
                captured[idx] = exc
        return hook

    for idx in layers:
        block = tr.blocks[idx]
        sa = getattr(block, "attn1", None) or getattr(block, "attn")
        handles.append(sa.register_forward_hook(make_hook(idx)))

    g = torch.Generator(device="cpu").manual_seed(args.seed)
    latents = torch.randn(1, z_dim, lat_f, lat_h, lat_w, generator=g, device="cpu")
    # iid noise has no temporal structure, so the model has no reason to prefer a
    # nearby frame and a uniform temporal profile would describe the model's
    # DEFAULT rather than its behaviour on real content.  a>0 blends each frame
    # toward the previous one, which is what a real video latent looks like.
    _a = float(getattr(args, "temporal_correlation", 0.0))
    if _a > 0 and latents.shape[2] > 1:
        for _fi in range(1, latents.shape[2]):
            latents[:, :, _fi] = _a * latents[:, :, _fi - 1] + (1 - _a) * latents[:, :, _fi]
    latents = latents.to(device=args.device, dtype=dtype)
    embeds = torch.zeros(1, 64, int(tr.config.text_dim), device=args.device, dtype=dtype)
    try:
        with torch.no_grad():
            try:
                tr(hidden_states=latents, encoder_hidden_states=embeds,
                   timestep=torch.tensor([500.0], device=args.device), return_dict=False)
            except TypeError:
                tr(latents, embeds, timestep=torch.tensor([500.0], device=args.device))
    finally:
        for h in handles:
            h.remove()

    report = {"probe": "video_temporal_structure", "model": args.model,
              "latent_shape": list(latents.shape), "grid_fhw": [gf, gh, gw],
              "n_keys": int(n_tok), "frames_latent": int(gf), "layers": layers,
              "per_layer": {}, "notes": []}

    fq = frame_of.unsqueeze(1)          # (n_q, 1)
    fk = frame_of.unsqueeze(0)          # (1, n_k)
    dist = (fq - fk).abs()              # (n_q, n_k) in frames

    for idx, probs in captured.items():
        if isinstance(probs, Exception):
            report["per_layer"][str(idx)] = {"error": f"{type(probs).__name__}: {probs}"[:200]}
            continue
        p = probs[0].mean(dim=0)        # (n_q, n_k), head-averaged
        if p.shape[0] != n_tok:
            report["per_layer"][str(idx)] = {
                "error": f"query count {p.shape[0]} != patch grid {n_tok}"}
            continue
        entry = {"keys": int(p.shape[1])}
        for k in (0, 1, 2, 4, 8):
            m = (dist <= k).float()
            entry[f"within_{k}"] = float((p * m).sum(dim=-1).mean())
            entry[f"uniform_ref_within_{k}"] = float(
                (m.sum(dim=-1).float() / p.shape[1]).mean())
        for name, frac in (("eighth", 8), ("quarter", 4), ("half", 2)):
            k = max(1, gf // frac)
            m = (dist <= k).float()
            entry[f"within_{name}"] = float((p * m).sum(dim=-1).mean())
            entry[f"uniform_ref_{name}"] = float((m.sum(dim=-1).float() / p.shape[1]).mean())
        report["per_layer"][str(idx)] = entry

    report["notes"].append(
        "Softmax is on pre-rotation q@k because Wan applies RoPE inside the processor; that "
        "changes which frames align with a query, not how mass spreads across frames, which is "
        "the quantity here.")
    report["notes"].append(
        "Transformer only, zero conditioning. Temporal spread is a property of the "
        "spatio-temporal mixing in the block, not of the prompt.")
    report["notes"].append(
        "within_k is compared against uniform_ref_within_k = (2k+1)/F, the value a flat "
        "distribution over frames would give. The ratio is the concentration in time.")
    Path(args.out).write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "notes"}, indent=1)[:2600])


if __name__ == "__main__":
    main()
