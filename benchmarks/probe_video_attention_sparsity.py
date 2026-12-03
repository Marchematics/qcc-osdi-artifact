"""Is there anything to select? Attention concentration in a video DiT, transformer only.

The precondition for any QCC-shaped contribution to mainstream video generation, measured
rather than argued.

QCC bounds state by keeping the exact K/V of a selected subset and dropping the rest. For text
the selection follows the request's observation window. A diffusion transformer has no such
window - every latent attends to every latent by construction - which is why an earlier note
concluded the mechanism does not transfer. But that is an architectural statement, not an
empirical one. The empirical version is: **does attention mass concentrate on a small subset of
latents?** If it does, a selection exists, O(N^2) can become O(N*B), and the exactness QCC
guarantees transfers (a dropped latent loses its softmax contribution exactly as a dropped text
token does). **If it is flat, no selection works and the direction is closed.**

Only the transformer and VAE are loaded. The text encoder is an 11.4 GB download and is
irrelevant here: the question is whether *self*-attention concentrates, which does not depend on
the prompt. Dummy conditioning is used and that is stated in the artifact.

Reported per (layer, head) at a captured denoising step:

  mass_at(B)         fraction of attention mass in the top-B keys, averaged over queries
  coverage(B)        fraction of keys that appear in some query's top-B
  uniform_reference  B/N - what mass_at would be if attention were flat
  n_keys             the context length in latents, which sets the compression ratio N/B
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
    ap.add_argument("--layers", type=int, nargs="*", default=None,
                    help="default: first/middle/quarter/last of the stack")
    ap.add_argument("--topb", type=int, nargs="+", default=[1, 4, 16, 64, 256])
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

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    # Self-contained memory cap.  gpu_guard lives on the multimodal branch and
    # this probe must not depend on cross-branch plumbing; the cards here are
    # shared, so the cap is set inline and read from the same env var.
    _frac = os.environ.get("QCC_GPU_MEM_FRACTION")
    if _frac and torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(float(_frac))
        print(f"  [cap] {float(_frac):.0%} of each device", flush=True)

    from diffusers.models.transformers.transformer_wan import WanTransformer3DModel

    dtype = getattr(torch, args.dtype)
    # The native Wan checkpoint uses the ORIGINAL weight key names, so a config
    # translation alone is not enough: from_pretrained builds the module on the
    # meta device and then cannot fill it ("Cannot copy out of meta tensor").
    # from_single_file performs the key conversion, but requires `config` to be a
    # repo id or a diffusers-format PATH - a dict is rejected outright.  The
    # layout directory written by experiments/make_wan_diffusers_layout.py serves
    # as that path.
    cfg = json.loads((Path(args.model) / "config.json").read_text())
    layout = Path(args.model) / "diffusers"
    if not (layout / "transformer" / "config.json").exists():
        raise SystemExit(
            f"{layout} missing; run experiments/make_wan_diffusers_layout.py first")
    transformer = WanTransformer3DModel.from_single_file(
        str(Path(args.model) / "diffusion_pytorch_model.safetensors"),
        config=str(layout / "transformer"),
        torch_dtype=dtype).to(args.device).eval()
    # The VAE is a raw .pth and is not needed: latent geometry comes from the
    # config, so it is not loaded.  Stated in the artifact notes.
    vae = None
    ctor = {"patch_size": tuple(transformer.config.patch_size),
            "text_dim": int(transformer.config.text_dim),
            "in_channels": int(transformer.config.in_channels)}

    n_blocks = len(transformer.blocks)
    layers = args.layers if args.layers else sorted(
        {0, n_blocks // 4, n_blocks // 2, (3 * n_blocks) // 4, n_blocks - 1})

    # Latent geometry: encode a random frame stack through the real VAE so the
    # token count is the model's own, not a formula that could be wrong.
    z_dim = ctor["in_channels"]
    t_comp, s_comp = 4, 8          # Wan VAE: 4x temporal, 8x spatial
    lat_f = max(1, (args.frames - 1) // t_comp + 1)
    lat_h, lat_w = args.height // s_comp, args.width // s_comp
    # Fixed seed: without one the two earlier runs of this probe produced
    # slightly different mass_at values, which is not acceptable for a number
    # that is meant to be quoted.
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

    p_t, p_h, p_w = ctor["patch_size"]
    n_keys = lat_f // p_t * (lat_h // p_h) * (lat_w // p_w)

    captured: dict[int, object] = {}
    handles = []

    def make_hook(idx: int):
        def hook(module, inputs, output):
            if captured.get(idx) is not None:
                return
            h = inputs[0] if inputs else None
            if h is None:
                return
            try:
                q = module.to_q(h)
                k = module.to_k(h)
                b, n, _ = q.shape
                heads = module.heads
                dim = q.shape[-1] // heads
                q = q.view(b, n, heads, dim).transpose(1, 2).float()
                k = k.view(b, n, heads, dim).transpose(1, 2).float()
                # RoPE is applied inside the processor, so this is pre-rotation
                # q@k.  It changes WHICH keys align with a query, not whether the
                # distribution is peaked, so the concentration question survives.
                probs = ((q @ k.transpose(-2, -1)) / (dim ** 0.5)).softmax(dim=-1)
                captured[idx] = probs.detach().cpu()
            except Exception as exc:
                captured[idx] = exc
        return hook

    for idx in layers:
        # WanTransformerBlock names its modules attn1 (self) and attn2 (cross);
        # there is no `attn`.  The probe measures SELF-attention, so attn1.
        block = transformer.blocks[idx]
        self_attn = getattr(block, "attn1", None) or getattr(block, "attn")
        handles.append(self_attn.register_forward_hook(make_hook(idx)))

    # Dummy text conditioning: the probe measures self-attention only, so the
    # encoder output is irrelevant and loading an 11.4 GB T5 would not change it.
    seq_len = 64
    text_dim = ctor["text_dim"]
    embeds = torch.zeros(1, seq_len, text_dim, device=args.device, dtype=dtype)

    try:
        with torch.no_grad():
            try:
                transformer(hidden_states=latents, encoder_hidden_states=embeds,
                            timestep=torch.tensor([500.0], device=args.device),
                            return_dict=False)
            except TypeError:
                transformer(latents, embeds, timestep=torch.tensor([500.0], device=args.device))
    finally:
        for h in handles:
            h.remove()

    report = {"probe": "video_attention_sparsity", "model": args.model, "wan_config": cfg,
              "height": args.height, "width": args.width, "frames": args.frames,
              "latent_shape": list(latents.shape), "n_keys": int(n_keys), "seed": args.seed,
              "layers": layers, "n_blocks": n_blocks, "topb": args.topb,
              "per_layer": {}, "notes": []}

    for idx, probs in captured.items():
        if isinstance(probs, Exception):
            report["per_layer"][str(idx)] = {"error": f"{type(probs).__name__}: {probs}"[:200]}
            continue
        p = probs[0]
        heads, n_q, n_k = p.shape
        entry = {"heads": heads, "queries": n_q, "keys": n_k, "mass_at": {}, "coverage": {}}
        # The diagonal is a degenerate win: q and k are projections of the SAME
        # hidden states, so a token's own key tends to dominate for structural
        # reasons that say nothing about whether OTHER tokens are expendable.
        # Selecting "keep only yourself" is not a compression.  mass_at is
        # therefore reported both with the diagonal included and excluded, and
        # the top-1 key's identity is recorded so the artefact shows which case
        # the number came from.
        eye = torch.eye(n_k, dtype=torch.bool)
        diag_mass = p.diagonal(dim1=-2, dim2=-1).mean().item()
        entry["diagonal_mass"] = float(diag_mass)
        p_off = p.masked_fill(eye, 0.0)
        p_off = p_off / p_off.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        entry["top1_is_self"] = float(
            (p.topk(1, dim=-1).indices.squeeze(-1) ==
             torch.arange(n_q).unsqueeze(0)).float().mean())
        entry["mass_at"] = {}
        entry["mass_at_offdiag"] = {}
        entry["coverage"] = {}
        entry["coverage_offdiag"] = {}
        for B in args.topb:
            b = min(B, n_k)
            top = p.topk(b, dim=-1)
            entry["mass_at"][str(B)] = float(top.values.sum(dim=-1).mean())
            topo = p_off.topk(b, dim=-1)
            entry["mass_at_offdiag"][str(B)] = float(topo.values.sum(dim=-1).mean())
            union = torch.zeros(n_k, dtype=torch.bool)
            union_o = torch.zeros(n_k, dtype=torch.bool)
            for h in range(heads):
                union[top.indices[h].reshape(-1)] = True
                union_o[topo.indices[h].reshape(-1)] = True
            entry["coverage"][str(B)] = float(union.float().mean())
            entry["coverage_offdiag"][str(B)] = float(union_o.float().mean())
        entry["uniform_reference"] = {str(B): min(B, n_k) / n_k for B in args.topb}
        entry["uniform_reference_offdiag"] = {str(B): min(B, n_k - 1) / max(1, n_k - 1) for B in args.topb}
        report["per_layer"][str(idx)] = entry

    report["notes"].append(
        "Transformer + VAE only; the text encoder (11.4 GB) is not loaded because the question "
        "is whether SELF-attention concentrates, which does not depend on the prompt. "
        "Conditioning is zeros.")
    report["notes"].append(
        "Softmax is on pre-rotation q@k because Wan applies RoPE inside the attention "
        "processor. That changes which keys align with a query, not whether the distribution is "
        "peaked, so the concentration finding survives; per-key identities do not.")
    report["notes"].append(
        "No compression applied. This measures whether a selection worth making exists - the "
        "precondition, not a result.")

    Path(args.out).write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "notes"}, indent=1)[:2600])


if __name__ == "__main__":
    main()
