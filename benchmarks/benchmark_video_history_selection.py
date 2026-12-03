"""Which past frames should survive? QCC's selection question, on the frame axis.

`experiments/video_compiled_history_results.md` established the paradigm: resident history pinned
at B frames while the video grows, 3.51x faster at 8 chunks, cosine 0.952. But the compiled arm
there used `recent` - keep the last B frames - which is the most naive fixed-state rule there is
and has no notion of what the next chunk needs. Every point of quality lost at 4 and 8 chunks is
headroom for a rule that keeps the RELEVANT past instead of the LATEST.

On text, QCC's rule is: score each historical key by the attention it receives from the current
request's observation window, keep the top B, retain their exact values and positions. The direct
analogue here scores each past FRAME by the attention it receives from the chunk currently being
generated. That is the candidate this measures, against the rules it has to beat:

  recent    the last B frames                      - the baseline from the previous result
  first     the first B frames                     - does the anchor matter more than recency?
  uniform   B frames evenly spaced over the past   - is coverage enough without a signal?
  attn      top-B by attention from the new chunk  - the QCC-shaped rule
  attn_uniform  top-B attention within an even skeleton - signal plus forced coverage

All rules keep the SAME number of frames, so a difference is a difference in what is kept, and the
frames kept are exact - no merging, no resampling.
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


def frame_attention(tr, past, new, device):
    """Per-past-frame attention mass from the new chunk's queries.

    Captured from the block at the middle of the stack, averaged over heads. One
    forward pass, no gradients - the same cost model as QCC's observation-window
    scoring, which also reads attention rather than adding a network.
    """
    import torch

    n_past = past.shape[2]
    x = torch.cat([past, new], dim=2)
    n_blocks = len(tr.blocks)
    idx = n_blocks // 2
    captured = {}

    def hook(module, inputs, output):
        if captured:
            return
        h = inputs[0] if inputs else None
        if h is None:
            return
        q, k = module.to_q(h), module.to_k(h)
        b, n, _ = q.shape
        heads = module.heads
        dim = q.shape[-1] // heads
        q = q.view(b, n, heads, dim).transpose(1, 2).float()
        k = k.view(b, n, heads, dim).transpose(1, 2).float()
        probs = ((q @ k.transpose(-2, -1)) / dim ** 0.5).softmax(dim=-1)
        captured["p"] = probs.detach()

    block = tr.blocks[idx]
    sa = getattr(block, "attn1", None) or getattr(block, "attn")
    h = sa.register_forward_hook(hook)
    try:
        with torch.no_grad():
            try:
                tr(hidden_states=x, encoder_hidden_states=torch.zeros(
                    1, 64, int(tr.config.text_dim), device=device,
                    dtype=x.dtype), timestep=torch.tensor([500.0], device=device),
                   return_dict=False)
            except TypeError:
                tr(x, torch.zeros(1, 64, int(tr.config.text_dim), device=device,
                                  dtype=x.dtype), timestep=torch.tensor([500.0], device=device))
    finally:
        h.remove()

    p = captured.get("p")
    if p is None:
        return None
    p = p[0].mean(dim=0)                       # (n_q, n_k)
    # past is (B, C, F, H, W) - five dims, not four.
    _, _, _, lat_h, lat_w = past.shape
    p_t, p_h, p_w = tuple(tr.config.patch_size)
    gh, gw = lat_h // p_h, lat_w // p_w
    per_frame = max(1, gh * gw)
    # Past frames occupy the first n_past*gh*gw keys; queries from the new chunk
    # are the last block.  Mass per past frame, summed over the new queries.
    n_new_tok = p.shape[0] - n_past * per_frame
    q_rows = p[-n_new_tok:, : n_past * per_frame]
    by_frame = q_rows.sum(dim=0).reshape(n_past, per_frame).sum(dim=-1)
    return by_frame.detach().float().cpu()


def choose(past_frames: int, budget: int, mode: str, scores=None) -> list[int]:
    """Frame indices to keep, sorted. All modes keep exactly min(budget, F)."""
    import torch
    F = past_frames
    if F <= budget:
        return list(range(F))
    if mode == "recent":
        return list(range(F - budget, F))
    if mode == "first":
        return list(range(budget))
    if mode == "uniform":
        return sorted({round(i * (F - 1) / (budget - 1)) for i in range(budget)})
    if mode in ("attn", "attn_prev", "attn_cur"):
        if scores is None:
            raise ValueError(
                "attn needs attention scores; got None. Silently falling back to "
                "recent is what hid this before - it made four different rules look "
                "identical.")
        return sorted(torch.topk(scores, budget).indices.tolist())
    if mode == "recent_plus_first":
        # The second seed showed the gap is seed-dependent, which means on some
        # seeds old frames carry content the compilation drops.  An anchor slot
        # costs one frame of the budget and tests whether identity/setup from the
        # start is what those seeds lose.
        return sorted(set([0] + list(range(F - budget + 1, F))))
    if mode == "change":
        # Keep the frames that differ most from their predecessor - keyframes
        # rather than latest frames.  Needs no attention, so it is a cheap
        # control for whether "informative" beats "recent" at all.
        import torch as _t
        if scores is None:
            return list(range(F - budget, F))
        return sorted(_t.topk(scores, budget).indices.tolist())
    if mode == "attn_uniform":
        # An even skeleton, then spend the remaining slots on the highest scores.
        skel = {round(i * (F - 1) / (budget - 1)) for i in range(budget)}
        rest = [int(i) for i in torch.argsort(scores, descending=True).tolist()
                if int(i) not in skel]
        keep = list(skel)
        for i in rest:
            if len(keep) >= budget:
                break
            keep.append(i)
        return sorted(set(keep))[:budget]
    # Fallback LAST, not in the middle.  It used to sit above the rules that follow
    # it, so any rule needing no `scores` (recent_plus_first) or arriving with
    # scores=None silently returned the recent selection instead - which is why
    # four supposedly different rules produced byte-identical kept lists.
    if scores is None:
        return list(range(F - budget, F))
    raise ValueError(mode)


def denoise_chunk(tr, past, n_new, steps, device, dtype, seed, capture_scores=False,
                  ctx=None, guidance=5.0, neg_ctx=None, lat_shape=None):
    """Denoise one chunk.  With capture_scores, also return per-past-frame attention
    from the LAST denoising step of this chunk.

    The zero-probe scorer used elsewhere asks a placeholder chunk what it attends to.
    That placeholder carries no content, so the answer is dominated by position and
    came out identical on every seed tried - [0..8] three times running, which is
    what an uninformative signal looks like.  Attention from a real chunk at a real
    step is the signal the paradigm actually describes.
    """
    import torch
    from diffusers.schedulers.scheduling_flow_match_euler_discrete import (
        FlowMatchEulerDiscreteScheduler)
    z_dim = int(tr.config.in_channels)
    if lat_shape is not None:
        lat_h, lat_w = int(lat_shape[0]), int(lat_shape[1])
    elif past is not None and past.shape[2] > 0:
        lat_h, lat_w = past.shape[-2], past.shape[-1]
    else:
        lat_h, lat_w = 32, 32
    g = torch.Generator(device="cpu").manual_seed(seed)
    new = torch.randn(1, z_dim, n_new, lat_h, lat_w, generator=g,
                      device="cpu").to(device=device, dtype=dtype)
    # Wan uses flow_shift 3.0 at 480p and 5.0 at 720p; the scheduler default
    # is 1.0.  With the wrong shift the denoising trajectory is wrong and the
    # model produces texture - which is exactly what every earlier video run
    # on this branch produced, and why the quality axis had to be rebuilt.
    _shift = float(os.environ.get("QCC_FLOW_SHIFT", "3.0"))
    sched = FlowMatchEulerDiscreteScheduler(shift=_shift)
    sched.set_timesteps(steps)
    # Zero conditioning by default; a real prompt overrides it when supplied.  The
    # distinction matters: on zero conditioning the model produces unstructured
    # texture, so any quality metric computed there is about texture, not video.
    embeds = (ctx if ctx is not None else
              torch.zeros(1, 64, int(tr.config.text_dim), device=device, dtype=dtype))
    n_past_fixed = 0 if past is None else past.shape[2]
    captured = {}
    if capture_scores and n_past_fixed > 0:
        block = tr.blocks[len(tr.blocks) // 2]
        sa = getattr(block, "attn1", None) or getattr(block, "attn")

        def hook(module, inputs, output):
            h = inputs[0] if inputs else None
            if h is None:
                return
            q, k = module.to_q(h), module.to_k(h)
            b, n, _ = q.shape
            heads = module.heads
            dim = q.shape[-1] // heads
            q = q.view(b, n, heads, dim).transpose(1, 2).float()
            k = k.view(b, n, heads, dim).transpose(1, 2).float()
            captured["p"] = ((q @ k.transpose(-2, -1)) / dim ** 0.5).softmax(dim=-1).detach()

        hh = sa.register_forward_hook(hook)
    else:
        hh = None

    # Classifier-free guidance, as the reference pipeline does it: one conditional
    # and one unconditional pass per step, combined as
    #     uncond + guidance * (cond - uncond)
    # Without it the sample drifts away from the prompt and the decoder renders
    # texture.  This was the last of three reasons every video on this branch was
    # texture, and the one that mattered most.
    if neg_ctx is None:
        neg_ctx = torch.zeros(1, 64, int(tr.config.text_dim), device=device, dtype=dtype)
    do_cfg = guidance is not None and guidance > 1.0

    try:
        with torch.no_grad():
            for t in sched.timesteps:
                x = new if past is None else torch.cat([past, new], dim=2)
                n_past = 0 if past is None else past.shape[2]
                tt = t.expand(1).to(device)
                try:
                    cond = tr(hidden_states=x, encoder_hidden_states=embeds, timestep=tt,
                              return_dict=False)[0]
                    if do_cfg:
                        uncond = tr(hidden_states=x, encoder_hidden_states=neg_ctx,
                                    timestep=tt, return_dict=False)[0]
                        pred = uncond + guidance * (cond - uncond)
                    else:
                        pred = cond
                except TypeError:
                    pred = tr(x, embeds, timestep=tt)[0]
                new = sched.step(pred[:, :, n_past:], t, new, return_dict=False)[0]
    finally:
        if hh is not None:
            hh.remove()

    if not capture_scores or "p" not in captured or n_past_fixed == 0:
        return new, None
    return new, _frame_scores(captured["p"][0].mean(dim=0),
                              n_past_fixed + n_new, n_new, tr)


def _frame_scores(p, n_total_frames, n_new_frames, tr):
    """Attention mass each frame receives from the chunk being denoised.

    Covers ALL frames in the sequence - the history AND the chunk currently being
    denoised - because the truncation that follows this capture chooses among all
    of them.  An earlier version scored only the history, which left the first
    truncation with no signal at all (nothing preceded it) and was wrong in
    principle for every later one too.
    """
    import torch
    n_keys = p.shape[1]
    per_frame = n_keys // n_total_frames
    if per_frame <= 0:
        return None
    q_rows = p[-n_new_frames * per_frame:, :]
    return q_rows.sum(dim=0).reshape(n_total_frames, per_frame).sum(dim=-1).float().cpu()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--chunk-frames", type=int, default=9)
    ap.add_argument("--chunks", type=int, default=8)
    ap.add_argument("--budget", type=int, default=9)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--modes", nargs="+",
                    default=["full", "recent", "first", "uniform", "attn", "attn_uniform"])
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--seeds", type=int, nargs="*", default=None,
                    help="run the whole rule comparison once per seed.  A single "
                         "seed cannot show whether a rule helps the WORST case, "
                         "which is what the second-seed result says matters.")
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

    report = {"probe": "video_history_selection", "model": args.model,
              "chunk_frames": args.chunk_frames, "chunks": args.chunks,
              "budget": args.budget, "steps": args.steps, "modes": {}, "notes": [],
              "per_seed": {}}
    seeds = args.seeds if args.seeds else [args.seed]
    for seed in seeds:
      args.seed = seed
      finals = {}
      print(f"  ===== seed {seed}", flush=True)
      for mode in args.modes:
          t0 = time.time()
          past = None
          kept_history = []
          real_scores = None
          for c in range(args.chunks):
              # Score BEFORE generating this chunk, from a cheap probe forward that
              # sees the current past and a zero placeholder for the new chunk.
              scores = None
              # Compare against the length AFTER this chunk is appended, because
              # that is the F choose() will see.  Using the pre-concat length left
              # scores=None on the first truncation while choose() already needed
              # them - which the old fallback masked by silently returning recent.
              _will_truncate = (past is not None
                                and past.shape[2] + args.chunk_frames > args.budget)
              if mode == "change" and _will_truncate:
                  # Mean absolute frame-to-frame difference, one scalar per frame.
                  d = (past[:, :, 1:] - past[:, :, :-1]).abs().mean(dim=(0, 1, 3, 4))
                  scores = torch.cat([d[:1], d]).float().cpu()
              if mode in ("attn", "attn_uniform") and _will_truncate:
                  z_dim = int(tr.config.in_channels)
                  probe = torch.zeros(1, z_dim, args.chunk_frames,
                                      past.shape[-2], past.shape[-1],
                                      device=device, dtype=dtype)
                  scores = frame_attention(tr, past, probe, device)
              new, real_scores = denoise_chunk(
                  tr, past, args.chunk_frames, args.steps, device, dtype,
                  args.seed + c, capture_scores=(mode in ("attn_prev", "attn_cur")))
              past = new if past is None else torch.cat([past, new], dim=2)
              # AFTER denoise_chunk, not before: the scores are captured during
              # THIS chunk's last denoising step, so reading real_scores earlier
              # would use the previous chunk's value - and at the first truncation
              # that value is None, because nothing preceded it.  That ordering is
              # what made this crash on its own assertion twice.
              if mode in ("attn_prev", "attn_cur"):
                  scores = (real_scores if real_scores is not None
                            and real_scores.numel() >= 2 else None)
              if mode != "full" and past.shape[2] > args.budget:
                  idx = choose(past.shape[2], args.budget, mode, scores)
                  kept_history.append(idx)
                  past = past[:, :, idx].contiguous()
              if torch.cuda.is_available():
                  torch.cuda.synchronize()
          report["modes"][mode] = {"seconds": round(time.time() - t0, 3),
                                   "resident_frames": int(past.shape[2]),
                                   "resident_bytes": int(past.numel() * past.element_size()),
                                   "kept_last": kept_history[-1] if kept_history else None}
          finals[mode] = past[:, :, -args.chunk_frames:].float().cpu()
          # Per-seed record.  The comparison below indexes this, so it must be
          # written for EVERY mode including full - a missing entry raised
          # KeyError: '1234' only after a whole seed of compute had run.
          report["per_seed"].setdefault(str(seed), {})[mode] = {
              "seconds": round(time.time() - t0, 3),
              "resident_frames": int(past.shape[2]),
              "kept_last": kept_history[-1] if kept_history else None,
          }
          print(f"  {mode:14s} {time.time()-t0:8.2f}s resident={int(past.shape[2])} "
                f"kept={report['modes'][mode]['kept_last']}", flush=True)

      # Compared WITHIN a seed: the full arm is that seed's own trajectory, since
      # a different seed is a different video and comparing across them would
      # measure the seed, not the rule.
      ref = finals.get("full")
      for mode in args.modes:
          if ref is None or mode == "full":
              continue
          f = finals[mode]
          cos = float(torch.nn.functional.cosine_similarity(
              f.flatten(), ref.flatten(), dim=0))
          rel = float((f - ref).abs().mean() / ref.abs().mean().clamp_min(1e-6))
          rec = report["per_seed"].setdefault(str(seed), {}).setdefault(mode, {})
          rec["vs_full_rel_l1"] = rel
          rec["vs_full_cos"] = cos
          print(f"    seed {seed} {mode:18s} cos={cos:.5f}", flush=True)
          report["modes"].setdefault(mode, {})["vs_full_cos"] = cos

    # Cross-seed summary: the worst case per rule is what matters, because a rule
    # that helps only the seeds that were already fine adds nothing.
    summary = {}
    for mode in args.modes:
        vals = [v[mode]["vs_full_cos"] for v in report["per_seed"].values()
                if mode in v and "vs_full_cos" in v.get(mode, {})]
        if vals:
            summary[mode] = {"n_seeds": len(vals), "cos_min": min(vals),
                             "cos_max": max(vals),
                             "cos_mean": sum(vals) / len(vals)}
    report["summary"] = summary

    report["notes"].append(
        "Every compiled mode keeps exactly min(budget, F) frames, so a difference between modes is "
        "a difference in WHICH past survives, not how much. Frames kept are exact - no merging.")
    report["notes"].append(
        "The attention modes score each past frame by the mass it receives from the new chunk, "
        "using a probe forward with a zero placeholder for the new chunk. That is the frame-axis "
        "analogue of QCC's observation-window scoring, and it costs one forward per chunk.")
    report["notes"].append(
        "`full` is the control: a bidirectional DiT was not trained autoregressively, so chunked "
        "conditioning costs quality in every arm, and the compiled arms are compared with it at the "
        "same chunking.")
    Path(args.out).write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report["modes"], indent=1)[:2400])


if __name__ == "__main__":
    main()
