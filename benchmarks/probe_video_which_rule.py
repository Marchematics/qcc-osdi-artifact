"""Find the property that says WHICH past to keep, instead of guessing another rule.

Four seeds measured so far, budget one chunk, 16 chunks:

    seed    recent    first-chunk    winner
    7777    0.82810   0.93523        first
    1234    0.94286   0.94613        first
    31337   0.95064   0.66466        recent
    4242    0.96178   0.96860        first

Same budget, same frame count, same speed, same state - the only difference is WHICH nine frames
survive, and the outcomes span 0.66 to 0.97. So the question is not "what is a better rule" but
"what observable distinguishes the trajectories where the early frames matter from those where the
recent ones do".

This records, per seed, statistics of the trajectory that could plausibly discriminate:

  chunk_drift[k]      mean |chunk k - chunk k-1| / mean |chunk k|   - how fast content moves
  drift_trend         drift of later chunks relative to earlier ones - still moving, or settled
  first_vs_rest       similarity of chunk 0 to the chunks that follow
  last_vs_rest        similarity of the final chunk to the ones before it
  early_energy        share of total frame-to-frame change that happens in the first chunk

Then the rule comparison is run on the same seeds, and the two are joined on seed. The variable to
look for is one whose value separates the seeds where `recent` wins from those where `first` wins -
that is the signal an adaptive rule would need, and if no such variable exists in this list, that is
itself the answer: the choice is not predictable from the trajectory so far.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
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


def trajectory(tr, chunks, chunk_frames, steps, device, dtype, seed):
    """Generate the FULL-history trajectory and keep every chunk."""
    import torch
    sys.path.insert(0, str(Path(__file__).parent))
    from benchmark_video_history_selection import denoise_chunk

    parts = []
    past = None
    for c in range(chunks):
        new, _ = denoise_chunk(tr, past, chunk_frames, steps, device, dtype, seed + c)
        past = new if past is None else torch.cat([past, new], dim=2)
        parts.append(new.float().cpu())
    return parts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--chunk-frames", type=int, default=9)
    ap.add_argument("--chunks", type=int, default=16)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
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

    report = {"probe": "video_which_rule", "model": args.model,
              "chunks": args.chunks, "chunk_frames": args.chunk_frames,
              "per_seed": {}, "notes": []}

    for seed in args.seeds:
        parts = trajectory(tr, args.chunks, args.chunk_frames, args.steps,
                           device, dtype, seed)
        n = len(parts)

        def rel(a, b):
            return float((a - b).abs().mean() / a.abs().mean().clamp_min(1e-6))

        drift = [rel(parts[k], parts[k - 1]) for k in range(1, n)]
        first_vs = [rel(parts[0], parts[k]) for k in range(1, n)]
        last_vs = [rel(parts[-1], parts[k]) for k in range(n - 1)]
        # Frame-to-frame change inside the first chunk vs inside the last chunk.
        def inner_change(p):
            if p.shape[2] < 2:
                return 0.0
            return float((p[:, :, 1:] - p[:, :, :-1]).abs().mean())
        early_energy = inner_change(parts[0])
        late_energy = inner_change(parts[-1])
        total = early_energy + late_energy
        report["per_seed"][str(seed)] = {
            "drift_mean": sum(drift) / len(drift),
            "drift_first_half": sum(drift[: len(drift) // 2]) / max(1, len(drift) // 2),
            "drift_second_half": sum(drift[len(drift) // 2:]) / max(1, len(drift) - len(drift) // 2),
            "first_vs_later_min": min(first_vs),
            "first_vs_later_mean": sum(first_vs) / len(first_vs),
            "last_vs_earlier_mean": sum(last_vs) / len(last_vs),
            "early_inner_change": early_energy,
            "late_inner_change": late_energy,
            "early_share_of_change": early_energy / total if total else 0.0,
        }
        r = report["per_seed"][str(seed)]
        print(f"  seed {seed}: drift={r['drift_mean']:.4f} "
              f"(first {r['drift_first_half']:.4f} / second {r['drift_second_half']:.4f}) "
              f"first_vs_later={r['first_vs_later_mean']:.4f} "
              f"early_share={r['early_share_of_change']:.3f}", flush=True)

    report["notes"].append(
        "These are candidate discriminators, not conclusions. The intended use is to join them with "
        "the rule comparison on seed and look for a variable whose value separates the seeds where "
        "`recent` wins from those where `first` wins. If none separates them, the honest reading is "
        "that the choice is not predictable from the trajectory so far - which is a stronger and "
        "more useful statement than another heuristic.")
    report["notes"].append(
        "The trajectory is generated with FULL history, so these statistics describe the content, "
        "not the compilation; a compiled run would take a different path.")
    Path(args.out).write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report["per_seed"], indent=1)[:1600])


if __name__ == "__main__":
    main()
