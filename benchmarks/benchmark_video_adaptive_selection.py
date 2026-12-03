"""The adaptive rule, built on the discriminator that survived an out-of-sample test.

Fixed rules have now been tried three times and lost in aggregate. Six seeds of the rule comparison:

  rule               worst     best      mean
  recent             0.82810   0.96178   0.92304
  keep-first-chunk   0.66466   0.96860   0.88722

`recent` leads on both the worst case and the mean, so the target is not "beat recent on average" but
"beat max(recent, first) on every seed": 0.93523, 0.94613, 0.95064, 0.96860, 0.94282, 0.92471 -
mean 0.94469, worst 0.92471 against recent's 0.92304 / 0.82810.

The discriminator, and the reason this is not another guess:

  seed    rule won by   first_vs_rest
  4242    first         1.4967
  1234    first         2.4278
  7777    first         2.8584
  90210   recent        3.4635
  31337   recent        5.1000

`first_vs_rest` - the mean absolute difference between the first chunk and the chunks that follow it
- separates the two classes at 2.8584 / 3.4635. The direction was read off 31337 alone and HELD on
90210, which had not been measured when the variable was chosen, so it is not a selection artefact of
testing nine candidates against one example.

Mechanistically: when the trajectory has moved far from its start, the start is a stale
representation and keeping it hurts; when it has not moved far, the start is still a good anchor.

The rule is therefore: compute `first_vs_rest` from the history already in hand, keep the first chunk
if it is below the threshold, otherwise keep the most recent chunk. No extra forward pass, no
attention, no future.

**The threshold's margin is 0.605 (2.8584 vs 3.4635), about 21% relative, over 2 positive and 3
negative examples.** That is thin, and this script exists to widen the sample rather than to assume
the threshold is right: it takes a list of seeds, runs both rules and the statistic on each, and
reports the accuracy of the adaptive choice against the oracle `max(recent, first)`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Midpoint of the observed gap.  Stated as a constant so it is obvious that it is
# fitted to five seeds and is the thing most likely to be wrong.
DEFAULT_THRESHOLD = 3.16


def first_vs_rest(parts):
    """Mean |first chunk - each later chunk| / |first chunk|, from chunks in hand."""
    import torch
    a = parts[0]
    vals = []
    for b in parts[1:]:
        vals.append(float((a - b).abs().mean() / a.abs().mean().clamp_min(1e-6)))
    return sum(vals) / len(vals) if vals else 0.0


def run_arm(tr, chunks, chunk_frames, steps, device, dtype, seed, rule, threshold):
    """Generate with one fixed rule, plus the statistic, on the same trajectory."""
    import torch
    sys.path.insert(0, str(Path(__file__).parent))
    from benchmark_video_history_selection import denoise_chunk, choose

    past = None
    parts = []
    decisions = []
    for c in range(chunks):
        new, _ = denoise_chunk(tr, past, chunk_frames, steps, device, dtype, seed + c)
        # `parts` must hold the ORIGINAL chunks, in order: first_vs_rest compares
        # the first chunk against the chunks that follow it, and the diagnostic
        # that established the threshold computed it that way.  Collecting the
        # KEPT history instead would make parts[1] whichever chunk survived the
        # previous truncation, which is a different quantity.
        parts.append(new.float().cpu())
        past = new if past is None else torch.cat([past, new], dim=2)
        if past.shape[2] > chunk_frames:  # truncate to one chunk of history
            F = past.shape[2]
            use = rule
            if rule == "adaptive":
                stat = first_vs_rest(parts)
                use = "first" if stat < threshold else "recent"
                decisions.append({"chunk": c, "stat": stat, "kept": use})
            idx = choose(F, chunk_frames, "first" if use == "first" else "recent")
            past = past[:, :, idx].contiguous()
    return past[:, :, -chunk_frames:].float().cpu(), decisions


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--chunk-frames", type=int, default=9)
    ap.add_argument("--chunks", type=int, default=16)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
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
    from benchmark_video_history_selection import load_transformer
    tr = load_transformer(args.model, dtype, device)

    report = {"probe": "video_adaptive_selection", "model": args.model,
              "chunks": args.chunks, "chunk_frames": args.chunk_frames,
              "threshold": args.threshold, "per_seed": {}, "notes": []}

    for seed in args.seeds:
        # `full` is the reference this seed is scored against.
        ref, _ = run_arm(tr, args.chunks, args.chunk_frames, args.steps,
                         device, dtype, seed, "recent", args.threshold)  # placeholder shape
        sys.path.insert(0, str(Path(__file__).parent))
        from benchmark_video_history_selection import denoise_chunk
        past = None
        for c in range(args.chunks):
            new, _ = denoise_chunk(tr, past, args.chunk_frames, args.steps, device, dtype, seed + c)
            past = new if past is None else torch.cat([past, new], dim=2)
        ref = past[:, :, -args.chunk_frames:].float().cpu()

        outs = {}
        for rule in ("recent", "first", "adaptive"):
            out, dec = run_arm(tr, args.chunks, args.chunk_frames, args.steps,
                               device, dtype, seed, rule, args.threshold)
            outs[rule] = {
                "cos": float(torch.nn.functional.cosine_similarity(
                    out.flatten(), ref.flatten(), dim=0)),
                "decisions": dec,
            }
        oracle = max(outs["recent"]["cos"], outs["first"]["cos"])
        report["per_seed"][str(seed)] = {
            "recent": outs["recent"]["cos"],
            "first": outs["first"]["cos"],
            "adaptive": outs["adaptive"]["cos"],
            "oracle_max": oracle,
            "chose_first": bool(outs["adaptive"]["decisions"]
                                and outs["adaptive"]["decisions"][0]["kept"] == "first"),
            "regret": oracle - outs["adaptive"]["cos"],
        }
        r = report["per_seed"][str(seed)]
        print(f"  seed {seed}: recent={r['recent']:.5f} first={r['first']:.5f} "
              f"adaptive={r['adaptive']:.5f} oracle={r['oracle_max']:.5f} "
              f"regret={r['regret']:.5f}", flush=True)

    vals = list(report["per_seed"].values())
    for key in ("recent", "first", "adaptive", "oracle_max"):
        col = [v[key] for v in vals]
        report.setdefault("summary", {})[key] = {
            "min": min(col), "max": max(col), "mean": sum(col) / len(col)}
    report["summary"]["mean_regret"] = sum(v["regret"] for v in vals) / len(vals)
    report["summary"]["n_seeds"] = len(vals)

    report["notes"].append(
        "The adaptive rule uses only history already generated, so it costs nothing extra; it picks "
        "between the two candidate sets the fixed rules already define.")
    report["notes"].append(
        "The threshold is fitted to five seeds and is the weakest part of this. The point of running "
        "more seeds is to see the regret, not to confirm the threshold.")
    report["notes"].append(
        "The reference is each seed's own full-history arm, so the comparison never crosses seeds.")
    Path(args.out).write_text(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
    main()
