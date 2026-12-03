"""Build the offline RL dataset: (context, action, reward) for history selection.

## Why RL is the right shape here, not another heuristic

Three hand-designed selection rules have now been tried against `recent` (keep the latest B frames)
and all three lost in aggregate over six seeds:

    rule                     worst     best      mean
    recent                   0.82810   0.96178   0.92304
    keep-first-chunk         0.66466   0.96860   0.88722
    zero-probe attention     same as keep-first (the placeholder is positional)
    recent_plus_first        0.78859   0.91177   0.85018

while the spread across seeds for the SAME budget, SAME nine frames, SAME speed and SAME state is
0.665 to 0.969. So the quantity that matters is "which frames", it is worth up to 0.3 cosine, and no
fixed rule I have written captures it.

The selection is also genuinely sequential: the frames kept at one truncation change the trajectory
that every later truncation sees. That is a decision problem, and the reward (agreement with the
full-history trajectory) is measurable but not differentiable. So: learn the policy from reward.

## Formulation

A contextual bandit with a small, enumerable action set, because that is what the evidence supports.
The candidates are the two behaviours the measurements actually separate - keep the EARLY chunk, keep
the LATEST chunk - plus two mixtures. Any richer action space would need a per-frame value estimate,
and a leave-one-out estimate of that costs `F` extra trajectories per truncation, which is not a
starting point.

  context  phi(trajectory)   scalar features of the history in hand at each truncation
  action   a in CANDIDATES   which frame set to keep
  reward   cosine(compiled final chunk, full-history final chunk)

The policy is then a mapping phi -> a. Fitting it is the second script; this one only produces the
data, because a policy fitted and evaluated on the same seeds is the mistake this work has made twice
already.

## What is recorded

Per (seed, truncation) the context, each candidate's reward, and the oracle best. The dataset keeps
the seed id so the policy script can split by seed - a split by truncation would leak, since every
truncation of one seed shares that seed's trajectory.

Context features are chosen to be cheap and to include the signal that survived an out-of-sample
test: `first_vs_rest` separated "keep the early chunk" from "keep the latest" at 2.8584 / 3.4635,
predicted from one seed and confirmed on a second that had not been measured when it was chosen.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

CANDIDATES = ("first", "recent", "half_half", "uniform")


def choose_candidate(F: int, budget: int, name: str, scores=None) -> list[int]:
    """Frame indices for one candidate action. All keep exactly min(budget, F)."""
    import torch
    if F <= budget:
        return list(range(F))
    if name == "first":
        return list(range(budget))
    if name == "recent":
        return list(range(F - budget, F))
    if name == "half_half":
        h = budget // 2
        return sorted(list(range(h)) + list(range(F - (budget - h), F)))
    if name == "uniform":
        return sorted({round(i * (F - 1) / (budget - 1)) for i in range(budget)})
    raise ValueError(name)


def context_features(chunks, scores=None):
    """phi: scalar features of the history in hand. Cheap, no extra forward pass.

    `chunks` are the ORIGINAL generated chunks so far, in order. `first_vs_rest` is
    computed the same way as in probe_video_which_rule.py, because that is where the
    only signal that survived an out-of-sample test came from.
    """
    import torch
    a = chunks[0]
    rel = []
    for b in chunks[1:]:
        rel.append(float((a - b).abs().mean() / a.abs().mean().clamp_min(1e-6)))
    drift = []
    for k in range(1, len(chunks)):
        drift.append(float((chunks[k] - chunks[k - 1]).abs().mean()
                           / chunks[k].abs().mean().clamp_min(1e-6)))
    feats = {
        "first_vs_rest": sum(rel) / len(rel) if rel else 0.0,
        "first_vs_rest_min": min(rel) if rel else 0.0,
        "first_vs_rest_max": max(rel) if rel else 0.0,
        "drift_mean": sum(drift) / len(drift) if drift else 0.0,
        "drift_last": drift[-1] if drift else 0.0,
        "drift_first": drift[0] if drift else 0.0,
        "n_chunks": len(chunks),
    }
    # Attention profile shape, when a scorer was captured: is mass front- or
    # back-loaded?  This is the quantity a hand-written rule cannot express.
    if scores is not None and scores.numel() >= 2:
        s = scores.float()
        s = s / s.sum().clamp_min(1e-9)
        n = s.numel()
        half = max(1, n // 2)
        feats["attn_front_share"] = float(s[:half].sum())
        feats["attn_back_share"] = float(s[half:].sum())
        feats["attn_front_minus_back"] = feats["attn_front_share"] - feats["attn_back_share"]
        idx = torch.arange(n).float()
        mu = float((s * idx).sum())
        var = float((s * (idx - mu) ** 2).sum())
        feats["attn_centroid"] = mu / max(1, n - 1)   # 0 = front, 1 = back
        feats["attn_spread"] = var ** 0.5 / max(1, n - 1)
        feats["attn_max"] = float(s.max())
    return feats


def run_candidate(tr, seed, chunks, chunk_frames, steps, device, dtype, name,
                  reference, capture=False):
    """Generate `chunks` chunks keeping `name`'s selection, and score against reference."""
    import torch
    sys.path.insert(0, str(Path(__file__).parent))
    from benchmark_video_history_selection import denoise_chunk

    past = None
    originals = []
    records = []
    for c in range(chunks):
        scores = None
        new, real_scores = denoise_chunk(tr, past, chunk_frames, steps, device, dtype,
                                         seed + c, capture_scores=capture)
        originals.append(new.float().cpu())
        past = new if past is None else torch.cat([past, new], dim=2)
        if past.shape[2] > chunk_frames:
            F = past.shape[2]
            # Score the history that EXISTS now, before truncating: this is the
            # context the decision is actually made in.
            records.append(context_features(originals, real_scores))
            idx = choose_candidate(F, chunk_frames, name)
            past = past[:, :, idx].contiguous()
    final = past[:, :, -chunk_frames:].float().cpu()
    cos = float(torch.nn.functional.cosine_similarity(
        final.flatten(), reference.flatten(), dim=0))
    return cos, records


def full_reference(tr, seed, chunks, chunk_frames, steps, device, dtype):
    import torch
    sys.path.insert(0, str(Path(__file__).parent))
    from benchmark_video_history_selection import denoise_chunk
    past = None
    for c in range(chunks):
        new, _ = denoise_chunk(tr, past, chunk_frames, steps, device, dtype, seed + c)
        past = new if past is None else torch.cat([past, new], dim=2)
    return past[:, :, -chunk_frames:].float().cpu()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--chunk-frames", type=int, default=9)
    ap.add_argument("--chunks", type=int, default=16)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--candidates", nargs="+", default=list(CANDIDATES))
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch
    _frac = os.environ.get("QCC_GPU_MEM_FRACTION")
    if _frac and torch.cuda.is_available():
        torch.cuda.set_process_memory_fraction = torch.cuda.set_per_process_memory_fraction
        torch.cuda.set_per_process_memory_fraction(float(_frac))
        print(f"  [cap] {float(_frac):.0%} of each device", flush=True)

    dtype = getattr(torch, args.dtype)
    device = torch.device(args.device)
    sys.path.insert(0, str(Path(__file__).parent))
    from benchmark_video_history_selection import load_transformer
    tr = load_transformer(args.model, dtype, device)

    report = {"probe": "video_rl_dataset", "model": args.model,
              "chunk_frames": args.chunk_frames, "chunks": args.chunks,
              "candidates": args.candidates, "episodes": [], "notes": []}

    for seed in args.seeds:
        ref = full_reference(tr, seed, args.chunks, args.chunk_frames, args.steps,
                             device, dtype)
        per_action = {}
        contexts = None
        for name in args.candidates:
            cos, recs = run_candidate(tr, seed, args.chunks, args.chunk_frames,
                                      args.steps, device, dtype, name, ref)
            per_action[name] = cos
            if contexts is None:
                contexts = recs
        best = max(per_action, key=per_action.get)
        report["episodes"].append({
            "seed": seed,
            "rewards": per_action,
            "best_action": best,
            "oracle": per_action[best],
            "regret_of_recent": per_action[best] - per_action.get("recent", 0.0),
            "contexts": contexts,
        })
        print(f"  seed {seed}: " + "  ".join(f"{k}={v:.5f}" for k, v in per_action.items())
              + f"   best={best}", flush=True)

    # Summary the policy script will be judged against.
    eps = report["episodes"]
    report["summary"] = {
        "n_seeds": len(eps),
        "oracle_mean": sum(e["oracle"] for e in eps) / len(eps),
        "oracle_worst": min(e["oracle"] for e in eps),
    }
    for name in args.candidates:
        vals = [e["rewards"][name] for e in eps if name in e["rewards"]]
        if vals:
            report["summary"][name] = {
                "mean": sum(vals) / len(vals), "worst": min(vals), "best": max(vals)}
    report["notes"].append(
        "The policy must be fitted and evaluated on DIFFERENT seeds. Splitting by truncation would "
        "leak, because every truncation of a seed shares that seed's trajectory.")
    report["notes"].append(
        "The candidate set is small on purpose. A per-frame value estimate would need F extra "
        "trajectories per truncation to label by leave-one-out, which is not a starting point.")
    report["notes"].append(
        "`recent` is the bar. Any policy that does not beat it on held-out seeds has not earned its "
        "complexity, and three fixed rules have already failed that test.")
    Path(args.out).write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report["summary"], indent=1)[:1200])


if __name__ == "__main__":
    main()
