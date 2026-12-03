"""Fit a selection policy on the RL dataset and judge it the only way that counts: held-out seeds.

The bar is `recent`. Three fixed rules have already failed to beat it in aggregate, and a policy that
only beats it on the seeds it was fitted to has added nothing. So:

  leave-one-seed-out   fit on all seeds but one, predict that seed, repeat
  baseline             `recent`'s reward on the same held-out seed
  oracle               the best candidate on that seed, the ceiling

Reported per held-out seed: which action the policy chose, its reward, `recent`'s reward, and the
regret against the oracle. If the policy does not beat `recent` on held-out seeds, the honest
conclusion is that the features do not carry the decision and the fixed rule stands.

## Why a linear policy

With O(20) seeds and ~10 context features, anything richer overfits and the held-out numbers become
noise. A softmax over the candidate actions is the largest model the data can justify, and its
weights are inspectable - if the fitted policy leans on `first_vs_rest`, that is consistent with the
discriminator that survived an out-of-sample test, and if it leans on something else that is worth
knowing too.

## A second, cheaper policy

The dataset also supports the simplest possible rule: choose the action whose mean reward is best on
the training seeds, applied unchanged to the held-out seed. That is a one-parameter policy and it is
the right control - if the linear model cannot beat it, the features are not adding anything.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def featurize(episodes, keys):
    import torch
    rows = []
    for ep in episodes:
        # One context per truncation; average them into one vector per episode,
        # since the action is chosen per truncation but the reward is per episode.
        ctxs = ep.get("contexts") or []
        if not ctxs:
            rows.append(torch.zeros(len(keys)))
            continue
        vec = torch.tensor([[float(c.get(k, 0.0)) for k in keys] for c in ctxs])
        rows.append(vec.mean(dim=0))
    return torch.stack(rows)


def fit_softmax(X, y, n_actions, iters=800, lr=0.15, l2=1e-3):
    import torch
    W = torch.zeros(X.shape[1], n_actions, requires_grad=True)
    b = torch.zeros(n_actions, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=lr)
    # Standardise before fitting: first_vs_rest and attn_max live on different scales.
    mu, sd = X.mean(0, keepdim=True), X.std(0, keepdim=True).clamp_min(1e-6)
    Xs = (X - mu) / sd
    for _ in range(iters):
        opt.zero_grad()
        logits = Xs @ W + b
        loss = torch.nn.functional.cross_entropy(logits, y) + l2 * (W ** 2).sum()
        loss.backward()
        opt.step()
    return {"W": W.detach(), "b": b.detach(), "mu": mu, "sd": sd}


def predict(model, X):
    import torch
    Xs = (X - model["mu"]) / model["sd"]
    return (Xs @ model["W"] + model["b"]).argmax(dim=-1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--min-seeds", type=int, default=6,
                    help="below this the held-out numbers are noise and the script says so")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch
    d = json.loads(Path(args.data).read_text())
    eps = [e for e in d.get("episodes", []) if e.get("contexts")]
    cand = d.get("candidates") or sorted({a for e in eps for a in e["rewards"]})
    if len(eps) < args.min_seeds:
        print(f"  only {len(eps)} seeds; {args.min_seeds} needed before held-out numbers mean "
              f"anything. Writing the dataset summary and stopping.")
        Path(args.out).write_text(json.dumps(
            {"status": "insufficient_seeds", "n_seeds": len(eps),
             "needed": args.min_seeds}, indent=1))
        return

    keys = sorted({k for e in eps for c in e["contexts"] for k in c})
    X = featurize(eps, keys)
    act_idx = {a: i for i, a in enumerate(cand)}
    y = torch.tensor([act_idx[e["best_action"]] for e in eps])
    R = torch.tensor([[e["rewards"].get(a, 0.0) for a in cand] for e in eps])

    report = {"probe": "video_rl_policy", "n_seeds": len(eps), "candidates": cand,
              "features": keys, "folds": [], "notes": []}

    for hold in range(len(eps)):
        train = [i for i in range(len(eps)) if i != hold]
        Xtr, ytr = X[train], y[train]
        model = fit_softmax(Xtr, ytr, len(cand))
        pred = int(predict(model, X[hold:hold + 1])[0])
        chosen = cand[pred]
        chosen_r = float(R[hold, pred])
        recent_i = cand.index("recent") if "recent" in cand else 0
        recent_r = float(R[hold, recent_i])
        oracle_r = float(R[hold].max())
        # Control: best mean action on the training seeds.
        mean_action = int(R[train].mean(dim=0).argmax())
        report["folds"].append({
            "held_out_seed": eps[hold]["seed"],
            "policy_action": chosen, "policy_reward": chosen_r,
            "recent_reward": recent_r, "oracle_reward": oracle_r,
            "mean_action_control": cand[mean_action],
            "control_reward": float(R[hold, mean_action]),
            "policy_minus_recent": chosen_r - recent_r,
            "policy_regret_vs_oracle": oracle_r - chosen_r,
        })
        f = report["folds"][-1]
        print(f"  hold out {eps[hold]['seed']:>7}: policy={chosen:<10} {chosen_r:.5f}  "
              f"recent {recent_r:.5f}  delta {chosen_r - recent_r:+.5f}  "
              f"oracle {oracle_r:.5f}", flush=True)

    folds = report["folds"]
    n = len(folds)
    wins = sum(1 for f in folds if f["policy_minus_recent"] > 1e-6)
    losses = sum(1 for f in folds if f["policy_minus_recent"] < -1e-6)
    report["summary"] = {
        "policy_mean": sum(f["policy_reward"] for f in folds) / n,
        "policy_worst": min(f["policy_reward"] for f in folds),
        "recent_mean": sum(f["recent_reward"] for f in folds) / n,
        "recent_worst": min(f["recent_reward"] for f in folds),
        "control_mean": sum(f["control_reward"] for f in folds) / n,
        "oracle_mean": sum(f["oracle_reward"] for f in folds) / n,
        "wins_vs_recent": wins, "losses_vs_recent": losses, "ties": n - wins - losses,
    }
    s = report["summary"]
    report["verdict"] = (
        "policy beats recent" if s["policy_mean"] > s["recent_mean"] + 1e-4
        and s["policy_worst"] >= s["recent_worst"] - 1e-4
        else "policy does NOT beat recent on held-out seeds"
    )
    report["notes"].append(
        "Leave-one-seed-out. Splitting by truncation would leak: every truncation of a seed shares "
        "that seed's trajectory.")
    report["notes"].append(
        "The control is the best-mean-action rule fitted on the same training seeds. A linear policy "
        "that cannot beat that one-parameter control is not using the features.")
    report["notes"].append(
        f"n={n} seeds. The wins/losses counts are the honest statistic; the means are reported so "
        f"the size of any gain is visible.")
    Path(args.out).write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report["summary"], indent=1))
    print("  verdict:", report["verdict"])


if __name__ == "__main__":
    main()
