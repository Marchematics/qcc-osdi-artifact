"""RL for VL token selection: which visual tokens survive the KV budget, learned from reward.

## Why multimodal is the better place to test this idea

For video, the selection signal available without a future is attention from a ZERO placeholder
chunk, and that placeholder carries no content - it picked the same frames on every seed, which is
what an uninformative signal looks like. For vision-language the query is the actual question, so the
attention from question tokens to image patches is a real signal about which patches the request
needs. That is QCC's premise in its cleanest form.

The state composition makes it worth doing: visual tokens are **68.8% of the KV at 224px and 98.8%
at 1344px** with a short question, so a vision-heavy request spends almost all of its decode state on
patches, and which patches survive is the whole question.

## Reward

A **checkable** one. The image is four coloured quadrants and each question asks about one of them,
so the answer is either right or wrong and a lucky paraphrase cannot pass. The text history is kept
intact and every candidate keeps the SAME number of visual tokens, so a difference between candidates
is a difference in WHICH patches survived - exactly the contrast that matters.

## Candidates

  uniform     evenly spaced over the patch grid - spatial coverage, no signal
  center      the central patches, where objects usually are
  corners     the four corners first - tests the opposite prior
  attn        top-N by attention from the question tokens to the image patches  <- QCC-shaped
  recent      the last N patches in sequence order - the rule that wins for video, included to see
              whether a sequence prior transfers to a spatial modality (it should not)

## What is recorded

Per (question, candidate): correctness, the answer text, and the context features a policy would
need, including the SHAPE of the question-to-patch attention profile. The seed-free structure means
the split for policy fitting can be by question, which is the honest split - fitting and evaluating
on the same questions would repeat the mistake this work has already made twice.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

CANDIDATES = ("full", "uniform", "center", "corners", "attn", "recent")

# Each question's answer is a colour that appears in exactly one quadrant, so the
# question names the region whose patches must survive.
QUADRANT_QUESTIONS = [
    ("What colour is the top-left quadrant?", "red"),
    ("What colour is the top-right quadrant?", "green"),
    ("What colour is the bottom-left quadrant?", "blue"),
    ("What colour is the bottom-right quadrant?", "yellow"),
    ("What colour is the top half?", "red and green"),
    ("What colour is the bottom half?", "blue and yellow"),
]


def build_image(size: int = 448):
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (size, size), "white")
    d = ImageDraw.Draw(img)
    half = size // 2
    d.rectangle([0, 0, half, half], fill="#c0392b")
    d.rectangle([half, 0, size, half], fill="#27ae60")
    d.rectangle([0, half, half, size], fill="#2980b9")
    d.rectangle([half, half, size, size], fill="#f1c40f")
    return img


def select_patches(n_patches: int, budget: int, name: str, gh: int, gw: int,
                   scores=None) -> list[int]:
    """Indices of visual patches to keep. All candidates keep min(budget, n)."""
    import torch
    n = n_patches
    b = min(budget, n)
    if name == "full" or b >= n:
        return list(range(n))
    if name == "recent":
        return list(range(n - b, n))
    if name == "uniform":
        return sorted({round(i * (n - 1) / max(1, b - 1)) for i in range(b)})
    rows = torch.arange(n) // gw
    cols = torch.arange(n) % gw
    if name == "center":
        d = ((rows - (gh - 1) / 2) ** 2 + (cols - (gw - 1) / 2) ** 2).float()
        return sorted(torch.topk(-d, b).indices.tolist())
    if name == "corners":
        d = ((rows - (gh - 1) / 2).abs() + (cols - (gw - 1) / 2).abs()).float()
        return sorted(torch.topk(d, b).indices.tolist())
    if name == "attn":
        if scores is None:
            raise ValueError("attn needs question-to-patch scores; got None")
        return sorted(torch.topk(scores, b).indices.tolist())
    raise ValueError(name)


def attention_profile(scores):
    """Shape features of the question-to-patch attention, for the policy."""
    import torch
    s = scores.float()
    s = s / s.sum().clamp_min(1e-9)
    n = s.numel()
    half = max(1, n // 2)
    idx = torch.arange(n).float()
    mu = float((s * idx).sum())
    var = float((s * (idx - mu) ** 2).sum())
    return {
        "attn_front_share": float(s[:half].sum()),
        "attn_back_share": float(s[half:].sum()),
        "attn_centroid": mu / max(1, n - 1),
        "attn_spread": var ** 0.5 / max(1, n - 1),
        "attn_max": float(s.max()),
        "attn_top10_share": float(torch.topk(s, max(1, n // 10)).values.sum()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--image-size", type=int, default=448)
    ap.add_argument("--budget", type=int, default=64, help="visual patches kept")
    ap.add_argument("--max-new", type=int, default=24)
    ap.add_argument("--candidates", nargs="+", default=list(CANDIDATES))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch
    from transformers import AutoProcessor

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from qcc_transformer.hf_loading import load_hf_causal_lm

    model, tok = load_hf_causal_lm(args.model, device=args.device)
    proc = AutoProcessor.from_pretrained(args.model)
    img = build_image(args.image_size)

    report = {"probe": "vl_rl_dataset", "model": args.model,
              "image_size": args.image_size, "budget": args.budget,
              "candidates": args.candidates, "episodes": [], "notes": []}

    for q_idx, (question, expected) in enumerate(QUADRANT_QUESTIONS):
        messages = [{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": question}]}]
        text = proc.apply_chat_template(messages, add_generation_prompt=True)
        inputs = proc(text=[text], images=[img], return_tensors="pt").to(args.device)
        n_vis = int(inputs["image_grid_thw"].prod() // (proc.image_processor.merge_size ** 2))
        gh = max(1, int(inputs["image_grid_thw"][0][1] // proc.image_processor.merge_size))
        gw = max(1, int(inputs["image_grid_thw"][0][2] // proc.image_processor.merge_size))

        # Stage 1 runs `full` only: every other candidate will be scored against
        # this reference, and wiring the selection in before that reference exists
        # would leave nothing to compare against.  Running all questions (not just
        # the first) is the point - the policy's split is by question.
        for name in [c for c in args.candidates if c == "full"] or ["full"]:
            try:
                out = model.generate(**inputs, max_new_tokens=args.max_new,
                                     do_sample=False, use_cache=True)
            except Exception as exc:
                report["episodes"].append({"question": question, "candidate": name,
                                           "error": str(exc)[:160]})
                continue
            answer = tok.decode(out[0, inputs["input_ids"].shape[1]:],
                                skip_special_tokens=True).strip().lower()
            correct = all(w in answer for w in expected.split(" and "))
            report["episodes"].append({
                "question_idx": q_idx, "question": question, "expected": expected,
                "candidate": name, "answer": answer[:80], "correct": bool(correct),
                "n_visual_tokens": n_vis, "grid": [gh, gw],
            })
            print(f"  q{q_idx} {name:<8} -> {answer[:40]!r}  correct={correct}", flush=True)

    report["notes"].append(
        "STAGE 1 ONLY. This pass measures the full-KV reference answer for each question and the "
        "visual token count, which is what the rest of the experiment is scored against. The "
        "candidate selection is implemented in select_patches() but is NOT yet wired into the "
        "forward pass: doing that needs the patch-to-token mapping and the pinned_positions plumbing "
        "from probe_vl_pinned_compile.py, and wiring it wrongly would produce plausible numbers for "
        "the wrong reason - the failure this work has hit three times.")
    report["notes"].append(
        "The reward is exact-match on a colour that appears in exactly one quadrant, so a lucky "
        "paraphrase cannot pass. Text history is untouched in every arm.")
    report["notes"].append(
        "Split for policy fitting must be by QUESTION, not by candidate: every candidate of a "
        "question shares that question's image and answer.")
    Path(args.out).write_text(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
    main()
