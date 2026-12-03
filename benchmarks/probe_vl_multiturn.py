"""Route B probe: pin the image, compress the conversation.

Question this answers, and nothing broader:

    In a multi-turn vision-language request, if every image patch is retained
    exactly and only the *textual* history is compiled to a fixed budget, does
    the answer survive?

That is the case the state-composition sweep says is worth having: text is a
minority of decode state on a single image with a short question (1.2% at
1344px), but grows with turns, while the image is a fixed cost.  Pinning keeps
the visual state exact - which matters because the question's attention is a
poor guide to which *regions* matter - so the only thing at risk is the text.

Design note: two question families are asked, because they fail differently.

  visual_*  answer is in the image   -> tests that pinning preserved visual state
  text_*    answer is in the history -> tests that text compilation works

A run that keeps every visual answer and loses every textual one is the expected
shape; a run that loses visual answers means pinning is not working, which is a
bug rather than a result.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def build_image(size: int = 448):
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (size, size), "white")
    d = ImageDraw.Draw(img)
    half = size // 2
    d.rectangle([0, 0, half, half], fill="#c0392b")        # top-left   red
    d.rectangle([half, 0, size, half], fill="#27ae60")     # top-right  green
    d.rectangle([0, half, half, size], fill="#2980b9")     # bot-left   blue
    d.rectangle([half, half, size, size], fill="#f1c40f")  # bot-right  yellow
    return img


# Facts planted in the conversation history.  Distinctive enough that a wrong
# answer cannot be a lucky paraphrase.
HISTORY_FACTS = [
    ("My access code is ZQ-4417.", "What is my access code?"),
    ("The project is codenamed HALCYON.", "What is the project codename?"),
    ("The meeting is on Thursday at 4pm.", "When is the meeting?"),
    ("My badge number is 90813.", "What is my badge number?"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--image-size", type=int, default=448)
    ap.add_argument("--turns", type=int, default=4, help="history facts to plant")
    ap.add_argument("--budget", type=int, default=256)
    ap.add_argument("--lex-cap", type=int, default=0)
    ap.add_argument("--max-new", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch
    from transformers import AutoProcessor

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from qcc_transformer.hf_loading import load_hf_causal_lm
    from qcc_transformer.gpu_guard import guard_gpu
    from qcc_transformer.arch_resolve import resolve_decoder_layers
    from qcc_transformer.preallocated_cache import preallocated_cache_for

    guard_gpu()
    model = load_hf_causal_lm(args.model, device=args.device, trust_remote_code=True)
    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
    tok = processor.tokenizer

    image = build_image(args.image_size)
    facts = HISTORY_FACTS[: max(1, args.turns)]

    # Image first so its expanded patches occupy [0, n_visual) - the layout the
    # chat template itself produces for a user turn that leads with an image, and
    # the only layout where pin positions can be stated without re-deriving the
    # merge map.
    content = [{"type": "image", "image": image}]
    content.append({"type": "text", "text": facts[0][0]})
    messages = [{"role": "user", "content": content}]
    for stmt, _ in facts[1:]:
        messages.append({"role": "assistant", "content": [{"type": "text", "text": "Understood."}]})
        messages.append({"role": "user", "content": [{"type": "text", "text": stmt}]})

    report: dict = {
        "probe": "vl_multiturn_pinned",
        "model": args.model,
        "image_size": args.image_size,
        "turns": len(facts),
        "budget": args.budget,
        "lex_cap": args.lex_cap,
        "questions": [],
        "notes": [],
    }

    def ask(question: str) -> dict:
        msgs = list(messages) + [{"role": "user", "content": [{"type": "text", "text": question}]}]
        prompt = processor.apply_chat_template(msgs, add_generation_prompt=True)
        inputs = processor(text=prompt, images=[image], return_tensors="pt").to(args.device)
        ids = inputs["input_ids"]
        with torch.no_grad():
            gen = model.generate(**inputs, max_new_tokens=args.max_new, do_sample=False)
        ans = tok.decode(gen[0][ids.shape[-1]:], skip_special_tokens=True).strip()
        return {"q": question, "answer": ans, "prompt_tokens": int(ids.shape[-1])}

    # Reference: Full-KV, no compression.
    for _, q in facts:
        report["questions"].append({"kind": "text", **ask(q)})
    report["questions"].append({"kind": "visual", **ask("What colour is the top-left quadrant?")})
    report["questions"].append({"kind": "visual", **ask("What colour is the bottom-right quadrant?")})

    report["notes"].append(
        "Full-KV reference only in this pass.  The pinned-compile pass needs the "
        "observation-window capture over an expanded VL sequence, which is the "
        "next step; this run fixes the prompt layout and the reference answers "
        "that pass will be compared against.")

    Path(args.out).write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
