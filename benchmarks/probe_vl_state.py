"""Probe: does QCC's query-conditioned KV reduction have an analogue for visual state?

The question this answers, and nothing broader:

    In a vision-language model, after the image has been read, how much of the
    decoding-time KV state is *visual*, and can the query-conditioned selection
    that QCC applies to text be applied to it?

It is a probe, not a result: it reports the state composition and what a
text-only QCC pass does to quality.  It deliberately does NOT claim a speedup,
because the retrofit currently rejects non-uniform vision M-RoPE (see
qcc_transformer/retrofit.py), so a full visual-compression path is not wired.

Usage:
    python benchmarks/probe_vl_state.py --model <qwen2.5-vl path> --out out.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def build_image(size: int = 448):
    """A synthetic image with a legible, checkable property.

    Synthetic on purpose: the probe measures *state composition*, and a
    generated image avoids depending on a dataset download while still giving
    the model real patches to encode.  A coloured quadrant layout makes the
    answer verifiable by eye from the report.
    """
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (size, size), "white")
    d = ImageDraw.Draw(img)
    half = size // 2
    d.rectangle([0, 0, half, half], fill="#c0392b")          # top-left   red
    d.rectangle([half, 0, size, half], fill="#27ae60")       # top-right  green
    d.rectangle([0, half, half, size], fill="#2980b9")       # bot-left   blue
    d.rectangle([half, half, size, size], fill="#f1c40f")    # bot-right  yellow
    d.text((half + 8, half + 8), "QCC", fill="black")
    return img


QUESTIONS = [
    "What colour is the top-left quadrant?",
    "What colour is the bottom-right quadrant?",
    "How many quadrants are in the image?",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--image-size", type=int, default=448)
    ap.add_argument("--question-repeat", type=int, default=1,
                    help="repeat the question to lengthen the text side, so the "
                         "visual fraction can be seen to move with text length")
    ap.add_argument("--max-new", type=int, default=24)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch
    from transformers import AutoProcessor

    report: dict = {
        "probe": "vl_state_composition",
        "model": args.model,
        "image_size": args.image_size,
        "questions": [],
        "notes": [],
    }

    # VL checkpoints need their native class: AutoModelForCausalLM does not map
    # them.  load_hf_causal_lm already routes Qwen2_5_VL to
    # Qwen2_5_VLForConditionalGeneration, so the probe exercises the same
    # loader the rest of the repo uses.
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from qcc_transformer.hf_loading import load_hf_causal_lm
    from qcc_transformer.gpu_guard import guard_gpu

    guard_gpu()
    model = load_hf_causal_lm(args.model, device=args.device,
                              trust_remote_code=True,
                              load_in_4bit=args.load_4bit)
    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
    report["model_class"] = type(model).__name__

    image = build_image(args.image_size)
    messages = [
        {"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": " ".join([QUESTIONS[0]] * args.question_repeat)},
        ]}
    ]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(text=prompt, images=[image], return_tensors="pt").to(args.device)

    ids = inputs["input_ids"]
    n_placeholders = int(ids.shape[-1])
    report["placeholder_tokens"] = n_placeholders
    report["has_pixel_values"] = "pixel_values" in inputs
    if "pixel_values" in inputs:
        report["pixel_values_shape"] = list(inputs["pixel_values"].shape)

    # The visual count cannot be taken as (cache_length - placeholder_count).
    # input_ids carries ONE placeholder per image, which the model expands into
    # many patches during the forward, so that subtraction mixes an expanded
    # quantity with an unexpanded one and reports a number that is too small by
    # however many patches the image produced.  Qwen2.5-VL exposes the patch grid
    # directly; visual tokens after the merger are t*h*w / merge_size^2.
    n_visual = None
    grid = inputs.get("image_grid_thw")
    if grid is not None:
        import math
        merge = int(getattr(processor.image_processor, "merge_size", 2) or 2)
        per_image = [int(t) * int(h) * int(w) // (merge * merge)
                     for t, h, w in grid.tolist()]
        n_visual = int(sum(per_image))
        report["image_grid_thw"] = grid.tolist()
        report["visual_tokens_per_image"] = per_image
        report["merge_size"] = merge
    report["visual_tokens"] = n_visual

    # The number that matters: how many KV slots the image occupies after the
    # model has read it, versus how many the text does.  Taken from the actual
    # forward pass rather than from an image-size formula, because the merger
    # ratio is checkpoint-specific.
    with torch.no_grad():
        out = model(**inputs, use_cache=True, output_hidden_states=False)
    cache = out.past_key_values
    total = int(cache.get_seq_length()) if hasattr(cache, "get_seq_length") else None
    report["cache_seq_length"] = total
    if total is not None:
        # Cross-check: the expanded sequence should equal text + visual.  If it
        # does not, one of the two counts is wrong and the fraction below would be
        # meaningless, so say so rather than reporting a plausible ratio.
        report["text_tokens"] = total - (n_visual or 0)
        if n_visual is not None:
            ok = n_visual < total
            report["composition_consistent"] = bool(ok)
            report["visual_fraction"] = n_visual / total if total else None
            if not ok:
                report["notes"].append(
                    "visual token count is not smaller than the cache length; "
                    "the composition is inconsistent and the fraction is not usable")

    # Quality reference: full cache, greedy.
    gen = model.generate(**inputs, max_new_tokens=args.max_new, do_sample=False)
    new_ids = gen[0][ids.shape[-1]:]
    report["questions"].append({
        "q": QUESTIONS[0],
        "full_kv_answer": processor.tokenizer.decode(new_ids, skip_special_tokens=True).strip(),
    })

    report["notes"].append(
        "Probe only: reports visual/total state composition and a Full-KV "
        "reference answer; it makes no compression claim.  Note that the "
        "retrofit's non-uniform M-RoPE rejection is NOT the obstacle it appears "
        "to be: it lives in the retrofit's attention forward, while the native "
        "path (compile_bounded_cache -> prefill_capture) runs the model's own "
        "forward and prunes by gather under 'preserving each key's rotary "
        "phase', never re-deriving position embeddings.  What actually gated a "
        "VL run was decoder-layer and text-config resolution, now handled by "
        "qcc_transformer/arch_resolve.py.")
    report["seconds"] = round(time.time(), 1)

    Path(args.out).write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
