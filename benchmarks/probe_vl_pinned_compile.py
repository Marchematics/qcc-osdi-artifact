"""Route B: pin every image patch, compile the conversation to a text budget.

The comparison that decides whether this is worth doing:

    Full-KV  vs  compiled(text budget B, image pinned)

on the same multi-turn request, asking two question families that fail for
different reasons - textual answers (is the history preserved?) and visual
answers (did pinning actually keep the image exact?).

The expected shape is all visual correct and textual degrading with B.  Visual
answers going missing would mean pinning is broken, which is a bug to fix rather
than a result to report.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from probe_vl_multiturn import HISTORY_FACTS, build_image


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--image-size", type=int, default=448)
    ap.add_argument("--turns", type=int, default=4)
    ap.add_argument("--budgets", type=int, nargs="+", default=[64, 256, 1024])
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
    from qcc_transformer.retention import RetentionConfig, compile_bounded_cache

    guard_gpu()
    model = load_hf_causal_lm(args.model, device=args.device, trust_remote_code=True)
    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
    tok = processor.tokenizer

    image = build_image(args.image_size)
    facts = HISTORY_FACTS[: max(1, args.turns)]

    content = [{"type": "image", "image": image},
               {"type": "text", "text": facts[0][0]}]
    messages = [{"role": "user", "content": content}]
    for stmt, _ in facts[1:]:
        messages.append({"role": "assistant",
                         "content": [{"type": "text", "text": "Understood."}]})
        messages.append({"role": "user", "content": [{"type": "text", "text": stmt}]})

    report: dict = {"probe": "vl_pinned_compile", "model": args.model,
                    "image_size": args.image_size, "turns": len(facts),
                    "lex_cap": args.lex_cap, "runs": [], "notes": []}

    def build(question: str):
        msgs = list(messages) + [{"role": "user",
                                  "content": [{"type": "text", "text": question}]}]
        prompt = processor.apply_chat_template(msgs, add_generation_prompt=True)
        inputs = processor(text=prompt, images=[image], return_tensors="pt").to(args.device)
        return inputs

    def visual_count(inputs) -> int:
        grid = inputs.get("image_grid_thw")
        if grid is None:
            return 0
        merge = int(getattr(processor.image_processor, "merge_size", 2) or 2)
        return int(sum(int(t) * int(h) * int(w) // (merge * merge)
                       for t, h, w in grid.tolist()))

    questions = [(f"text", q) for _, q in facts]
    questions += [("visual", "What colour is the top-left quadrant?"),
                  ("visual", "What colour is the bottom-right quadrant?")]

    # Full-KV reference.
    ref = []
    for kind, q in questions:
        inputs = build(q)
        ids = inputs["input_ids"]
        with torch.no_grad():
            gen = model.generate(**inputs, max_new_tokens=args.max_new, do_sample=False)
        ref.append({"kind": kind, "q": q,
                    "answer": tok.decode(gen[0][ids.shape[-1]:],
                                         skip_special_tokens=True).strip()})
    report["full_kv"] = ref

    # Compiled runs.
    for budget in args.budgets:
        run = {"budget": budget, "answers": []}
        for (kind, q), baseline in zip(questions, ref):
            inputs = build(q)
            ids = inputs["input_ids"]
            n_vis = visual_count(inputs)
            n_ph = int(ids.shape[-1])
            # Expanded length: placeholders are replaced by patches, and the
            # placeholder count includes one per image, so subtract those.
            n_images = int(inputs["image_grid_thw"].shape[0]) if "image_grid_thw" in inputs else 0
            expanded = n_ph - n_images + n_vis
            fkw = {k: inputs[k] for k in ("pixel_values", "image_grid_thw") if k in inputs}
            cfg = RetentionConfig(
                budget=budget, lex_cap=args.lex_cap,
                observation_window=64, prefill_chunk=expanded,
                pinned_positions=tuple(range(n_vis)))
            try:
                cache, _ = compile_bounded_cache(
                    model, ids, cfg, tokenizer=tok,
                    forward_kwargs=fkw, expanded_length=expanded)
                kept = int(cache.get_seq_length())
                nxt = int(ids[0, -1])
                with torch.no_grad():
                    out = model(input_ids=torch.tensor([[nxt]], device=ids.device),
                                past_key_values=cache, use_cache=True)
                    gen = [int(out.logits[0, -1].argmax())]
                    for _ in range(args.max_new - 1):
                        out = model(input_ids=torch.tensor([[gen[-1]]], device=ids.device),
                                    past_key_values=cache, use_cache=True)
                        nid = int(out.logits[0, -1].argmax())
                        if nid == tok.eos_token_id:
                            break
                        gen.append(nid)
                ans = tok.decode(gen, skip_special_tokens=True).strip()
                run["answers"].append({"kind": kind, "q": q, "answer": ans,
                                       "kept": kept, "expanded": expanded,
                                       "pinned": n_vis,
                                       "matches_full_kv": ans == baseline["answer"]})
            except Exception as exc:                       # keep the run going
                run["answers"].append({"kind": kind, "q": q,
                                       "error": f"{type(exc).__name__}: {exc}"[:200],
                                       "expanded": expanded, "pinned": n_vis})
        report["runs"].append(run)

    Path(args.out).write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1)[:3000])


if __name__ == "__main__":
    main()
