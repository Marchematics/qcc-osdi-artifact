#!/usr/bin/env python3
"""Remote-only, single-request integration of the archived prefix acceptance rule.

Each measured arm owns its prefill, compilation and answer generation. The
prefix-first arm ranks the same proposals as the legacy quality harness, decides
from the first four tokens, releases unused caches, and continues only the chosen
answer. The legacy arm is an equivalence control, never a free shared service.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import socket
import sys
import time


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def atomic(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


@dataclass
class Cursor:
    cache: object
    tokens: list[int]
    logits: list


def advance(g, model, cursor, length, count, eos, fw, logit_cap=0):
    """Continue from the last emitted token, which is not yet in the cache."""
    torch = g.torch
    while len(cursor.tokens) < count and cursor.tokens[-1] not in eos:
        step = len(cursor.tokens) - 1
        token = torch.tensor([[cursor.tokens[-1]]], device=model.device)
        mask = torch.ones(1, cursor.cache.get_seq_length() + 1,
                          device=model.device, dtype=torch.long)
        call = dict(past_key_values=cursor.cache, attention_mask=mask,
                    use_cache=True, position_ids=torch.tensor(
                        [[length + step]], device=model.device))
        if "cache_position" in fw:
            call["cache_position"] = torch.arange(length + step,
                                                    length + step + 1,
                                                    device=model.device)
        out = model(token, **call)
        cursor.tokens.append(int(out.logits[0, -1].argmax()))
        if len(cursor.logits) < logit_cap:
            cursor.logits.append(out.logits[0, -1].float().clone())
    return cursor


def start(g, model, cache, logits, length, count, eos, fw):
    if count < 1:
        raise ValueError("A cursor needs at least one output token")
    cursor = Cursor(cache, [int(logits.argmax())], [logits.float().clone()])
    return advance(g, model, cursor, length, count, eos, fw, logit_cap=count)


@contextmanager
def candidate_prefix(g, model, h, captured):
    """Retain the exact candidate cache instead of decoding the discarded tail."""
    original = g.c1lib.batched_greedy

    def decode(m, cache, logits, length, max_new, eos_ids, forward_kwargs=()):
        if logits.shape[0] != 1 or captured:
            raise RuntimeError("Expected exactly one selected candidate")
        cursor = start(g, m, cache, logits[0], length, min(h, max_new),
                       eos_ids, forward_kwargs)
        captured.append(cursor)
        return [cursor.tokens]

    g.c1lib.batched_greedy = decode
    try:
        yield
    finally:
        g.c1lib.batched_greedy = original


@contextmanager
def without_task_scoring(g):
    """Discard legacy diagnostic score fields without accessing task labels."""
    original = g.lbm.score_record
    calls = []

    def ignored(*args, **kwargs):
        calls.append(1)
        return 0.0

    g.lbm.score_record = ignored
    try:
        yield calls
    finally:
        g.lbm.score_record = original


def execute(g, model, tokenizer, ctx, record, args, cfg, mode, count, eos, fw,
            mapping, defer_completion=False):
    torch = g.torch
    ids = ctx["ids"].to(model.device)
    length = ids.shape[1]
    h = min(args.ref_tokens, count)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    begin = time.perf_counter()
    stages = {}
    with g.fixed_rope_length(model, length):
        statistics = None
        if mode == "residual":
            from residual_estimate import ForwardStatistics
            statistics = ForwardStatistics(model).start()
        dense, first, observation = g.prefill_capture(
            model, ids, cfg.observation_window, cfg.prefill_chunk)
        if statistics:
            statistics.phase = None
        # The helper returns a view of the last prefill logits. Materialize that
        # row so every arm can release the chunk-sized vocabulary allocation.
        first = first.clone()
        torch.cuda.synchronize()
        stages["prefill_s"] = time.perf_counter() - begin
        dense_prompt_bytes = g._kv_bytes(dense)
        choice = None
        if mode == "full":
            cursor = start(g, model, dense, first[0, -1], length, 1, eos, fw)
            committed_bytes = dense_prompt_bytes
            del observation, dense
        else:
            setup = time.perf_counter()
            if mode == "snapkv_native":
                indices = g.snapkv_gqa_indices(
                    model, observation, dense, length, capacity=args.budget,
                    window=args.snapkv_window, kernel=args.snapkv_kernel,
                    pooling=args.snapkv_pooling,
                    aggregate=args.snapkv_gqa_aggregate)
                scores = anchors = None
            else:
                scores = g.observation_scores(model, observation, dense, length, cfg)
                prompt = tokenizer.decode(ids[0].tolist(), skip_special_tokens=False)
                anchors = g.lexical_anchors(tokenizer, prompt, cfg)
                indices = g.select_indices(scores, dense, length, cfg, anchors)
            cache = g._gather_native_cache(dense, indices, length, model.device)
            committed_bytes = g._kv_bytes(cache)
            torch.cuda.synchronize()
            compile_s = time.perf_counter() - setup
            stages["selection_and_gather_s"] = compile_s
            if mode in ("refined_prefix", "selective", "residual", "replay_kl") and length > args.replay_suffix and args.budget > args.replay_suffix:
                if statistics:
                    statistics.phase = "reference"
                reference = start(g, model, dense, first[0, -1], length, h, eos, fw)
                if statistics:
                    statistics.stop()
                cursor = start(g, model, cache, first[0, -1], length, h, eos, fw)
                static = dict(anchors=anchors, indices=indices,
                              kept=int(cache.get_seq_length()) - len(cursor.tokens) + 1,
                              real_per_head=float(min(args.budget, length)),
                              physical=committed_bytes, logical=committed_bytes,
                              compile_s=compile_s, decode_s=0.0)
                matches, ref_len = g.c1lib.prefix_agreement(cursor.tokens, reference.tokens)
                skip = mode == "selective" and matches > ref_len / 2
                stages["search_invoked"] = not skip
                if not skip:
                    held = []
                    ranking = nullcontext()
                    estimator = None
                    if mode == "residual":
                        from residual_estimate import Estimate, rank_with_estimate
                        estimator = Estimate(g, model, dense, statistics,
                                             reference.logits, length)
                        ranking = rank_with_estimate(g, estimator)
                    elif mode == "replay_kl":
                        from residual_estimate import rank_with_true_kl
                        ranking = rank_with_true_kl(g, reference.logits)
                    inference_record = {k: record[k] for k in ("dataset", "_id")}
                    with without_task_scoring(g) as diagnostics, ranking, candidate_prefix(g, model, h, held):
                        gate = g._run_gate_arm(
                            model, tokenizer, inference_record, ctx, ids, length, args, cfg,
                            scores, dense, first, reference.tokens, reference.logits,
                            static, cursor.tokens, 0.0, model.device, count, eos, fw,
                            {})
                    stages["diagnostic_scores_suppressed"] = len(diagnostics)
                    if len(held) != 1:
                        raise RuntimeError("Candidate generation did not return a cache")
                    choice = bool(gate["gate"]["accept"])
                    stages["prefix_gate"] = {"reference_tokens": reference.tokens,
                        "static_tokens": list(cursor.tokens),
                        "candidate_tokens": list(held[0].tokens),
                        "reference_length": gate["gate"]["ref_len"],
                        "static_matches": gate["gate"]["baseline_prefix_matches"],
                        "candidate_matches": gate["gate"]["candidate_prefix_matches"],
                        "plan_id": gate["candidate"]["plan_id"]}
                    selected = held[0] if choice else cursor
                    cursor = selected
                    del held, selected, gate, estimator, ranking
                else:
                    stages["prefix_gate"] = {"reference_tokens": reference.tokens,
                        "static_tokens": list(cursor.tokens), "static_matches": matches,
                        "reference_length": ref_len, "rule": "invoke at agreement <= half"}
                del static, reference
            else:
                if statistics:
                    statistics.stop()
                cursor = start(g, model, cache, first[0, -1], length, 1, eos, fw)
            del cache, dense, indices, observation, scores, anchors
        del statistics
        torch.cuda.synchronize()
        ready = time.perf_counter()
        stages["first_emittable_s"] = ready - begin
        stages["allocated_after_commit_bytes"] = torch.cuda.memory_allocated()
        stages["prompt_kv_bytes"] = committed_bytes
        stages["dense_prompt_kv_bytes"] = dense_prompt_bytes
        stages["candidate_accepted"] = choice
        if defer_completion:
            stages["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            stages["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
            return cursor, stages
        advance(g, model, cursor, length, count, eos, fw)
        torch.cuda.synchronize()
        stages["wall_s"] = time.perf_counter() - begin
        stages["continuation_s"] = time.perf_counter() - ready
        stages["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        stages["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        stages["generated_tokens"] = len(cursor.tokens)
        stages["candidate_accepted"] = choice
        tokens = cursor.tokens
        del cursor
    return tokens, stages


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--max-input", type=int, default=32768)
    parser.add_argument("--memory-fraction", type=float, default=.36)
    parser.add_argument("--prefill-chunk", type=int, default=4096)
    parser.add_argument("--deadline", type=int, required=True)
    parser.add_argument("--fixed-output", type=int)
    parser.add_argument("--legacy-check", action="store_true")
    parser.add_argument("--min-prompt", type=int, default=0)
    parser.add_argument("--max-rows", type=int)
    parser.add_argument("--order-seed", type=int, default=104729)
    parser.add_argument("--fast-selection", action="store_true")
    parser.add_argument("--selective", action="store_true")
    parser.add_argument("--residual-control", action="store_true")
    parser.add_argument("--matched-kl-control", action="store_true")
    parser.add_argument("--modes", nargs="+", choices=["full", "snapkv_native", "static", "refined_prefix", "selective", "residual", "replay_kl"])
    opt = parser.parse_args()
    if time.time() >= opt.deadline - 60:
        raise SystemExit("Past authorized experiment window")
    repo = opt.repo.resolve()
    for q in [repo, repo / "benchmarks", repo / "experiments"]:
        sys.path.insert(0, str(q))
    spec = importlib.util.spec_from_file_location(
        "osdi_archived_gpu", repo / "experiments/sota_gpu_v3.frozen.py")
    g = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = g
    spec.loader.exec_module(g)
    original_select, original_transform = g.select_indices, g._transform
    if opt.fast_selection:
        from vector_selection import select, transform
        g.select_indices, g._transform = select, transform
    g.force_deterministic_math()
    g.torch.cuda.set_per_process_memory_fraction(opt.memory_fraction)
    args = g.parse_args(["--model", opt.model, "--cache-dir", opt.cache_dir,
                         "--out", str(opt.out), "--limit", str(opt.limit),
                         "--max-input-tokens", str(opt.max_input),
                         "--prefill-chunk", str(opt.prefill_chunk),
                         "--plan-tie-epsilon", "0",
                         "--arms", "full", "qcc768_static", "qcc768_gate",
                         "snapkv_gqa"])
    cfg, _ = g.build_configs(args)
    if opt.fixed_output:
        args.max_new = opt.fixed_output
    model, tokenizer = g.load_model_and_tokenizer(args)
    chat = g.resolve_use_chat_template(args, tokenizer)
    _, _, templates, maxlens, records = g.load_dataset(args)
    mapping = g.lbm.load_dataset2metric(args.cache_dir)
    eos = set() if opt.fixed_output else g.harness.eos_token_ids(model)
    fw = g.harness.forward_kwargs_of(model)
    opt.out.parent.mkdir(parents=True, exist_ok=True)
    if opt.out.exists():
        raise FileExistsError("A run cannot overwrite an existing artifact")
    result = {"schema": "osdi-prefix-runtime-v1", "host": socket.gethostname(),
              "start_epoch": time.time(), "deadline_epoch": opt.deadline,
              "driver_sha256": digest(__file__), "config": vars(args),
              "fixed_output": opt.fixed_output, "legacy_check": opt.legacy_check,
              "min_prompt": opt.min_prompt, "max_rows": opt.max_rows,
              "order_seed": opt.order_seed,
              "fast_selection": opt.fast_selection,
              "selective": opt.selective,
              "residual_control": opt.residual_control,
              "matched_kl_control": opt.matched_kl_control,
              "timed_task_labels": "Absent: gate receives dataset/id only; legacy diagnostic scoring is suppressed",
              "memory_fraction": opt.memory_fraction, "rows": [], "skipped": [],
              "status": "running",
              "notes": ["One independent prefill and compilation per measured arm.",
                        "All arms use the same chunked exact prefill capture.",
                        "Request timing excludes tokenization, model load and scoring.",
                        "Prefix-first gate uses at most four reference distributions.",
                        "Shared GPU timing requires explicit co-tenancy reporting."]}
    atomic(opt.out, result)
    for index, record in enumerate(records):
        if opt.max_rows and len(result["rows"]) >= opt.max_rows:
            break
        if time.time() >= opt.deadline - 90:
            result["stopped_by_deadline"] = True
            break
        ctx, skipped = g._prepare_ids(tokenizer, record, templates, chat, args, cfg)
        if ctx is None:
            result["skipped"].append({"task": record["dataset"], "id": record["_id"], **skipped})
            continue
        if ctx["prompt_tokens"] < opt.min_prompt:
            result["skipped"].append({"task": record["dataset"],
                "id": record["_id"], "reason": "below_planned_prompt_length"})
            continue
        count = opt.fixed_output or maxlens.get(record["dataset"], 128)
        row = {"task": record["dataset"], "id": record["_id"], **ctx["hashes"],
               "prompt_tokens": ctx["prompt_tokens"], "output_limit": count, "arms": {}}
        modes = ["full", "snapkv_native", "static", "refined_prefix"]
        if opt.selective:
            modes.append("selective")
        if opt.residual_control:
            modes.append("residual")
        if opt.matched_kl_control:
            modes.append("replay_kl")
        if opt.modes:
            modes = list(opt.modes)
        random.Random(index + opt.order_seed).shuffle(modes)
        row["arm_order"] = modes
        with g.torch.inference_mode():
            for mode in modes:
                tokens, stats = execute(g, model, tokenizer, ctx, record, args, cfg,
                                        mode, count, eos, fw, mapping)
                text = g._decode(tokenizer, tokens)
                row["arms"][mode] = {"tokens": tokens, "prediction": text, **stats,
                    "score": g.lbm.score_record(record["dataset"], text, record, mapping)}
            if opt.legacy_check:
                active = g.select_indices, g._transform
                g.select_indices, g._transform = original_select, original_transform
                try:
                    legacy, skip = g.run_row(model, tokenizer, record, index, args,
                        cfg, None, model.device, templates, maxlens, chat, eos, fw, mapping)
                finally:
                    g.select_indices, g._transform = active
                if skip or any(k not in legacy["arms"] for k in args.arms):
                    raise RuntimeError("Incomplete legacy equivalence control")
                row["legacy_identity"] = {}
                for new, old in [("full", "full"), ("static", "qcc768_static"),
                                 ("snapkv_native", "snapkv_gqa"),
                                 ("refined_prefix", "qcc768_gate")]:
                    original = legacy["arms"][old]["prediction"]
                    row["legacy_identity"][new] = row["arms"][new]["prediction"] == original
                if not all(row["legacy_identity"].values()):
                    row["legacy_control"] = legacy
        result["rows"].append(row)
        atomic(opt.out, result)
        print(json.dumps({"row": index, "task": row["task"], "id": row["id"],
                          "wall_s": {k: v["wall_s"] for k,v in row["arms"].items()},
                          "legacy_identity": row.get("legacy_identity")}), flush=True)
    result["finish_epoch"] = time.time()
    complete = (len(result["rows"]) + len(result["skipped"]) == len(records)
                or bool(opt.max_rows and len(result["rows"]) >= opt.max_rows))
    result["status"] = "complete" if complete else "deadline_partial"
    atomic(opt.out, result)


if __name__ == "__main__":
    main()
