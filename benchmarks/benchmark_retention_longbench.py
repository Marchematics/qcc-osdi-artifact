#!/usr/bin/env python3
"""LongBench retention: bounded decode cache vs matched Full-KV, real documents.

The RULER evidence in ``docs/REPORT.md`` is
synthetic (needle-in-a-haystack and variable tracking).  This harness runs the
same shipped law on **LongBench** (THUDM, 2023): real long-document QA,
summarisation and retrieval, scored with the official metrics, so the retention
number does not depend on synthetic needle strings.

Structure (mirrors ``benchmarks/benchmark_retention_multimodel.py``):

* for every record, build the official prompt and run each arm --
  ``full`` = exact chunked Full-KV prefill (:func:`prefill_capture`),
  ``bounded`` = the historical observation-only :func:`compile_bounded_cache`
  (the shipped API now defaults to ``blend_lex``) --
* decode greedily with the usual max_new/stop-at-EOS loop and absolute
  position ids, so a shorter-than-prompt cache still decodes correctly,
* score the decoded text with the official LongBench metric of the task,
* report per-task ``mean_score`` for every arm plus a matched ``retention``
  ratio ``bounded / full`` over the records the Full-KV arm scored above zero.

Truncation (explicit): a prompt longer than ``--max-input-tokens`` is truncated
the way the official LongBench harness does it -- keep the first half and the
last half of the *token ids* -- because both ends carry instruction (the head)
and question (the tail).  Token ids are kept instead of the official
detokenise/re-encode round trip.  ``--truncation skip`` drops such records
instead; either way the choice is recorded per record and in the JSON header
(``truncation_policy``).

``--tasks`` defaults to the English non-code LongBench subset.  ``vcsum`` is in
that default list, but it is skipped with an explicit reason unless ``jieba`` is
installed: its official metric is Chinese ROUGE-L
(:mod:`longbench_metrics`); the skip is recorded in ``skipped_tasks`` and never
silently scored as zero.

Example (one 1B model, one GPU)::

    python benchmarks/benchmark_retention_longbench.py \\
        --model meta-llama/Llama-3.2-1B-Instruct \\
        --tasks narrativeqa qasper hotpotqa 2wikimqa gov_report multi_news \\
                triviaqa samsum vcsum passage_retrieval_en \\
        --limit 20 --budget 4096 --lex-cap 512 --hops 6 \\
        --out artifacts/longbench-retention-llama32-1b.json
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import sys
import time
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path

import torch

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
for entry in (str(REPO_ROOT), str(BENCH_DIR)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import longbench_data as lbd
import longbench_metrics as lbm
import os
from qcc_transformer.hf_loading import _ensure_remote_code_compat, load_hf_causal_lm
from qcc_transformer.retention import (RetentionConfig, compile_bounded_cache,
                                       fixed_rope_length, prefill_capture)

try:  # the selection rules the published-family arms share with the RULER runner
    import benchmark_bounded_decode_frontier as frontier
except ImportError:  # pragma: no cover - benchmarks/ is not on sys.path
    frontier = None

SCHEMA = "qcc-longbench-retention-v1"
TRUNCATION_POLICIES = ("head_tail", "skip")

#: `bounded` preserves the historical observation-only compile; the rest are families as
#: selection rules (see `benchmarks/benchmark_bounded_decode_frontier.py`)
POLICIES = ("full", "bounded", "qcc", "obs_mean", "obs_max", "obs_last", "quest", "snapkv", "h2o_faithful",
            "pyramid", "h2o", "tova",
            # anchor channel held fixed, filler signal varied
            "mean_lex", "h2o_lex", "blend_lex", "union_lex",
            # anchor width adapted per prompt by evidence demand (see adaptive_lex_cap)
            "qcc_adaptive",
            # anchor width allocated from the observation-score concentration (lex_cap_from_attention)
            "qcc_attn_adaptive",
            # adaptive anchor width AND the mass blend gated on the same concentration signal
            "qcc_full_adaptive")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--label", default=None,
                        help="display label; defaults to the model directory name")
    parser.add_argument("--tasks", nargs="*", default=list(lbd.DEFAULT_TASKS))
    parser.add_argument("--limit", type=int, default=None, help="records per task")
    # Records are sharded by global index so several processes can share the load across GPUs.
    # Sharding by task instead would be unbalanced (narrativeqa contexts are twice gov_report's),
    # and the run is long enough that imbalance is the difference between three and five hours.
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--budget", type=int, default=4096)
    parser.add_argument(
        "--pad-factor", type=float, default=1.0,
        help="grow each prompt to this multiple of its original length by prepending "
             "contexts from OTHER records of the same task. Leaves the question and "
             "its answer-bearing passages untouched - the 'fix the information the "
             "question needs, add only irrelevant context' design - so B* can be "
             "measured against L on a real task instead of a synthetic one. Padding "
             "comes from other rows, whose answers differ from this row's. Sized by "
             "target length rather than by record count: one hotpotqa context is "
             "already ~70k characters, so counting records overshoots by ~8x per "
             "record and reaches the context limit immediately.")
    parser.add_argument("--lex-cap", type=int, default=512)
    parser.add_argument(
        "--lex-cap-adaptive", action="store_true",
        help="vary the anchor width per prompt by how many literal evidence cues the question "
             "names, instead of applying one global constant to every task.  See "
             "RetentionConfig.adaptive_lex_cap: anchors take 1B multikey from 0.250 to 1.000 at a "
             "64-slot budget, and cost hotpotqa 16%% at 1024 slots, so one constant cannot serve "
             "both.  Off by default so existing artifacts reproduce.")
    # chain hops are already plumbed as --hops (default 6); adding a second spelling of the same field
    # is how this run first died: RetentionConfig() got multiple values for 'chain_hops'.
    parser.add_argument(
        "--coverage-slots", type=int, default=0,
        help="reserve this many evenly spaced slots as a coverage backbone alongside the importance-ranked "
             "selection. 0 keeps the historical behaviour. A summary needs the whole document at reduced "
             "resolution; with an adequate decode budget the nine-task loss concentrates in summarisation "
             "(gov_report -3.3 points, G48) and tuning the importance channel does not produce coverage.")
    parser.add_argument(
        "--two-pass-prefix", type=int, default=0,
        help="iterative compilation: decode this many tokens from the first selection, take the entities it "
             "names that the question does not, add their positions as anchors, and re-select from the same "
             "prefilled cache. 0 keeps one-pass behaviour. Motivated by the measured 14-point 2wikimqa gap "
             "that neither the prior, the chain budget nor a doubled working set closes (G42).")
    parser.add_argument(
        "--chain-budget-share", type=float, default=None,
        help="fraction of the anchor budget reserved for chained (second-hop) sites. Unset leaves the library "
             "default of 0.0, which starves the chain: with a zero share the first hop fills lex_cap outright, "
             "so the second-hop mechanism contributes nothing even though --hops defaults to 6. Hotpotqa measured "
             "81.9%% without the reservation and 80.6%% with it, which is why the default stayed 0 - but hotpotqa "
             "is not the two-hop task; 2wikimqa is, and it has never been run with a non-zero share.")
    parser.add_argument(
        "--select-block", type=int, default=0,
        help="retained UNIT for the bounded arm: 0 (default) keeps individual "
             "tokens, N keeps whole N-token blocks ranked by their best token. "
             "Published block-granular retention uses 16.")
    parser.add_argument("--hops", type=int, default=6, help="chain_hops of the law")
    parser.add_argument("--chain-trigger", default="auto",
                        choices=("auto", "assigned", "mentioned"),
                        help="how chain hops pick entities: assigned needs NAME=value, "
                             "mentioned follows prose co-occurrence, auto decides")
    parser.add_argument("--obs", type=int, default=64, help="observation_window")
    parser.add_argument("--nsink", type=int, default=4, help="attention_sinks")
    parser.add_argument(
        "--smooth-avg", type=int, default=0,
        help="average-sliding smoother of this kernel width, matching SnapKV's "
             "F.avg_pool1d(k=5, padding=2, stride=1). Separate from --pool/"
             "--dilate, which are sliding/block MAX: changing those would "
             "invalidate existing artifacts, so the published rule gets its own "
             "knob. The SnapKV reference arm instead uses its isolated "
             "--snapkv-window/--snapkv-kernel/--snapkv-pooling recipe.")
    parser.add_argument(
        "--no-lex-cap-auto", action="store_true",
        help="pin the anchor channel at --lex-cap instead of min(lex_cap, max(64, budget//4)). "
             "Exists to test whether the anchor width or the attention width is the limiter at a "
             "small budget: the two channels currently shrink together, so lowering the budget "
             "cuts both and no measurement can tell which one cost the accuracy.")
    parser.add_argument(
        "--prior-strength", type=float, default=None,
        help="multiplicative recency prior on the observation score: a position at relative depth d "
             "gets 1 + strength*d. Measured on padded prompts, 3 of 20 spent 48-66%% of a 1040-slot "
             "budget on prepended off-topic text; a strength of 2 removed that entirely (mean off-topic "
             "share 9.8%% -> 0.4%%). Unset keeps the historical behaviour.")
    parser.add_argument(
        "--recent-fraction", type=float, default=None,
        help="override RetentionConfig.recent_fraction (default 0.25). "
             "recent_window is derived as max(1, budget*recent_fraction). "
             "The isolated SnapKV arm ignores this option and keeps its "
             "observation window inside its total capacity."),
    parser.add_argument("--snapkv-window", type=int, default=32,
                        help="SnapKV-only observation/recent window; upstream LongBench default 32")
    parser.add_argument("--snapkv-kernel", type=int, default=5,
                        help="SnapKV-only pooling kernel; must be positive and odd")
    parser.add_argument("--snapkv-pooling", default="avgpool", choices=("avgpool", "maxpool"),
                        help="SnapKV-only pooling; both are supported by upstream")
    parser.add_argument("--pool", type=int, default=7)
    parser.add_argument("--dilate", type=int, default=1)
    parser.add_argument("--scoring", default="last", choices=("last", "mean", "max"))
    parser.add_argument("--max-new", type=int, default=None,
                        help="greedy decode length; default: the official "
                             "dataset2maxlen.json value of each task (128/512/32/64)")
    parser.add_argument("--no-repeat-ngram", type=int, default=0,
                        help="mask a token that would repeat an n-gram already generated "
                             "(the record-level collapse this project keeps measuring is "
                             "decoder degeneration, not missing content)")
    parser.add_argument("--blend-mode", default="mean", choices=("mean", "union"),
                        help="how blend_lex/union_lex combine the two filler rankings")
    parser.add_argument("--blend-alpha", type=float, default=0.5,
                        help="weight of the accumulated-attention ranking in `blend_lex`")
    parser.add_argument("--max-input-tokens", type=int, default=32768,
                        help="prompts above this are truncated or skipped "
                             "(see --truncation); default 32768")
    parser.add_argument(
        "--chat-template", default="auto", choices=("auto", "on", "off"),
        help="wrap the official prompt in the checkpoint's chat template. LongBench's "
             "own pred.py feeds raw text, which is right for the base models it "
             "targets, but an instruct checkpoint fed raw text answers with assistant "
             "boilerplate instead of the question. 'auto' enables it when the "
             "tokenizer has a template and the model name looks like an instruct/chat "
             "checkpoint.")
    parser.add_argument("--truncation", default="head_tail", choices=TRUNCATION_POLICIES,
                        help="head_tail: keep the first and last half of the token ids "
                             "(the official LongBench policy); skip: drop the record")
    parser.add_argument("--prefill-chunk", type=int, default=8192)
    parser.add_argument("--key-chunk", type=int, default=4096)
    parser.add_argument("--kv-quant", default="none", choices=["none", "int8", "int4"],
                        help="quantise the RETAINED state after compilation.  The selection "
                             "itself always runs on the unquantised cache, so this isolates the "
                             "space axis (bits per slot) from the time axis (which slots).")
    parser.add_argument("--kv-quant-group", type=int, default=128,
                        help="group size for int4; unused for int8")
    parser.add_argument("--arms", nargs="*", default=["full", "bounded"],
                        choices=POLICIES,
                        help="full, historical observation-only compile (`bounded`), "
                             "shipped blend compiler (`qcc`), or one "
                             "of the published-family selection rules implemented "
                             "in benchmark_bounded_decode_frontier.py")
    parser.add_argument("--cache-dir", default=None,
                        help=f"LongBench cache; default ${lbd.ENV_CACHE_DIR} or "
                             f"{lbd.DEFAULT_CACHE_DIR}")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--load-4bit", action="store_true")
    parser.add_argument("--dtype", default="bfloat16",
                        choices=("bfloat16", "float16", "float32"))
    parser.add_argument("--device", default="cuda", help="cuda (default) or cpu")
    parser.add_argument("--attn-impl", default="sdpa",
                        help="attention implementation to request at load time")
    parser.add_argument("--tiny-random-model", action="store_true",
                        help="smoke test only: build a small randomly initialised "
                             "Llama from --model's tokenizer instead of loading its "
                             "weights (CPU, no GPU); never evidence")
    parser.add_argument("--progress", default=None,
                        help="progress JSONL; default <out>.progress.jsonl")
    parser.add_argument("--out", required=True)
    return parser.parse_args(argv)


def forward_kwargs_of(model):
    """Which optional forward arguments this checkpoint accepts."""
    from qcc_transformer.retention import forward_accepts

    return ("cache_position",) if forward_accepts(model, "cache_position") else ()


def eos_token_ids(model) -> set[int]:
    ids: set[int] = set()
    for source in (model.config.eos_token_id,
                   getattr(getattr(model, "generation_config", None), "eos_token_id", None)):
        if source is None:
            continue
        ids |= set(source) if isinstance(source, (list, tuple, set)) else {source}
    return ids


def truncate_ids(input_ids: torch.Tensor, max_tokens: int):
    """Official LongBench middle truncation, on token ids.

    ``prompt = decode(ids[:max//2]) + decode(ids[-max//2:])`` in the official
    harness; keeping the ids is the same cut without the re-encoding round trip.
    Returns ``(ids, truncated)``.
    """
    length = int(input_ids.shape[1])
    if max_tokens is None or length <= max_tokens:
        return input_ids, False
    half = max_tokens // 2
    return torch.cat([input_ids[:, :half], input_ids[:, length - (max_tokens - half):]],
                     dim=1), True


def prompt_and_ids(tokenizer, prompt: str, use_chat_template: bool):
    """Keep lexical offsets in the exact text whose tokens the model consumes."""
    if not use_chat_template:
        return prompt, tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids
    messages = [{"role": "user", "content": prompt}]
    formatted = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True)
    native = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_tensors="pt")
    native_ids = native["input_ids"] if hasattr(native, "keys") else native
    ids = tokenizer(formatted, return_tensors="pt", add_special_tokens=False).input_ids
    if not torch.equal(ids, native_ids):
        raise ValueError("formatted chat prompt does not reproduce native template token IDs")
    return formatted, ids


def truncated_anchor_prompt(tokenizer, ids: torch.Tensor) -> str:
    """Reject lexical offsets that no longer describe head/tail-truncated tokens."""
    text = tokenizer.decode(ids[0].tolist(), skip_special_tokens=False)
    check = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids
    if not torch.equal(check.cpu(), ids.cpu()):
        raise ValueError("truncated prompt cannot be retokenized exactly for lexical anchors; use --truncation skip")
    return text


def prompt_hashes(prompt: str, ids: torch.Tensor) -> dict:
    """Hash exact UTF-8 text and compact JSON integer-array token IDs, without LF."""
    tokens = json.dumps(ids[0].tolist(), separators=(",", ":")).encode("utf-8")
    return {"prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "token_ids_sha256": hashlib.sha256(tokens).hexdigest()}


def pick_token(logits, generated, no_repeat_ngram: int = 0):
    """Argmax, with an optional no-repeat n-gram guard.

    The LongBench losses this project keeps finding are not missing content but *decoder
    degeneration*: a bounded context makes the greedy loop fall into a repeated n-gram and
    the answer collapses (measured on the worst record: distinct-word ratio 0.091 against
    0.409 for the Full-KV arm, one repeated 8-gram covering 22% of its words; the same
    signature collapses three of `narrativeqa`'s twenty records to score 0.000 under the
    blended filler).  The guard masks a token that would repeat an n-gram already present in
    the generation and takes the next-best one, which is a decoding setting applied to every
    arm rather than a change to what is retained.
    """
    row = logits[0, -1]
    n = int(no_repeat_ngram)
    if n <= 1 or len(generated) < n - 1:
        return int(row.argmax())
    prefix = tuple(generated[-(n - 1):])
    banned = {generated[start + n - 1]
              for start in range(len(generated) - n + 1)
              if tuple(generated[start:start + n - 1]) == prefix}
    if not banned:
        return int(row.argmax())
    masked = row.clone()
    masked[list(banned)] = float("-inf")
    return int(masked.argmax())


@torch.no_grad()
def greedy(model, cache, first, length, max_new, eos_ids, forward_kwargs=("cache_position",),
           no_repeat_ngram: int = 0):
    """Generate at most max_new tokens, including the token from prefill logits."""
    if max_new < 0:
        raise ValueError("max_new must be nonnegative")
    if max_new == 0:
        return [], 0.0
    kept = cache.get_seq_length()
    mask = torch.ones(1, kept + 1, device=first.device, dtype=torch.long)
    # `first` is the argmax of the *prefill* logits, i.e. already the first generated
    # token. Starting `generated` empty dropped it: the loop feeds `first` and appends
    # only what comes out of that forward, so every prediction lost its first token.
    # Observed directly - the harness produced 'ates v. Collier' where the same model
    # and prompt produce 'Gates v. Collier', and 'ell'/'upiter' for Bell/Jupiter.
    generated = [int(first)]
    current, start = first, time.time()
    if int(first) in eos_ids:
        return generated, time.time() - start
    for step in range(max_new - 1):
        call = dict(past_key_values=cache, attention_mask=mask, use_cache=True,
                    position_ids=torch.tensor([[length + step]], device=first.device))
        if "cache_position" in forward_kwargs:
            # `cache_position` must stay ABSOLUTE for a pruned cache. `kept` is the
            # compiled width (e.g. 5120), not the prompt length (e.g. 12492), so
            # indexing from `kept` told the model the new token sat ~7000 positions
            # earlier than `position_ids` claimed. For `full` the two coincide, which
            # is why this only ever hurt the bounded arm -- and why QCC scored below
            # its own obs_last selector despite selecting identical slots.
            call["cache_position"] = torch.arange(length + step, length + step + 1,
                                                  device=first.device)
        out = model(current, **call)
        token = torch.tensor([[pick_token(out.logits, generated, no_repeat_ngram)]],
                             device=first.device)
        generated.append(int(token))
        mask = torch.cat([mask, torch.ones(1, 1, device=first.device, dtype=torch.long)],
                         dim=-1)
        current = token
        if int(token) in eos_ids:
            break
    return generated, time.time() - start


def load_model(args):
    if args.trust_remote_code:
        _ensure_remote_code_compat()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model,
                                              trust_remote_code=args.trust_remote_code)
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16,
             "float32": torch.float32}[args.dtype]
    if args.tiny_random_model:
        # Smoke-test path: same code path, random tiny weights, no checkpoint load.
        from transformers import LlamaConfig, LlamaForCausalLM

        config = LlamaConfig(vocab_size=len(tokenizer), hidden_size=64,
                             intermediate_size=128, num_hidden_layers=2,
                             num_attention_heads=4, num_key_value_heads=2,
                             max_position_embeddings=4096)
        model = LlamaForCausalLM(config)
        if torch.cuda.is_available() and args.device.startswith("cuda"):
            model = model.to(args.device)
        return model.eval(), tokenizer
    model = load_hf_causal_lm(args.model, dtype=dtype, device=args.device,
                              trust_remote_code=args.trust_remote_code,
                              load_in_4bit=args.load_4bit,
                              attn_implementation=args.attn_impl).eval()
    return model, tokenizer


def snapkv_recipe(args):
    """Validate an isolated reference recipe without changing other arms' flags."""
    from benchmarks.snapkv_reference import UPSTREAM_SOURCES, validate_parameters

    capacity = args.budget + args.lex_cap
    window, kernel = args.snapkv_window, args.snapkv_kernel
    validate_parameters(capacity, window, kernel, args.snapkv_pooling)
    if args.budget <= 0 or args.lex_cap < 0:
        raise ValueError("SnapKV requires a positive total budget and nonnegative lex_cap")
    if args.kv_quant != "none":
        raise ValueError("SnapKV reference KV quantization is unsupported; use --kv-quant none")
    if args.attn_impl not in ("eager", "sdpa"):
        raise ValueError("SnapKV reference requires --attn-impl eager or sdpa")
    return {"capacity_per_query_head": capacity, "window_size": window,
            "kernel_size": kernel, "pooling": args.snapkv_pooling,
            "attention_sinks": 0, "anchors": False, "recent_inside_capacity": True,
            "layout": "per_query_head_expanded_gqa", "upstream_sources": UPSTREAM_SOURCES,
            "implementation": "hf_reference_not_upstream_native_backend"}


def screen_tasks(tasks, mapping):
    """Split the request into runnable tasks and tasks with a missing metric."""
    runnable, skipped = [], {}
    for task in tasks:
        if task not in lbd.ALL_TASKS:
            raise SystemExit(f"unknown LongBench task {task!r}; known: {list(lbd.ALL_TASKS)}")
        reason = lbm.unavailable_reason(task, mapping)
        if reason is None:
            runnable.append(task)
        else:
            skipped[task] = reason
    return runnable, skipped


def _force_deterministic_math() -> None:
    """Pin cuBLAS/cuDNN so the same prompt gives the same answer regardless of what else the process ran.

    Measured: with identical commands the Full-KV arm scored 0.1883 in an eleven-arm process and 0.1836 in a
    two-arm process, and three of twenty records differed although their prompts were token-identical (same
    prompt_tokens, same truncation flag).  Two arms with different answers to the same question, from plain
    full attention, means the difference is not the method.  cuBLAS picks its algorithm from the workspace it is
    allowed to allocate, so process history changes kernel selection, which changes bf16 reduction order, which
    flips argmax on near-ties.  CUBLAS_WORKSPACE_CONFIG fixes the workspace size and the deterministic flags
    forbid the unstable kernels.
    """
    import os as _os
    _os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def main(argv=None):
    args = parse_args(argv)
    _force_deterministic_math()
    args.snapkv_reference = snapkv_recipe(args) if "snapkv" in args.arms else {}
    if args.snapkv_reference:
        from benchmarks.snapkv_reference import compile_snapkv_cache, snapkv_decode_context
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but torch.cuda.is_available() is False")
    device = torch.device(args.device)

    mapping = lbm.load_dataset2metric()
    tasks, skipped_tasks = screen_tasks(args.tasks, mapping)
    if not tasks:
        raise SystemExit(f"no runnable task in {args.tasks}; skipped: {skipped_tasks}")
    for task, reason in skipped_tasks.items():
        print(f"[skip] {task}: {reason}", flush=True)

    manifest = lbd.ensure_dataset(args.cache_dir, tasks=tasks, verbose=True)
    templates = lbd.load_prompt_templates(args.cache_dir)
    maxlens = lbd.load_max_lengths(args.cache_dir)
    records = lbd.load_records(tasks, args.cache_dir, limit=args.limit,
                               auto_download=False, verbose=True)
    if args.shard_count > 1:
        before = len(records)
        records = [r for i, r in enumerate(records) if i % args.shard_count == args.shard_index]
        print(f"[shard {args.shard_index}/{args.shard_count}] {len(records)} of {before} records",
              flush=True)

    model, tokenizer = load_model(args)
    has_template = getattr(tokenizer, "chat_template", None) is not None
    looks_instruct = any(k in str(args.model).lower()
                         for k in ("instruct", "chat", "-it"))
    if args.chat_template == "on":
        use_chat_template = True
    elif args.chat_template == "off":
        use_chat_template = False
    else:
        use_chat_template = bool(has_template and looks_instruct)
    print(f"[longbench] chat_template={args.chat_template} -> "
          f"{'APPLIED' if use_chat_template else 'raw text'} "
          f"(tokenizer_has_template={has_template}, looks_instruct={looks_instruct})",
          flush=True)
    # SnapKV's query-head layout and parameters are isolated: registering it
    # must not overwrite the historical QCC/other-policy configuration.
    if args.snapkv_reference:
        print("[snapkv-reference] " + json.dumps(args.snapkv_reference), flush=True)

    # ---- faithful H2O arm ---------------------------------------------------
    # H2O keeps the heavy hitters by attention ACCUMULATED over the whole prefill.  It has
    # no observation window, no smoothing and no forced sinks, so the faithful version is
    # the existing `h2o` signal (frontier.prefill_accumulate -> mass) with those three
    # removed.  Same reasoning as the snapkv arm: the flags exist, but four of them have to
    # be right at once, and getting three right yields a plausible non-faithful artifact.
    #
    # These overrides must NOT be written back into `args`.  They are H2O's recipe, not the
    # run's configuration, and `config` below is shared by every arm.  Mutating `args.lex_cap`
    # to 0 here silently gave every *later* arm zero anchors: with `--lex-cap 512` a run
    # containing `h2o_faithful` compiled QCC at 1024 slots instead of its configured 1280,
    # while SnapKV still took `budget + lex_cap` = 1536.  That is a 25% state disadvantage for
    # QCC in the arm ordering that happened to put h2o_faithful first - a comparison bug that
    # reads exactly like a quality deficit.  Keep the recipe local instead.
    h2o_faithful_recipe = None
    if "h2o_faithful" in args.arms:
        # Field names are RetentionConfig's, not the CLI's: `replace()` re-invokes the dataclass
        # constructor, so `nsink` (the argparse dest) would raise instead of being ignored.
        # `smooth_avg` is not a config field at all - it is a `build_idxs` argument, and is passed
        # explicitly below - so it does not belong in this dict.
        h2o_faithful_recipe = {"pool": 1, "dilate": 1, "attention_sinks": 0, "lex_cap": 0}
        print("[h2o_faithful] pool=1 dilate=1 sinks=0 smooth_avg=0 lex_cap=0 "
              f"budget={args.budget}", flush=True)

    config = RetentionConfig(
        budget=args.budget, observation_window=args.obs, attention_sinks=args.nsink,
        pool=args.pool, dilate=args.dilate, lex_cap=args.lex_cap,
        chain_hops=args.hops, chain_trigger=args.chain_trigger, prefill_chunk=args.prefill_chunk,
        **({"chain_budget_share": args.chain_budget_share}
           if getattr(args, "chain_budget_share", None) is not None else {}),
        key_chunk=args.key_chunk, scoring=args.scoring, blend_alpha=args.blend_alpha,
        blend_mode=args.blend_mode, select_block=args.select_block, policy="observation",
        lex_cap_adaptive=args.lex_cap_adaptive,
        **({"recent_fraction": args.recent_fraction}
           if args.recent_fraction is not None else {}),
        **({"lex_cap_auto": False} if getattr(args, "no_lex_cap_auto", False) else {}),
        **({"prior_strength": args.prior_strength} if getattr(args, "prior_strength", None) is not None else {}),
        two_pass_prefix=int(args.two_pass_prefix),
        coverage_slots=int(args.coverage_slots))
    # The faithful-H2O arm gets its own config object; every other arm keeps the run's.
    #
    # Its budget is set to the run's *total* retained width (`config.target_slots`), not to
    # `args.budget`.  H2O has no anchor channel, so leaving it on `args.budget` would give it
    # `budget` slots while QCC and SnapKV both hold `budget + lex_cap` - a comparison in which
    # H2O is charged for less state and looks better than it is.  Equal state is the only
    # framing in which the quality numbers mean anything.
    h2o_faithful_config = (
        None if h2o_faithful_recipe is None
        else replace(config, budget=config.target_slots, **h2o_faithful_recipe))
    eos_ids = eos_token_ids(model)
    kwargs_names = forward_kwargs_of(model)
    print(f"[model] {args.model} device={device} records={len(records)} "
          f"arms={args.arms} budget={args.budget}+{args.lex_cap} "
          f"truncation={args.truncation}<={args.max_input_tokens} "
          f"forward_kwargs={kwargs_names}", flush=True)

    progress_path = Path(args.progress) if args.progress else Path(f"{args.out}.progress.jsonl")
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    progress = progress_path.open("w", encoding="utf-8", buffering=1)

    results, skipped_records = [], []
    metric_errors = 0
    try:
        for index, record in enumerate(records):
            task = record["dataset"]
            if args.pad_factor > 1.0 and record.get("context"):
                # Pad to a target length, not to a count of records. Pull from other
                # rows so the added text is off-topic for this question, and truncate
                # the last piece so the result lands on the requested multiple.
                base_ctx = str(record["context"])
                # PAD amount, not final length: the original context is kept as well,
                # so padding by factor*C would yield (factor+1)*C. Measured: factor 2
                # gave 2.99x and factor 4 gave 4.97x before this correction.
                target = int(len(base_ctx) * (args.pad_factor - 1.0))
                pad, have = [], 0
                offset = 1
                while have < target and offset <= len(records):
                    other = records[(index + offset) % len(records)]
                    offset += 1
                    if other is record:
                        continue
                    ctx = other.get("context")
                    if not ctx:
                        continue
                    piece = str(ctx)
                    if have + len(piece) > target:
                        piece = piece[: target - have]
                    pad.append(piece)
                    have += len(piece)
                if pad:
                    record = dict(record)
                    record["context"] = "\n\n".join(pad) + "\n\n" + base_ctx
            prompt, ids = prompt_and_ids(
                tokenizer, lbd.build_prompt(record, templates), use_chat_template)
            before = int(ids.shape[1])
            if args.max_input_tokens is not None and before > args.max_input_tokens:
                if args.truncation == "skip":
                    skipped_records.append({"row": index, "task": task, "id": record.get("_id"),
                                            "prompt_tokens": before,
                                            "reason": f"prompt_tokens>{args.max_input_tokens}"})
                    print(f"[{index:>4d}/{len(records)}] {task:<20} L={before:>6d} "
                          f"SKIPPED (over --max-input-tokens)", flush=True)
                    continue
                ids, _ = truncate_ids(ids, args.max_input_tokens)
                if config.lex_cap > 0 and any(
                        arm in ("bounded", "qcc", "qcc_adaptive", "qcc_attn_adaptive",
                                "qcc_full_adaptive")
                        or arm.endswith("_lex")
                        for arm in args.arms):
                    prompt = truncated_anchor_prompt(tokenizer, ids)
                else:
                    prompt = tokenizer.decode(ids[0].tolist(), skip_special_tokens=False)
            input_hashes = prompt_hashes(prompt, ids)
            ids = ids.to(device)
            length = int(ids.shape[1])
            max_new = (args.max_new if args.max_new is not None
                       else int(maxlens.get(task, 128)))

            with fixed_rope_length(model, length) as pinned:
                for arm in args.arms:
                    snapkv_metadata = None
                    quant_bytes = None
                    compile_seconds = None
                    selection_indices = [] if arm == "full" else None
                    if device.type == "cuda":
                        torch.cuda.reset_peak_memory_stats()
                        torch.cuda.synchronize()
                    start = time.time()
                    if arm == "full":
                        cache, logits, captured = prefill_capture(
                            model, ids, config.observation_window, config.prefill_chunk)
                        mass = top1 = None
                    elif arm in ("bounded", "qcc", "qcc_adaptive", "qcc_attn_adaptive",
                                 "qcc_full_adaptive"):
                        # `qcc_adaptive` is the same compiler and the same blend policy as `qcc`;
                        # only the anchor width changes, and it changes per prompt.  Keeping it a
                        # separate arm means the two share one prefill per record and the difference
                        # is attributable to the width rule rather than to a different selection.
                        arm_config = (replace(config, policy="blend_lex")
                                      if arm in ("qcc", "qcc_adaptive", "qcc_attn_adaptive",
                                                 "qcc_full_adaptive")
                                      else config)
                        if arm == "qcc_adaptive":
                            arm_config = replace(arm_config, lex_cap_adaptive=True)
                        if arm == "qcc_attn_adaptive":
                            arm_config = replace(arm_config, lex_cap_from_attention=True)
                        if arm == "qcc_full_adaptive":
                            arm_config = replace(arm_config, lex_cap_from_attention=True,
                                                 blend_from_attention=True)
                        # Figure 4 needs compile time separated from prefill time: the qcc arm's
                        # compile is a second scoring pass over the same prefill, and until it was
                        # timed on its own the payback decomposition could only report their sum.
                        _compile_start = time.time()
                        cache, logits = compile_bounded_cache(model, ids, arm_config,
                                                              tokenizer=tokenizer)
                        compile_seconds = time.time() - _compile_start
                        if args.kv_quant != "none":
                            # The space axis applied to the SHIPPED arm, not only to the *_lex
                            # proxies: the compression ratio the paper quotes has to be measured on
                            # `qcc` itself, not on a stand-in.  The selection is untouched - the
                            # cache is quantised after compile and decoded from the dequantised
                            # values - so a quality delta is attributable to bits alone.
                            import kv_quant as _KQ
                            _qc = _KQ.quantize_cache(cache, mode=args.kv_quant,
                                                     group_size=args.kv_quant_group)
                            # Packed codes + scales + metadata, i.e. what actually has to be
                            # resident.  Recording the dequantised size instead would silently
                            # report the dense footprint and make INT4 look free.
                            quant_bytes = _KQ.state_bytes(_qc)
                            cache = _KQ.dequantize_cache(_qc)
                            if args.label is None:
                                print(f"[kv-quant] {arm} {args.kv_quant}: retained state "
                                      f"{quant_bytes / 2**20:.2f} MiB", flush=True)
                    elif arm == "snapkv":
                        recipe = args.snapkv_reference
                        cache, logits, snapkv_metadata = compile_snapkv_cache(
                            model, ids, capacity=recipe["capacity_per_query_head"],
                            window=recipe["window_size"], kernel=recipe["kernel_size"],
                            pooling=recipe["pooling"], prefill_chunk=config.prefill_chunk)
                        selection_indices = cache.selected_positions
                    else:
                        # a published-family arm shares the exact prefill and the
                        # observation-window capture, then selects with its own rule
                        if frontier is None:
                            raise SystemExit("published-family arms need benchmarks/ "
                                             "on sys.path")
                        if arm in ("h2o", "h2o_faithful", "tova", "h2o_lex",
                                   "blend_lex", "union_lex"):
                            cache, logits, captured, mass, top1 = frontier.prefill_accumulate(
                                model, ids, config.observation_window,
                                config.prefill_chunk, config.key_chunk)
                        else:
                            cache, logits, captured = prefill_capture(
                                model, ids, config.observation_window,
                                config.prefill_chunk)
                            mass = top1 = None
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    prefill_seconds = time.time() - start
                    kept = int(cache.get_seq_length())
                    if arm not in ("full", "bounded", "qcc", "qcc_adaptive",
                                   "qcc_attn_adaptive", "qcc_full_adaptive", "snapkv"):
                        if arm in ("blend_lex", "union_lex"):
                            scores = frontier.blend_scores(
                                frontier.obs_scores(model, captured, cache, length,
                                                    config.observation_window, "last",
                                                    config.key_chunk),
                                mass, config.blend_alpha,
                                mode=("union" if arm == "union_lex" else config.blend_mode))
                        elif arm in ("h2o", "h2o_faithful", "h2o_lex"):
                            scores = mass
                        elif arm == "tova":
                            scores = top1
                        else:
                            mode = {"quest": "last", "pyramid": "mean",
                                    "mean_lex": "mean"}.get(
                                arm, arm.split("_")[-1] if arm.startswith("obs_") else "last")
                            scores = frontier.obs_scores(
                                model, captured, cache, length,
                                config.observation_window, mode, config.key_chunk)
                        originals = [(layer.keys, layer.values) for layer in cache.layers]
                        # the *_lex arms also need the question's rare strings
                        lexical = (frontier.question_lexical_positions(
                            tokenizer, prompt, config.observation_window, hops=config.chain_hops)
                            if arm.endswith("_lex") else [])
                        if args.kv_quant != "none":
                            # Space axis, applied AFTER the time axis has chosen slots, so the
                            # quality delta is attributable to bits rather than to a changed
                            # selection.  quantize_cache stores packed codes + scales; we record
                            # that footprint and decode from the dequantised values.
                            import kv_quant as _KQ
                            _qc = _KQ.quantize_cache(cache, mode=args.kv_quant,
                                                     group_size=args.kv_quant_group)
                            _sbytes = _KQ.state_bytes(_qc)
                            quant_bytes = _sbytes
                            _dense = _KQ.dequantize_cache(_qc)
                            cache = _dense
                            print(f"[kv-quant] {args.kv_quant}: retained state "
                                  f"{_sbytes/2**20:.2f} MiB ({_sbytes} B)", flush=True)
                        else:
                            _sbytes = None

                        idxs = frontier.build_idxs(
                            arm, scores, cache, _PlainRecord(lexical), config.budget,
                            config.attention_sinks, config.recent_window, length,
                            config.pool, ids.device, config.dilate, config.lex_cap,
                            smooth_avg=args.smooth_avg)
                        if arm == "h2o_faithful" and h2o_faithful_config is not None:
                            # The faithful recipe (no sinks, no smoothing, no anchors) is H2O's
                            # configuration, not the run's; applying it here keeps every other arm
                            # on the run's own budget and anchor width.
                            idxs = frontier.build_idxs(
                                arm, scores, cache, _PlainRecord(lexical),
                                h2o_faithful_config.budget,
                                h2o_faithful_config.attention_sinks,
                                h2o_faithful_config.recent_window, length,
                                h2o_faithful_config.pool, ids.device,
                                h2o_faithful_config.dilate, h2o_faithful_config.lex_cap,
                                smooth_avg=0)
                        selection_indices = idxs
                        for layer, (ok, ov), slots in zip(cache.layers, originals, idxs):
                            heads = ok.shape[1]
                            gather = slots.unsqueeze(0).unsqueeze(-1).expand(
                                1, heads, slots.shape[1], ok.shape[-1])
                            layer.keys = ok.gather(2, gather).contiguous()
                            layer.values = ov.gather(2, gather).contiguous()
                        kept = int(cache.get_seq_length())
                        kept_mean = round(
                            sum(int(slots.shape[1]) for slots in idxs) / len(idxs), 1)
                    else:
                        kept_mean = float(kept)
                    # Reuse required-set tensor accounting, not process-level
                    # allocation that may still own full-prefill references.
                    from benchmarks.benchmark_required_set import cache_storage_metadata
                    storage = cache_storage_metadata(cache, selection_indices)
                    if quant_bytes is not None:
                        # `kv_tensor_payload_bytes` describes the cache that is decoded from, which is
                        # the dequantised one.  The resident size under quantization is this field,
                        # and the compression ratio must be computed from it.
                        storage["quant_state_bytes"] = int(quant_bytes)
                    if compile_seconds is not None:
                        storage["compile_s"] = round(float(compile_seconds), 4)
                    storage.update({
                        "stage": "post_compile_pre_decode",
                        "layout": ("per_query_head_expanded_gqa" if arm == "snapkv"
                                   else "native_kv_head_cache"),
                        "selection_index_status": ("measured_live_tensors" if selection_indices is not None
                                                   else "not_exposed_by_packaged_compiler"),
                    })
                    context = (snapkv_decode_context(model, cache)
                               if arm == "snapkv" else nullcontext())
                    with context:
                        generated, decode_seconds = greedy(
                            model, cache, logits[:, -1:].argmax(-1), length, max_new,
                            eos_ids, kwargs_names, no_repeat_ngram=args.no_repeat_ngram)
                    text = tokenizer.decode(generated, skip_special_tokens=True).strip()

                    entry = {
                        "row": index, "task": task, "id": record.get("_id"),
                        "official_length": record.get("length"),
                        "prompt_tokens": length, "prompt_tokens_before": before,
                        "truncated": bool(before > length),
                        "arm": arm, "kept_slots": kept, "kept_slots_mean": kept_mean,
                        "slots_per_token": round(kept / length, 4),
                        "max_new": max_new, "generated": len(generated),
                        "prediction": text,
                        "cache_storage": storage,
                        **input_hashes,
                    }
                    if snapkv_metadata is not None:
                        entry["snapkv_reference"] = snapkv_metadata
                        entry["snapkv_resource_timepoint"] = "post_compile_pre_decode"
                    try:
                        entry["score"] = round(float(lbm.score_record(task, text, record,
                                                                      mapping)), 6)
                    except Exception as exc:  # keep the run alive, surface the record
                        entry["score"] = 0.0
                        entry["metric_error"] = f"{type(exc).__name__}: {exc}"
                        metric_errors += 1
                    entry.update({
                        "prefill_s": round(prefill_seconds, 2),
                        "decode_s": round(decode_seconds, 2),
                        "pinned_rope": bool(pinned),
                        # Legacy name: post-decode PROCESS allocation includes
                        # the model and possibly live captured/original full
                        # tensors; this is not compiled-KV/serving capacity.
                        "resident_gib": (round(torch.cuda.memory_allocated() / 2**30, 3)
                                         if device.type == "cuda" else None),
                        "resident_gib_scope": "post_decode_process_allocation_including_model_and_transients_not_kv_capacity",
                        "peak_gib": (round(torch.cuda.max_memory_allocated() / 2**30, 2)
                                     if device.type == "cuda" else None),
                    })
                    results.append(entry)
                    progress.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    print(f"[{index:>4d}/{len(records)}] {task:<20} L={length:>6d} "
                          f"{arm:<7} pinned={int(pinned)} kept={kept:>6d} "
                          f"score={entry['score']:.3f} pred={text[:32]!r}", flush=True)
                    del cache
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
    except BaseException:
        # an interrupted run still produces a usable (partial) artifact
        progress.close()
        write_report(args, manifest, mapping, results, skipped_tasks, skipped_records,
                     metric_errors, progress_path, partial=True,
                     use_chat_template=use_chat_template)
        raise
    progress.close()

    summary = write_report(args, manifest, mapping, results, skipped_tasks, skipped_records,
                           metric_errors, progress_path, partial=False,
                           use_chat_template=use_chat_template)
    print("\n" + json.dumps(summary, indent=1))
    return summary


class _PlainRecord:
    """Record stand-in carrying the question's rare-string positions."""

    def __init__(self, lexical_positions=None):
        self.lexical_positions = lexical_positions or []


def summarize(results, args):
    """Per-task mean score per arm and the matched bounded/full retention."""
    by_arm = defaultdict(list)
    for entry in results:
        by_arm[entry["arm"]].append(entry)
    full = {entry["row"]: entry for entry in by_arm.get("full", [])}
    summary = {"tasks": {}, "aggregate": {}}
    for task in sorted({entry["task"] for entry in results}):
        rows = [entry for entry in results if entry["task"] == task]
        arms: dict[str, dict] = {}
        for arm in args.arms:
            arm_rows = [entry for entry in rows if entry["arm"] == arm]
            if not arm_rows:
                continue
            arms[arm] = {
                "records": len(arm_rows),
                "mean_score": round(sum(e["score"] for e in arm_rows) / len(arm_rows), 4),
                "mean_kept_slots": round(sum(e["kept_slots"] for e in arm_rows) / len(arm_rows), 1),
                "mean_prompt_tokens": round(sum(e["prompt_tokens"] for e in arm_rows) / len(arm_rows), 1),
                "mean_generated": round(sum(e["generated"] for e in arm_rows) / len(arm_rows), 1),
                "positive_records": sum(1 for e in arm_rows if e["score"] > 0),
            }
        if "full" in arms and "bounded" in arms:
            ratios = []
            for entry in rows:
                if entry["arm"] != "bounded":
                    continue
                reference = full.get(entry["row"])
                if reference and reference["score"] > 0:
                    ratios.append(entry["score"] / reference["score"])
            arms["retention"] = {
                "matched_records": len(ratios),
                "skipped_zero_full": arms["full"]["records"] - len(ratios),
                "mean": round(sum(ratios) / len(ratios), 4) if ratios else None,
                "worst": round(min(ratios), 4) if ratios else None,
            }
        summary["tasks"][task] = arms
    matched = [(task, data["retention"]) for task, data in summary["tasks"].items()
               if data.get("retention", {}).get("mean") is not None]
    if matched:
        full_means = [data["full"]["mean_score"] for data in summary["tasks"].values()
                      if "full" in data]
        bounded_means = [data["bounded"]["mean_score"] for data in summary["tasks"].values()
                         if "bounded" in data]
        summary["aggregate"] = {
            "tasks": len(matched),
            "mean_retention": round(sum(r["mean"] for _t, r in matched) / len(matched), 4),
            "worst_task_retention": round(min(r["mean"] for _t, r in matched), 4),
            "worst_record_retention": round(min(r["worst"] for _t, r in matched), 4),
            "matched_records": sum(r["matched_records"] for _t, r in matched),
            "macro_mean_full_score": round(sum(full_means) / len(full_means), 4),
            "macro_mean_bounded_score": round(sum(bounded_means) / len(bounded_means), 4),
        }
    return summary


def write_report(args, manifest, mapping, results, skipped_tasks, skipped_records,
                 metric_errors, progress_path, partial, use_chat_template=False):
    summary = summarize(results, args)
    report = {
        "schema": SCHEMA,
        "partial": partial,
        "model": args.model,
        "label": (("tiny-random-" if args.tiny_random_model else "")
                  + (args.label or Path(args.model).name)),
        "tiny_random_model": bool(args.tiny_random_model),
        "evidence": not args.tiny_random_model,
        "benchmark": "longbench",
        "dataset": {
            "repo": lbd.HF_REPO_ID,
            "cache_dir": manifest["cache_dir"],
            "tasks_requested": list(args.tasks),
            "tasks_run": sorted({entry["task"] for entry in results}),
            "records_run": len({entry["row"] for entry in results}),
            "records_skipped": len(skipped_records),
            "record_counts": {task: entry["records"]
                              for task, entry in manifest["tasks"].items()},
            "configs": manifest["configs"],
        },
        "skipped_tasks": skipped_tasks,
        "skipped_records": skipped_records,
        "metric_errors": metric_errors,
        "dataset2metric": {task: mapping[task] for task in sorted(mapping)},
        "truncation_policy": {
            "policy": args.truncation,
            "max_input_tokens": args.max_input_tokens,
            "head_tail": "keep the first and last half of the token ids, the "
                         "official LongBench middle truncation",
            "skip": "records over the limit are dropped and listed in skipped_records",
        },
        "decode": {
            "greedy": True,
            "max_new": ("per-task official dataset2maxlen.json"
                        if args.max_new is None else args.max_new),
            "max_new_includes_prefill_token": True,
            "stop_at_eos": True,
            "add_special_tokens": False,
            "chat_template": args.chat_template,
            "chat_template_applied": bool(use_chat_template),
            "chat_template_token_ids_verified": bool(use_chat_template),
            "device": args.device,
            "dtype": args.dtype,
            "attn_impl": args.attn_impl,
            "load_4bit": args.load_4bit,
        },
        "config": vars(args),
        "packaged_retention_policy": "observation",  # historical `bounded` arm
        "packaged_retention_policies": {"bounded": "observation", "qcc": "blend_lex"},
        "family_lexical_arms_scope": "historical frontier implementations; not the shipped qcc arm",
        "snapkv_forced": getattr(args, "snapkv_reference", {}),
        "summary": summary,
        "records": results,
    }
    # Stamp the code version and environment, so this artifact can be traced to the commit that made it.
    # Zero of the 74 artifacts present before this line carried a commit id, which made "which version
    # produced this number" unanswerable from the files alone.
    try:
        from qcc_transformer.provenance import attach as _attach_provenance
        _attach_provenance(report)
    except Exception:
        report["provenance"] = {"error": "provenance collection failed"}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    report["progress_path"] = str(progress_path)
    return summary


if __name__ == "__main__":
    main()
