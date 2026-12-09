#!/usr/bin/env python3
"""C1: same-budget page swap + cross-layer causal suffix replay (protocol v2.2).

What this script does
---------------------
For every LongBench request it runs, from **one shared exact prefill**:

1. ``full``  : exact Full-KV greedy decode (official ``dataset2maxlen`` budget).
2. ``qcc``   : the paper baseline -- observation-only QCC compile at the matched
               768-slot state (``budget=256`` attention + ``lex_cap=512`` anchors,
               ``lex_cap_auto=False``), decoded exactly like the harness ``bounded``
               arm.  ``--qcc-policy blend`` switches the baseline to the shipped
               ``blend_lex`` compiler (slow; not the C1 default).
3. ``d0``    : replay divergence of the static QCC state (online trigger signal).
4. search    : K≈120 same-budget page-swap plans (attention / entity / question-word /
               random / coverage pages x page sizes 16/32/64/128).  Each plan is
               ``anchors' = anchors U page_positions`` followed by the *same*
               selection rule (fast vectorised reselect, bit-identical to
               ``select_indices`` when no page is appended), so the retained width
               is exactly 768 in every layer and every KV head.
5. replay    : ONE batched cross-layer causal suffix replay per chunk of candidates
               (last ``r`` prompt tokens re-encoded through the candidate history +
               ``h`` Full-KV reference tokens teacher-forced), producing
               ``d_out = max_t TV(p_full, p_cand)`` for every plan.
6. arms      : all arms share the same candidate pool, the same replay pass and the
               same number of answer decodes (exactly 1 each):
                 attention = argmax attention_score over round-1 plans
                 random    = min seeded random_rank over round-1 plans
                 c1        = argmin d_out over round-1 + round-2 plans (label-free)
               The C1 round-2 pass proposes 32 further pages on top of the round-1
               d_out winner, replays them, and keeps the single best d_out plan; it
               adds replay forwards but **no additional answer decode**.
7. oracle    : optional (``--oracle``, off by default) diagnostic upper bound: for
               rows whose full/qcc scores put them in pool P1 it decodes 8 random
               plans.  Gating happens only AFTER every arm record is fixed, so arm
               selection never reads scores/labels (recorded in ``online_contract``).

The artifact follows the verifier contract ``schema="c1-swap-replay-v1"``; see
``docs/C1_PROTOCOL.md`` (v2.2) for the pre-registered criteria.

Reproduce on the remote host (a dedicated GPU; runner owns GPU preflight)
-----------------------------------------------------------------------
Run from the ``fixed-bench`` checkout root (script copied under ``experiments/``),
with the environment sourced by ``c1/run_c1.sh`` (it pins ``CUDA_VISIBLE_DEVICES``
to the GPU3 UUID, ``CUBLAS_WORKSPACE_CONFIG`` is pinned inside the harness/script)::

    QCC_PY=env/conda/bin/python

    # ---- Llama-3.2-1B-Instruct: 5 QA tasks x 200 rows ----
    $QCC_PY experiments/c1_swap_replay.py \
      --model ../cache/models/Llama-3.2-1B-Instruct --label llama32-1b \
      --tasks hotpotqa 2wikimqa qasper narrativeqa triviaqa --limit 200 \
      --budget 768 --attn-budget 256 --lex-cap 512 \
      --obs 64 --nsink 4 --dilate 9 --pool 7 --scoring last \
      --max-input-tokens 32768 --truncation head_tail \
      --prefill-chunk 8192 --key-chunk 4096 \
      --replay-suffix 32 --replay-prefix 16 \
      --plans 120 --plan-page-sizes 16 32 64 128 --replay-chunk 32 \
      --cache-dir ../cache/longbench --dtype bfloat16 --device cuda \
      --out ../c1/out/c1_llama32-1b.json \
      --progress ../c1/out/c1_llama32-1b.json.progress.jsonl

    # ---- Qwen2.5-3B-Instruct: 4 QA tasks x 200 rows (lead: 3B pool is sparse) ----
    $QCC_PY experiments/c1_swap_replay.py \
      --model ../cache/models/Qwen2.5-3B-Instruct --label qwen25-3b \
      --tasks hotpotqa 2wikimqa qasper narrativeqa --limit 200 \
      --budget 768 --attn-budget 256 --lex-cap 512 \
      --obs 64 --nsink 4 --dilate 9 --pool 7 --scoring last \
      --max-input-tokens 32768 --truncation head_tail \
      --prefill-chunk 8192 --key-chunk 4096 \
      --replay-suffix 32 --replay-prefix 16 \
      --plans 120 --plan-page-sizes 16 32 64 128 --replay-chunk 32 \
      --cache-dir ../cache/longbench --dtype bfloat16 --device cuda \
      --out ../c1/out/c1_qwen25-3b.json \
      --progress ../c1/out/c1_qwen25-3b.json.progress.jsonl

    # (--max-new omitted above means "official dataset2maxlen.json"; the empty
    #  string shown is NOT a valid value -- omit the flag entirely.)

    # ---- harness consistency check (full + bounded, same flags; N=20 rows) ----
    $QCC_PY benchmarks/benchmark_retention_longbench.py \
      --model ../cache/models/Llama-3.2-1B-Instruct --label llama32-1b \
      --tasks hotpotqa 2wikimqa qasper narrativeqa triviaqa --limit 4 \
      --budget 256 --lex-cap 512 --no-lex-cap-auto \
      --obs 64 --nsink 4 --dilate 9 --pool 7 --scoring last \
      --max-input-tokens 32768 --truncation head_tail \
      --prefill-chunk 8192 --key-chunk 4096 \
      --cache-dir ../cache/longbench --dtype bfloat16 --device cuda \
      --arms full bounded --out ../c1/out/harness_validate_1b.json
    $QCC_PY experiments/c1_swap_replay.py \
      --validate ../c1/out/harness_validate_1b.json --validate-limit 20 \
      --model ../cache/models/Llama-3.2-1B-Instruct --label llama32-1b \
      --cache-dir ../cache/longbench --dtype bfloat16 --device cuda \
      --out ../c1/out/validate_c1_llama32-1b.json

Acceptance gate (label-free, applied to the C1 arm only)
---------------------------------------------------------
``--accept-mode`` (default ``none`` = exactly the old behaviour):

  * ``replay-ratio`` -- accept the C1 candidate iff ``d_c1 <= beta * d0``
    (``--replay-ratio-beta 0.6``), both being replay divergences, no labels;
  * ``ref-prefix``   -- accept iff the candidate's **token-level prefix agreement**
    against the first ``--ref-tokens`` (4) tokens that the Full-KV arm itself
    generated is >= the static QCC baseline's agreement (CompileQCC reference
    trajectory; no ground truth);
  * ``combined``     -- both of the above.

The arm output is the candidate answer when accepted and the static QCC baseline
answer when rejected; ``row["arms"]["c1_gate"]`` / ``row["acceptance"]`` record the
decision, both prefix-agreement values and the reference prefix token ids, and
``row["arms"]["c1_candidate"]`` keeps the ungated candidate for offline analysis.
With ``--accept-mode none`` every existing field is unchanged (only extra audit
fields are added), so old artifacts stay directly comparable.  The artifact also
records the execution condition (``conditions.device``/``conditions.dtype``) and
``online_contract.gate_signals``/``gate_uses_scores``, so the decision can be
recomputed from recorded fields alone; ``--device cpu`` runs (float32) must not be
merged with GPU bf16 runs in pool statistics.

Cross-process determinism (G82-class reproducibility)
-----------------------------------------------------
Two processes running the same configuration used to produce different candidate
page pools (58/120 plans differed in page/span), because the page ranking used
GPU ``conv1d``/``topk`` reductions whose order is not stable across processes.  The
pool generation is now deterministic:

  * per-row seed = ``sha256(seed | task | id)`` (independent of record order/sharding);
  * the page-ranking aggregate is computed on the **CPU** (``float64`` by default,
    ``float32`` with ``--score-dtype float32``) with exact cumulative-sum window
    scores, then quantised to ``--page-score-quantum`` and ranked by
    ``(-quantised_score, start)`` with a stable sort, so ~1e-7 reduction-order noise
    cannot reorder windows;
  * ``--plan-tie-epsilon`` additionally resolves near-ties in ``d_out`` by the
    smallest ``plan_id`` (0 reproduces the historical strict argmin);
  * ``--replay-dtype float32`` optionally computes d0/d_c1 in fp32 (model + gathered
    replay KV cast for the replay phase only; answer decoding keeps the cache dtype).

Every search row records ``plan_pool_sha256 = {round1, round2, combined}``; the GPU
dual-process check is "same row -> same plan_pool_sha256, same accept decisions".

CPU dual-process reproducibility check (run the same command twice in two separate
processes and compare the two artifacts' ``plan_pool_sha256``/``acceptance`` fields)::

    for i in 1 2; do python3 experiments/c1_swap_replay.py --model /path/tiny-model \
      --tasks hotpotqa --limit 1 --plans 120 --replay-round2-plans 0 \
      --accept-mode ref-prefix --ref-tokens 4 --device cpu --dtype float32 \
      --cache-dir /path/longbench --out /tmp/c1_cpu_det_$i.json; done

Candidate pool modes and the swap-only control arm
---------------------------------------------------
``--candidate-mode single`` (default, historical) keeps the K one-page swap plans.
``--candidate-mode multi`` additionally enumerates K deterministic **two-page combos**
(two page swaps pinned in the same 768-slot state, capacity-filtered against the
shared anchor/forced pins); no RNG is used, so the combo pool is cross-process
identical.  Every plan records ``swap_count``/``n_pages``/``added_count``, and
``row.candidate_pool`` records ``n_single/n_combo/n_round2/combo_overflow_skipped``
plus the per-row replay/decode cost.  ``row.plan_pool_sha256`` gains a ``combo``
signature next to ``round1/round2/combined``.

``--swap-only-arm`` adds the same-compute simple page-swap control: ONE page picked
without any replay selection (``--swap-only-pick random|attention``), decoded exactly
once (batched with the other arms) and passed through the ref-prefix part of the same
acceptance gate.  ``row.arms.swap_only`` records its plan, candidate/baseline prefix
agreement, accept decision, deployed answer/score and cost
(``replay_forwards=0, answer_decodes=1``), so "replay-selected swap vs simple swap"
can be compared rescue-for-rescue offline.  The replay-ratio gate is undefined for an
arm that performs no replay; that is recorded as ``gate_used="none"``.

GPU rescue comparison template (same fixed decode budget, label-free gate)::

    COMMON="--budget 768 --attn-budget 256 --lex-cap 512 --obs 64 --nsink 4 \
      --dilate 9 --pool 7 --scoring last --max-input-tokens 32768 \
      --truncation head_tail --prefill-chunk 8192 --key-chunk 4096 \
      --replay-suffix 32 --replay-prefix 16 --plan-page-sizes 16 32 64 128 \
      --replay-chunk 32 --replay-round2-plans 0       --accept-mode ref-prefix --swap-only-arm --swap-only-pick random"
    # 1) plans120 / h4  2) plans120 / h8  3) multi 240 / h8
    $QCC_PY experiments/c1_swap_replay.py --model ../cache/models/Llama-3.2-1B-Instruct \
      --label rescue_120_h4 --tasks hotpotqa 2wikimqa --limit 100 $COMMON \
      --plans 120 --candidate-mode single --ref-tokens 4 --out ../c1/out/rescue_120_h4.json
    $QCC_PY experiments/c1_swap_replay.py ... --label rescue_120_h8 \
      --plans 120 --candidate-mode single --ref-tokens 8 --out ../c1/out/rescue_120_h8.json
    $QCC_PY experiments/c1_swap_replay.py ... --label rescue_240_h8 \
      --plans 120 --candidate-mode multi --ref-tokens 8 --out ../c1/out/rescue_240_h8.json

CPU repro command (no GPU; dtype is forced to float32 by ``--device cpu``)::

    python3 experiments/c1_swap_replay.py \
      --model /path/to/Llama-3.2-1B-Instruct --label llama32-1b-cpu \
      --tasks hotpotqa qasper --limit 10 \
      --budget 768 --attn-budget 256 --lex-cap 512 \
      --obs 64 --nsink 4 --dilate 9 --pool 7 --scoring last \
      --max-input-tokens 32768 --truncation head_tail \
      --prefill-chunk 8192 --key-chunk 4096 \
      --replay-suffix 32 --replay-prefix 16 \
      --plans 60 --plan-page-sizes 16 32 64 128 --replay-chunk 16 \
      --replay-round2-plans 0 \
      --accept-mode ref-prefix --ref-tokens 4 \
      --cache-dir ../cache/longbench --device cpu --dtype float32 \
      --out ../c1/out/cpu_ref_prefix_1b.json

Local CPU self-test (no GPU / real model / dataset)::

    python3 experiments/c1_swap_replay.py --self-test

Audit invariants enforced by ``--self-test`` and by in-process assertions:
  * every candidate selection width == ``min(target_slots, prompt_tokens)`` (768 on
    real rows) in every layer and every KV head;
  * candidate history width == width - replay_suffix (736) uniformly;
  * every candidate keeps ``anchors U forced`` (the forced recent window always
    survives) and a page plan whose page(s) cannot be fully pinned before ``target``
    is dropped before replay instead of being half-pinned;
  * fast reselect with no appended page == library ``select_indices`` bit-exactly;
  * C1 arm plan == argmin d_out over ``row["plans"]``, attention == argmax
    attention_score over round-1 plans, random == min random_rank over round-1;
  * one answer decode per arm (``decode_counts``);
  * acceptance gate: ``--accept-mode none`` reproduces the ungated answer, both
    accept and reject branches are exercised, and ``row["acceptance"]`` is
    consistent with the token-id prefix agreements recorded in ``c1_gate``;
  * multi-candidate combos are valid two-page swaps inside the pin budget, and the
    swap-only control arm is decoded once and gated consistently with its decision;
  * deterministic plan generation: same row inputs reproduce the same
    ``plan_pool_sha256`` across runs, page ranking breaks ties on the lower start,
    and the C1 arm follows the declared d_out/tie-epsilon rule;
  * progress JSONL has exactly one ``status=done`` line per artifact row.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import socket
import sys
import tempfile
import time
import traceback
from bisect import bisect_right
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

SCRIPT_PATH = Path(__file__).resolve()
REPO_ROOT = SCRIPT_PATH.parents[1]
BENCH_DIR = REPO_ROOT / "benchmarks"
for _entry in (str(REPO_ROOT), str(BENCH_DIR)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import benchmark_retention_longbench as harness  # noqa: E402
import longbench_data as lbd  # noqa: E402
import longbench_metrics as lbm  # noqa: E402
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM  # noqa: E402
from transformers.cache_utils import DynamicCache  # noqa: E402

from qcc_transformer.retention import (  # noqa: E402
    RetentionConfig,
    _forced_positions,
    _transform,
    attention_concentration,
    blend_from_concentration,
    fixed_rope_length,
    forward_accepts,
    lexical_anchors,
    observation_scores,
    prefill_capture,
    select_indices,
)

SCHEMA = "c1-swap-replay-v1"
PROTOCOL_VERSION = "v2.2"
SPLIT_RULE = (
    "v2.2: h=hashlib.sha256((task+'\\x1f'+id).encode('utf-8')).hexdigest(); "
    "bucket=int(h,16)%10; split='calib' if bucket<=2 else 'test'"
)
CONDITIONS = {"slots": 768, "decode": "official_dataset2maxlen", "padding": 1.0}


def conditions_for(args) -> dict:
    """Four-condition block plus the execution condition (device/dtype).

    Quality numbers are only comparable within one ``(slots, decode, padding,
    device, dtype)`` condition: a CPU/fp32 exploratory run must never be merged with
    the GPU main run (bf16) in pool/H1 statistics.
    """
    block = dict(CONDITIONS)
    block["device"] = str(getattr(args, "device", "cuda"))
    block["dtype"] = str(getattr(args, "dtype", "bfloat16"))
    return block

DEFAULT_TASKS = ["hotpotqa", "2wikimqa", "qasper", "narrativeqa", "triviaqa"]

# Small code books for the page sources (see build_plan_pages).
ATTN_PAGES_PER_SIZE = 3
ENTITY_PAGES_PER_SIZE = 8
QUESTION_PAGES_PER_SIZE = 4
RANDOM_PAGES_PER_SIZE = 10
COVERAGE_PAGES_PER_SIZE = 5

#: Logits are never materialised for the full replay batch; keep only the
#: distribution positions the ranking needs (r-1 .. r-1+h-1).  This flag records
#: whether the transformers version accepted a tensor ``logits_to_keep``.
_LOGITS_KEEP_OK = True


# --------------------------------------------------------------------------- #
# small utilities
# --------------------------------------------------------------------------- #
def force_deterministic_math() -> None:
    """The G58 fix: pin cuBLAS workspace + deterministic kernels."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:  # pragma: no cover - very old torch
        pass
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


@torch.no_grad()
def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


class Timer:
    def __init__(self, device: torch.device):
        self.device = device
        self.t = time.time()

    def stop(self) -> float:
        _sync(self.device)
        dt = time.time() - self.t
        self.t = time.time()
        return round(dt, 4)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def stable_split(task: str, request_id) -> str:
    """Protocol v2.2 30/70 split: int(sha256(task || 0x1f || id), 16) % 10."""
    h = hashlib.sha256((str(task) + "\x1f" + str(request_id)).encode("utf-8")).hexdigest()
    return "calib" if int(h, 16) % 10 <= 2 else "test"


def atomic_write_json(path: Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / (path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=1, ensure_ascii=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _f(x) -> float | None:
    if x is None:
        return None
    try:
        value = float(x)
    except (TypeError, ValueError):
        return None
    if math.isnan(value) or math.isinf(value):
        return None
    return round(value, 6)


def _decode(tokenizer, tokens) -> str:
    return tokenizer.decode(tokens, skip_special_tokens=True).strip()


def _seek(t: str) -> None:
    """Flush stdout so the runner's monitor sees progress."""
    sys.stdout.flush()
    del t


# --------------------------------------------------------------------------- #
# char tokenizer (self-test only: exercises the lexical-anchor code path)
# --------------------------------------------------------------------------- #
class CharTokenizer:
    """One token per character, with HF-compatible offsets (self-test only)."""

    vocab_size = 256
    eos_token_id = None
    pad_token_id = None
    chat_template = None

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False,
                 return_tensors=None, **kwargs):
        ids = [ord(c) for c in text]
        offsets = [(i, i + 1) for i in range(len(ids))]
        if return_tensors is not None:
            return SimpleNamespace(input_ids=torch.tensor([ids], dtype=torch.long),
                                   offset_mapping=offsets)
        return SimpleNamespace(input_ids=ids, offset_mapping=offsets)

    def decode(self, ids, skip_special_tokens=False, **kwargs):
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        if ids and isinstance(ids[0], (list, tuple)):
            ids = ids[0]
        return "".join(chr(int(i)) for i in ids)


def self_test_prompt() -> str:
    filler = ("The archive records routine notes about the harbour, the weather and the "
              "visiting ships of the season. ")
    body = ""
    while len(body) < 780:
        body += filler
    body = body[:780]
    key_line = "\nThe access code KX-7741 = 47 is written on the bronze plate.\n"
    mid = len(body) // 2
    return body[:mid] + key_line + body[mid:] + "\nQuestion: What value is assigned to KX-7741?"


def tiny_model_cpu() -> LlamaForCausalLM:
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=256, hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=4096, rope_theta=10000.0)
    model = LlamaForCausalLM(config).eval()
    with torch.no_grad():  # sharpen the random output head, as the CPU proto does
        model.lm_head.weight.mul_(8.0)
    return model


# --------------------------------------------------------------------------- #
# config / model / data
# --------------------------------------------------------------------------- #
def build_retention_config(args) -> RetentionConfig:
    recent_fraction = (args.recent_fraction if args.recent_fraction is not None else 0.25)
    policy = "blend_lex" if args.qcc_policy == "blend" else "observation"
    config = RetentionConfig(
        budget=int(args.attn_budget),
        lex_cap=int(args.lex_cap),
        lex_cap_auto=False,
        observation_window=int(args.obs),
        attention_sinks=int(args.nsink),
        recent_fraction=float(recent_fraction),
        dilate=int(args.dilate),
        pool=int(args.pool),
        scoring=str(args.scoring),
        prefill_chunk=int(args.prefill_chunk),
        key_chunk=int(args.key_chunk),
        # The harness `bounded` arm passes chain_hops=args.hops (default 6) into
        # RetentionConfig; lexical_anchors then appends second-hop chain anchors.
        # Leaving the dataclass default (0) silently changes the anchor set on some
        # rows and was exactly the 1/20 --validate mismatch (row 13 hotpotqa).
        # chain_trigger stays the library default "auto" (what the harness uses).
        chain_hops=int(getattr(args, "hops", 6)),
        policy=policy,
    )
    if int(config.target_slots) != int(args.budget):
        raise SystemExit(
            f"--budget {args.budget} != attn_budget+lex_cap "
            f"({args.attn_budget}+{args.lex_cap}={config.target_slots}); "
            f"C1 requires the total retained width to be the matched state width")
    return config


def load_model_and_tokenizer(args):
    from qcc_transformer.hf_loading import _ensure_remote_code_compat, load_hf_causal_lm

    if args.trust_remote_code:
        _ensure_remote_code_compat()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    if args.tiny_random_model:
        config = LlamaConfig(vocab_size=len(tokenizer), hidden_size=64, intermediate_size=128,
                             num_hidden_layers=2, num_attention_heads=4,
                             num_key_value_heads=2, max_position_embeddings=4096)
        model = LlamaForCausalLM(config)
        if args.device.startswith("cuda"):
            model = model.to(args.device)
        return model.eval(), tokenizer
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16,
             "float32": torch.float32}[args.dtype]
    model = load_hf_causal_lm(args.model, dtype=dtype, device=args.device,
                              trust_remote_code=args.trust_remote_code,
                              load_in_4bit=False,
                              attn_implementation=args.attn_impl).eval()
    return model, tokenizer


def resolve_use_chat_template(args, tokenizer) -> bool:
    has_template = getattr(tokenizer, "chat_template", None) is not None
    looks_instruct = any(k in str(args.model).lower() for k in ("instruct", "chat", "-it"))
    if args.chat_template == "on":
        return True
    if args.chat_template == "off":
        return False
    return bool(has_template and looks_instruct)


def load_dataset(args):
    tasks = list(args.tasks) if args.tasks else list(lbd.DEFAULT_TASKS)
    manifest = lbd.ensure_dataset(args.cache_dir, tasks=tasks, verbose=True)
    templates = lbd.load_prompt_templates(args.cache_dir)
    maxlens = lbd.load_max_lengths(args.cache_dir)
    records = lbd.load_records(tasks, args.cache_dir, limit=args.limit,
                               auto_download=False, verbose=True)
    return tasks, manifest, templates, maxlens, records


# --------------------------------------------------------------------------- #
# KV-cache helpers
# --------------------------------------------------------------------------- #
def gather_cache(full_cache, rows_per_layer, length: int, device: torch.device,
                 out_dtype: torch.dtype | None = None) -> DynamicCache:
    """Build a batched cache by gathering prompt KV rows from the Full-KV cache.

    ``rows_per_layer``: list over layers of LongTensor ``[C, kv_heads, W]`` with
    retained *prompt* positions.  The Full-KV cache is only read (the decode
    appends generated tokens beyond ``length``; those slices are ignored).
    """
    cache = DynamicCache()
    n_layers = len(rows_per_layer)
    if n_layers == 0:
        raise ValueError("cannot gather an empty cache")
    for layer_idx in range(n_layers):
        layer = full_cache.layers[layer_idx]
        keys = layer.keys[0, :, :length]          # [H, L, d]
        values = layer.values[0, :, :length]
        index = rows_per_layer[layer_idx]          # [C, H, W]
        C, H, W = index.shape
        D = keys.shape[-1]
        flat_src_k = keys.reshape(H * length, D)
        flat_src_v = values.reshape(H * length, D)
        # Source rows are shared by every candidate: index = head*length + position,
        # so advanced-indexing dim 0 gathers the (C, H, W) rows for this layer.
        head_offsets = (torch.arange(H, device=device) * length).view(1, H, 1)
        flat_index = (head_offsets + index).reshape(-1)
        k = flat_src_k.index_select(0, flat_index).view(C, H, W, D)
        v = flat_src_v.index_select(0, flat_index).view(C, H, W, D)
        if out_dtype is not None and k.dtype != out_dtype:
            # --replay-dtype float32: upgrade only the replay KV/logits computation.
            k = k.to(out_dtype)
            v = v.to(out_dtype)
        cache.update(k, v, layer_idx)
    return cache


def replay_forward(model, cache, replay_ids: torch.Tensor, first_position: int,
                   logits_to_keep: torch.Tensor | None = None):
    """One cross-layer causal suffix replay through a candidate history cache.

    ``replay_ids``: ``[C, n]`` (identical rows: prompt suffix + Full-KV reference
    tokens).  Positions are absolute; the attention mask is all ones because the
    causal structure inside the replay is built by the model from the cached width.
    """
    C, n = replay_ids.shape
    width = cache.get_seq_length()
    device = replay_ids.device
    mask = torch.ones(C, width + n, dtype=torch.long, device=device)
    positions = torch.arange(first_position, first_position + n,
                             device=device).unsqueeze(0).expand(C, n)
    kwargs = {}
    if logits_to_keep is not None:
        kwargs["logits_to_keep"] = logits_to_keep
    out = model(input_ids=replay_ids, past_key_values=cache, attention_mask=mask,
                position_ids=positions, use_cache=True, **kwargs)
    return out.logits


def replay_with_keep(model, full_cache, hist_layers, replay_ids, first_position,
                     keep: torch.Tensor | None, length: int, device: torch.device):
    """Replay and return ``(logits, cache)``; falls back if tensor keep is rejected."""
    global _LOGITS_KEEP_OK
    out_dtype = _REPLAY_CAST["dtype"]
    cache = gather_cache(full_cache, hist_layers, length, device, out_dtype=out_dtype)
    if keep is not None and _LOGITS_KEEP_OK:
        try:
            logits = replay_forward(model, cache, replay_ids, first_position,
                                    logits_to_keep=keep)
            return logits, cache
        except Exception as exc:  # pragma: no cover - version-dependent
            print(f"[warn] logits_to_keep rejected ({type(exc).__name__}: {exc}); "
                  f"falling back to full logits for replay", flush=True)
            _LOGITS_KEEP_OK = False
    cache = gather_cache(full_cache, hist_layers, length, device, out_dtype=out_dtype)
    logits = replay_forward(model, cache, replay_ids, first_position, logits_to_keep=None)
    return (logits[:, keep] if keep is not None else logits), cache


#: replay-only dtype override.  ``None`` keeps the cache/model dtype (old behaviour);
#: ``torch.float32`` is set by ``_replay_dtype_context`` for ``--replay-dtype float32``.
_REPLAY_CAST: dict = {"dtype": None}


@contextmanager
def _replay_dtype_context(model, args, device):
    """Cast the model (and gathered replay KV) to fp32 for the d_out computation only.

    The greedy answer-decoding path is untouched: the context exits before the
    arm/oracle decodes, and the model is restored to its original dtype.  This makes
    the replay divergence (and therefore the candidate ranking / acceptance gate)
    insensitive to bf16 reduction-order noise, at the cost of one weight cast per row
    (recorded in ``timings_s.replay_convert``).
    """
    enabled = str(getattr(args, "replay_dtype", "cache")) == "float32"
    parameters = list(model.parameters())
    original = parameters[0].dtype if parameters else torch.float32
    info = {"enabled": bool(enabled), "converted": False,
            "model_dtype_original": str(original), "model_dtype_replay": str(original),
            "convert_s": 0.0, "restore_s": 0.0}
    if not enabled:
        yield info
        return
    timer = Timer(device)
    _REPLAY_CAST["dtype"] = torch.float32
    try:
        if original != torch.float32:
            model.float()
            info["converted"] = True
            info["model_dtype_replay"] = "float32"
        info["convert_s"] = timer.stop()
        yield info
    finally:
        if info["converted"]:
            timer = Timer(device)
            model.to(dtype=original)
            info["restore_s"] = timer.stop()
        _REPLAY_CAST["dtype"] = None


def dists_from_logits(logits: torch.Tensor, ref_probs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``d_out = max_t TV`` and ``d_mean = mean_t KL(p_full || p_cand)``.

    ``logits``: ``[C, n, V]`` candidate logits at the h reference positions;
    ``ref_probs``: ``[n, V]`` Full-KV probability distributions at the same
    absolute positions.  Computed in row blocks so the ``[C, n, V]`` softmax never
    has to be resident at full batch size.
    """
    C, n, V = logits.shape
    step = max(1, 32_000_000 // max(1, n * V))
    tvs, kls = [], []
    log_ref = ref_probs.clamp_min(1e-30).log()
    for start in range(0, C, step):
        block = logits[start:start + step].float()
        probs = torch.softmax(block, dim=-1)
        p_ref = ref_probs.unsqueeze(0)
        tv = 0.5 * (probs - p_ref).abs().sum(dim=-1)                      # [b, n]
        kl = (p_ref * (log_ref.unsqueeze(0) - probs.clamp_min(1e-30).log())).sum(dim=-1)
        tvs.append(tv.max(dim=-1).values)
        kls.append(kl.mean(dim=-1))
    return torch.cat(tvs), torch.cat(kls)


def greedy_collect(model, cache, first_logits: torch.Tensor, length: int, max_new: int,
                   eos_ids: set[int], forward_kwargs=(), collect: int = 0):
    """Harness-compatible single-row greedy decode that also keeps the first logits.

    This mirrors ``benchmark_retention_longbench.greedy`` line for line (same mask,
    same absolute ``position_ids``/``cache_position``, argmax pick with no n-gram
    guard) and additionally stores the first ``collect`` next-token logit vectors so
    the Full-KV reference distributions for the replay divergence are available
    without a second Full-KV pass.
    """
    if max_new < 0:
        raise ValueError("max_new must be nonnegative")
    if max_new == 0:
        return [], []
    first = first_logits.argmax().view(1, 1)
    collected = [first_logits.float().clone()] if collect > 0 else []
    generated = [int(first)]
    kept = cache.get_seq_length()
    mask = torch.ones(1, kept + 1, device=first.device, dtype=torch.long)
    current = first
    if int(first) in eos_ids:
        return generated, collected
    for step in range(max_new - 1):
        call = dict(past_key_values=cache, attention_mask=mask, use_cache=True,
                    position_ids=torch.tensor([[length + step]], device=first.device))
        if "cache_position" in forward_kwargs:
            call["cache_position"] = torch.arange(length + step, length + step + 1,
                                                  device=first.device)
        out = model(current, **call)
        if len(collected) < collect:
            collected.append(out.logits[0, -1].float().clone())
        token = int(out.logits[0, -1].argmax())
        generated.append(token)
        mask = torch.cat([mask, torch.ones(1, 1, device=first.device, dtype=torch.long)],
                         dim=-1)
        current = torch.tensor([[token]], device=first.device)
        if token in eos_ids:
            break
    return generated, collected


def batched_greedy(model, cache, first_logits: torch.Tensor, length: int, max_new: int,
                   eos_ids: set[int], forward_kwargs=()) -> list[list[int]]:
    """Greedy decode C rows at once; each row stops (records) at its own EOS."""
    if max_new <= 0:
        return [[] for _ in range(first_logits.shape[0])]
    A = first_logits.shape[0]
    device = first_logits.device
    first = first_logits.argmax(dim=-1).view(A, 1)
    generated = [[int(t)] for t in first[:, 0]]
    finished = [bool(int(t) in eos_ids) for t in first[:, 0]]
    kept = cache.get_seq_length()
    mask = torch.ones(A, kept + 1, device=device, dtype=torch.long)
    current = first
    if all(finished):
        return generated
    for step in range(max_new - 1):
        call = dict(past_key_values=cache, attention_mask=mask, use_cache=True,
                    position_ids=torch.full((A, 1), length + step, device=device,
                                            dtype=torch.long))
        if "cache_position" in forward_kwargs:
            call["cache_position"] = torch.arange(length + step, length + step + 1,
                                                  device=device)
        out = model(current, **call)
        nxt = out.logits[:, -1].argmax(dim=-1)
        for row in range(A):
            if finished[row]:
                continue
            token = int(nxt[row])
            generated[row].append(token)
            if token in eos_ids:
                finished[row] = True
        current = nxt.view(A, 1)
        mask = torch.cat([mask, torch.ones(A, 1, device=device, dtype=torch.long)], dim=-1)
        if all(finished):
            break
    return generated


# --------------------------------------------------------------------------- #
# exact + fast selection
# --------------------------------------------------------------------------- #
def selection_truncate(rows: list[int], target: int) -> list[int]:
    return sorted(rows)[:target]


def pinned_context(anchors, forced, length: int, target: int) -> list[int]:
    """Mandatory retained positions shared by every candidate: anchors U forced.

    ``forced`` (sinks + recent window) are scored ``+inf`` by ``_transform`` and are
    therefore always inside the shipped ``select_indices`` top-k fill at the 512-anchor
    operating point.  Making them explicit here keeps that invariant for page-swap
    plans too, where the shared anchor list plus a page can approach ``target`` itself.
    """
    ordered = selection_truncate([int(p) for p in anchors if 0 <= int(p) < length],
                                 target)
    seen = set(ordered)
    for p in forced:
        value = int(p)
        if 0 <= value < length and value not in seen:
            seen.add(value)
            ordered.append(value)
    return ordered


def split_extras_by_capacity(extras, target: int, pins, length: int):
    """Split a plan's extra positions into ``(accepted, dropped)`` under the pin budget.

    Accepted entries are unique, in the input's deterministic priority order (a
    round-2 plan passes its round-1 base page first, then the new page) and never
    repeat an already-pinned position.  ``dropped`` counts entries that do not fit
    before ``target``.  Callers must only feed plans with ``dropped == 0`` to the
    replay: a partially pinned page would not be a fully pinned page swap, and, worse,
    it would squeeze the forced recent window out of the retained set.
    """
    pinned = set(int(p) for p in pins)
    room = max(0, int(target) - len(pinned))
    accepted: list[int] = []
    seen = set(pinned)
    dropped = 0
    for p in extras:
        value = int(p)
        if not 0 <= value < length:
            dropped += 1
            continue
        if value in seen:
            continue
        if len(accepted) >= room:
            dropped += 1
            continue
        accepted.append(value)
        seen.add(value)
    return accepted, dropped


def fast_reselect_batch(transformed, tops, target: int, length: int,
                        anchors, extras_list, device, forced=()):
    """Vectorised ``select_indices`` with extra pinned pages, per plan.

    Bit-identical to ``retention.select_indices``' token-granular branch
    (``select_block == 0``) for every plan whose extras fully fit the pin budget:
    each head keeps the shared mandatory set (``anchors U forced``) plus the page,
    then fills up to ``target`` with the head's transformed-score top-k positions not
    already pinned, and returns the row ascending.  Extras that do not fit are
    reported in ``dropped_counts`` (they are never silently half-pinned).

    ``transformed`` / ``tops`` are per-layer; ``extras_list`` is a list of plans.
    Returns ``(per_layer[C,H,target], width_min, width_max, checks, dropped_counts)``.
    """
    C = len(extras_list)
    heads = int(transformed[0].shape[0])
    pins = pinned_context(anchors, forced, length, target)
    if len(pins) > target:
        raise RuntimeError(f"mandatory pins {len(pins)} > target {target}")
    plan_pins, dropped_counts = [], []
    for extras in extras_list:
        accepted, dropped = split_extras_by_capacity(extras, target, pins, length)
        plan_pins.append(pins + accepted)
        dropped_counts.append(dropped)
    if C == 0:
        return [], target, target, 0, []

    max_len = max((len(values) for values in plan_pins), default=1) or 1
    pos = torch.zeros((C, max_len), dtype=torch.long, device=device)
    valid = torch.zeros((C, max_len), dtype=torch.bool, device=device)
    for c, values in enumerate(plan_pins):
        take = min(len(values), max_len)
        pos[c, :take] = torch.tensor(values[:take], dtype=torch.long, device=device)
        valid[c, :take] = True
    sentinel = torch.zeros((C, length + 1), dtype=torch.bool, device=device)
    # Column 0 is the invalid-entry sentinel; a valid position p lands on column p+1.
    sentinel.scatter_(1, pos + 1, valid)
    anchor_mask = sentinel[:, 1:]
    anchor_count = anchor_mask.sum(dim=1)             # [C]
    if int(anchor_count.max()) > target:
        raise RuntimeError(f"a plan pins {int(anchor_count.max())} positions > target {target}")
    needed = (target - anchor_count).clamp_min(0)     # [C]

    out_layers, width_min, width_max, checks = [], target, target, 0
    for layer_idx, (tr, top) in enumerate(zip(transformed, tops)):
        top_expanded = top.unsqueeze(0).expand(C, heads, target).contiguous()
        anchor_hit = anchor_mask.gather(1, top_expanded.reshape(C, -1)).view(C, heads, target)
        valid_top = ~anchor_hit
        cum = valid_top.cumsum(dim=-1)
        selected_top = valid_top & (cum <= needed.view(C, 1, 1))
        hits = torch.zeros((C, heads, length), dtype=torch.bool, device=device)
        hits.scatter_(2, top_expanded, selected_top)
        union = hits | anchor_mask.unsqueeze(1)
        counts = union.sum(dim=-1)                    # [C, heads]
        cmin, cmax = int(counts.min()), int(counts.max())
        if cmin != target or cmax != target:
            raise RuntimeError(f"fast_reselect produced width {cmin}..{cmax} != {target}")
        width_min, width_max = min(width_min, cmin), max(width_max, cmax)
        checks += int(counts.numel())
        flat = union.nonzero()                        # [C*heads*target, 3], row-major
        rows = flat.view(C, heads, target, 3)[..., 2].to(torch.long)
        out_layers.append(rows)
    return out_layers, width_min, width_max, checks, dropped_counts


class WidthLog:
    """Accumulates per-(layer, KV-head) width checks for ``row["width_assertion"]``."""

    def __init__(self):
        self.checked = 0
        self.min = None
        self.max = None
        self.bad = 0

    def add(self, cmin: int, cmax: int, checks: int) -> None:
        self.checked += int(checks)
        self.min = int(cmin) if self.min is None else min(self.min, int(cmin))
        self.max = int(cmax) if self.max is None else max(self.max, int(cmax))
        if int(cmin) != int(cmax):
            self.bad += 1

    def as_dict(self, target: int, page_retained: bool) -> dict:
        return {
            "all_768": bool(self.min == target and self.max == target and self.bad == 0),
            "checked": int(self.checked),
            "min": int(self.min) if self.min is not None else None,
            "max": int(self.max) if self.max is not None else None,
            "page_positions_retained": bool(page_retained),
        }


def selections_to_histories(sel_layers, length: int, r: int, target: int):
    """Drop the last ``r`` prompt positions from each plan's selection.

    The shipped selection forces the recent window (``recent_fraction * budget`` =
    64 slots at 768), so the last ``r`` positions are forced and are the largest
    entries of every head's row: they are exactly ``[L-r .. L-1]`` and removing
    them keeps a uniform width.  Asserted rather than assumed.
    """
    expected = torch.arange(length - r, length, device=sel_layers[0].device)
    histories = []
    for layer_idx, sel in enumerate(sel_layers):
        C, H, W = sel.shape
        if W != target:
            raise RuntimeError(f"selection width {W} != target {target} at layer {layer_idx}")
        tail = sel[:, :, target - r:]
        want = expected.view(1, 1, r).expand(C, H, r)
        if not bool(torch.equal(tail, want)):
            raise RuntimeError(
                f"candidate rows do not end in the recent window at layer {layer_idx}; "
                f"cannot drop the replay suffix uniformly")
        histories.append(sel[:, :, : target - r].contiguous())
    return histories


def page_positions_retained(sel_layers, extras_list) -> bool:
    """Every page position must be in the retained set of every layer and head."""
    ok = True
    for c, extra in enumerate(extras_list):
        positions = sorted({int(p) for p in extra})
        if not positions:
            continue
        p = torch.tensor(positions, dtype=torch.long, device=sel_layers[0].device)
        for sel in sel_layers:
            rows = sel[c]                              # [H, target]
            for head in range(rows.shape[0]):
                if not bool(torch.isin(p, rows[head]).all()):
                    ok = False
    return ok


# --------------------------------------------------------------------------- #
# candidate page plans
# --------------------------------------------------------------------------- #
_DISCOURSE = frozenset({
    "According", "The", "This", "That", "These", "Those", "There", "Their", "Then",
    "Than", "Thus", "Therefore", "However", "Based", "Also", "Both", "Each", "Every",
    "Some", "Many", "Most", "Such", "When", "Where", "While", "After", "Before",
    "Since", "Until", "During", "Given", "Here", "Now", "So", "As", "At", "By",
    "For", "From", "In", "It", "Its", "On", "To", "With", "Answer", "Question",
    "Note", "First", "Second", "Third", "Finally", "Yes", "No", "Not", "But", "And",
    "Or", "If", "Is", "Was", "Were", "A", "An", "He", "She", "They", "His", "Her",
    "One", "Two", "What", "Who", "Which", "How", "Why",
})
_ENTITY_RE = re.compile(r"[A-Z][A-Za-z0-9'’\-]{2,}(?:\s+[A-Z][A-Za-z0-9'’\-]{2,}){0,3}")
_WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_\-]{2,}")


def _token_at(starts, position: int) -> int:
    return max(0, min(len(starts) - 1, bisect_right(starts, position) - 1))


def text_page_centers(tokenizer, prompt_text: str, ids_count: int, config):
    """Token centres for entity pages (bridge entities) and question-word pages.

    Returns ``(entity_centers, question_centers, offsets_ok)``.  Falls back to
    ``([], [], False)`` when the decoded text cannot be re-tokenised with
    preserved offsets, in which case those page sources are dropped (the
    attention/random/coverage sources remain).
    """
    try:
        encoded = tokenizer(prompt_text, add_special_tokens=False,
                            return_offsets_mapping=True)
        offsets = encoded.offset_mapping
        if hasattr(encoded, "keys") and not offsets:
            offsets = encoded["offset_mapping"]
        if len(offsets) != ids_count:
            return [], [], False
        starts = [int(a) for a, _b in offsets]
    except Exception:
        return [], [], False
    obs = int(config.observation_window)
    qstart_token = max(0, ids_count - obs)
    question_char_start = (int(offsets[qstart_token][0])
                           if qstart_token < len(offsets) else len(prompt_text))
    body = prompt_text[:question_char_start]
    question = prompt_text[question_char_start:]

    entity_centers: list[int] = []
    matches = list(_ENTITY_RE.finditer(body))
    counts = Counter(m.group(0) for m in matches)
    question_words = set(_WORD_RE.findall(question))
    seen: set[str] = set()
    for name, count in sorted(counts.items(), key=lambda kv: (kv[1], -len(kv[0]), kv[0])):
        if name in seen or len(name) < 4 or name in _DISCOURSE:
            continue
        if name.split()[0] in _DISCOURSE or name in question:
            continue
        # A bridge entity is a body-only rare string: drop strings whose words all
        # appear in the question (those are already covered by question pages).
        words = [w for w in re.split(r"[\s]+", name) if len(w) >= 3]
        if words and all(w in question_words for w in words):
            continue
        if count > 8:
            continue
        position = body.find(name)
        if position < 0:
            continue
        entity_centers.append(_token_at(starts, position))
        seen.add(name)
        if len(entity_centers) >= ENTITY_PAGES_PER_SIZE:
            break

    question_centers: list[int] = []
    qcounts = Counter(_WORD_RE.findall(question))
    for word, _count in sorted(qcounts.items(), key=lambda kv: (-len(kv[0]), kv[0])):
        if len(word) < 3 or word in _DISCOURSE:
            continue
        occurrences, start = [], 0
        while len(occurrences) < 8:
            found = body.find(word, start)
            if found < 0:
                break
            occurrences.append(found)
            start = found + 1
        if not occurrences:
            continue
        question_centers.append(_token_at(starts, occurrences[-1]))
        if len(question_centers) >= QUESTION_PAGES_PER_SIZE:
            break
    return entity_centers, question_centers, True


def plan_pool_signature(plans) -> str:
    """Stable sha256 of a plan pool (source/size/span/pages/added_count/plan_id).

    Two independent processes running the same configuration must produce the same
    signature for the same row; the GPU dual-process determinism check compares this
    field directly.
    """
    payload = []
    for plan in plans:
        payload.append([
            int(plan["plan_id"]), str(plan["source"]),
            int(plan["page_size"]), int(plan["span_start"]),
            int(plan.get("added_count", 0)),
            [[int(s), int(m)] for s, m in plan_pages_summary(plan)],
        ])
    return sha256_bytes(json.dumps(payload, separators=(",", ":")).encode("utf-8"))


def rank_window_starts(window_score: torch.Tensor, max_start: int, n: int,
                       quantum: float) -> list[int]:
    """Deterministically rank candidate page starts.

    ``window_score`` is a CPU float64 vector over window starts.  Scores are
    quantised to ``quantum`` and sorted by ``(-quantised_score, start_index)`` with a
    stable sort, so (a) exact ties and (b) near-ties smaller than the quantum break on
    the lower start index instead of on GPU reduction-order noise.  Returns the top-n
    start indices.
    """
    if n <= 0:
        return []
    limit = min(int(max_start) + 1, int(window_score.numel()))
    if limit <= 0:
        return []
    score = window_score[:limit].double()
    quantum = max(float(quantum), 0.0)
    finite = torch.isfinite(score)
    if quantum > 0:
        quantised = torch.round(score / quantum)
    else:
        quantised = score
    key = torch.where(finite, -quantised,
                      torch.full_like(quantised, float("inf")))
    order = torch.argsort(key, stable=True)  # stable: equal keys keep start order
    return [int(index) for index in order[: min(int(n), limit)].tolist()]


def deterministic_page_aggregate(scores, score_dtype: str = "cache"):
    """Aggregate observation scores on CPU for deterministic page ranking.

    GPU ``mean``/``conv1d``/``topk`` reductions can pick different kernel/reduction
    orders in different processes, which used to change the candidate page pool
    (58/120 plan page-span signatures across two runs).  Aggregating on the CPU in
    float64 and ranking with a stable deterministic sort removes that source.
    """
    dtype = torch.float32 if str(score_dtype) == "float32" else torch.float64
    stack = torch.stack([layer.detach().to("cpu", dtype=dtype) for layer in scores],
                        dim=0)
    return stack.mean(dim=(0, 1)).to(torch.float64)


def deterministic_window_scores(agg: torch.Tensor, exclude_cpu: torch.Tensor,
                                size: int) -> torch.Tensor:
    """Exact window sums/counts via CPU float64 cumulative sums (no conv kernels)."""
    agg_zero = agg.masked_fill(exclude_cpu, 0.0)
    novel = (~exclude_cpu).to(torch.float64)
    pref_agg = torch.cat([torch.zeros(1, dtype=torch.float64), torch.cumsum(agg_zero, 0)])
    pref_novel = torch.cat([torch.zeros(1, dtype=torch.float64), torch.cumsum(novel, 0)])
    window_sum = pref_agg[size:] - pref_agg[:-size]
    window_novel = pref_novel[size:] - pref_novel[:-size]
    min_novel = max(1, size // 2)
    scores = window_sum / (window_novel + 1e-6)
    return torch.where(window_novel >= min_novel, scores,
                       torch.full_like(scores, float("-inf")))


def build_plan_pages(prompt_text: str, ids: torch.Tensor, scores, tokenizer,
                     config, args, rng, anchors, forced, base_union,
                     page_sizes=None) -> list[dict]:
    """Round-1 page plans: attention / entity / question / random / coverage pages.

    ``exclude`` = every already-retained position (base selection, anchors, forced);
    attention windows are scored on the masked aggregate observation profile, so a
    page targets *unselected* high-attention regions instead of re-pinning slots the
    static QCC state already keeps (a page fully inside the pinned set would be a
    no-op swap).  Pages that add no new pinned position are dropped and replaced by
    seeded random pages, so every plan is a real same-budget swap.
    """
    length = int(ids.shape[1])
    device = ids.device
    sizes = ([int(m) for m in page_sizes if int(m) > 0] if page_sizes is not None
             else [int(m) for m in args.plan_page_sizes if int(m) > 0])
    if not sizes:
        sizes = [16, 32, 64, 128]
    body_limit = max(1, length - min(int(config.recent_window), max(1, length - 1)))
    # Deterministic CPU aggregation (cross-process reproducible; see helper docstring).
    agg = deterministic_page_aggregate(scores, str(getattr(args, "score_dtype", "cache")))

    exclude = torch.zeros(length, dtype=torch.bool, device=device)
    pinned = torch.zeros(length, dtype=torch.bool, device=device)
    for group in (anchors, forced):
        values = [int(p) for p in group if 0 <= int(p) < length]
        if values:
            index = torch.tensor(values, dtype=torch.long, device=device)
            exclude[index] = True
            pinned[index] = True
    if base_union is not None and base_union.numel() > 0:
        exclude[base_union] = True
    exclude_cpu = exclude.detach().to("cpu")
    pinned_cpu = pinned.detach().to("cpu")

    per_kind: dict[str, dict[int, list[int]]] = {
        kind: {m: [] for m in sizes}
        for kind in ("attention", "entity", "question", "random", "coverage")
    }
    for m in sizes:
        max_start = max(0, body_limit - m)
        # 1) attention pages: highest mean aggregate score among UNSELECTED windows
        if length >= m and max_start + 1 > 0:
            window_score = deterministic_window_scores(agg, exclude_cpu, m)
            starts = rank_window_starts(window_score, max_start,
                                        ATTN_PAGES_PER_SIZE,
                                        float(args.page_score_quantum))
            per_kind["attention"][m].extend(int(st) for st in starts)
        # 2) coverage pages: evenly spaced windows (a summary needs the whole doc)
        n_cov = COVERAGE_PAGES_PER_SIZE
        if max_start > 0:
            per_kind["coverage"][m].extend(
                int(round(i * max_start / (n_cov + 1))) for i in range(1, n_cov + 1))
        # 3) random pages (seeded; shared deterministic stream per row)
        if max_start > 0:
            per_kind["random"][m].extend(rng.randint(0, max_start)
                                         for _ in range(RANDOM_PAGES_PER_SIZE))

    entity_centers, question_centers, offsets_ok = text_page_centers(
        tokenizer, prompt_text, length, config)
    for m in sizes:
        max_start = max(0, body_limit - m)
        for centre in entity_centers:
            start = max(0, min(centre - m // 2, max_start))
            per_kind["entity"][m].append(int(start))
        for centre in question_centers:
            start = max(0, min(centre - m // 2, max_start))
            per_kind["question"][m].append(int(start))

    # Assemble round-robin over sources (then sizes) so a truncated K still covers
    # every page size and every source.
    pages: list[dict] = []
    seen_spans: set[tuple[int, int]] = set()
    for kind in ("attention", "entity", "question", "random", "coverage"):
        for m in sizes:
            for start in per_kind[kind][m]:
                key = (int(start), int(m))
                if key in seen_spans:
                    continue
                seen_spans.add(key)
                pages.append({"source": kind, "page_size": int(m),
                              "span_start": int(start),
                              "positions": list(range(int(start), int(start) + int(m)))})

    def _added(positions) -> int:
        return int(sum(1 for p in positions if not bool(pinned_cpu[p])))

    for plan in pages:
        plan["added_count"] = _added(plan["positions"])
    # A page fully inside the pinned/base set is a no-op swap: drop it.
    pages = [plan for plan in pages if plan["added_count"] > 0]

    extra_i, attempts = 0, 0
    while len(pages) < int(args.plans) and attempts < 20_000:
        attempts += 1
        m = sizes[extra_i % len(sizes)]
        extra_i += 1
        max_start = max(0, body_limit - m)
        start = rng.randint(0, max_start) if max_start > 0 else 0
        key = (int(start), int(m))
        positions = list(range(int(start), int(start) + int(m)))
        added = _added(positions)
        if added <= 0 and attempts < 10_000:
            continue
        if key in seen_spans and added <= 0:
            continue
        seen_spans.add(key)
        pages.append({"source": "random_extra", "page_size": int(m),
                      "span_start": int(start), "positions": positions,
                      "added_count": added})
    if len(pages) < int(args.plans):  # degenerate prompt: allow zero-novel pages
        while len(pages) < int(args.plans):
            m = sizes[extra_i % len(sizes)]
            extra_i += 1
            max_start = max(0, body_limit - m)
            start = rng.randint(0, max_start) if max_start > 0 else 0
            positions = list(range(int(start), int(start) + int(m)))
            pages.append({"source": "random_extra", "page_size": int(m),
                          "span_start": int(start), "positions": positions,
                          "added_count": _added(positions)})
    pages = pages[: int(args.plans)]
    for plan in pages:
        start, m = plan["span_start"], plan["page_size"]
        segment = agg[start:start + m]
        plan["attention_score"] = (float(segment.mean()) if segment.numel()
                                   else float("nan"))
    return pages


def ordered_union(*sequences) -> list[int]:
    """Deterministic priority-order union of position sequences (base page first)."""
    out, seen = [], set()
    for seq in sequences:
        for value in seq or ():
            position = int(value)
            if position not in seen:
                seen.add(position)
                out.append(position)
    return out


def plan_pages_summary(plan: dict) -> list[list[int]]:
    """[[start, size], ...] for a plan (1 page for round 1, 2 for round 2)."""
    pages = plan.get("pages")
    if pages:
        return [[int(s), int(m)] for s, m in pages]
    return [[int(plan["span_start"]), int(plan["page_size"])]]


def build_combo_plans(round1, target: int, pins, length: int, count: int,
                      anchors_set, forced_set) -> tuple[list[dict], int]:
    """Deterministic two-page combo candidates for ``--candidate-mode multi``.

    Each combo pins TWO pages (two page swaps in the same 768-slot state): a base page
    ordered by the attention signal and a second page ordered by plan_id, so the
    enumeration itself consumes no RNG and is identical across processes.  Combos that
    do not fully fit the pin budget are skipped (recorded count); a combo whose union
    adds nothing over its base page is discarded.  Returns ``(combos, skipped)``.
    """
    count = int(count)
    if count <= 0 or not round1:
        return [], 0
    base_order = sorted(round1, key=lambda p: (-float(p["attention_score"]),
                                               int(p["plan_id"])))
    second_order = sorted(round1, key=lambda p: int(p["plan_id"]))
    combos: list[dict] = []
    seen: set[tuple[int, ...]] = set()
    skipped = 0
    total_pairs = len(base_order) * len(second_order)
    cursor = 0
    while len(combos) < count and cursor < total_pairs:
        base = base_order[cursor % len(base_order)]
        second = second_order[(cursor // len(base_order)) % len(second_order)]
        cursor += 1
        if int(second["plan_id"]) == int(base["plan_id"]):
            continue
        union = ordered_union(base["positions"], second["positions"])
        if len(union) <= len(base["positions"]):
            continue  # the second page adds no new pinned position
        _accepted, dropped = split_extras_by_capacity(union, target, pins, length)
        if dropped:
            skipped += 1
            continue
        key = tuple(sorted(union))
        if key in seen:
            continue
        seen.add(key)
        pages = plan_pages_summary(base) + plan_pages_summary(second)
        combos.append({
            "source": f"combo:{base['source']}+{second['source']}",
            "page_size": int(base["page_size"]),
            "span_start": int(base["span_start"]),
            "pages": pages,
            "positions": sorted(union),
            "positions_all": sorted(union),
            "added_count": int(sum(1 for p in union
                                   if p not in anchors_set and p not in forced_set)),
            "combo": True,
            "swap_count": len(pages),
            "attention_score": float(base["attention_score"]),
        })
    return combos, skipped


def build_swap_only_plan(round1, at_plan, ids, args, config, anchors, forced_list,
                         mandatory_pins, target: int, length: int,
                         capacity_room: int, seed: int):
    """Pick the ``--swap-only-arm`` candidate WITHOUT replay selection.

    ``random``: a seeded single page drawn from the fit-able page sizes (no replay
    pass at all; the only cost is its answer decode).  ``attention``: the round-1
    attention-page winner (the existing simple dynamic-swap heuristic).  Returns a
    plan dict or ``None`` when no fit-able page exists.
    """
    pick = str(getattr(args, "swap_only_pick", "random"))
    if pick == "attention" and at_plan is not None:
        pages = plan_pages_summary(at_plan)
        return {
            "source": "swap_only:attention", "page_size": int(at_plan["page_size"]),
            "span_start": int(at_plan["span_start"]), "pages": pages,
            "positions": list(at_plan["positions"]),
            "added_count": int(at_plan.get("added_count", 0)),
            "swap_count": len(pages), "attention_score": float(at_plan["attention_score"]),
            "pick": "attention", "plan_id": int(at_plan["plan_id"]),
            "replay_selections": 0, "decodes": 1,
        }
    sizes = [int(m) for m in args.plan_page_sizes if 0 < int(m) <= capacity_room]
    if not sizes:
        return None
    body_limit = max(1, length - min(int(config.recent_window), max(1, length - 1)))
    rng = random.Random(int(seed) ^ 0x5A5A5A5A)
    pinned = set(int(p) for p in mandatory_pins)
    best = None
    for _attempt in range(64):
        size = sizes[rng.randrange(len(sizes))]
        max_start = max(0, body_limit - size)
        start = rng.randint(0, max_start) if max_start > 0 else 0
        positions = list(range(start, start + size))
        added = int(sum(1 for p in positions if p not in pinned))
        if added <= 0:
            continue
        candidate = {
            "source": "swap_only:random", "page_size": int(size),
            "span_start": int(start), "pages": [[int(start), int(size)]],
            "positions": positions, "added_count": added, "swap_count": 1,
            "attention_score": float("nan"), "pick": "random",
            "replay_selections": 0, "decodes": 1,
        }
        if best is None:
            best = candidate
        if added >= max(1, size // 2):
            return candidate
    return best


# --------------------------------------------------------------------------- #
# replay divergence
# --------------------------------------------------------------------------- #
def douts_for_extras(model, full_cache, transformed, tops, extras_list, length: int,
                     target: int, r: int, suffix_ids: torch.Tensor,
                     ref_tokens: torch.Tensor, ref_probs: torch.Tensor,
                     chunk: int, device, width_log: WidthLog):
    """Chunked fast-reselect -> batched cross-layer replay -> d_out/d_mean per plan."""
    n_layers = len(transformed)
    heads = int(transformed[0].shape[0])
    replay_ids = torch.cat([suffix_ids, ref_tokens], dim=1)      # [1, r+h]
    keep = torch.arange(r - 1, r - 1 + ref_tokens.shape[1], device=device)
    results: list[dict] = []
    total = len(extras_list)
    chunk = max(1, int(chunk))
    for start in range(0, total, chunk):
        sub = extras_list[start:start + chunk]
        sel_layers, wmin, wmax, checks, dropped = fast_reselect_batch(
            transformed, tops, target, length, _SELECTION_CONTEXT["anchors"],
            sub, device, forced=_SELECTION_CONTEXT["forced"])
        bad = [(start + i, count) for i, count in enumerate(dropped) if count]
        if bad:
            raise RuntimeError(
                f"page plan {bad[0][0]} overflows the pin budget: {bad[0][1]} page "
                f"position(s) cannot be pinned before target={target}; the caller must "
                f"filter such plans (a partially pinned page is not a page swap)")
        width_log.add(wmin, wmax, checks)
        histories = selections_to_histories(sel_layers, length, r, target)
        _HISTORY_AUDIT["width"] = int(target - r)
        _HISTORY_AUDIT["checked"] += int(checks)
        ids = replay_ids.expand(len(sub), -1)
        logits, _cache = replay_with_keep(model, full_cache, histories, ids,
                                          length - r, keep, length, device)
        d_out, d_mean = dists_from_logits(logits, ref_probs)
        for c in range(len(sub)):
            results.append({"d_out": float(d_out[c]), "d_mean": float(d_mean[c])})
        del _cache
        if device.type == "cuda":
            torch.cuda.empty_cache()
    del heads, n_layers
    return results


@torch.no_grad()
def decode_plans(model, full_cache, transformed, tops, extras_list, length: int,
                 target: int, r: int, suffix_ids: torch.Tensor, max_new: int,
                 eos_ids: set[int], forward_kwargs, device, width_log: WidthLog):
    """Decode ONE answer per plan: 768-slot candidate history + r-token suffix replay.

    The last ``r`` prompt positions are re-encoded through the candidate history
    (no Full-KV reference tokens: those are ranking-only), so the decode starts at
    absolute position ``length`` from a cache of exactly ``target`` slots.
    """
    sel_layers, wmin, wmax, checks, dropped = fast_reselect_batch(
        transformed, tops, target, length, _SELECTION_CONTEXT["anchors"],
        extras_list, device, forced=_SELECTION_CONTEXT["forced"])
    bad = [count for count in dropped if count]
    if bad:
        raise RuntimeError(f"decode plan overflows the pin budget ({bad[0]} dropped)")
    width_log.add(wmin, wmax, checks)
    histories = selections_to_histories(sel_layers, length, r, target)
    _HISTORY_AUDIT["width"] = int(target - r)
    _HISTORY_AUDIT["checked"] += int(checks)
    C = len(extras_list)
    ids = suffix_ids.expand(C, -1)
    keep = torch.tensor([r - 1], device=device)
    logits, cache = replay_with_keep(model, full_cache, histories, ids,
                                     length - r, keep, length, device)
    kept = int(cache.get_seq_length())
    tokens = batched_greedy(model, cache, logits[:, -1], length, max_new,
                            eos_ids, forward_kwargs)
    return tokens, sel_layers, kept


#: filled per row with the baseline anchor list so the replay helpers do not have
#: to thread it through every call (single-threaded row processing).
_SELECTION_CONTEXT: dict = {"anchors": [], "forced": []}

#: per-row assertion bookkeeping for candidate-history widths (target - r)
_HISTORY_AUDIT: dict = {"width": None, "checked": 0}


def baseline_replay_divergence(model, full_cache, base_selection, args, config,
                               length: int, ref_tokens, ref_probs, suffix_ids,
                               device, width_log: WidthLog):
    """d0: replay divergence of the static QCC state (online trigger)."""
    target = min(int(config.target_slots), length)
    r = int(args.replay_suffix)
    base_layers = [sel.unsqueeze(0) for sel in base_selection]
    histories = selections_to_histories(base_layers, length, r, target)
    _HISTORY_AUDIT["width"] = int(target - r)
    _HISTORY_AUDIT["checked"] += int(base_selection[0].numel()) * len(base_selection)
    replay_ids = torch.cat([suffix_ids, ref_tokens], dim=1)
    keep = torch.arange(r - 1, r - 1 + ref_tokens.shape[1], device=device)
    logits, _cache = replay_with_keep(model, full_cache, histories, replay_ids,
                                      length - r, keep, length, device)
    d_out, d_mean = dists_from_logits(logits, ref_probs)
    del _cache
    return {"d_out": float(d_out[0]), "d_mean": float(d_mean[0])}


# --------------------------------------------------------------------------- #
# baseline computation (shared by the main row and --validate)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def compute_baselines(model, tokenizer, ids: torch.Tensor, args, config,
                      device, eos_ids: set[int], forward_kwargs, max_new: int):
    """One shared prefill -> full decode -> QCC selection -> qcc decode."""
    length = int(ids.shape[1])
    timings: dict[str, float] = {}
    timer = Timer(device)
    mass = None
    if args.qcc_policy == "blend":
        from qcc_transformer.retention_blend import prefill_with_mass
        cache, last_logits, captured, mass = prefill_with_mass(model, ids, config)
    else:
        cache, last_logits, captured = prefill_capture(
            model, ids, int(config.observation_window), int(config.prefill_chunk))
    timings["prefill"] = timer.stop()

    scores = observation_scores(model, captured, cache, length, config)
    if mass is not None:
        concentration = attention_concentration(scores, config)
        if blend_from_concentration(concentration, config):
            from qcc_transformer.mass import blend_rank
            scores = [blend_rank(obs, m, float(config.blend_alpha))
                      for obs, m in zip(scores, mass)]
    prompt_text = tokenizer.decode(ids[0].tolist(), skip_special_tokens=False)
    anchors = lexical_anchors(tokenizer, prompt_text, config) if config.lex_cap > 0 else []

    timer = Timer(device)
    base_indices = select_indices(scores, cache, length, config, anchors)
    timings["selection"] = timer.stop()

    timer = Timer(device)
    full_tokens, full_logits = greedy_collect(
        model, cache, last_logits[0, -1], length, max_new, eos_ids,
        forward_kwargs, collect=int(args.replay_prefix))
    timings["full_decode"] = timer.stop()

    target = min(int(config.target_slots), length)
    timer = Timer(device)
    qcc_cache = gather_cache(cache, [sel.unsqueeze(0) for sel in base_indices],
                             length, device)
    kept = int(qcc_cache.get_seq_length())   # compiled width, before decode grows it
    qcc_tokens, _ = greedy_collect(model, qcc_cache, last_logits[0, -1], length,
                                  max_new, eos_ids, forward_kwargs, collect=0)
    del qcc_cache
    timings["qcc_decode"] = timer.stop()

    return {
        "cache": cache,
        "last_logits": last_logits,
        "scores": scores,
        "prompt_text": prompt_text,
        "anchors": anchors,
        "base_indices": base_indices,
        "target": target,
        "full_tokens": full_tokens,
        "full_logits": full_logits,
        "qcc_tokens": qcc_tokens,
        "qcc_kept": kept,
        "timings": timings,
    }


# --------------------------------------------------------------------------- #
# acceptance gate (label-free: d_out ratio and/or Full-KV reference prefix)
# --------------------------------------------------------------------------- #
def prefix_agreement(tokens, reference) -> tuple[int, int]:
    """Token-level prefix agreement of an answer against the Full-KV reference prefix.

    Returns ``(matches, ref_len)``.  Position ``i`` counts as a match when
    ``tokens[i] == reference[i]``; positions beyond the answer length (or beyond the
    reference) cannot match.  The normaliser is ``ref_len``, so candidate and baseline
    are always compared on the same scale.  This is the token-level counterpart of the
    offline word-level proxy: the reference is the first tokens the Full-KV arm itself
    generated, never the ground truth.
    """
    reference = [int(t) for t in reference]
    n = len(reference)
    matches = 0
    for index in range(min(len(tokens), n)):
        if int(tokens[index]) == reference[index]:
            matches += 1
    return matches, n


def decide_accept(mode: str, *, d_c1: float | None, d0: float | None, beta: float,
                  cand_matches: int, base_matches: int, ref_len: int):
    """Acceptance decision + auditable detail for one row.

    Modes (all label-free -- no ground truth is read):
      * ``none``          gate disabled; the arm returns the raw C1 candidate answer;
      * ``replay-ratio``  accept iff ``d_c1 <= beta * d0`` (both are replay divergences);
      * ``ref-prefix``    accept iff the candidate's token-level prefix agreement against
                          the Full-KV reference prefix is ``>=`` the baseline's;
      * ``combined``      accept iff both signals accept.
    Returns ``(accept, detail)``; ``accept is None`` means "no gate applied".
    """
    d_c1_f = None if d_c1 is None else float(d_c1)
    d0_f = None if d0 is None else float(d0)
    ratio = (d_c1_f / d0_f) if (d_c1_f is not None and d0_f is not None and d0_f > 0) else None
    ratio_ok = bool(d_c1_f is not None and d0_f is not None
                    and d_c1_f <= float(beta) * d0_f)
    ref_ok = (bool(cand_matches >= base_matches) if ref_len > 0 else None)
    cand_rate = (cand_matches / ref_len) if ref_len > 0 else None
    base_rate = (base_matches / ref_len) if ref_len > 0 else None
    detail = {
        "mode": str(mode),
        "d_c1": _f(d_c1_f),
        "d0": _f(d0_f),
        "beta": _f(beta),
        "replay_ratio": _f(ratio),
        "replay_ratio_ok": bool(ratio_ok),
        "ref_len": int(ref_len),
        "candidate_prefix_matches": int(cand_matches),
        "baseline_prefix_matches": int(base_matches),
        "candidate_prefix_agree": _f(cand_rate),
        "baseline_prefix_agree": _f(base_rate),
        "ref_prefix_ok": (None if ref_ok is None else bool(ref_ok)),
    }
    if mode == "none":
        return None, detail
    if mode == "replay-ratio":
        return ratio_ok, detail
    if mode == "ref-prefix":
        return (True if ref_ok is None else ref_ok), detail
    if mode == "combined":
        if ref_ok is None:
            return ratio_ok, detail
        return bool(ratio_ok and ref_ok), detail
    raise ValueError(f"unknown accept mode: {mode!r}")


def select_plan_deterministic(plans, epsilon: float = 0.0,
                              epsilon_mode: str = "abs"):
    """Deterministic argmin-``d_out`` plan selection with an epsilon tie window.

    Near-ties in ``d_out`` (bf16 replay reduction-order noise, ~1e-7) used to flip
    which plan got decoded between processes.  Plans whose ``d_out`` is within
    ``tolerance`` of the row minimum are treated as tied and the smallest ``plan_id``
    wins.  ``epsilon == 0`` is exactly the historical strict ``(d_out, plan_id)``
    argmin; ``epsilon_mode="rel"`` uses ``epsilon * max(1, |best|)``, ``"abs"`` uses
    ``epsilon`` directly.  Returns ``(plan, audit_info)``.
    """
    if not plans:
        return None, {"epsilon": float(epsilon), "epsilon_mode": str(epsilon_mode),
                      "rule": "no_plans"}
    best_d = min(float(p["d_out"]) for p in plans)
    eps = max(0.0, float(epsilon))
    if eps <= 0:
        tolerance = 0.0
    elif str(epsilon_mode) == "rel":
        tolerance = eps * max(1.0, abs(best_d))
    else:
        tolerance = eps
    near = [p for p in plans if float(p["d_out"]) - best_d <= tolerance]
    if eps <= 0:
        chosen = min(near, key=lambda p: (float(p["d_out"]), int(p["plan_id"])))
    else:
        chosen = min(near, key=lambda p: int(p["plan_id"]))
    others = [p for p in plans if int(p["plan_id"]) != int(chosen["plan_id"])]
    second_d = min((float(p["d_out"]) for p in others), default=None)
    info = {
        "epsilon": eps,
        "epsilon_mode": str(epsilon_mode),
        "tolerance": _f(tolerance),
        "best_d_out": _f(best_d),
        "chosen_plan_id": int(chosen["plan_id"]),
        "chosen_d_out": _f(float(chosen["d_out"])),
        "second_d_out": _f(second_d),
        "margin": _f(second_d - best_d) if second_d is not None else None,
        "n_plans": int(len(plans)),
        "n_near": int(len(near)),
        "near_plan_ids": sorted(int(p["plan_id"]) for p in near),
        "tie_break_applied": bool(len(near) > 1),
        "rule": ("strict_argmin_then_plan_id" if eps <= 0
                 else "min_d_out_within_tolerance_then_plan_id_asc"),
    }
    return chosen, info


# --------------------------------------------------------------------------- #
# main row
# --------------------------------------------------------------------------- #
@torch.no_grad()
def run_row(model, tokenizer, record, row_index, args, config, device, score_fn,
            templates, maxlens, use_chat_template, eos_ids, forward_kwargs,
            is_self_test: bool = False, force_oracle: bool = False,
            prompt_override: str | None = None, skip_sink: list | None = None):
    """Run the complete C1 pipeline for one independent request.  Returns row or None.

    ``None`` means the record was skipped *before* any model work (over the input-token
    limit under ``--truncation skip``, or a head_tail-truncated prompt that cannot be
    retokenised for lexical anchors -- an existing harness limitation on some
    narrativeqa rows); the reason is appended to ``skip_sink`` for the artifact's
    ``skipped_records`` audit trail.  Rows that fail for any other reason raise.
    """
    t_row = time.time()
    task = record["dataset"]

    def _skip(reason: str, detail: str = "") -> None:
        entry = {"row": int(row_index), "task": task, "id": record.get("_id"),
                 "reason": str(reason)}
        if detail:
            entry["detail"] = str(detail)
        if skip_sink is not None:
            skip_sink.append(entry)
        print(f"[skip] {task} id={record.get('_id')} reason={reason}"
              + (f" ({detail})" if detail else ""), flush=True)
        return None
    timings: dict[str, float] = {}
    r = int(args.replay_suffix)
    h = int(args.replay_prefix)

    # ------------- prompt: tokenize / truncate / chat template (harness code) ----
    if is_self_test:
        prompt_text = prompt_override or self_test_prompt()
        ids = torch.tensor([[ord(c) for c in prompt_text]], dtype=torch.long, device=device)
        before = int(ids.shape[1])
        truncated = False
        hashes = harness.prompt_hashes(prompt_text, ids.cpu())
    else:
        prompt_text, ids = harness.prompt_and_ids(
            tokenizer, lbd.build_prompt(record, templates), use_chat_template)
        before = int(ids.shape[1])
        truncated = False
        if args.max_input_tokens is not None and before > args.max_input_tokens:
            if args.truncation == "skip":
                return _skip("prompt_tokens_over_max_input_tokens",
                             f"prompt_tokens={before} "
                             f"max_input_tokens={args.max_input_tokens}")
            ids, _ = harness.truncate_ids(ids, args.max_input_tokens)
            if config.lex_cap > 0:
                try:
                    prompt_text = harness.truncated_anchor_prompt(tokenizer, ids)
                except ValueError as exc:
                    # Existing harness limitation: decode(head_tail truncation) does not
                    # always re-tokenise to the same ids, so lexical-anchor offsets are
                    # unavailable for this record.  Skip it instead of aborting the run.
                    return _skip("truncated_prompt_not_retokenizable",
                                 f"prompt_tokens_before={before} "
                                 f"prompt_tokens={int(ids.shape[1])} error={exc}")
            else:
                prompt_text = tokenizer.decode(ids[0].tolist(), skip_special_tokens=False)
            truncated = True
        hashes = harness.prompt_hashes(prompt_text, ids)
        ids = ids.to(device)
    length = int(ids.shape[1])
    max_new = (int(args.max_new) if args.max_new is not None
               else int(maxlens.get(task, 128)))

    row = {
        "row": int(row_index), "task": task, "id": record.get("_id"),
        "split": stable_split(task, record.get("_id")),
        "prompt_sha256": hashes["prompt_sha256"],
        "token_ids_sha256": hashes["token_ids_sha256"],
        "prompt_tokens": length, "prompt_tokens_before": before,
        "truncated": bool(truncated),
        "official_length": record.get("length"), "max_new": int(max_new),
        "full": {}, "qcc": {}, "d0": None, "plans": [], "arms": {},
        "width_assertion": {}, "decode_counts": {}, "timings_s": timings,
        "audit": {"selection_parity": None, "logits_keep": bool(_LOGITS_KEEP_OK),
                  "history_width": None, "history_checked": 0},
        "search_skipped": None,
        "plan_selection": None,
    }
    timings["replay_convert"] = 0.0
    width_log = WidthLog()
    _HISTORY_AUDIT["width"] = None
    _HISTORY_AUDIT["checked"] = 0
    decode_counts = {"attention": 0, "random": 0, "c1": 0, "replay_iter": 0, "oracle": 0}

    with fixed_rope_length(model, length):
        # ------------- 1) shared prefill + full/qcc baselines --------------------
        base = compute_baselines(model, tokenizer, ids, args, config, device,
                                 eos_ids, forward_kwargs, max_new)
        cache = base["cache"]
        timings.update(base["timings"])
        timings["prefill"] = base["timings"].get("prefill", 0.0)
        full_tokens, full_logits = base["full_tokens"], base["full_logits"]
        qcc_tokens = base["qcc_tokens"]
        target = int(base["target"])
        base_indices = base["base_indices"]
        scores = base["scores"]
        prompt_for_lex = base["prompt_text"]
        anchors = base["anchors"]
        forced_list = _forced_positions(length, config)
        _SELECTION_CONTEXT["anchors"] = list(anchors)
        _SELECTION_CONTEXT["forced"] = list(forced_list)
        mandatory_pins = pinned_context(anchors, forced_list, length, target)
        # room left for a page plan after the shared anchor list + forced positions
        capacity_room = max(0, target - len(mandatory_pins))
        row["audit"]["pinned_positions"] = len(mandatory_pins)
        row["audit"]["capacity_room"] = capacity_room

        full_text = _decode(tokenizer, full_tokens)
        qcc_text = _decode(tokenizer, qcc_tokens)
        row["full"] = {"score": None, "prediction": full_text,
                       "kept_slots": int(length), "generated": len(full_tokens)}
        row["qcc"] = {"score": None, "prediction": qcc_text,
                      "kept_slots": int(base["qcc_kept"]), "generated": len(qcc_tokens),
                      "policy": args.qcc_policy}

        # transformed scores + exact top-k tables (one pass, shared by every plan)
        timer = Timer(device)
        transformed = [_transform(layer_scores, length, config) for layer_scores in scores]
        target_eff = target
        tops = [torch.topk(tr, target_eff, dim=-1).indices for tr in transformed]
        timings["search"] = timer.stop()

        # selection parity: fast reselect (no page) vs the library rule
        fast_base, wmin, wmax, checks, dropped_base = fast_reselect_batch(
            transformed, tops, target_eff, length, anchors, [[]], device,
            forced=forced_list)
        if sum(dropped_base):
            raise RuntimeError(f"baseline reselect dropped {dropped_base} extras")
        width_log.add(wmin, wmax, checks)
        parity = all(bool(torch.equal(fast_base[layer][0], base_indices[layer]))
                     for layer in range(len(base_indices)))
        row["audit"]["selection_parity"] = bool(parity)

        # ------------- 2) search: plans + replay + arms --------------------------
        h_eff = min(h, len(full_tokens), int(max_new))
        page_sizes = [int(m) for m in args.plan_page_sizes
                      if 0 < int(m) <= capacity_room]
        # the recent window must be present and uniform for the suffix replay
        if h_eff < 1 or length <= int(config.recent_window) + r + 8:
            row["search_skipped"] = ("no_full_kv_reference_token" if h_eff < 1
                                     else "prompt_too_short_for_replay")
        elif not page_sizes:
            row["search_skipped"] = "no_page_swap_room"
        else:
            ref_tokens = torch.tensor(full_tokens[:h_eff], dtype=torch.long,
                                      device=device).view(1, -1)
            ref_probs = torch.softmax(torch.stack(full_logits[:h_eff]).float(), dim=-1)
            anchor_set = set(int(a) for a in anchors)
            forced_set = set(forced_list)
            base_union = torch.zeros(length, dtype=torch.bool, device=device)
            for sel in base_indices:
                base_union[sel.reshape(-1)] = True
            suffix_ids = ids[:, length - r:]
            # Stable per-row seed derived from (seed, task, id): independent of record
            # order / sharding and identical across processes.
            plan_seed = int.from_bytes(hashlib.sha256(
                f"{int(args.seed)}|{task}|{record.get('_id')}".encode("utf-8")
            ).digest()[:8], "big")
            rng = random.Random(plan_seed)
            row["audit"]["plan_generation"] = {
                "seed": int(plan_seed),
                "seed_rule": "sha256(seed|task|id)",
                "page_score_quantum": float(args.page_score_quantum),
                "score_dtype": str(args.score_dtype),
                "aggregate_device": "cpu",
                "aggregate_dtype": ("float32" if str(args.score_dtype) == "float32"
                                    else "float64"),
                "rank_rule": "quantised_desc_start_asc_stable",
            }
            timer = Timer(device)
            plan_pages = build_plan_pages(prompt_for_lex, ids, scores, tokenizer,
                                          config, args, rng, anchors, forced_list,
                                          base_union, page_sizes=page_sizes)
            for plan_id, page in enumerate(plan_pages):
                page["plan_id"] = plan_id
                page["round"] = 1
            row["plan_pool_sha256"] = {
                "round1": plan_pool_signature(plan_pages),
                "round2": None,
                "combined": plan_pool_signature(plan_pages),
            }
            timings["search"] = round(timings["search"] + timer.stop(), 4)

            round1 = plan_pages
            # d0 (baseline replay divergence) + round-1 candidate divergences.
            # --replay-dtype float32 enters here and exits after the round-2 replay:
            # only d_out computation is upgraded; the decode path stays cache-dtype.
            _replay_ctx = _replay_dtype_context(model, args, device)
            replay_info = _replay_ctx.__enter__()
            timer = Timer(device)
            d0 = baseline_replay_divergence(
                model, cache, base_indices, args, config, length,
                ref_tokens, ref_probs, suffix_ids, device, width_log)
            row["d0"] = _f(d0["d_out"])
            extras1 = [plan["positions"] for plan in round1]
            d1 = douts_for_extras(model, cache, transformed, tops, extras1,
                                  length, target_eff, r, suffix_ids, ref_tokens,
                                  ref_probs, args.replay_chunk, device, width_log)
            timings["replay"] = round(timer.stop(), 4)
            for plan, diverg in zip(round1, d1):
                # Store the rounded values FIRST: every subsequent selection (round-1
                # winner, round-2 base, final c1 plan, gate d_c1) must use exactly the
                # numbers the artifact records, otherwise a plan whose raw d_out
                # differs but rounds equal would look mis-selected to an auditor.
                plan["d_out"] = _f(diverg["d_out"])
                plan["d_mean"] = _f(diverg["d_mean"])
                plan["random_rank"] = -1
            order = list(range(len(round1)))
            rng.shuffle(order)
            for rank, index in enumerate(order):
                round1[index]["random_rank"] = int(rank)

            # ---- arm picks: label-free signals only (no score/label read here) --
            attention_plan = max(round1, key=lambda p: (p["attention_score"], -p["plan_id"]))
            random_plan = min(round1, key=lambda p: (p["random_rank"], p["plan_id"]))

            # ---- candidate-mode multi: deterministic two-page combo candidates ---
            combos: list[dict] = []
            combo_overflow_skipped = 0
            if str(args.candidate_mode) == "multi":
                timer = Timer(device)
                combos, combo_overflow_skipped = build_combo_plans(
                    round1, target_eff, mandatory_pins, length, int(args.plans),
                    anchor_set, forced_set)
                if combos:
                    extras_combo = [plan["positions"] for plan in combos]
                    d_combo = douts_for_extras(
                        model, cache, transformed, tops, extras_combo, length,
                        target_eff, r, suffix_ids, ref_tokens, ref_probs,
                        args.replay_chunk, device, width_log)
                    for offset, (plan, diverg) in enumerate(zip(combos, d_combo)):
                        plan["plan_id"] = len(round1) + offset
                        plan["round"] = 1
                        plan["d_out"] = _f(diverg["d_out"])
                        plan["d_mean"] = _f(diverg["d_mean"])
                        plan["random_rank"] = -1
                        plan["kept_width"] = int(target_eff)
                timings["replay"] = round(timings["replay"] + timer.stop(), 4)
                row["plan_pool_sha256"]["combo"] = (
                    plan_pool_signature(combos) if combos else None)
                row["plan_pool_sha256"]["combined"] = plan_pool_signature(
                    round1 + combos)
            if str(args.candidate_mode) == "multi":
                # candidate accounting exists only for the multi pool: the default
                # single-candidate row keeps exactly the previous artifact shape.
                row["candidate_pool"] = {
                    "mode": "multi",
                    "n_single": len(round1),
                    "n_combo": len(combos),
                    "n_round2": 0,
                    "combo_overflow_skipped": int(combo_overflow_skipped),
                    "planned_total": len(round1) + len(combos),
                    "cost": {"replay_candidates": len(round1) + len(combos),
                             "answer_decodes": 3,
                             "max_swap_count": 2 if combos else 1},
                }
            first_pool = round1 + combos
            c1_best, plan_sel_round1 = select_plan_deterministic(
                first_pool, float(args.plan_tie_epsilon),
                str(args.plan_tie_epsilon_mode))

            # ---- round 2: further pages on top of the current C1 winner ----------
            timer = Timer(device)
            base_pages = plan_pages_summary(c1_best)
            base_positions = [int(p) for p in
                              (c1_best.get("positions_all") or c1_best["positions"])]
            pool = [p for p in round1 if p["plan_id"] != c1_best["plan_id"]]
            rng.shuffle(pool)
            # A round-2 plan pins the round-1 winning page AND a new page.  Skip any
            # proposal whose two pages do not both fit before target: pinning it
            # partially would push the forced recent window out of the retained set
            # (the real-model crash this filter fixes), and would stop being a
            # fully-pinned same-budget page swap.
            r2_selected, extras2 = [], []
            overflow_skipped = 0
            round2_requested = int(args.replay_round2_plans)
            for candidate in (pool if round2_requested > 0 else []):
                ordered = ordered_union(base_positions, candidate["positions"])
                _accepted, dropped = split_extras_by_capacity(
                    ordered, target_eff, mandatory_pins, length)
                if dropped:
                    overflow_skipped += 1
                    continue
                r2_selected.append(candidate)
                extras2.append(ordered)
                if len(r2_selected) >= round2_requested:
                    break
            round2 = []
            if extras2:
                d2 = douts_for_extras(model, cache, transformed, tops, extras2,
                                      length, target_eff, r, suffix_ids, ref_tokens,
                                      ref_probs, args.replay_chunk, device, width_log)
                for offset, (candidate, diverg) in enumerate(zip(r2_selected, d2)):
                    pages = base_pages + plan_pages_summary(candidate)
                    added = sorted(extras2[offset])
                    round2.append({
                        "plan_id": len(first_pool) + offset, "round": 2,
                        "source": "round2:" + str(candidate["source"]),
                        "page_size": int(candidate["page_size"]),
                        "span_start": int(candidate["span_start"]),
                        "pages": pages, "positions_all": added,
                        "added_count": int(sum(
                            1 for p in added
                            if p not in anchor_set and p not in forced_set)),
                        "d_out": _f(diverg["d_out"]),
                        "d_mean": _f(diverg["d_mean"]),
                        "random_rank": -1,
                        "attention_score": float(
                            candidate["attention_score"]),
                        "base_plan_id": int(c1_best["plan_id"]),
                        "kept_width": int(target_eff),
                    })
            timings["replay"] = round(timings["replay"] + timer.stop(), 4)
            row["plan_pool_sha256"]["round2"] = (
                plan_pool_signature(round2) if round2 else None)
            row["plan_pool_sha256"]["combined"] = plan_pool_signature(
                round1 + combos + round2)
            if "candidate_pool" in row:
                row["candidate_pool"]["n_round2"] = len(round2)
                row["candidate_pool"]["planned_total"] = (
                    len(round1) + len(combos) + len(round2))
                row["candidate_pool"]["cost"]["replay_candidates"] += len(round2)

            _replay_ctx.__exit__(None, None, None)
            timings["replay_convert"] = round(
                float(replay_info.get("convert_s", 0.0))
                + float(replay_info.get("restore_s", 0.0)), 4)
            row["audit"]["replay_dtype"] = {
                "mode": str(args.replay_dtype),
                "model_dtype_original": replay_info.get("model_dtype_original"),
                "model_dtype_replay": replay_info.get("model_dtype_replay"),
                "converted": bool(replay_info.get("converted", False)),
                "convert_s": timings["replay_convert"],
            }

            all_plans = round1 + combos + round2
            c1_plan, plan_sel_final = select_plan_deterministic(
                all_plans, float(args.plan_tie_epsilon),
                str(args.plan_tie_epsilon_mode))
            row["plan_selection"] = {
                "epsilon": float(args.plan_tie_epsilon),
                "epsilon_mode": str(args.plan_tie_epsilon_mode),
                "replay_dtype": str(args.replay_dtype),
                "round1": plan_sel_round1,
                "final": plan_sel_final,
            }

            # ---- answer decodes: exactly 1 per arm, batched into one call --------
            timer = Timer(device)
            selected = [attention_plan, random_plan, c1_plan]
            extras_selected = [plan.get("positions_all") or plan.get("positions")
                               for plan in selected]
            swap_plan = None
            if args.swap_only_arm:
                swap_plan = build_swap_only_plan(
                    round1, attention_plan, ids, args, config, anchors, forced_list,
                    mandatory_pins, target_eff, length, capacity_room,
                    plan_seed ^ 0x9E3779B97F4A7C15)
            decode_extras = list(extras_selected) + (
                [swap_plan["positions"]] if swap_plan is not None else [])
            arm_tokens, sel_layers, decoded_width = decode_plans(
                model, cache, transformed, tops, decode_extras, length,
                target_eff, r, suffix_ids, max_new, eos_ids, forward_kwargs,
                device, width_log)
            timings["decode_arms"] = timer.stop()
            if decoded_width != target_eff:
                raise RuntimeError(f"decode cache width {decoded_width} != {target_eff}")
            retained = page_positions_retained(sel_layers, decode_extras)
            if swap_plan is not None and "candidate_pool" in row:
                # answer_decodes: attention+random+c1+swap_only
                row["candidate_pool"]["cost"]["answer_decodes"] = 4
            for plan in all_plans:
                if int(plan["plan_id"]) in {int(attention_plan["plan_id"]),
                                            int(random_plan["plan_id"]),
                                            int(c1_plan["plan_id"])}:
                    plan["_retained"] = bool(retained)
            for arm_name, index in (("attention", 0), ("random", 1)):
                plan = selected[index]
                row["arms"][arm_name] = {
                    "plan_id": int(plan["plan_id"]),
                    "score": None,
                    "prediction": _decode(tokenizer, arm_tokens[index]),
                    "generated": len(arm_tokens[index]),
                }
                decode_counts[arm_name] = 1

            # ---- acceptance gate (label-free): only the C1 arm is gated ----------
            # The reference prefix is what the Full-KV arm itself generated (the
            # CompileQCC reference-trajectory design); no ground truth is read.
            timer = Timer(device)
            cand_tokens = arm_tokens[2]
            h_ref = min(int(args.ref_tokens), len(full_tokens))
            ref_prefix = [int(t) for t in full_tokens[:h_ref]]
            cand_matches, ref_len = prefix_agreement(cand_tokens, ref_prefix)
            base_matches, _ = prefix_agreement(qcc_tokens, ref_prefix)
            # Decide on exactly the rounded values the artifact records, so the
            # decision can be recomputed from the artifact bit-for-bit.
            d_c1_recorded = _f(float(c1_plan["d_out"]))
            d0_recorded = row.get("d0")
            beta_recorded = _f(float(args.replay_ratio_beta))
            accept, gate_detail = decide_accept(
                str(args.accept_mode),
                d_c1=d_c1_recorded,
                d0=d0_recorded,
                beta=beta_recorded,
                cand_matches=cand_matches,
                base_matches=base_matches,
                ref_len=ref_len,
            )
            gate_detail.update({
                "applied": accept is not None,
                "accept": None if accept is None else bool(accept),
                "source": ("baseline" if accept is False else "candidate"),
                "ref_tokens": int(h_ref),                    # actual reference length used
                "ref_tokens_requested": int(args.ref_tokens),
                "ref_len": int(ref_len),
                "ref_available": bool(ref_len > 0),
                "full_generated": int(len(full_tokens)),
                "ref_prefix_token_ids": ref_prefix,
                "ref_prefix_text": _decode(tokenizer, ref_prefix),
                "candidate_prefix_token_ids": [int(t) for t in cand_tokens[:h_ref]],
                "baseline_prefix_token_ids": [int(t) for t in qcc_tokens[:h_ref]],
                "decision_inputs": {
                    "d_c1": d_c1_recorded,
                    "d0": d0_recorded,
                    "beta": beta_recorded,
                    "threshold": (beta_recorded * d0_recorded
                                  if (beta_recorded is not None and d0_recorded is not None)
                                  else None),
                },
                "candidate_plan_id": int(c1_plan["plan_id"]),
                "candidate_round": int(c1_plan["round"]),
                "candidate_plan_tie_break": bool(plan_sel_final["tie_break_applied"]),
                "candidate_plan_tie_margin": plan_sel_final["margin"],
            })
            raw_candidate = {
                "plan_id": int(c1_plan["plan_id"]),
                "prediction": _decode(tokenizer, cand_tokens),
                "generated": len(cand_tokens),
                "d_out": _f(float(c1_plan["d_out"])),
                "prefix_agree": _f(cand_matches / ref_len) if ref_len else None,
                "score": None,
            }
            baseline_ref = {
                "prediction": qcc_text,
                "generated": len(qcc_tokens),
                "prefix_agree": _f(base_matches / ref_len) if ref_len else None,
                "score": None,
            }
            if accept is False:
                source, out_prediction, out_generated = "baseline", qcc_text, len(qcc_tokens)
            else:
                source = "candidate"
                out_prediction = raw_candidate["prediction"]
                out_generated = raw_candidate["generated"]
            row["arms"]["c1"] = {
                "plan_id": int(c1_plan["plan_id"]),
                "score": None,
                "prediction": out_prediction,
                "generated": out_generated,
                "source": source,
                "accept": None if accept is None else bool(accept),
                "plan_tie_break": bool(plan_sel_final["tie_break_applied"]),
                "plan_tie_margin": plan_sel_final["margin"],
            }
            row["arms"]["c1_gate"] = gate_detail
            row["arms"]["c1_candidate"] = raw_candidate
            row["arms"]["c1_baseline_ref"] = baseline_ref
            row["acceptance"] = {
                "mode": str(args.accept_mode),
                "applied": accept is not None,
                "accept": None if accept is None else bool(accept),
                "source": source,
                "ref_tokens": int(h_ref),
                "ref_tokens_requested": int(args.ref_tokens),
                "beta": beta_recorded,
                "decision_inputs": gate_detail["decision_inputs"],
                "candidate_prefix_agree": gate_detail["candidate_prefix_agree"],
                "baseline_prefix_agree": gate_detail["baseline_prefix_agree"],
                "candidate_d_out": gate_detail["d_c1"],
                "d0": gate_detail["d0"],
                "replay_ratio": gate_detail["replay_ratio"],
                "replay_ratio_ok": gate_detail["replay_ratio_ok"],
                "ref_prefix_ok": gate_detail["ref_prefix_ok"],
                "candidate_score": None,
                "baseline_score": None,
                "accepted_score": None,
            }
            decode_counts["c1"] = 1

            # ---- swap-only control arm: same page-swap family, NO replay selection --
            # It is decoded once (batched with the other arms) and passed through the
            # ref-prefix part of the acceptance gate; the replay-ratio gate is not
            # defined for an arm that performs no replay, which is recorded explicitly.
            if swap_plan is not None and len(arm_tokens) > 3:
                sw_tokens = arm_tokens[3]
                sw_matches, sw_ref_len = prefix_agreement(sw_tokens, ref_prefix)
                sw_pick = str(args.swap_only_pick)
                if str(args.accept_mode) in ("ref-prefix", "combined") and sw_ref_len > 0:
                    sw_accept, sw_detail = decide_accept(
                        "ref-prefix", d_c1=None, d0=None, beta=beta_recorded,
                        cand_matches=sw_matches, base_matches=base_matches,
                        ref_len=sw_ref_len)
                    sw_gate_used = "ref-prefix"
                else:
                    sw_accept = None
                    sw_gate_used = "none"
                    sw_detail = {
                        "mode": str(args.accept_mode), "applied": False,
                        "reason": ("swap_only_has_no_replay_signal"
                                   if str(args.accept_mode) in ("replay-ratio", "none")
                                   else "no_reference_prefix"),
                        "ref_len": int(sw_ref_len),
                        "candidate_prefix_matches": int(sw_matches),
                        "baseline_prefix_matches": int(base_matches),
                        "candidate_prefix_agree": (_f(sw_matches / sw_ref_len)
                                                   if sw_ref_len else None),
                        "baseline_prefix_agree": (_f(base_matches / sw_ref_len)
                                                  if sw_ref_len else None),
                    }
                sw_source = "baseline" if sw_accept is False else "candidate"
                sw_prediction = (qcc_text if sw_source == "baseline"
                                 else _decode(tokenizer, sw_tokens))
                # record the full gate contract on the swap-only arm as well
                sw_detail.update({
                    "mode": sw_gate_used,
                    "applied": sw_accept is not None,
                    "accept": None if sw_accept is None else bool(sw_accept),
                    "source": sw_source,
                    "ref_tokens": int(len(ref_prefix)),
                    "ref_tokens_requested": int(args.ref_tokens),
                    "ref_len": int(sw_ref_len),
                    "ref_available": bool(sw_ref_len > 0),
                    "candidate_prefix_token_ids": [int(t) for t in sw_tokens[:sw_ref_len]],
                    "baseline_prefix_token_ids": [int(t) for t in qcc_tokens[:sw_ref_len]],
                    "ref_prefix_token_ids": ref_prefix,
                    "note": "swap-only arm: replay-ratio gate not applicable (no replay)",
                })
                row["arms"]["swap_only"] = {
                    "enabled": True,
                    "pick": sw_pick,
                    "plan": {
                        "source": str(swap_plan.get("source")),
                        "page_size": int(swap_plan["page_size"]),
                        "span_start": int(swap_plan["span_start"]),
                        "pages": plan_pages_summary(swap_plan),
                        "positions": [int(p) for p in swap_plan["positions"]],
                        "added_count": int(swap_plan["added_count"]),
                        "swap_count": int(swap_plan.get("swap_count", 1)),
                        "attention_score": _f(swap_plan.get("attention_score")),
                    },
                    "candidate": {
                        "prediction": _decode(tokenizer, sw_tokens),
                        "generated": int(len(sw_tokens)),
                        "prefix_matches": int(sw_matches),
                        "prefix_agree": (_f(sw_matches / sw_ref_len)
                                         if sw_ref_len else None),
                        "score": None,
                    },
                    "baseline": {
                        "prediction": qcc_text,
                        "generated": int(len(qcc_tokens)),
                        "prefix_matches": int(base_matches),
                        "prefix_agree": (_f(base_matches / sw_ref_len)
                                         if sw_ref_len else None),
                        "score": None,
                    },
                    "gate_used": sw_gate_used,
                    "accept": (None if sw_accept is None else bool(sw_accept)),
                    "source": sw_source,
                    "prediction": sw_prediction,
                    "generated": int(len(sw_tokens) if sw_source == "candidate"
                                     else len(qcc_tokens)),
                    "score": None,
                    "acceptance": sw_detail,
                    "cost": {
                        "replay_candidate_evaluations": 0,
                        "replay_forwards": 0,
                        "answer_decodes": 1,
                        "pinned_positions": int(len(swap_plan["positions"])),
                        "swap_count": int(swap_plan.get("swap_count", 1)),
                    },
                }
                decode_counts["swap_only"] = 1
            timings["accept_gate"] = timer.stop()

            # ---- assemble plan records -----------------------------------------
            chosen_ids = {int(attention_plan["plan_id"]), int(random_plan["plan_id"]),
                          int(c1_plan["plan_id"]), int(c1_best["plan_id"])}
            retained_ids = {int(attention_plan["plan_id"]), int(random_plan["plan_id"]),
                            int(c1_plan["plan_id"])}
            row["plans"] = [_plan_record(p, chosen_ids, retained_ids) for p in all_plans]

            row["arms"]["replay_iter"] = {
                "round": 2,
                "base_plan_id": int(c1_best["plan_id"]),
                "n_plans": len(round2),
                "requested_plans": int(args.replay_round2_plans),
                "capacity_room": int(capacity_room),
                "overflow_plans_skipped": int(overflow_skipped),
                "best_plan_id": (int(min(round2, key=lambda p: (p["d_out"], p["plan_id"]))["plan_id"])
                                 if round2 else None),
                "d_out": (float(min(round2, key=lambda p: (p["d_out"], p["plan_id"]))["d_out"])
                          if round2 else None),
                "extra_replay_s": timings.get("replay", 0.0),
                "adds_decode": False,
                "chosen_for_c1": bool(int(c1_plan["plan_id"]) >= len(first_pool)),
            }
            decode_counts["replay_iter"] = 0
            row["arms"]["c1"]["round"] = int(c1_plan["round"])
            row["arms"]["attention"]["round"] = 1
            row["arms"]["random"]["round"] = 1
            row["width_assertion"] = width_log.as_dict(target_eff, retained)

        # ------------- 3) scores (recording only; arms are already fixed) --------
        timer = Timer(device)
        full_score = float(score_fn(task, full_text, record))
        qcc_score = float(score_fn(task, qcc_text, record))
        row["full"]["score"] = _f(full_score)
        row["qcc"]["score"] = _f(qcc_score)
        for arm_name in ("attention", "random", "c1"):
            if row["arms"].get(arm_name):
                text = row["arms"][arm_name]["prediction"]
                row["arms"][arm_name]["score"] = _f(float(score_fn(task, text, record)))
        swap_arm = row.get("arms", {}).get("swap_only")
        if swap_arm:
            swap_arm["score"] = _f(float(score_fn(task, swap_arm["prediction"], record)))
            cand = swap_arm["candidate"]
            cand["score"] = _f(float(score_fn(task, cand["prediction"], record)))
            swap_arm["baseline"]["score"] = row["qcc"]["score"]
        if row.get("arms", {}).get("c1_candidate"):
            # audit-only scores for the two pre-gate texts (no additional decodes)
            cand = row["arms"]["c1_candidate"]
            cand["score"] = _f(float(score_fn(task, cand["prediction"], record)))
            row["arms"]["c1_baseline_ref"]["score"] = row["qcc"]["score"]
            if row.get("acceptance"):
                row["acceptance"]["candidate_score"] = cand["score"]
                row["acceptance"]["baseline_score"] = row["qcc"]["score"]
                row["acceptance"]["accepted_score"] = row["arms"]["c1"]["score"]
        timings["score"] = timer.stop()
        p1 = bool(full_score >= 0.5 and qcc_score < 0.5)
        p2 = bool((full_score - qcc_score) >= 0.2)
        row["pool"] = {"P1": p1, "P2": p2}

        # ------------- 4) optional diagnostic oracle (reads scores AFTER arms) ---
        if (args.oracle or force_oracle) and (force_oracle or p1):
            timer = Timer(device)
            oracle_rng = random.Random(int(args.seed) * 7919 + row_index * 104_729 + 5)
            candidates = [p for p in round1 if p["plan_id"] not in
                          {int(attention_plan["plan_id"]), int(random_plan["plan_id"])}]
            n_oracle = min(int(args.oracle_decodes), len(candidates))
            picks = oracle_rng.sample(candidates, n_oracle) if n_oracle > 0 else []
            oracle_entries = []
            if picks:
                extras_o = [p["positions"] for p in picks]
                tokens_o, _sel_o, _ = decode_plans(
                    model, cache, transformed, tops, extras_o, length, target_eff,
                    r, suffix_ids, max_new, eos_ids, forward_kwargs, device,
                    width_log)
                for plan, tokens in zip(picks, tokens_o):
                    text = _decode(tokenizer, tokens)
                    oracle_entries.append({
                        "plan_id": int(plan["plan_id"]),
                        "d_out": float(plan["d_out"]),
                        "score": _f(float(score_fn(task, text, record))),
                        "prediction": text,
                        "generated": len(tokens),
                    })
            decode_counts["oracle"] = len(oracle_entries)
            scores_o = [e["score"] for e in oracle_entries]
            row["arms"]["oracle"] = {
                "decodes": len(oracle_entries),
                "best_score": (max(scores_o) if scores_o else None),
                "rescued": bool(any((s or 0.0) >= 0.5 for s in scores_o)),
                "plans": oracle_entries,
            }
            timings["oracle"] = timer.stop()
        elif args.oracle:
            row["arms"]["oracle"] = None  # enabled but row is not in P1

        if length <= int(config.recent_window) + r + 8 or row.get("search_skipped"):
            row["arms"].setdefault("attention", None)
            row["arms"].setdefault("random", None)
            row["arms"].setdefault("c1", None)
            row["arms"].setdefault("c1_gate", None)
            row["arms"].setdefault("c1_candidate", None)
            row["arms"].setdefault("c1_baseline_ref", None)
            row["arms"]["replay_iter"] = None
            row["arms"]["oracle"] = None
            row["acceptance"] = {
                "mode": str(args.accept_mode), "applied": False, "accept": None,
                "source": None, "reason": row.get("search_skipped") or "search_skipped",
            }
            row["plan_selection"] = None
            row["audit"]["replay_dtype"] = {
                "mode": str(args.replay_dtype), "converted": False,
                "model_dtype_replay": None, "convert_s": 0.0,
            }
            timings.setdefault("accept_gate", 0.0)
            decode_counts = {"attention": 0, "random": 0, "c1": 0,
                             "replay_iter": 0, "oracle": 0}
            row["width_assertion"] = {
                "all_768": False, "checked": int(width_log.checked),
                "min": width_log.min, "max": width_log.max,
                "page_positions_retained": False}

    row["arms"].setdefault("oracle", None)
    row["audit"]["history_width"] = _HISTORY_AUDIT["width"]
    row["audit"]["history_checked"] = _HISTORY_AUDIT["checked"]
    row["decode_counts"] = decode_counts
    timings["total"] = round(time.time() - t_row, 4)
    return row


def _plan_record(plan: dict, chosen_ids: set[int], retained_ids: set[int]) -> dict:
    record = {
        "plan_id": int(plan["plan_id"]),
        "source": str(plan["source"]),
        "round": int(plan.get("round", 1)),
        "page_size": int(plan["page_size"]),
        "span_start": int(plan["span_start"]),
        "pages": plan_pages_summary(plan),
        "added_count": int(plan.get("added_count", 0)),
        "swap_count": int(plan.get("swap_count", len(plan_pages_summary(plan)))),
        "combo": bool(plan.get("combo", False)),
        "n_pages": int(len(plan_pages_summary(plan))),
        "d_out": _f(plan.get("d_out")),
        "d_mean": _f(plan.get("d_mean")),
        "attention_score": _f(plan.get("attention_score")),
        "random_rank": (int(plan["random_rank"])
                        if plan.get("random_rank") is not None else -1),
        "kept_width": int(plan.get("kept_width", 768)),
        "page_positions_retained": None,
    }
    positions = plan.get("positions_all") or plan.get("positions")
    if int(plan["plan_id"]) in chosen_ids and positions:
        record["positions"] = [int(p) for p in positions]
    if int(plan["plan_id"]) in retained_ids:
        record["page_positions_retained"] = bool(plan.get("_retained", True))
    if "base_plan_id" in plan:
        record["base_plan_id"] = int(plan["base_plan_id"])
    return record


# --------------------------------------------------------------------------- #
# artifact / provenance / suite
# --------------------------------------------------------------------------- #
def collect_provenance(model, device: torch.device, args) -> dict:
    import transformers

    def module_hash(path: Path) -> str | None:
        try:
            return sha256_file(path)
        except Exception:
            return None

    provenance = {
        "code_sha256": module_hash(SCRIPT_PATH),
        "source_sha256": {
            "experiments/c1_swap_replay.py": module_hash(SCRIPT_PATH),
            "qcc_transformer/retention.py": module_hash(REPO_ROOT / "qcc_transformer/retention.py"),
            "qcc_transformer/retention_blend.py":
                module_hash(REPO_ROOT / "qcc_transformer/retention_blend.py"),
            "qcc_transformer/mass.py": module_hash(REPO_ROOT / "qcc_transformer/mass.py"),
            "benchmarks/benchmark_retention_longbench.py":
                module_hash(REPO_ROOT / "benchmarks/benchmark_retention_longbench.py"),
        },
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "python_version": sys.version.split()[0],
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "hostname": socket.gethostname(),
        "device": str(device),
        "device_type": str(device.type),
        "dtype": str(getattr(args, "dtype", None)),
        "accept_mode": str(getattr(args, "accept_mode", "none")),
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_initialized": bool(torch.cuda.is_initialized()),
        "gpu_name": (torch.cuda.get_device_name(device)
                     if device.type == "cuda" and torch.cuda.is_available() else None),
        "argv": list(sys.argv),
        "cwd": os.getcwd(),
        "protocol_version": PROTOCOL_VERSION,
        "logits_to_keep_supported": bool(_LOGITS_KEEP_OK),
    }
    return provenance


def config_block(args, config, tasks) -> dict:
    block = {
        "protocol_version": PROTOCOL_VERSION,
        "budget": int(args.budget),
        "attn_budget": int(args.attn_budget),
        "lex_cap": int(config.effective_lex_cap),
        "lex_cap_auto": False,
        "target_slots": int(config.target_slots),
        "observation_window": int(config.observation_window),
        "attention_sinks": int(config.attention_sinks),
        "recent_fraction": float(config.recent_fraction),
        "recent_window": int(config.recent_window),
        "dilate": int(config.dilate),
        "pool": int(config.pool),
        "scoring": str(config.scoring),
        "chain_hops": int(config.chain_hops),
        "chain_trigger": str(config.chain_trigger),
        "chain_budget_share": float(config.chain_budget_share),
        "prefill_chunk": int(config.prefill_chunk),
        "key_chunk": int(config.key_chunk),
        "max_input_tokens": (int(args.max_input_tokens)
                             if args.max_input_tokens is not None else None),
        "truncation": str(args.truncation),
        "chat_template": str(args.chat_template),
        "replay_suffix": int(args.replay_suffix),
        "replay_prefix": int(args.replay_prefix),
        "replay_chunk": int(args.replay_chunk),
        "replay_round2_plans": int(args.replay_round2_plans),
        "plans": int(args.plans),
        "plan_page_sizes": [int(m) for m in args.plan_page_sizes],
        "tasks": ([str(t) for t in tasks] if tasks is not None else None),
        "limit": (int(args.limit) if args.limit is not None else None),
        "max_new": (int(args.max_new) if args.max_new is not None else None),
        "seed": int(args.seed),
        "qcc_policy": str(args.qcc_policy),
        "accept_mode": str(args.accept_mode),
        "replay_ratio_beta": float(args.replay_ratio_beta),
        "ref_tokens": int(args.ref_tokens),
        "plan_tie_epsilon": float(args.plan_tie_epsilon),
        "plan_tie_epsilon_mode": str(args.plan_tie_epsilon_mode),
        "replay_dtype": str(args.replay_dtype),
        "page_score_quantum": float(args.page_score_quantum),
        "score_dtype": str(args.score_dtype),
        "plan_seed_rule": "sha256(seed|task|id)",
        "candidate_mode": str(args.candidate_mode),
        "swap_only_arm": bool(args.swap_only_arm),
        "swap_only_pick": str(args.swap_only_pick),
        "dtype": str(args.dtype),
        "device": str(args.device),
        "attn_impl": str(args.attn_impl),
        "oracle": bool(args.oracle),
        "oracle_decodes": int(args.oracle_decodes),
        "split": {"rule": SPLIT_RULE},
    }
    return block


ARM_SETS = {
    "attention": {"plan_set": "round1", "signal": "attention_score_max"},
    "random": {"plan_set": "round1", "signal": "random_rank_min"},
    "swap_only": {"plan_set": "swap_only_fixed_page",
                  "signal": "none_no_replay_selection",
                  "note": "cheapest dynamic-swap control: one page picked without "
                          "replay, decoded once, passed through the same acceptance gate"},
    "c1": {"plan_set": "all_rounds",
           "signal": "d_out_min_with_epsilon_tie_window",
           "tie_break": "min_plan_id_within_epsilon_of_row_min",
           "epsilon_parameter": "--plan-tie-epsilon (absolute by default)",
           "epsilon_zero_reproduces": "strict (d_out, plan_id) argmin"},
}


def online_contract(args) -> dict:
    accept_mode = str(getattr(args, "accept_mode", "none"))
    gate_signals = []
    if accept_mode in ("replay-ratio", "combined"):
        gate_signals.append("replay_ratio")
    if accept_mode in ("ref-prefix", "combined"):
        gate_signals.append("prefix_agreement")
    return {
        "label_reads": False,
        "ranking_signals": ["d_out", "attention_score", "random_rank"],
        "gate_signals": gate_signals,
        "gate_label_free": True,
        "gate_uses_scores": False,
        "gate_reference": ("full_kv_generated_prefix" if gate_signals else None),
        "accept_mode": accept_mode,
        "replay_ratio_beta": float(getattr(args, "replay_ratio_beta", 0.6)),
        "ref_tokens": int(getattr(args, "ref_tokens", 4)),
        "arm_selection_reads_scores": False,
        "scores_computed_after_arm_records_fixed": True,
        "scores_do_not_participate_in_accept": True,
        "deterministic_plan_selection": {
            "rule": "epsilon_tie_window_then_plan_id_asc",
            "epsilon": float(getattr(args, "plan_tie_epsilon", 0.0)),
            "epsilon_mode": str(getattr(args, "plan_tie_epsilon_mode", "abs")),
            "replay_dtype": str(getattr(args, "replay_dtype", "cache")),
        },
        "candidate_mode": str(getattr(args, "candidate_mode", "single")),
        "candidate_cost_accounting": (
            "row.candidate_pool records n_single/n_combo/n_round2, combo overflow "
            "skips and per-row replay/decode counts; every plan records swap_count/"
            "n_pages/added_count"),
        "swap_only_arm": bool(getattr(args, "swap_only_arm", False)),
        "swap_only_pick": str(getattr(args, "swap_only_pick", "random")),
        "deterministic_plan_generation": {
            "seed_rule": "sha256(seed|task|id)",
            "aggregate_device": "cpu",
            "aggregate_dtype": ("float32" if str(getattr(args, "score_dtype", "cache"))
                                == "float32" else "float64"),
            "page_rank_rule": "quantised_desc_start_asc_stable",
            "page_score_quantum": float(getattr(args, "page_score_quantum", 1e-6)),
            "artifact_plan_pool_sha256": "per-row round1/round2/combined signatures",
        },
        "label_reads_for_recording": True,
        "oracle_uses_scores_after_arms": bool(args.oracle),
        "notes": ("full/qcc scores are computed only after every arm answer is fixed; "
                  "the C1/attention/random picks are derivable from d_out/"
                  "attention_score/random_rank alone. --oracle (off by default) is a "
                  "diagnostic upper bound gated on pool membership AFTER arm records "
                  "are fixed and never feeds back into any arm."),
    }


def _dedupe_skipped(skipped_records) -> list[dict]:
    """One skip entry per (row, task, id); a resumed re-attempt overwrites the old one."""
    deduped: dict[tuple[int, str, str], dict] = {}
    for entry in skipped_records or []:
        key = (int(entry.get("row", -1)), str(entry.get("task")), str(entry.get("id")))
        deduped[key] = entry
    return [deduped[key] for key in sorted(deduped)]


def build_artifact(args, config, tasks, rows, provenance, partial: bool,
                   split_rule: str = SPLIT_RULE, skipped_records=None) -> dict:
    split_counts = Counter(row.get("split") for row in rows)
    artifact = {
        "schema": SCHEMA,
        "partial": bool(partial),
        "label": str(args.label),
        "model": str(args.model),
        "tiny_random_model": bool(getattr(args, "tiny_random_model", False)),
        "evidence": bool(not getattr(args, "tiny_random_model", False)
                         and not getattr(args, "_is_self_test", False)),
        "benchmark": "longbench",
        "protocol_version": PROTOCOL_VERSION,
        "oracle_enabled": bool(getattr(args, "oracle", False)),
        "conditions": conditions_for(args),
        "skipped_records": list(skipped_records or []),
        "split": {
            "rule": split_rule,
            "calib": int(split_counts.get("calib", 0)),
            "test": int(split_counts.get("test", 0)),
        },
        "config": config_block(args, config, tasks),
        "arm_sets": dict(ARM_SETS),
        "online_contract": online_contract(args),
        "provenance": provenance,
        "rows": rows,
    }
    return artifact


def write_artifact(out_path: Path, artifact: dict) -> None:
    atomic_write_json(Path(out_path), artifact)


def progress_line(row: dict) -> dict:
    return {
        "row": int(row["row"]), "task": row["task"], "id": row.get("id"),
        "status": "done", "split": row.get("split"),
        "prompt_tokens": int(row.get("prompt_tokens", 0)),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def run_suite(model, tokenizer, args, config, device, out_path: Path,
              progress_path: Path, records, templates, maxlens, use_chat_template,
              eos_ids, forward_kwargs, score_fn, is_self_test: bool = False,
              oracle_force: bool = False, tasks=None) -> dict:
    out_path = Path(out_path)
    progress_path = Path(progress_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    provenance = collect_provenance(model, device, args)

    rows: list[dict] = []
    skipped_records: list[dict] = []
    done_keys: set[tuple[str, str]] = set()
    if args.resume and out_path.exists():
        try:
            previous = json.loads(out_path.read_text(encoding="utf-8"))
            rows = [row for row in previous.get("rows", []) if row.get("qcc")]
            skipped_records = list(previous.get("skipped_records") or [])
            done_keys = {(str(row["task"]), str(row.get("id"))) for row in rows}
            print(f"[resume] {len(rows)} completed rows restored from {out_path} "
                  f"({len(skipped_records)} skipped records)", flush=True)
        except Exception as exc:  # a corrupt partial artifact -> rerun from scratch
            print(f"[resume] could not read {out_path} ({exc!r}); starting from scratch",
                  flush=True)
            rows, skipped_records, done_keys = [], [], set()
    elif args.resume and progress_path.exists():
        # No artifact to restore rows from: rerun (progress alone is not authoritative).
        print("[resume] progress file exists but no artifact rows; rerunning rows",
              flush=True)

    progress = progress_path.open("w", encoding="utf-8", buffering=1)
    for row in rows:
        progress.write(json.dumps(progress_line(row), ensure_ascii=False) + "\n")

    started = time.time()
    try:
        for index, record in enumerate(records):
            if int(args.shard_count) > 1 and index % int(args.shard_count) != int(args.shard_index):
                continue
            key = (str(record.get("dataset")), str(record.get("_id")))
            if key in done_keys:
                continue
            row = run_row(model, tokenizer, record, index, args, config, device,
                          score_fn, templates, maxlens, use_chat_template,
                          eos_ids, forward_kwargs, is_self_test=is_self_test,
                          force_oracle=oracle_force, skip_sink=skipped_records)
            if row is None:
                continue
            rows.append(row)
            done_keys.add(key)
            # A re-attempted row (resume / changed limit) supersedes its old skip entry.
            row_key = (int(row["row"]), str(row["task"]), str(row.get("id")))
            skipped_records = [entry for entry in skipped_records
                               if (int(entry.get("row", -1)), str(entry.get("task")),
                                   str(entry.get("id"))) != row_key]
            progress.write(json.dumps(progress_line(row), ensure_ascii=False) + "\n")
            print(f"[{index:>4d}] {row['task']:<18} L={row['prompt_tokens']:>6d} "
                  f"full={row['full'].get('score')} qcc={row['qcc'].get('score')} "
                  f"P1={int(bool(row.get('pool', {}).get('P1')))} "
                  f"d0={row.get('d0')} "
                  f"c1={row.get('arms', {}).get('c1', {}).get('score') if row.get('arms', {}).get('c1') else None} "
                  f"search_s={row['timings_s'].get('search')} "
                  f"replay_s={row['timings_s'].get('replay')} "
                  f"total_s={row['timings_s'].get('total')}", flush=True)
            if int(args.checkpoint_every) > 0 and len(rows) % int(args.checkpoint_every) == 0:
                artifact = build_artifact(args, config, tasks, rows, provenance,
                                          partial=True,
                                          skipped_records=_dedupe_skipped(skipped_records))
                write_artifact(out_path, artifact)
                print(f"[checkpoint] {len(rows)} rows -> {out_path}", flush=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()
    except BaseException:
        artifact = build_artifact(args, config, tasks, rows, provenance, partial=True,
                                  skipped_records=_dedupe_skipped(skipped_records))
        write_artifact(out_path, artifact)
        progress.close()
        print(f"[error] partial artifact written with {len(rows)} rows -> {out_path}",
              flush=True)
        raise
    skipped_records = _dedupe_skipped(skipped_records)
    artifact = build_artifact(args, config, tasks, rows, provenance, partial=False,
                              skipped_records=skipped_records)
    write_artifact(out_path, artifact)
    progress.close()
    elapsed = time.time() - started
    summary = {
        "out": str(out_path),
        "progress": str(progress_path),
        "rows": len(rows),
        "skipped_records": len(skipped_records),
        "elapsed_s": round(elapsed, 2),
        "split": artifact["split"],
    }
    if rows:
        split_counts = artifact["split"]
        p1 = sum(1 for row in rows if row.get("pool", {}).get("P1"))
        summary.update({
            "calib_rows": split_counts["calib"],
            "test_rows": split_counts["test"],
            "P1_rows": int(p1),
            "mean_full_score": round(sum((row["full"].get("score") or 0.0)
                                         for row in rows) / len(rows), 4),
            "mean_qcc_score": round(sum((row["qcc"].get("score") or 0.0)
                                        for row in rows) / len(rows), 4),
            "mean_c1_score": round(sum(((row.get("arms", {}).get("c1") or {}).get("score") or 0.0)
                                       for row in rows) / len(rows), 4),
            "mean_attention_score": round(sum(
                ((row.get("arms", {}).get("attention") or {}).get("score") or 0.0)
                for row in rows) / len(rows), 4),
            "mean_random_score": round(sum(
                ((row.get("arms", {}).get("random") or {}).get("score") or 0.0)
                for row in rows) / len(rows), 4),
        })
    print(json.dumps(summary, indent=1))
    return summary


# --------------------------------------------------------------------------- #
# --validate
# --------------------------------------------------------------------------- #
def _validate_config_from_artifact(artifact: dict, args) -> tuple[RetentionConfig, dict]:
    cfg = dict(artifact.get("config") or {})
    budget = int(cfg.get("budget", args.attn_budget))
    lex_cap = int(cfg.get("lex_cap", args.lex_cap))
    lex_cap_auto = not bool(cfg.get("no_lex_cap_auto", False))
    if "lex_cap_auto" in cfg:
        lex_cap_auto = bool(cfg["lex_cap_auto"])
    config = RetentionConfig(
        budget=budget,
        lex_cap=lex_cap,
        lex_cap_auto=lex_cap_auto,
        observation_window=int(cfg.get("obs", cfg.get("observation_window", args.obs))),
        attention_sinks=int(cfg.get("nsink", cfg.get("attention_sinks", args.nsink))),
        pool=int(cfg.get("pool", args.pool)),
        dilate=int(cfg.get("dilate", args.dilate)),
        scoring=str(cfg.get("scoring", args.scoring)),
        prefill_chunk=int(cfg.get("prefill_chunk", args.prefill_chunk)),
        key_chunk=int(cfg.get("key_chunk", args.key_chunk)),
        # Same alignment as build_retention_config: the harness artifact records its
        # own `hops` (default 6); chain anchors must be reproduced line by line.
        chain_hops=int(cfg.get("hops", getattr(args, "hops", 6))),
        policy="observation",
    )
    if "recent_fraction" in cfg and cfg["recent_fraction"] is not None:
        config = RetentionConfig(**{**config.__dict__, "recent_fraction": float(cfg["recent_fraction"])})
    settings = {
        "max_input_tokens": cfg.get("max_input_tokens", args.max_input_tokens),
        "truncation": cfg.get("truncation", args.truncation),
        "chat_template": cfg.get("chat_template", args.chat_template),
        "model_arg": cfg.get("model", args.model),
        "max_new": cfg.get("max_new", None),
    }
    return config, settings


@torch.no_grad()
def run_validate_row(model, tokenizer, record, row_index, args, config, device,
                     settings, score_fn, maxlens, use_chat_template, eos_ids,
                     forward_kwargs, expected: dict):
    """Recompute full + qcc baselines for one harness-validate row and compare."""
    task = record["dataset"]
    prompt_text, ids = harness.prompt_and_ids(
        tokenizer, lbd.build_prompt(record, templates=settings["templates"]),
        use_chat_template)
    before = int(ids.shape[1])
    truncated = False
    if settings["max_input_tokens"] is not None and before > settings["max_input_tokens"]:
        if settings["truncation"] == "skip":
            raise RuntimeError(f"row {task}/{record.get('_id')} would be skipped by truncation")
        ids, _ = harness.truncate_ids(ids, settings["max_input_tokens"])
        if config.lex_cap > 0:
            try:
                prompt_text = harness.truncated_anchor_prompt(tokenizer, ids)
            except ValueError as exc:
                # Same existing-harness limitation as the main run: skip this record
                # instead of aborting the consistency check.
                print(f"[validate][skip] {task}/{record.get('_id')} truncated prompt not "
                      f"retokenizable: {exc}", flush=True)
                return None
        else:
            prompt_text = tokenizer.decode(ids[0].tolist(), skip_special_tokens=False)
        truncated = True
    hashes = harness.prompt_hashes(prompt_text, ids)
    length = int(ids.shape[1])
    ids = ids.to(device)
    max_new = (int(args.max_new) if args.max_new is not None
               else int(settings.get("max_new") if settings.get("max_new") is not None
                        else maxlens.get(task, 128)))
    row = {
        "row": int(row_index), "task": task, "id": record.get("_id"),
        "split": stable_split(task, record.get("_id")),
        "prompt_sha256": hashes["prompt_sha256"],
        "token_ids_sha256": hashes["token_ids_sha256"],
        "prompt_tokens": length, "prompt_tokens_before": before,
        "truncated": bool(truncated),
        "official_length": record.get("length"), "max_new": int(max_new),
        "full": {}, "qcc": {}, "d0": None, "plans": [], "arms": {},
        "width_assertion": {}, "decode_counts": {}, "timings_s": {},
        "audit": {"selection_parity": None, "logits_keep": bool(_LOGITS_KEEP_OK)},
        "search_skipped": "validate_mode_baselines_only",
    }
    with fixed_rope_length(model, length):
        base = compute_baselines(model, tokenizer, ids, args, config, device,
                                 eos_ids, forward_kwargs, max_new)
        row["timings_s"] = dict(base["timings"])
        cache = base["cache"]
        target = int(base["target"])
        row["full"] = {"score": _f(float(score_fn(task, _decode(tokenizer, base["full_tokens"]),
                                                  record))),
                       "prediction": _decode(tokenizer, base["full_tokens"]),
                       "kept_slots": int(length), "generated": len(base["full_tokens"])}
        row["qcc"] = {"score": _f(float(score_fn(task, _decode(tokenizer, base["qcc_tokens"]),
                                                 record))),
                      "prediction": _decode(tokenizer, base["qcc_tokens"]),
                      "kept_slots": int(base["qcc_kept"]), "generated": len(base["qcc_tokens"]),
                      "policy": "observation"}
        full_score = float(row["full"]["score"] or 0.0)
        qcc_score = float(row["qcc"]["score"] or 0.0)
        row["pool"] = {"P1": bool(full_score >= 0.5 and qcc_score < 0.5),
                       "P2": bool((full_score - qcc_score) >= 0.2)}
        # d0 of the static QCC state (same signal the main run records)
        try:
            h_eff = min(int(args.replay_prefix), len(base["full_tokens"]))
            if h_eff > 0:
                ref_tokens = torch.tensor(base["full_tokens"][:h_eff], dtype=torch.long,
                                          device=device).view(1, -1)
                ref_probs = torch.softmax(torch.stack(base["full_logits"][:h_eff]).float(), -1)
                suffix_ids = ids[:, length - int(args.replay_suffix):]
                width_log = WidthLog()
                d0 = baseline_replay_divergence(
                    model, cache, base["base_indices"], args, config, length,
                    ref_tokens, ref_probs, suffix_ids, device, width_log)
                row["d0"] = _f(d0["d_out"])
                row["width_assertion"] = width_log.as_dict(target, True)
        except Exception as exc:  # d0 is informational for --validate
            print(f"[validate] d0 failed on {task}/{record.get('_id')}: {exc!r}", flush=True)
    if expected:
        row["expected"] = expected
    return row


def validate_main(args) -> int:
    force_deterministic_math()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but torch.cuda.is_available() is False")
    validate_path = Path(args.validate)
    artifact = json.loads(validate_path.read_text(encoding="utf-8"))
    # The harness writes its per-arm entries under "records" (schema
    # qcc-longbench-retention-v1); accept an already-normalised "rows" too.
    if not artifact.get("rows") and artifact.get("records"):
        artifact["rows"] = artifact["records"]
    if not artifact.get("rows"):
        raise SystemExit(f"{validate_path} has no rows")
    config, settings = _validate_config_from_artifact(artifact, args)
    from collections import OrderedDict

    expected: "OrderedDict[tuple[str, str], dict]" = OrderedDict()
    for entry in artifact["rows"]:
        arm = entry.get("arm")
        if arm not in ("full", "bounded", "qcc"):
            continue
        key = (str(entry["task"]), str(entry.get("id")))
        expected.setdefault(key, {})[arm] = {
            "score": entry.get("score"),
            "prediction": entry.get("prediction"),
            "kept_slots": entry.get("kept_slots"),
            "prompt_sha256": entry.get("prompt_sha256"),
            "token_ids_sha256": entry.get("token_ids_sha256"),
            "prompt_tokens": entry.get("prompt_tokens"),
            "truncated": entry.get("truncated"),
        }
    keys = list(expected.keys())[: int(args.validate_limit)] if args.validate_limit else list(expected)
    model, tokenizer = load_model_and_tokenizer(args)
    use_chat_template = resolve_use_chat_template(
        SimpleNamespace(model=settings.get("model_arg", args.model),
                        chat_template=settings.get("chat_template", "auto")), tokenizer)
    tasks = sorted({key[0] for key in keys})
    manifest = lbd.ensure_dataset(args.cache_dir, tasks=tasks, verbose=True)
    templates = lbd.load_prompt_templates(args.cache_dir)
    maxlens = lbd.load_max_lengths(args.cache_dir)
    mapping = lbm.load_dataset2metric(args.cache_dir)
    records = lbd.load_records(tasks, args.cache_dir, limit=None,
                               auto_download=False, verbose=False)
    by_key = {(str(record.get("dataset")), str(record.get("_id"))): record
              for record in records}
    eos_ids = harness.eos_token_ids(model)
    forward_kwargs = harness.forward_kwargs_of(model)
    score_fn = lambda task, text, record: lbm.score_record(task, text, record, mapping)  # noqa: E731
    settings["templates"] = templates

    rows, mismatches, skipped_records = [], [], []
    for index, key in enumerate(keys):
        record = by_key.get(key)
        if record is None:
            mismatches.append({"row": index, "task": key[0], "id": key[1],
                               "reason": "record not found in local dataset cache"})
            continue
        want = expected[key]
        row = run_validate_row(model, tokenizer, record, index, args, config, device,
                               settings, score_fn, maxlens, use_chat_template,
                               eos_ids, forward_kwargs, expected=want)
        if row is None:
            skipped_records.append({"row": index, "task": key[0], "id": key[1],
                                    "reason": "truncated_prompt_not_retokenizable"})
            continue
        row.update({"validate": True})
        rows.append(row)
        problems = []
        full_ref = want.get("full")
        qcc_ref = want.get("bounded") or want.get("qcc")
        if full_ref:
            if row["full"]["prediction"] != full_ref.get("prediction"):
                problems.append(f"full prediction differs: "
                                f"{row['full']['prediction']!r} != {full_ref.get('prediction')!r}")
            if (full_ref.get("score") is not None and row["full"]["score"] is not None
                    and abs(float(row["full"]["score"]) - float(full_ref["score"])) > 1e-6):
                problems.append(f"full score differs: {row['full']['score']} != "
                                f"{full_ref['score']}")
            if (full_ref.get("kept_slots") is not None
                    and int(full_ref["kept_slots"]) != int(row["full"]["kept_slots"])):
                problems.append(f"full kept_slots differs: {row['full']['kept_slots']} != "
                                f"{full_ref['kept_slots']}")
            if (full_ref.get("prompt_sha256")
                    and full_ref["prompt_sha256"] != row["prompt_sha256"]):
                problems.append("full prompt_sha256 differs (tokenisation mismatch)")
            if (full_ref.get("token_ids_sha256")
                    and full_ref["token_ids_sha256"] != row["token_ids_sha256"]):
                problems.append("full token_ids_sha256 differs (tokenisation mismatch)")
        if qcc_ref:
            if row["qcc"]["prediction"] != qcc_ref.get("prediction"):
                problems.append(f"qcc prediction differs: {row['qcc']['prediction']!r} != "
                                f"{qcc_ref.get('prediction')!r}")
            if (qcc_ref.get("score") is not None and row["qcc"]["score"] is not None
                    and abs(float(row["qcc"]["score"]) - float(qcc_ref["score"])) > 1e-6):
                problems.append(f"qcc score differs: {row['qcc']['score']} != "
                                f"{qcc_ref['score']}")
            if (qcc_ref.get("kept_slots") is not None
                    and int(qcc_ref["kept_slots"]) != int(row["qcc"]["kept_slots"])):
                problems.append(f"qcc kept_slots differs: {row['qcc']['kept_slots']} != "
                                f"{qcc_ref['kept_slots']}")
        if problems:
            mismatches.append({"row": index, "task": key[0], "id": key[1],
                               "problems": problems})
        label = f"[{index:>3d}] {key[0]}/{key[1]} full={row['full']['score']} " \
                f"qcc={row['qcc']['score']} d0={row['d0']}"
        print(label + ("  MISMATCH" if problems else "  ok"), flush=True)

    out_path = Path(args.out) if args.out else validate_path.with_name(
        f"validate_c1_{args.label}.json")
    provenance = collect_provenance(model, device, args)
    validation = {
        "schema": SCHEMA,
        "partial": False,
        "label": str(args.label),
        "model": str(args.model),
        "validate_source": str(validate_path),
        "validate_limit": int(args.validate_limit),
        "protocol_version": PROTOCOL_VERSION,
        "conditions": conditions_for(args),
        "skipped_records": skipped_records,
        "split": {"rule": SPLIT_RULE,
                  "calib": sum(1 for row in rows if row["split"] == "calib"),
                  "test": sum(1 for row in rows if row["split"] == "test")},
        "config": config_block(args, config,
                               sorted({str(row["task"]) for row in rows})),
        "arm_sets": dict(ARM_SETS),
        "online_contract": online_contract(args),
        "provenance": provenance,
        "mismatches": mismatches,
        "matched": len(mismatches) == 0,
        "rows": rows,
    }
    write_artifact(out_path, validation)
    print(json.dumps({"validate": str(validate_path), "rows": len(rows),
                      "mismatches": len(mismatches),
                      "skipped_records": len(skipped_records),
                      "out": str(out_path)}, indent=1))
    return 0 if not mismatches else 1


# --------------------------------------------------------------------------- #
# --self-test
# --------------------------------------------------------------------------- #
class _Checks:
    def __init__(self):
        self.rows: list[dict] = []

    def add(self, name: str, ok: bool, detail: str) -> None:
        self.rows.append({"name": name, "ok": bool(ok), "detail": detail})
        print(f"[CHECK {'ok' if ok else 'FAIL'}] {name}: {detail}", flush=True)

    @property
    def all_ok(self) -> bool:
        return all(row["ok"] for row in self.rows)


@torch.no_grad()
def _self_test_logits_keep_check(model, tokenizer, config, device, checks: _Checks) -> None:
    """Replay with a tensor logits_to_keep must equal a slice of the full logits."""
    global _LOGITS_KEEP_OK
    prompt = self_test_prompt()
    ids = torch.tensor([[ord(c) for c in prompt]], dtype=torch.long, device=device)
    length = int(ids.shape[1])
    cache, last_logits, captured = prefill_capture(
        model, ids, int(config.observation_window), int(config.prefill_chunk))
    scores = observation_scores(model, captured, cache, length, config)
    anchors = lexical_anchors(tokenizer, prompt, config)
    base = select_indices(scores, cache, length, config, anchors)
    target = min(int(config.target_slots), length)
    r = 8
    histories = [sel.unsqueeze(0)[:, :, : target - r] for sel in base]
    suffix = ids[:, length - r:]
    keep = torch.arange(r - 2, r, device=device)
    cache_a = gather_cache(cache, histories, length, device)
    logits_a = replay_forward(model, cache_a, suffix, length - r, logits_to_keep=keep)
    cache_b = gather_cache(cache, histories, length, device)
    logits_b = replay_forward(model, cache_b, suffix, length - r, logits_to_keep=None)
    diff = float((logits_a.float() - logits_b[:, keep].float()).abs().max())
    checks.add("replay logits_to_keep == slice of full replay logits",
               diff == 0.0 and logits_a.isfinite().all().item(),
               f"keep={keep.tolist()} shape={tuple(logits_a.shape)} max|diff|={diff:.2e}")


@torch.no_grad()
def _self_test_round2_capacity_check(config, device, checks: _Checks) -> None:
    """Regression for the real-model round-2 crash (frozen 84268a67).

    With the shipped 512 lexical anchors + 68 forced positions only 188 pins are left
    before the 768-slot target.  A round-2 plan stacking two 128-token pages overflows
    it; the pre-fix code let the fill budget shrink below the forced count, so the
    recent window fell out of the retained set and the suffix replay assertion fired.
    This check pins down both halves of the fix: overflow is *detected* (never silently
    half-pinned), and a fittable plan keeps the forced recent window.
    """
    length, target, r = 900, 768, 32
    forced = _forced_positions(length, config)
    anchors = list(range(4, 4 + 512))                 # 512 lexical anchors
    pins = pinned_context(anchors, forced, length, target)
    room = target - len(pins)
    checks.add("pin room after 512 anchors + forced (real-data 768-slot state)",
               room == target - 512 - len(forced),
               f"room={room} target={target} anchors={len(anchors)} forced={len(forced)}")
    checks.add("real-data pin room leaves page space (>= 128 for round-1 pages)",
               room >= 128, f"room={room}")
    big = list(range(516, 644)) + list(range(644, 772))     # 2 x 128-token pages
    accepted, dropped = split_extras_by_capacity(big, target, pins, length)
    checks.add("overflowing 2-page round-2 plan is DETECTED (not half-pinned)",
               dropped > 0 and len(accepted) == room,
               f"accepted={len(accepted)} dropped={dropped} room={room}")
    small = list(range(516, 532)) + list(range(532, 548))   # 2 x 16-token pages
    accepted, dropped = split_extras_by_capacity(small, target, pins, length)
    transformed = [torch.zeros(2, length, device=device) for _ in range(2)]
    tops = [torch.topk(tr, target, dim=-1).indices for tr in transformed]
    layers, wmin, wmax, _checked, dropped_counts = fast_reselect_batch(
        transformed, tops, target, length, anchors, [small], device, forced=forced)
    rows = layers[0]                                        # [1, 2, target]
    forced_t = torch.tensor(sorted(forced), device=device)
    forced_ok = all(bool(torch.isin(forced_t, rows[0, head]).all())
                    for head in range(rows.shape[1]))
    histories = selections_to_histories(layers, length, r, target)  # raises if invalid
    checks.add("fittable page plan keeps forced recent window + valid history",
               dropped == 0 and dropped_counts[0] == 0 and forced_ok
               and wmin == wmax == target
               and tuple(histories[0].shape) == (1, 2, target - r),
               f"plan_dropped={dropped} rows={tuple(rows.shape)} forced_ok={forced_ok} "
               f"history={tuple(histories[0].shape)}")


def _self_test_plan_pool_consistency(baseline_artifact: dict, other_artifact: dict,
                                     checks: _Checks, label: str) -> None:
    """Same (seed, task, id) must reproduce the same round-1 plan pool."""
    base_row = (baseline_artifact.get("rows") or [None])[0]
    other_row = (other_artifact.get("rows") or [None])[0]
    if base_row is None or other_row is None:
        checks.add(f"plan pool reproducible across runs ({label})", False,
                   "missing row")
        return
    base_sig = (base_row.get("plan_pool_sha256") or {}).get("round1")
    other_sig = (other_row.get("plan_pool_sha256") or {}).get("round1")
    checks.add(f"plan pool reproducible across runs ({label})",
               bool(base_sig) and base_sig == other_sig,
               f"round1 {str(base_sig)[:16]} vs {str(other_sig)[:16]}")


def self_test_checks(artifact: dict, progress_path: Path, args, config,
                     model, tokenizer, device, checks: _Checks) -> None:
    rows = artifact.get("rows", [])
    checks.add("artifact has exactly one row", len(rows) == 1,
               f"rows={len(rows)} label={artifact.get('label')}")
    if not rows:
        return
    row = rows[0]
    required_row = ["row", "task", "id", "split", "prompt_sha256", "token_ids_sha256",
                    "prompt_tokens", "prompt_tokens_before", "truncated",
                    "official_length", "max_new", "full", "qcc", "d0", "plans",
                    "arms", "width_assertion", "decode_counts", "timings_s", "pool"]
    missing = [key for key in required_row if key not in row]
    checks.add("row has every contract field", not missing, f"missing={missing}")
    target = int(config.target_slots)
    checks.add("qcc kept_slots == matched 768-slot state",
               int(row["qcc"]["kept_slots"]) == target and target == 768,
               f"qcc.kept_slots={row['qcc']['kept_slots']} target={target}")
    checks.add("full kept_slots == prompt_tokens",
               int(row["full"]["kept_slots"]) == int(row["prompt_tokens"]),
               f"full={row['full']['kept_slots']} L={row['prompt_tokens']}")
    checks.add("selection parity (fast reselect == select_indices)",
               bool(row["audit"]["selection_parity"]),
               f"parity={row['audit']['selection_parity']}")
    widths = row["width_assertion"]
    checks.add("candidate widths all == 768",
               bool(widths.get("all_768")) and int(widths.get("min", -1)) == target
               and int(widths.get("max", -1)) == target and int(widths.get("checked", 0)) > 0,
               f"min={widths.get('min')} max={widths.get('max')} "
               f"checked={widths.get('checked')} all_768={widths.get('all_768')}")
    checks.add("candidate history widths all == 736 (= 768 - replay_suffix)",
               row["audit"].get("history_width") == target - int(args.replay_suffix)
               and int(row["audit"].get("history_checked", 0)) > 0,
               f"history_width={row['audit'].get('history_width')} "
               f"checked={row['audit'].get('history_checked')}")
    checks.add("page positions retained in every layer/head",
               bool(widths.get("page_positions_retained")),
               f"retained={widths.get('page_positions_retained')}")

    plans = row["plans"]
    n_round1 = int(args.plans)
    n_round2 = int(row["arms"]["replay_iter"]["n_plans"]) if row["arms"].get("replay_iter") else 0
    expected_round2 = min(int(args.replay_round2_plans), max(0, n_round1 - 1))
    checks.add("plans = round1 K + round2 proposals",
               len(plans) == n_round1 + n_round2
               and n_round2 <= expected_round2
               and (n_round2 == expected_round2
                    or int(row["arms"]["replay_iter"].get("overflow_plans_skipped", 0)) > 0),
               f"plans={len(plans)} round1={n_round1} round2={n_round2} "
               f"expected_round2={expected_round2} "
               f"overflow_skipped={row['arms']['replay_iter'].get('overflow_plans_skipped')}")
    round1 = [p for p in plans if p["round"] == 1]
    d_outs = [p["d_out"] for p in plans]
    checks.add("every plan has a finite d_out",
               all(value is not None and math.isfinite(float(value)) for value in d_outs),
               f"n={len(d_outs)} min={min(d_outs):.4f} max={max(d_outs):.4f}")
    # Deterministic d_out rule (epsilon tie window then plan_id ascending).  With
    # epsilon = 0 this collapses to the strict (d_out, plan_id) argmin.
    cfg = artifact.get("config") or {}
    eps = float(cfg.get("plan_tie_epsilon", 0.0) or 0.0)
    eps_mode = str(cfg.get("plan_tie_epsilon_mode", "abs"))
    best_d = min(float(p["d_out"]) for p in plans)
    tolerance = (eps * max(1.0, abs(best_d)) if eps_mode == "rel" else eps)
    near = [p for p in plans if float(p["d_out"]) - best_d <= tolerance]
    if eps <= 0:
        expected_pick = min(near, key=lambda p: (p["d_out"], p["plan_id"]))
    else:
        expected_pick = min(near, key=lambda p: p["plan_id"])
    selection = (row.get("plan_selection") or {}).get("final") or {}
    checks.add("C1 arm plan follows the declared deterministic d_out rule",
               int(row["arms"]["c1"]["plan_id"]) == int(expected_pick["plan_id"])
               and int(selection.get("chosen_plan_id", -1)) == int(expected_pick["plan_id"])
               and int(selection.get("n_near", -1)) == len(near),
               f"c1.plan_id={row['arms']['c1']['plan_id']} "
               f"expected={expected_pick['plan_id']} eps={eps}/{eps_mode} "
               f"n_near={len(near)} tie_break={selection.get('tie_break_applied')}")
    att_pick = max(round1, key=lambda p: (p["attention_score"], -p["plan_id"]))
    checks.add("attention arm plan == argmax attention_score over round-1 plans",
               int(row["arms"]["attention"]["plan_id"]) == int(att_pick["plan_id"]),
               f"attention.plan_id={row['arms']['attention']['plan_id']} "
               f"argmax={att_pick['plan_id']}")
    rnd_pick = min(round1, key=lambda p: (p["random_rank"], p["plan_id"]))
    checks.add("random arm plan == min random_rank over round-1 plans",
               int(row["arms"]["random"]["plan_id"]) == int(rnd_pick["plan_id"]),
               f"random.plan_id={row['arms']['random']['plan_id']} "
               f"argmin_rank={rnd_pick['plan_id']}")
    counts = row["decode_counts"]
    checks.add("exactly one answer decode per arm",
               counts == {"attention": 1, "random": 1, "c1": 1, "replay_iter": 0,
                          "oracle": counts.get("oracle")},
               f"decode_counts={counts}")
    replayed = row["arms"].get("replay_iter") or {}
    checks.add("round-2 adds replay only (no decode)",
               replayed.get("adds_decode") is False and counts.get("replay_iter") == 0,
               f"adds_decode={replayed.get('adds_decode')} "
               f"chosen_for_c1={replayed.get('chosen_for_c1')}")
    oracle = row["arms"].get("oracle") or {}
    checks.add("(--oracle) diagnostic oracle decoded 8 plans",
               oracle.get("decodes") == int(args.oracle_decodes),
               f"oracle decodes={oracle.get('decodes')} best={oracle.get('best_score')}")
    checks.add("d0 is a finite replay divergence",
               row.get("d0") is not None and math.isfinite(float(row["d0"])),
               f"d0={row.get('d0')}")
    timings = row["timings_s"]
    wanted = ["prefill", "full_decode", "qcc_decode", "search", "replay",
              "decode_arms", "total"]
    checks.add("timings has every accounting bucket",
               all(key in timings and float(timings[key] or 0.0) >= 0.0 for key in wanted),
               f"keys={sorted(timings)}")

    # progress <-> artifact consistency and the v2.2 split rule
    progress = [json.loads(line) for line in
                Path(progress_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    done = [line for line in progress if line.get("status") == "done"]
    keys_art = {(int(r["row"]), str(r["task"]), str(r["id"])) for r in rows}
    keys_prog = {(int(line["row"]), str(line["task"]), str(line["id"])) for line in done}
    checks.add("progress JSONL == artifact rows (deduped, one done line per row)",
               len(done) == len(rows) and keys_art == keys_prog,
               f"progress_done={len(done)} artifact_rows={len(rows)}")
    expected_split = stable_split(row["task"], row["id"])
    checks.add("split follows protocol v2.2 30/70 rule",
               row["split"] == expected_split
               and artifact["config"]["split"]["rule"] == SPLIT_RULE
               and artifact["protocol_version"] == PROTOCOL_VERSION,
               f"split={row['split']} expected={expected_split}")
    checks.add("schema/protocol/conditions/online contract present",
               artifact["schema"] == "c1-swap-replay-v1"
               and artifact["conditions"] == conditions_for(args)
               and artifact["online_contract"]["label_reads"] is False
               and {"attention", "random", "c1"} <= set(artifact["arm_sets"]),
               f"oracle_enabled={artifact.get('oracle_enabled')} "
               f"contract={artifact['online_contract']['ranking_signals']}")


def _self_test_accept_gate_checks(checks: _Checks) -> None:
    """Unit checks for both branches of every acceptance mode (no model needed)."""
    matches, n = prefix_agreement([10, 11, 12, 13], [10, 11, 99, 99])
    checks.add("prefix_agreement counts token-level matches",
               matches == 2 and n == 4,
               f"matches={matches}/{n} for one differing position")
    matches_short, _ = prefix_agreement([10], [10, 11, 12, 13])
    checks.add("prefix_agreement treats missing answer positions as mismatches",
               matches_short == 1, f"short answer matches={matches_short}/4")

    accept, detail = decide_accept("ref-prefix", d_c1=0.002, d0=0.004, beta=0.6,
                                   cand_matches=4, base_matches=1, ref_len=4)
    checks.add("ref-prefix ACCEPT branch (candidate prefix >= baseline)",
               accept is True and detail["ref_prefix_ok"] is True
               and detail["candidate_prefix_agree"] == 1.0,
               f"accept={accept} cand={detail['candidate_prefix_agree']} "
               f"base={detail['baseline_prefix_agree']}")
    reject, detail = decide_accept("ref-prefix", d_c1=0.002, d0=0.004, beta=0.6,
                                   cand_matches=1, base_matches=4, ref_len=4)
    checks.add("ref-prefix REJECT branch (candidate prefix < baseline)",
               reject is False and detail["ref_prefix_ok"] is False,
               f"accept={reject} cand={detail['candidate_prefix_agree']} "
               f"base={detail['baseline_prefix_agree']}")

    ratio_accept, ratio_detail = decide_accept(
        "replay-ratio", d_c1=0.0024, d0=0.004, beta=0.6,
        cand_matches=0, base_matches=0, ref_len=0)
    ratio_reject, ratio_detail2 = decide_accept(
        "replay-ratio", d_c1=0.0026, d0=0.004, beta=0.6,
        cand_matches=0, base_matches=0, ref_len=0)
    checks.add("replay-ratio gate accepts/rejects on d_c1 <= beta*d0",
               ratio_accept is True and ratio_reject is False
               and ratio_detail["replay_ratio_ok"] is True
               and ratio_detail2["replay_ratio_ok"] is False,
               f"accept d_c1/d0={ratio_detail['replay_ratio']} "
               f"reject d_c1/d0={ratio_detail2['replay_ratio']}")

    both_ok, _ = decide_accept("combined", d_c1=0.001, d0=0.004, beta=0.6,
                               cand_matches=4, base_matches=4, ref_len=4)
    ref_only, _ = decide_accept("combined", d_c1=0.003, d0=0.004, beta=0.6,
                                cand_matches=4, base_matches=1, ref_len=4)
    ratio_only, _ = decide_accept("combined", d_c1=0.001, d0=0.004, beta=0.6,
                                  cand_matches=1, base_matches=4, ref_len=4)
    checks.add("combined gate requires both signals",
               both_ok is True and ref_only is False and ratio_only is False,
               f"both={both_ok} ref_only={ref_only} ratio_only={ratio_only}")

    none_accept, none_detail = decide_accept(
        "none", d_c1=0.001, d0=0.004, beta=0.6,
        cand_matches=1, base_matches=4, ref_len=4)
    checks.add("accept-mode none disables the gate (old behaviour)",
               none_accept is None and none_detail["mode"] == "none",
               f"accept={none_accept} mode={none_detail['mode']}")


def _self_test_plan_generation_checks(checks: _Checks) -> None:
    """Deterministic candidate-page ranking (the real cross-process fix)."""
    # exact ties must break on the lower start index
    scores = torch.tensor([0.10, 0.20, 0.20, 0.05], dtype=torch.float64)
    starts = rank_window_starts(scores, max_start=3, n=3, quantum=1e-6)
    checks.add("page rank: equal window scores break on lower start index",
               starts == [1, 2, 0], f"starts={starts} scores={scores.tolist()}")
    # near-ties within the quantum must not change the order under +-1e-7 noise
    noisy_a = torch.tensor([0.2000001, 0.2000000, 0.0999999], dtype=torch.float64)
    noisy_b = torch.tensor([0.1999999, 0.2000001, 0.1000001], dtype=torch.float64)
    starts_a = rank_window_starts(noisy_a, max_start=2, n=2, quantum=1e-6)
    starts_b = rank_window_starts(noisy_b, max_start=2, n=2, quantum=1e-6)
    checks.add("page rank: quantum groups ~1e-7 noise into one tie (stable order)",
               starts_a == [0, 1] and starts_b == [0, 1],
               f"starts_a={starts_a} starts_b={starts_b}")
    # cumsum window scores are exact and deterministic (no conv kernel reductions)
    agg = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0], dtype=torch.float64)
    exclude = torch.tensor([False, False, True, False, False])
    window = deterministic_window_scores(agg, exclude, size=2)
    window_again = deterministic_window_scores(agg.clone(), exclude.clone(), size=2)
    checks.add("deterministic window scores: exact cumsum, repeat identical",
               bool(torch.equal(window, window_again))
               and abs(float(window[0]) - 3.0 / (2.0 + 1e-6)) < 1e-12
               and abs(float(window[2]) - 4.0 / (1.0 + 1e-6)) < 1e-12,
               f"window={window.tolist()}")


def _self_test_plan_tiebreak_checks(checks: _Checks) -> None:
    """Deterministic candidate selection: epsilon tie window + plan_id ascending."""
    def plan(plan_id, d_out):
        return {"plan_id": plan_id, "d_out": d_out}

    plans = [plan(3, 0.0100000), plan(1, 0.0100006), plan(2, 0.02)]
    chosen, info = select_plan_deterministic(plans, epsilon=1e-6, epsilon_mode="abs")
    checks.add("near-tie d_out selects the smallest plan_id inside the epsilon window",
               int(chosen["plan_id"]) == 1 and info["tie_break_applied"] is True
               and info["n_near"] == 2 and info["near_plan_ids"] == [1, 3],
               f"chosen={chosen['plan_id']} near={info['near_plan_ids']} "
               f"margin={info['margin']}")
    chosen_zero, info_zero = select_plan_deterministic(plans, epsilon=0.0,
                                                       epsilon_mode="abs")
    checks.add("epsilon 0 reproduces the historical strict (d_out, plan_id) argmin",
               int(chosen_zero["plan_id"]) == 3
               and info_zero["rule"] == "strict_argmin_then_plan_id",
               f"chosen={chosen_zero['plan_id']} rule={info_zero['rule']}")

    # bf16-noise simulation: perturb every d_out by +-1e-7 and require the same plan
    noise = {3: +0.9e-7, 1: -0.9e-7, 2: +0.2e-7}
    perturbed = [plan(p["plan_id"], p["d_out"] + noise[p["plan_id"]]) for p in plans]
    chosen_a, _ = select_plan_deterministic(perturbed, epsilon=1e-6, epsilon_mode="abs")
    noise2 = {3: -0.9e-7, 1: +0.9e-7, 2: -0.2e-7}
    perturbed2 = [plan(p["plan_id"], p["d_out"] + noise2[p["plan_id"]]) for p in plans]
    chosen_b, _ = select_plan_deterministic(perturbed2, epsilon=1e-6, epsilon_mode="abs")
    checks.add("epsilon tie window is invariant to +-1e-7 replay noise",
               int(chosen_a["plan_id"]) == 1 and int(chosen_b["plan_id"]) == 1,
               f"perturbed_a={chosen_a['plan_id']} perturbed_b={chosen_b['plan_id']}")

    chosen_rel, info_rel = select_plan_deterministic(plans, epsilon=1e-6,
                                                     epsilon_mode="rel")
    checks.add("relative epsilon mode uses epsilon*max(1,|best|)",
               info_rel["epsilon_mode"] == "rel"
               and abs(float(info_rel["tolerance"]) - 1e-6 * max(1.0, 0.0100006)) < 1e-15,
               f"tolerance={info_rel['tolerance']}")


def _self_test_fp32_replay_checks(fp32_artifact: dict, baseline_artifact: dict,
                                  checks: _Checks) -> None:
    """--replay-dtype float32 runs and changes nothing on an already-fp32 CPU model."""
    row = (fp32_artifact.get("rows") or [None])[0]
    base_row = (baseline_artifact.get("rows") or [None])[0]
    checks.add("fp32 replay path records its dtype and actually ran",
               row is not None
               and fp32_artifact["config"].get("replay_dtype") == "float32"
               and (row.get("audit", {}).get("replay_dtype", {}).get("mode") == "float32"),
               f"mode={fp32_artifact['config'].get('replay_dtype')} "
               f"audit={(row or {}).get('audit', {}).get('replay_dtype')}")
    if row is None or base_row is None:
        return
    same = all(row.get(key) == base_row.get(key) for key in
               ("full", "qcc", "d0", "width_assertion", "decode_counts"))
    same = same and row["arms"]["c1"]["plan_id"] == base_row["arms"]["c1"]["plan_id"]
    same = same and row["arms"]["c1"]["prediction"] == base_row["arms"]["c1"]["prediction"]
    checks.add("fp32 replay on a float32 CPU model reproduces the cache-dtype row",
               same,
               f"plan=(c1 {row['arms']['c1']['plan_id']} vs "
               f"{base_row['arms']['c1']['plan_id']}) d0={row.get('d0')}")


def _expected_selected_plan_id(plans, cfg) -> int:
    """Recompute the deterministic d_out selection from the artifact's plan records."""
    eps = float(cfg.get("plan_tie_epsilon", 0.0) or 0.0)
    eps_mode = str(cfg.get("plan_tie_epsilon_mode", "abs"))
    best_d = min(float(p["d_out"]) for p in plans)
    tolerance = eps * max(1.0, abs(best_d)) if eps_mode == "rel" else eps
    near = [p for p in plans if float(p["d_out"]) - best_d <= tolerance]
    if eps <= 0:
        return int(min(near, key=lambda p: (float(p["d_out"]), int(p["plan_id"])))["plan_id"])
    return int(min(near, key=lambda p: int(p["plan_id"]))["plan_id"])


def _self_test_multi_candidate_checks(artifact: dict, args, checks: _Checks) -> None:
    """--candidate-mode multi: two-page combos are valid, costed and selectable."""
    rows = artifact.get("rows") or []
    checks.add("multi-candidate run produced a row", len(rows) == 1, f"rows={len(rows)}")
    if not rows:
        return
    row = rows[0]
    plans = row.get("plans") or []
    pool = row.get("candidate_pool") or {}
    combos = [p for p in plans if p.get("combo")]
    required = ("mode", "n_single", "n_combo", "n_round2", "planned_total", "cost")
    checks.add("multi candidate_pool accounting fields present",
               pool.get("mode") == "multi"
               and all(key in pool for key in required)
               and int(pool.get("n_single", 0)) == int(args.plans)
               and int(pool.get("n_combo", 0)) == len(combos) > 0,
               f"pool={{mode:{pool.get('mode')}, n_single:{pool.get('n_single')}, "
               f"n_combo:{pool.get('n_combo')}, n_round2:{pool.get('n_round2')}}}")
    checks.add("every combo plan is a valid two-page (two-swap) candidate",
               bool(combos) and all(int(p.get("swap_count", 0)) >= 2
                                    and int(p.get("n_pages", 0)) >= 2
                                    and len(p.get("pages") or []) >= 2
                                    and int(p.get("added_count", 0)) > 0
                                    for p in combos),
               f"n_combos={len(combos)} max_swap="
               f"{max((p.get('swap_count', 0) for p in combos), default=0)}")
    checks.add("combo candidates respect the 768-slot pin budget",
               all(len(p.get("positions") or []) <= int(artifact["config"]["budget"])
                   for p in combos)
               and row["width_assertion"].get("all_768") is True
               and row["width_assertion"].get("page_positions_retained") is True,
               f"max_pins={max((len(p.get('positions') or []) for p in combos), default=0)} "
               f"widths={row['width_assertion'].get('all_768')}")
    sig = row.get("plan_pool_sha256") or {}
    checks.add("plan pool signature covers round1/combo/combined",
               isinstance(sig.get("round1"), str) and isinstance(sig.get("combo"), str)
               and isinstance(sig.get("combined"), str)
               and len(sig["combined"]) == 64
               and sig["combined"] != sig["round1"],
               f"round1={str(sig.get('round1'))[:12]} combo={str(sig.get('combo'))[:12]}")
    expected = _expected_selected_plan_id(plans, artifact["config"])
    checks.add("multi-pool selection recomputes from recorded d_out",
               int(row["arms"]["c1"]["plan_id"]) == expected
               and int((row.get("plan_selection") or {}).get("final", {})
                       .get("chosen_plan_id", -1)) == expected,
               f"c1.plan_id={row['arms']['c1']['plan_id']} expected={expected}")
    cost = pool.get("cost") or {}
    checks.add("multi candidate cost accounting is complete",
               int(cost.get("replay_candidates", -1)) == len(plans)
               and int(cost.get("answer_decodes", -1)) >= 3
               and row["decode_counts"].get("c1") == 1,
               f"cost={cost} decode_counts={row['decode_counts']}")


def _self_test_swap_only_checks(artifact: dict, args, checks: _Checks) -> None:
    """--swap-only-arm: one page picked without replay, decoded once, gated."""
    rows = artifact.get("rows") or []
    checks.add("swap-only run produced a row", len(rows) == 1, f"rows={len(rows)}")
    if not rows:
        return
    row = rows[0]
    arm = (row.get("arms") or {}).get("swap_only")
    required = ("enabled", "pick", "plan", "candidate", "baseline", "gate_used",
                "accept", "source", "prediction", "generated", "score", "acceptance",
                "cost")
    checks.add("swap-only arm artifact fields present",
               isinstance(arm, dict) and all(key in arm for key in required)
               and arm.get("enabled") is True
               and arm.get("pick") == str(args.swap_only_pick),
               f"missing={[k for k in required if not isinstance(arm, dict) or k not in arm]}")
    if not isinstance(arm, dict):
        return
    plan = arm.get("plan") or {}
    checks.add("swap-only plan: one page, no replay selection, within budget",
               int(plan.get("swap_count", 0)) == 1
               and len(plan.get("positions") or []) > 0
               and len(plan.get("positions") or []) <= int(artifact["config"]["budget"])
               and int((arm.get("cost") or {}).get("replay_forwards", -1)) == 0
               and int((arm.get("cost") or {}).get("answer_decodes", 0)) == 1
               and row["decode_counts"].get("swap_only") == 1
               and row["width_assertion"].get("page_positions_retained") is True,
               f"plan={ {k: plan.get(k) for k in ('source','page_size','span_start','swap_count')} } "
               f"cost={arm.get('cost')}")
    expected_prediction = (row["qcc"]["prediction"] if arm.get("accept") is False
                           else arm["candidate"]["prediction"])
    checks.add("swap-only gated output follows the acceptance decision",
               arm.get("source") in ("candidate", "baseline")
               and arm.get("prediction") == expected_prediction
               and arm.get("score") == (row["qcc"]["score"] if arm.get("accept") is False
                                        else arm["candidate"]["score"]),
               f"accept={arm.get('accept')} source={arm.get('source')} "
               f"gate={arm.get('gate_used')}")
    sw_acc = arm.get("acceptance") or {}
    checks.add("swap-only gate uses the ref-prefix signal when available",
               arm.get("gate_used") == "ref-prefix"
               and sw_acc.get("mode") == "ref-prefix"
               and sw_acc.get("applied") is True
               and sw_acc.get("accept") == arm.get("accept")
               and sw_acc.get("source") == arm.get("source")
               and sw_acc.get("ref_len", 0) > 0
               and int(sw_acc.get("candidate_prefix_matches", -1)) >= 0,
               f"gate_used={arm.get('gate_used')} accept={sw_acc.get('accept')} "
               f"ref_len={sw_acc.get('ref_len')}")


def _self_test_accept_e2e_checks(artifact: dict, args, checks: _Checks) -> None:
    """End-to-end checks of the ref-prefix gate wiring on the tiny model."""
    rows = artifact.get("rows") or []
    checks.add("ref-prefix run produced a row", len(rows) == 1,
               f"rows={len(rows)}")
    if not rows:
        return
    row = rows[0]
    gate = (row.get("arms") or {}).get("c1_gate")
    acceptance = row.get("acceptance") or {}
    required_gate = ("mode", "applied", "accept", "source", "ref_tokens",
                     "ref_prefix_token_ids", "candidate_prefix_token_ids",
                     "baseline_prefix_token_ids", "candidate_prefix_matches",
                     "baseline_prefix_matches", "candidate_prefix_agree",
                     "baseline_prefix_agree", "d_c1", "d0", "replay_ratio",
                     "replay_ratio_ok", "ref_prefix_ok")
    checks.add("accept gate artifact fields present",
               isinstance(gate, dict) and all(key in gate for key in required_gate)
               and artifact["config"].get("accept_mode") == "ref-prefix"
               and int(artifact["config"].get("ref_tokens", -1)) == int(args.ref_tokens),
               f"missing={[k for k in required_gate if not isinstance(gate, dict) or k not in gate]}")
    if not isinstance(gate, dict):
        return
    ref_len = int(gate["ref_len"])
    ref_ids = [int(t) for t in gate["ref_prefix_token_ids"]]
    cand_ids = [int(t) for t in gate["candidate_prefix_token_ids"]]
    base_ids = [int(t) for t in gate["baseline_prefix_token_ids"]]
    recomputed_cand = sum(1 for i in range(min(len(cand_ids), ref_len))
                          if cand_ids[i] == ref_ids[i])
    recomputed_base = sum(1 for i in range(min(len(base_ids), ref_len))
                          if base_ids[i] == ref_ids[i])
    checks.add("recorded prefix agreements recompute from the recorded token ids",
               ref_len == min(int(args.ref_tokens), int(row["full"]["generated"]))
               and recomputed_cand == int(gate["candidate_prefix_matches"])
               and recomputed_base == int(gate["baseline_prefix_matches"]),
               f"ref_len={ref_len} cand={recomputed_cand}/{ref_len} "
               f"base={recomputed_base}/{ref_len}")
    c1_arm = row["arms"].get("c1") or {}
    checks.add("gate decision is consistent with the recorded prefix agreements",
               bool(gate["accept"]) == (recomputed_cand >= recomputed_base)
               and gate["accept"] in (True, False)
               and c1_arm.get("accept") == gate["accept"]
               and acceptance.get("accept") == gate["accept"],
               f"accept={gate['accept']} cand={recomputed_cand} base={recomputed_base} "
               f"arm_accept={c1_arm.get('accept')}")
    expected_prediction = (row["qcc"]["prediction"] if gate["accept"] is False
                           else row["arms"]["c1_candidate"]["prediction"])
    checks.add("gated arm output = candidate (accept) or baseline (reject) answer",
               c1_arm.get("source") == ("baseline" if gate["accept"] is False else "candidate")
               and c1_arm.get("prediction") == expected_prediction
               and c1_arm.get("score") == (row["qcc"]["score"] if gate["accept"] is False
                                           else row["arms"]["c1_candidate"]["score"]),
               f"source={c1_arm.get('source')} accept={gate['accept']} "
               f"prediction={c1_arm.get('prediction')!r}")
    # verifier contract: decision must be recomputable from recorded fields, and the
    # run must carry its execution condition (CPU/fp32) explicitly.
    ref_ok_recomputed = recomputed_cand >= recomputed_base
    checks.add("ref-prefix accept recomputes from recorded token ids",
               bool(gate["accept"]) == ref_ok_recomputed
               and gate["candidate_prefix_matches"] == recomputed_cand
               and gate["baseline_prefix_matches"] == recomputed_base,
               f"accept={gate['accept']} recomputed_ok={ref_ok_recomputed}")
    conditions = artifact.get("conditions") or {}
    config = artifact.get("config") or {}
    provenance = artifact.get("provenance") or {}
    contract = artifact.get("online_contract") or {}
    checks.add("CPU condition recorded in conditions/config/provenance",
               conditions.get("device") == "cpu"
               and conditions.get("dtype") == "float32"
               and config.get("device") == "cpu"
               and config.get("dtype") == "float32"
               and provenance.get("device_type") == "cpu"
               and provenance.get("dtype") == "float32"
               and provenance.get("cuda_initialized") is False,
               f"conditions={ {k: conditions.get(k) for k in ('device','dtype')} } "
               f"prov.cuda_initialized={provenance.get('cuda_initialized')}")
    checks.add("online_contract lists the gate signals as label-free",
               contract.get("label_reads") is False
               and contract.get("gate_uses_scores") is False
               and contract.get("gate_signals") == ["prefix_agreement"]
               and contract.get("accept_mode") == "ref-prefix",
               f"gate_signals={contract.get('gate_signals')} "
               f"accept_mode={contract.get('accept_mode')}")
    replay_iter = (row["arms"] or {}).get("replay_iter") or {}
    plan_pool = row.get("plan_pool_sha256") or {}
    checks.add("plan pool signature recorded (round1/combined, 64 hex chars)",
               isinstance(plan_pool.get("round1"), str)
               and isinstance(plan_pool.get("combined"), str)
               and len(plan_pool["round1"]) == 64 and len(plan_pool["combined"]) == 64,
               f"round1?.len = {len(plan_pool.get('round1') or '')}")
    checks.add("gate run used no round-2 (requested=0)",
               replay_iter.get("n_plans") == 0
               and replay_iter.get("requested_plans") == 0,
               f"n_plans={replay_iter.get('n_plans')} "
               f"requested={replay_iter.get('requested_plans')}")
    checks.add("gate run keeps decode counts and width invariants",
               row["decode_counts"]["attention"] == 1
               and row["decode_counts"]["random"] == 1
               and row["decode_counts"]["c1"] == 1
               and row["width_assertion"].get("all_768") is True
               and row["qcc"]["kept_slots"] == 768,
               f"decode_counts={row['decode_counts']} "
               f"widths={row['width_assertion'].get('all_768')}")


def _self_test_reject_e2e_checks(artifact: dict, checks: _Checks) -> None:
    """End-to-end REJECT branch: replay-ratio beta < 0 can never accept."""
    rows = artifact.get("rows") or []
    checks.add("replay-ratio REJECT run produced a row", len(rows) == 1,
               f"rows={len(rows)}")
    if not rows:
        return
    row = rows[0]
    gate = (row.get("arms") or {}).get("c1_gate") or {}
    c1_arm = (row.get("arms") or {}).get("c1") or {}
    acceptance = row.get("acceptance") or {}
    checks.add("replay-ratio gate REJECT e2e returns the baseline answer",
               gate.get("applied") is True and gate.get("accept") is False
               and gate.get("source") == "baseline"
               and c1_arm.get("source") == "baseline"
               and c1_arm.get("prediction") == row["qcc"]["prediction"]
               and c1_arm.get("score") == row["qcc"]["score"]
               and acceptance.get("accept") is False
               and acceptance.get("source") == "baseline",
               f"accept={gate.get('accept')} source={c1_arm.get('source')} "
               f"prediction={c1_arm.get('prediction')!r}")
    inputs = gate.get("decision_inputs") or {}
    replay_ok = (inputs.get("d_c1") is not None and inputs.get("d0") is not None
                 and inputs.get("beta") is not None
                 and float(inputs["d_c1"]) <= float(inputs["beta"]) * float(inputs["d0"]))
    checks.add("replay-ratio accept recomputes from recorded decision inputs",
               bool(gate["accept"]) == replay_ok,
               f"accept={gate['accept']} recomputed_ok={replay_ok} inputs={inputs}")
    contract = artifact.get("online_contract") or {}
    checks.add("replay-ratio run declares only the replay-ratio gate signal",
               contract.get("gate_signals") == ["replay_ratio"]
               and contract.get("gate_label_free") is True
               and contract.get("gate_uses_scores") is False,
               f"gate_signals={contract.get('gate_signals')}")


def self_test_main(args) -> int:
    force_deterministic_math()
    device = torch.device("cpu")
    # Self-test uses the real pipeline at the real 768-slot width on a tiny random
    # model and a synthetic prompt; K is reduced to keep the CPU run short, and the
    # oracle is forced on so its branch is exercised.
    args.plans = 32
    args.replay_chunk = 32
    args.replay_round2_plans = 32
    args.oracle = True
    args.oracle_decodes = 8
    args.max_new = 8 if args.max_new is None else int(args.max_new)
    args.resume = False
    args.limit = 1
    args.tasks = ["dummy"]
    args.label = "self-test-tiny-random"
    args.model = "tiny-random-char-model"
    args.dtype = "float32"
    args.device = "cpu"
    args._is_self_test = True
    config = build_retention_config(args)
    model = tiny_model_cpu()
    tokenizer = CharTokenizer()
    prompt = self_test_prompt()
    record = {"dataset": "dummy", "_id": "self-test-0", "length": len(prompt),
              "answers": ["47"]}
    records = [record]
    eos_ids: set[int] = set()
    forward_kwargs = harness.forward_kwargs_of(model)
    out_dir = Path(tempfile.mkdtemp(prefix="c1_self_test_"))
    out_path = out_dir / "c1_self_test.json"
    progress_path = out_dir / "c1_self_test.json.progress.jsonl"

    def score_fn(task, text, record):
        return max((lbm.qa_f1_score(text, gt) for gt in record.get("answers", [])), default=0.0)

    checks = _Checks()
    print("=" * 78)
    print("C1 SELF-TEST (tiny RANDOM model, CPU: shapes/semantics/audit only, NOT evidence)")
    print("=" * 78)
    print(f"[model] layers={model.config.num_hidden_layers} "
          f"q_heads={model.config.num_attention_heads} "
          f"kv_heads={model.config.num_key_value_heads} "
          f"head_dim={model.config.head_dim} dtype={args.dtype}")
    print(f"[config] budget={config.budget}+{config.effective_lex_cap}="
          f"{config.target_slots} slots, recent_window={config.recent_window}, "
          f"obs={config.observation_window}, dilate={config.dilate}, pool={config.pool}, "
          f"policy={config.policy}")
    print(f"[prompt] chars/tokens={len(prompt)}  plans={args.plans} "
          f"round2={args.replay_round2_plans} replay_suffix={args.replay_suffix} "
          f"replay_prefix={args.replay_prefix} max_new={args.max_new}")

    _self_test_logits_keep_check(model, tokenizer, config, device, checks)
    _self_test_round2_capacity_check(config, device, checks)
    summary = run_suite(model, tokenizer, args, config, device, out_path, progress_path,
                        records, templates=None, maxlens={"dummy": args.max_new},
                        use_chat_template=False, eos_ids=eos_ids,
                        forward_kwargs=forward_kwargs, score_fn=score_fn,
                        is_self_test=True, oracle_force=True, tasks=["dummy"])
    artifact = json.loads(out_path.read_text(encoding="utf-8"))
    args.resume = True
    resumed = run_suite(model, tokenizer, args, config, device, out_path,
                        progress_path, records, templates=None,
                        maxlens={"dummy": args.max_new}, use_chat_template=False,
                        eos_ids=eos_ids, forward_kwargs=forward_kwargs,
                        score_fn=score_fn, is_self_test=True,
                        oracle_force=True, tasks=["dummy"])
    artifact_resumed = json.loads(out_path.read_text(encoding="utf-8"))
    progress_lines = [json.loads(line) for line in
                      progress_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    checks.add("--resume skips completed rows and dedupes progress",
               resumed.get("rows") == 1 and len(artifact_resumed["rows"]) == 1
               and len(progress_lines) == 1,
               f"resume_summary_rows={resumed.get('rows')} "
               f"artifact_rows={len(artifact_resumed['rows'])} "
               f"progress_lines={len(progress_lines)}")
    artifact = artifact_resumed
    self_test_checks(artifact, progress_path, args, config, model, tokenizer,
                     device, checks)

    # ---- deterministic plan generation / selection ----
    _self_test_plan_generation_checks(checks)
    _self_test_plan_tiebreak_checks(checks)
    # ---- acceptance gate: unit branches + end-to-end wiring (round-2 disabled) ----
    _self_test_accept_gate_checks(checks)
    args.resume = False
    args.accept_mode = "ref-prefix"
    args.ref_tokens = 4
    args.replay_round2_plans = 0
    gate_dir = out_dir / "ref_prefix"
    gate_out = gate_dir / "c1_self_test_ref_prefix.json"
    gate_progress = gate_dir / "c1_self_test_ref_prefix.json.progress.jsonl"
    run_suite(model, tokenizer, args, config, device, gate_out, gate_progress,
              records, templates=None, maxlens={"dummy": args.max_new},
              use_chat_template=False, eos_ids=eos_ids,
              forward_kwargs=forward_kwargs, score_fn=score_fn,
              is_self_test=True, oracle_force=True, tasks=["dummy"])
    gate_artifact = json.loads(gate_out.read_text(encoding="utf-8"))
    _self_test_accept_e2e_checks(gate_artifact, args, checks)
    _self_test_plan_pool_consistency(artifact, gate_artifact, checks,
                                     "baseline vs ref-prefix run")
    # force the reject branch end-to-end: beta < 0 can never satisfy d_c1 <= beta*d0
    args.accept_mode = "replay-ratio"
    args.replay_ratio_beta = -1.0
    reject_out = gate_dir / "c1_self_test_reject.json"
    reject_progress = gate_dir / "c1_self_test_reject.json.progress.jsonl"
    run_suite(model, tokenizer, args, config, device, reject_out, reject_progress,
              records, templates=None, maxlens={"dummy": args.max_new},
              use_chat_template=False, eos_ids=eos_ids,
              forward_kwargs=forward_kwargs, score_fn=score_fn,
              is_self_test=True, oracle_force=True, tasks=["dummy"])
    reject_artifact = json.loads(reject_out.read_text(encoding="utf-8"))
    _self_test_reject_e2e_checks(reject_artifact, checks)
    args.accept_mode = "none"
    args.replay_ratio_beta = 0.6

    # ---- candidate-mode multi + swap-only control arm (round-2 disabled) --------
    args.candidate_mode = "multi"
    args.swap_only_arm = True
    args.swap_only_pick = "random"
    args.accept_mode = "ref-prefix"
    args.plans = 24
    multi_out = gate_dir / "c1_self_test_multi.json"
    multi_progress = gate_dir / "c1_self_test_multi.json.progress.jsonl"
    run_suite(model, tokenizer, args, config, device, multi_out, multi_progress,
              records, templates=None, maxlens={"dummy": args.max_new},
              use_chat_template=False, eos_ids=eos_ids,
              forward_kwargs=forward_kwargs, score_fn=score_fn,
              is_self_test=True, oracle_force=True, tasks=["dummy"])
    multi_artifact = json.loads(multi_out.read_text(encoding="utf-8"))
    _self_test_multi_candidate_checks(multi_artifact, args, checks)
    _self_test_swap_only_checks(multi_artifact, args, checks)
    # default path must keep the historical single-candidate, no-swap-only shape
    base_row = artifact["rows"][0]
    checks.add("default run keeps the historical row shape (single candidates)",
               "candidate_pool" not in base_row
               and "combo" not in (base_row.get("plan_pool_sha256") or {})
               and "swap_only" not in (base_row.get("arms") or {})
               and "swap_only" not in (base_row.get("decode_counts") or {}),
               f"candidate_pool_present={'candidate_pool' in base_row} "
               f"plan_pool_keys={sorted(base_row.get('plan_pool_sha256') or {})} "
               f"arms={sorted((base_row.get('arms') or {}))}")
    args.candidate_mode = "single"
    args.swap_only_arm = False
    args.swap_only_pick = "random"
    args.accept_mode = "none"
    args.plans = 32
    checks.add("CPU path does not initialise CUDA",
               not torch.cuda.is_initialized(),
               f"torch.cuda.is_initialized()={torch.cuda.is_initialized()}, "
               f"device={device}")
    print("=" * 78)
    print(json.dumps({
        "schema": artifact["schema"],
        "protocol_version": artifact["protocol_version"],
        "rows": len(artifact["rows"]),
        "self_test_dir": str(out_dir),
        "out": str(out_path),
        "progress": str(progress_path),
        "checks": [{"name": row["name"], "ok": row["ok"]} for row in checks.rows],
        "summary": {key: value for key, value in summary.items()
                    if key in ("rows", "P1_rows", "mean_full_score", "mean_qcc_score",
                               "mean_c1_score")},
    }, indent=1))
    print("=" * 78)
    if not checks.all_ok:
        failed = [row["name"] for row in checks.rows if not row["ok"]]
        print(f"SELF-TEST FAILED: {len(failed)} CHECK(s) false: {failed}")
        return 1
    print(f"SELF-TEST PASSED: {len(checks.rows)} CHECK rows true")
    return 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="C1: same-budget page swap + cross-layer causal suffix replay",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--model", default=None, help="model directory / HF id")
    parser.add_argument("--label", default=None,
                        help="artifact label; defaults to the model directory name")
    parser.add_argument("--tasks", nargs="*", default=None,
                        help=f"LongBench tasks (default: {DEFAULT_TASKS})")
    parser.add_argument("--limit", type=int, default=None, help="records per task")
    parser.add_argument("--budget", type=int, default=768,
                        help="TOTAL matched retained width (attn + anchors)")
    parser.add_argument("--attn-budget", type=int, default=256,
                        help="RetentionConfig.budget / attention channel width")
    parser.add_argument("--lex-cap", type=int, default=512, help="anchor channel width")
    parser.add_argument("--obs", type=int, default=64, help="observation_window")
    parser.add_argument("--nsink", type=int, default=4, help="attention_sinks")
    parser.add_argument("--recent-fraction", type=float, default=None,
                        help="override recent_fraction (default 0.25)")
    parser.add_argument("--dilate", type=int, default=9)
    parser.add_argument("--pool", type=int, default=7)
    parser.add_argument("--hops", type=int, default=6,
                        help="RetentionConfig.chain_hops of the QCC baseline; harness "
                             "bounded arm passes --hops 6 and lexical_anchors follows "
                             "second-hop chain anchors, so this must match for "
                             "--validate parity")
    parser.add_argument("--scoring", default="last", choices=("last", "mean", "max"))
    parser.add_argument("--qcc-policy", default="observation",
                        choices=("observation", "blend"),
                        help="C1 baseline compiler; observation is the paper baseline "
                             "and ~10x cheaper than the shipped blend_lex")
    parser.add_argument("--accept-mode", default="none",
                        choices=("none", "replay-ratio", "ref-prefix", "combined"),
                        help="label-free acceptance gate for the C1 arm: none (old "
                             "behaviour), replay-ratio (d_c1 <= beta*d0), ref-prefix "
                             "(candidate prefix agreement vs the Full-KV reference "
                             "prefix >= baseline's), combined (both)")
    parser.add_argument("--replay-ratio-beta", type=float, default=0.6,
                        help="beta of the replay-ratio acceptance gate")
    parser.add_argument("--ref-tokens", type=int, default=4,
                        help="h: number of Full-KV generated tokens used as the "
                             "reference prefix for the ref-prefix acceptance gate")
    parser.add_argument("--plan-tie-epsilon", type=float, default=1e-6,
                        help="deterministic candidate selection: plans whose d_out is "
                             "within this tolerance of the row minimum are tied and the "
                             "smallest plan_id wins (0 = historical strict argmin)")
    parser.add_argument("--plan-tie-epsilon-mode", default="abs",
                        choices=("abs", "rel"),
                        help="abs: tolerance = epsilon; rel: epsilon*max(1,|best_d_out|)")
    parser.add_argument("--candidate-mode", default="single",
                        choices=("single", "multi"),
                        help="single = K one-page swap plans (historical); multi = add "
                             "deterministically enumerated two-page combos (K further "
                             "candidates, two swaps in the same 768-slot state)")
    parser.add_argument("--swap-only-arm", action="store_true",
                        help="add the same-compute simple page-swap control arm (no "
                             "replay-based selection; one seeded page swap, same "
                             "ref-prefix acceptance gate and one answer decode)")
    parser.add_argument("--swap-only-pick", default="random",
                        choices=("random", "attention"),
                        help="how the swap-only arm picks its single page")
    parser.add_argument("--page-score-quantum", type=float, default=1e-6,
                        help="deterministic page ranking: window scores are quantised to "
                             "this grid and ties break on the lower start index, so GPU "
                             "reduction-order noise (~1e-7) cannot change the plan pool; "
                             "raise it if a dual-process check still shows plan diffs")
    parser.add_argument("--score-dtype", default="cache", choices=("cache", "float32"),
                        help="precision of the candidate-page ranking signal: cache = "
                             "CPU float64 aggregate (deterministic default), float32 = "
                             "CPU float32 aggregate (recorded in the artifact)")
    parser.add_argument("--replay-dtype", default="cache", choices=("cache", "float32"),
                        help="dtype of the replay forward used for d_out: cache keeps the "
                             "model/cache dtype (old behaviour); float32 casts the model + "
                             "gathered replay KV to fp32 for the d0/d_c1 computation only "
                             "(answer decoding stays cache dtype)")
    parser.add_argument("--max-input-tokens", type=int, default=32768)
    parser.add_argument("--truncation", default="head_tail", choices=("head_tail", "skip"))
    parser.add_argument("--chat-template", default="auto", choices=("auto", "on", "off"))
    parser.add_argument("--prefill-chunk", type=int, default=8192)
    parser.add_argument("--key-chunk", type=int, default=4096)
    parser.add_argument("--replay-suffix", type=int, default=32,
                        help="r: prompt suffix tokens re-encoded through candidate history")
    parser.add_argument("--replay-prefix", type=int, default=16,
                        help="h: Full-KV reference tokens teacher-forced for d_out")
    parser.add_argument("--plans", type=int, default=120, help="round-1 candidate plans K")
    parser.add_argument("--plan-page-sizes", nargs="+", type=int, default=[16, 32, 64, 128])
    parser.add_argument("--replay-round2-plans", type=int, default=32,
                        help="round-2 proposals; adds replay forwards, not decodes")
    parser.add_argument("--replay-chunk", type=int, default=32,
                        help="candidate batch per replay forward (memory bound)")
    parser.add_argument("--max-new", type=int, default=None,
                        help="greedy decode length; default: official dataset2maxlen")
    parser.add_argument("--cache-dir", default=None,
                        help="LongBench cache dir; default $QCC_LONGBENCH_DIR")
    parser.add_argument("--out", default=None, help="artifact JSON path")
    parser.add_argument("--progress", default=None,
                        help="progress JSONL (default <out>.progress.jsonl)")
    parser.add_argument("--resume", action="store_true",
                        help="resume from a partial artifact, dedupe progress lines")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--checkpoint-every", type=int, default=20,
                        help="write a partial artifact every N rows (0 disables)")
    parser.add_argument("--oracle", action="store_true",
                        help="diagnostic oracle upper bound on P1 rows (labels read only "
                             "after every arm record is fixed; off by default)")
    parser.add_argument("--oracle-decodes", type=int, default=8)
    parser.add_argument("--validate", default=None,
                        help="harness qcc-longbench-retention-v1 artifact (arms full+bounded) "
                             "to compare line by line")
    parser.add_argument("--validate-limit", type=int, default=20)
    parser.add_argument("--self-test", action="store_true",
                        help="tiny random model + synthetic prompt on CPU")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bfloat16",
                        choices=("bfloat16", "float16", "float32"))
    parser.add_argument("--attn-impl", default="sdpa")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--tiny-random-model", action="store_true",
                        help="real data + tiny random weights (smoke only, never evidence)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.device == "cpu" and args.dtype != "float32":
        # bf16/fp16 CPU matmuls are slow (and some ops are unsupported); the CPU path
        # is specified as float32.
        print(f"[c1] --device cpu -> forcing --dtype float32 (requested {args.dtype})",
              flush=True)
        args.dtype = "float32"
    if int(args.ref_tokens) < 0:
        parser.error("--ref-tokens must be >= 0")
    if int(args.budget) != int(args.attn_budget) + int(args.lex_cap):
        parser.error(f"--budget must equal --attn-budget + --lex-cap "
                     f"({args.attn_budget}+{args.lex_cap})")
    if args.replay_chunk < 1:
        parser.error("--replay-chunk must be >= 1")
    if not args.self_test and not args.validate and not args.out:
        parser.error("--out is required")
    if args.validate and not Path(args.validate).exists():
        parser.error(f"--validate file not found: {args.validate}")
    if args.progress is None and args.out:
        args.progress = str(args.out) + ".progress.jsonl"
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return self_test_main(args)
    force_deterministic_math()
    if args.label is None and args.model:
        args.label = Path(str(args.model)).name
    if args.label is None:
        args.label = "c1"

    if args.validate:
        return validate_main(args)

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but torch.cuda.is_available() is False")
    config = build_retention_config(args)
    model, tokenizer = load_model_and_tokenizer(args)
    use_chat_template = resolve_use_chat_template(args, tokenizer)
    tasks, manifest, templates, maxlens, records = load_dataset(args)
    mapping = lbm.load_dataset2metric(args.cache_dir)
    eos_ids = harness.eos_token_ids(model)
    forward_kwargs = harness.forward_kwargs_of(model)
    score_fn = lambda task, text, record: lbm.score_record(task, text, record, mapping)  # noqa: E731
    print(f"[c1] model={args.model} label={args.label} device={device} "
          f"tasks={tasks} limit={args.limit} records={len(records)} "
          f"qcc_policy={args.qcc_policy} budget={args.budget} "
          f"(attn={config.budget} anchors={config.effective_lex_cap}) "
          f"probe={manifest['total_records']} total cached records", flush=True)
    print(f"[c1] chat_template={args.chat_template} -> "
          f"{'APPLIED' if use_chat_template else 'raw text'}; "
          f"forward_kwargs={forward_kwargs}; eos={sorted(eos_ids)}", flush=True)
    out_path = Path(args.out)
    progress_path = Path(args.progress)
    run_suite(model, tokenizer, args, config, device, out_path, progress_path,
              records, templates, maxlens, use_chat_template, eos_ids,
              forward_kwargs, score_fn, tasks=tasks)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
