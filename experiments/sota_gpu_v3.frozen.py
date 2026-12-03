#!/usr/bin/env python3
"""SOTA GPU multi-arm comparison: QCC-768+gate vs 2024-2026 KV selectors, one prompt.

Minimal, single-file GPU driver for a same-condition comparison of ~10 arms.  It does
NOT modify the frozen C1 script, ``benchmarks/`` or ``qcc_transformer/``: the C1
compiler/replay/acceptance-gate pieces are **imported** and the published selectors are
called through their existing APIs.

Arms (``--arms``)
-----------------
  full              Full-KV chunked prefill + exact decode (upper bound)
  qcc768_static     observation-only QCC compile at the matched 768-slot state
                    (budget=256 attention + lex_cap=512 anchors, lex_cap_auto=False);
                    the baseline the ref-prefix gate compares against
  qcc768_gate       QCC-768 + C1 same-budget page swap selected by replay d_out and
                    passed through the **ref-prefix acceptance gate** (label-free:
                    reference = the first h Full-KV generated tokens).  The gated
                    answer (candidate if accepted, static QCC otherwise) is the arm.
  qcc3072           QCC at 3072 slots (attn=1536 + anchors=1536, dilate=1), optional
  snapkv768         faithful SnapKV reference (capacity per query head = 768, expanded
                    GQA layout -> physical bytes are larger than the native state)
  pyramid768        PyramidKV via ``benchmark_bounded_decode_frontier.build_idxs``
  adakev            kv_methods_ext Ada-KV selector
  headkv            kv_methods_ext HeadKV selector
  cake              kv_methods_ext CAKE selector
  rocketkv          kv_methods_ext RocketKV selector
  duoattention      kv_methods_ext DuoAttention selector

All selector arms consume the SAME one shared prefill cache and the same observation
scores; the arms that take a lexical-anchor channel receive the same QCC-512 anchors and
the artifact records whether the anchors were actually consumed (PyramidKV's published
rule has no anchor channel -> ``anchors_consumed=false`` is recorded verbatim).  Every
arm records score/prediction, kept slots, logical distinct slots, physical KV payload
bytes, layout, compile/decode time and method provenance; the analysis block reports
the same-budget table, paired arm-vs-gated-QCC diffs with bootstrap 95% CIs, P1
rescue/harm rates and the (task, id) overlap with the existing CPU tables
(``artifacts/CPU_BYTE_FAIR/sota_eq|sota_fix``).

Run (GPU, cwd=fixed-bench; QCC_PY from env.sh)::

    $QCC_PY experiments/sota_gpu.py --model ../cache/models/Llama-3.2-1B-Instruct \\
      --label sota_gpu_1b --tasks hotpotqa 2wikimqa qasper narrativeqa --limit 50 \\
      --budget 768 --attn-budget 256 --lex-cap 512 --obs 64 --nsink 4 --dilate 9 \\
      --pool 7 --scoring last --max-input-tokens 32768 --truncation head_tail \\
      --prefill-chunk 8192 --key-chunk 4096 --replay-suffix 32 --replay-prefix 16 \\
      --accept-mode ref-prefix --ref-tokens 4 --plans 120 --replay-chunk 32 \\
      --arms full qcc768_static qcc768_gate snapkv768 pyramid768 adakev headkv cake \\
             rocketkv duoattention --qcc3072 \\
      --cache-dir ../cache/longbench --device cuda --dtype bfloat16 \\
      --out ../c1/out/sota_gpu_1b.json

Local CPU self-test (tiny random model, synthetic prompt, no dataset/GPU)::

    python3 experiments/sota_gpu.py --self-test

Expected 1B GPU cost for the command above (4 tasks x 50 = 200 rows, 32K limit, 11 arms):
single row ~2.5-4.5 s (prefill 0.6 s + full/QCC decodes + one replay batch + one decode
per selector; SnapKV pays its own 0.68 s prefill; QCC-3072 adds a 3072-slot decode) ->
**~10-20 min wall** plus model load.  Memory ~10-12 GiB bf16 on the 24 GiB card.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import random
import socket
import sys
import tempfile
import time
import traceback
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import torch

SCRIPT_PATH = Path(__file__).resolve()
REPO_ROOT = SCRIPT_PATH.parents[1]
BENCH_DIR = REPO_ROOT / "benchmarks"
EXPERIMENTS_DIR = REPO_ROOT / "experiments"
for _entry in (str(REPO_ROOT), str(BENCH_DIR), str(EXPERIMENTS_DIR)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import benchmark_retention_longbench as harness  # noqa: E402
import benchmark_bounded_decode_frontier as frontier  # noqa: E402
import kv_methods_ext as ext  # noqa: E402
import longbench_data as lbd  # noqa: E402
import longbench_metrics as lbm  # noqa: E402
import snapkv_reference as snapkv_ref  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from qcc_transformer.retention import (  # noqa: E402
    RetentionConfig,
    _forced_positions,
    _transform,
    fixed_rope_length,
    lexical_anchors,
    observation_scores,
    prefill_capture,
    select_indices,
)
from qcc_transformer.retention_blend import (  # noqa: E402
    blend_scores,
    prefill_with_mass,
)
from qcc_transformer.mass import blend_rank  # noqa: E402


def _load_c1lib():
    """Import the frozen C1 script as a library (never modifies it)."""
    for name in ("c1_swap_replay", "c1_swap_replay.frozen"):
        try:
            spec = importlib.util.find_spec(name)
            if spec is not None and spec.loader is not None:
                module = importlib.util.module_from_spec(spec)
                sys.modules[name] = module
                spec.loader.exec_module(module)
                return module
        except Exception:  # pragma: no cover - fall through to the path loader
            continue
    frozen = EXPERIMENTS_DIR / "c1_swap_replay.frozen.py"
    live = EXPERIMENTS_DIR / "c1_swap_replay.py"
    path = frozen if frozen.exists() else live
    spec = importlib.util.spec_from_file_location("c1_swap_replay_frozen", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


c1lib = _load_c1lib()

SCHEMA = "sota-gpu-bench-v1"
CONDITIONS_BASE = {"padding": 1.0, "truncation": "head_tail", "chat_template": "auto"}

DEFAULT_ARMS = [
    "full", "qcc768_static", "qcc768_gate",
    "static_qcc_prefix", "snapkv_gqa", "snapkv_gqa_prefix", "snapkv192",
    "snapkv768", "snapkv_prefix",
    "pyramid768", "adakev", "headkv", "cake", "rocketkv", "duoattention",
]
SELECTOR_ARMS = {
    "adakev": "Ada-KV", "headkv": "HeadKV", "cake": "CAKE",
    "rocketkv": "RocketKV", "duoattention": "DuoAttention",
}


# --------------------------------------------------------------------------- #
# small utilities (kept local so the frozen modules are untouched)
# --------------------------------------------------------------------------- #
def force_deterministic_math() -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:  # pragma: no cover - old torch
        pass
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


class Timer:
    def __init__(self, device):
        self.device = device
        self.t = time.time()

    def stop(self) -> float:
        _sync(self.device)
        dt = time.time() - self.t
        self.t = time.time()
        return round(dt, 4)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def stable_split(task: str, request_id) -> str:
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


def _f(x):
    try:
        value = float(x)
    except (TypeError, ValueError):
        return None
    if math.isnan(value) or math.isinf(value):
        return None
    return round(value, 6)


def _decode(tokenizer, tokens) -> str:
    return tokenizer.decode(tokens, skip_special_tokens=True).strip()


def _kv_bytes(cache) -> int:
    total = 0
    for layer in cache.layers:
        total += int(layer.keys.numel() * layer.keys.element_size())
        total += int(layer.values.numel() * layer.values.element_size())
    return total


def _cache_geometry(cache):
    layer = cache.layers[0]
    return int(layer.keys.shape[1]), int(layer.keys.shape[2]), int(layer.keys.shape[-1])


def _native_logical_bytes(n_layers: int, kv_heads: int, distinct_slots: int,
                          head_dim: int, item_bytes: int) -> int:
    return int(2 * n_layers * kv_heads * distinct_slots * head_dim * item_bytes)


def _bootstrap_ci(values, reps: int = 10000, seed: int = 1234):
    if len(values) < 2:
        return None
    arr = torch.tensor([float(v) for v in values], dtype=torch.float64)
    gen = torch.Generator().manual_seed(int(seed))
    means = []
    n = arr.numel()
    for _ in range(int(reps)):
        index = torch.randint(0, n, (n,), generator=gen)
        means.append(float(arr[index].mean()))
    means.sort()
    lo = means[int(0.025 * len(means))]
    hi = means[max(0, int(0.975 * len(means)) - 1)]
    return [round(lo, 6), round(hi, 6)]


def collect_provenance(model, device, args) -> dict:
    import transformers

    hashed = {}
    for rel in ("experiments/sota_gpu.py", "experiments/c1_swap_replay.py",
                "benchmarks/kv_methods_ext.py", "benchmarks/snapkv_reference.py",
                "benchmarks/benchmark_bounded_decode_frontier.py",
                "qcc_transformer/retention.py"):
        path = REPO_ROOT / rel
        hashed[rel] = sha256_file(path) if path.exists() else None
    return {
        "code_sha256": hashed["experiments/sota_gpu.py"],
        "source_sha256": hashed,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "python_version": sys.version.split()[0],
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "hostname": socket.gethostname(),
        "device": str(device),
        "device_type": str(device.type),
        "dtype": str(args.dtype),
        "gpu_name": (torch.cuda.get_device_name(device)
                     if device.type == "cuda" and torch.cuda.is_available() else None),
        "cuda_initialized": bool(torch.cuda.is_initialized()),
        "argv": list(sys.argv),
        "cwd": os.getcwd(),
    }


# --------------------------------------------------------------------------- #
# model / data / config
# --------------------------------------------------------------------------- #
def load_model_and_tokenizer(args):
    from qcc_transformer.hf_loading import _ensure_remote_code_compat, load_hf_causal_lm

    if args.trust_remote_code:
        _ensure_remote_code_compat()
    tokenizer = AutoTokenizer.from_pretrained(args.model,
                                              trust_remote_code=args.trust_remote_code)
    if args.tiny_random_model:
        from transformers import LlamaConfig, LlamaForCausalLM
        config = LlamaConfig(vocab_size=len(tokenizer), hidden_size=64,
                             intermediate_size=128, num_hidden_layers=2,
                             num_attention_heads=4, num_key_value_heads=2,
                             max_position_embeddings=4096)
        model = LlamaForCausalLM(config)
        if str(args.device).startswith("cuda"):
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


def build_configs(args):
    common = dict(
        lex_cap_auto=False,
        observation_window=int(args.obs),
        attention_sinks=int(args.nsink),
        recent_fraction=0.25,
        pool=int(args.pool),
        scoring=str(args.scoring),
        prefill_chunk=int(args.prefill_chunk),
        key_chunk=int(args.key_chunk),
        policy="observation",
    )
    cfg768 = RetentionConfig(budget=int(args.attn_budget),
                             lex_cap=int(args.lex_cap),
                             dilate=int(args.dilate), **common)
    if int(cfg768.target_slots) != int(args.budget):
        raise SystemExit(f"--budget {args.budget} != attn+lex {cfg768.target_slots}")
    qcc3072 = None
    if args.qcc3072:
        total = int(args.qcc3072_budget)
        qcc3072 = RetentionConfig(budget=total // 2, lex_cap=total // 2,
                                  dilate=1, **common)
    return cfg768, qcc3072


def load_dataset(args):
    tasks = list(args.tasks) if args.tasks else ["hotpotqa", "2wikimqa", "qasper",
                                                 "narrativeqa"]
    manifest = lbd.ensure_dataset(args.cache_dir, tasks=tasks, verbose=True)
    templates = lbd.load_prompt_templates(args.cache_dir)
    maxlens = lbd.load_max_lengths(args.cache_dir)
    records = lbd.load_records(tasks, args.cache_dir, limit=args.limit,
                               auto_download=False, verbose=True)
    return tasks, manifest, templates, maxlens, records


# --------------------------------------------------------------------------- #
# per-row shared prefill / decode helpers
# --------------------------------------------------------------------------- #
def _prepare_ids(tokenizer, record, templates, use_chat_template, args, cfg):
    """Harness-compatible prompt construction; returns ctx dict or None if skipped."""
    prompt_text, ids = harness.prompt_and_ids(
        tokenizer, lbd.build_prompt(record, templates), use_chat_template)
    before = int(ids.shape[1])
    truncated = False
    if args.max_input_tokens is not None and before > args.max_input_tokens:
        if args.truncation == "skip":
            return None, {"reason": "prompt_tokens_over_max_input_tokens",
                          "prompt_tokens": before}
        ids, _ = harness.truncate_ids(ids, args.max_input_tokens)
        if cfg.lex_cap > 0:
            try:
                prompt_text = harness.truncated_anchor_prompt(tokenizer, ids)
            except ValueError as exc:
                return None, {"reason": "truncated_prompt_not_retokenizable",
                              "detail": str(exc)}
        else:
            prompt_text = tokenizer.decode(ids[0].tolist(), skip_special_tokens=False)
        truncated = True
    hashes = harness.prompt_hashes(prompt_text, ids)
    return {
        "prompt_text": prompt_text, "ids": ids,
        "prompt_tokens": int(ids.shape[1]), "prompt_tokens_before": before,
        "truncated": bool(truncated), "hashes": hashes,
    }, None


@torch.no_grad()
def _decode_native(model, cache, first_logits, length, max_new, eos_ids, fw):
    tokens, _ = c1lib.greedy_collect(model, cache, first_logits, length, max_new,
                                    eos_ids, fw, collect=0)
    return tokens


def _gather_native_cache(full_cache, indices_layers, length, device):
    rows = []
    for index in indices_layers:
        if index.dim() == 2:
            index = index.unsqueeze(0)
        rows.append(index.to(device).long())
    return c1lib.gather_cache(full_cache, rows, length, device)


# --------------------------------------------------------------------------- #
# GQA-aware SnapKV selector (native KV heads, query-head importance aggregated)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def snapkv_gqa_indices(model, captured, cache, length: int, *, capacity: int,
                       window: int = 32, kernel: int = 5, pooling: str = "avgpool",
                       aggregate: str = "mean"):
    """SnapKV scoring aggregated to KV heads; one retained index row per native head.

    Upstream SnapKV expands the native KV heads to query heads and selects per query
    head, which multiplies the physical cache (1B: 4x).  This selector keeps the same
    SnapKV recipe (last ``window`` observation queries, kernel-``kernel`` pooling of
    the attention mass over keys, top-k past the recent window) but averages/sums the
    per-query-head importance **within each GQA group** before top-k, and stores the
    result against the *native* KV head.  Same slot budget as QCC at 1B 768 slots,
    without duplicated layout.
    """
    config, layers = snapkv_ref._supported_model(model)
    query_heads = int(config.num_attention_heads)
    native_heads = int(cache.layers[0].keys.shape[1])
    if query_heads % native_heads:
        raise ValueError("query heads must be a multiple of KV heads")
    group = query_heads // native_heads
    out = []
    for layer_idx, layer in enumerate(layers):
        attn = layer.self_attn
        head_dim = snapkv_ref._head_dim(model, attn)
        scale = float(getattr(attn, "scaling", head_dim ** -0.5))
        hidden = captured[layer_idx]
        n_obs = int(hidden.shape[1])
        query = snapkv_ref._query_states(attn, hidden[0], query_heads, head_dim)
        positions = torch.arange(length - n_obs, length, device=hidden.device)
        cos, sin = snapkv_ref._cos_sin(model, attn, hidden, positions)
        query = snapkv_ref._apply_rope(query, cos, sin)          # [hq, n_obs, d]
        # the shared Full-KV cache may already hold decoded tokens: score only the prompt
        keys = cache.layers[layer_idx].keys[0, :, :length]       # [hkv, L, d]
        last = min(int(window), n_obs)
        q_window = query[:, -last:, :].reshape(native_heads, group, last, head_dim)
        key_positions = torch.arange(length, device=keys.device)
        query_positions = positions[-last:]
        scores = torch.einsum("hgod,hld->hgol", q_window.float(),
                              keys.float()) * scale
        valid = key_positions[None, :] <= query_positions[:, None]      # [last, L]
        scores = scores.masked_fill(~valid[None, None, :, :], float("-inf"))
        weights = torch.softmax(scores, dim=-1)                          # [hkv,g,last,L]
        importance = weights.sum(dim=-2)                                 # [hkv,g,L]
        if str(aggregate) == "sum":
            importance = importance.sum(dim=1)
        elif str(aggregate) == "max":
            importance = importance.max(dim=1).values
        else:
            importance = importance.mean(dim=1)                          # [hkv,L]
        if length >= capacity:
            past = length - min(int(window), length)
            pooled = importance[:, :past]
            if int(kernel) > 1:
                if pooling == "avgpool":
                    pooled = torch.nn.functional.avg_pool1d(
                        pooled.unsqueeze(1), kernel_size=int(kernel),
                        padding=int(kernel) // 2, stride=1).squeeze(1)
                else:
                    pooled = torch.nn.functional.max_pool1d(
                        pooled.unsqueeze(1), kernel_size=int(kernel),
                        padding=int(kernel) // 2, stride=1).squeeze(1)
            n_keep = max(0, int(capacity) - min(int(window), length))
            n_keep = min(n_keep, int(pooled.shape[1]))
            rows = []
            recent = list(range(past, length))
            for head in range(native_heads):
                top = torch.topk(pooled[head], n_keep).indices.tolist()
                rows.append(sorted(set(int(t) for t in top) | set(recent)))
            out.append(torch.tensor(rows, dtype=torch.long, device=keys.device))
        else:
            rows = [list(range(length)) for _ in range(native_heads)]
            out.append(torch.tensor(rows, dtype=torch.long, device=keys.device))
    return out


# --------------------------------------------------------------------------- #
# arm implementations
# --------------------------------------------------------------------------- #
def _arm_record(tokens, text, score, kept, real_slots, physical_bytes, logical_bytes,
                layout, anchors_consumed, compile_s, decode_s, physical_width=None,
                **extra):
    record = {
        "prediction": text,
        "score": _f(score),
        "generated": int(len(tokens)),
        "kept_slots": int(kept),                 # logical retained slots per (layer, head)
        "physical_width": int(physical_width if physical_width is not None else kept),
        "real_slots": _f(real_slots),
        "physical_kv_bytes": int(physical_bytes),
        "logical_kv_bytes": int(logical_bytes),
        "cache_layout": str(layout),
        "anchors_consumed": anchors_consumed,
        "compile_s": _f(compile_s),
        "decode_s": _f(decode_s),
    }
    record.update(extra)
    return record


@torch.no_grad()
def run_row(model, tokenizer, record, row_index, args, cfg768, cfg3072, device,
            templates, maxlens, use_chat_template, eos_ids, fw, mapping):
    task = record.get("dataset")
    ctx, skip = _prepare_ids(tokenizer, record, templates, use_chat_template, args, cfg768)
    if ctx is None:
        print(f"[skip] {task} id={record.get('_id')} reason={skip.get('reason')}", flush=True)
        return None, skip
    if cfg3072 is not None:
        _, skip3072 = _prepare_ids(tokenizer, record, templates, use_chat_template,
                                   args, cfg3072)
        if skip3072 is not None:
            cfg3072 = None  # identical prompt path; only reachable on tokeniser edge
    ids = ctx["ids"].to(device)
    length = int(ids.shape[1])
    max_new = (int(args.max_new) if args.max_new is not None
               else int(maxlens.get(task, 128)))
    row = {
        "row": int(row_index), "task": task, "id": record.get("_id"),
        "split": stable_split(task, record.get("_id")),
        "prompt_sha256": ctx["hashes"]["prompt_sha256"],
        "token_ids_sha256": ctx["hashes"]["token_ids_sha256"],
        "prompt_tokens": length, "prompt_tokens_before": ctx["prompt_tokens_before"],
        "truncated": ctx["truncated"], "official_length": record.get("length"),
        "max_new": int(max_new), "arms": {}, "arm_errors": {},
        "timings_s": {}, "skipped": None,
    }
    timings = row["timings_s"]
    with fixed_rope_length(model, length):
        # ---------------- one shared prefill for every selector arm ------------
        timer = Timer(device)
        mass = None
        if str(args.qcc_blend) != "none":
            full_cache, last_logits, captured, mass = prefill_with_mass(
                model, ids, cfg768)
        else:
            full_cache, last_logits, captured = prefill_capture(
                model, ids, int(cfg768.observation_window),
                int(cfg768.prefill_chunk))
        timings["prefill"] = timer.stop()
        n_layers = len(full_cache.layers)
        kv_heads, _, head_dim = _cache_geometry(full_cache)
        item_bytes = full_cache.layers[0].keys.element_size()
        base_scores = observation_scores(model, captured, full_cache, length, cfg768)
        scores = base_scores
        if mass is not None:
            if str(args.qcc_blend) == "sym":
                # shipped blend_lex path: mass.blend_rank(obs, mass, alpha)
                scores = [blend_rank(observation, accumulated, float(args.blend_alpha))
                          for observation, accumulated in zip(base_scores, mass)]
            else:
                scores = blend_scores(base_scores, mass,
                                      alpha=float(args.blend_alpha),
                                      mode=str(args.qcc_blend))
            row["qcc_selection"] = {
                "blend": str(args.qcc_blend),
                "blend_alpha": float(args.blend_alpha),
                "mass_source": "retention_blend.prefill_with_mass (whole-prompt "
                               "accumulated attention)",
                "scores_blended": True,
                "shipped_path": str(args.qcc_blend) == "sym",
                "note": "sym and mean differ only in API; both are rank blends "
                        "(1-alpha)*rank(obs)+alpha*rank(mass); union takes min rank",
            }
        else:
            row["qcc_selection"] = {
                "blend": "none", "blend_alpha": float(args.blend_alpha),
                "mass_source": None, "scores_blended": False,
                "note": "observation-only QCC selection (historical sota_gpu family)",
            }
        prompt_text = tokenizer.decode(ids[0].tolist(), skip_special_tokens=False)
        anchors = (lexical_anchors(tokenizer, prompt_text, cfg768)
                   if cfg768.lex_cap > 0 else [])
        h_ref = min(int(args.ref_tokens), int(max_new))
        timer = Timer(device)
        full_tokens, full_first_logits = c1lib.greedy_collect(
            model, full_cache, last_logits[0, -1], length, max_new, eos_ids, fw,
            collect=h_ref)
        timings["full_decode"] = timer.stop()
        full_text = _decode(tokenizer, full_tokens)
        full_score = float(lbm.score_record(task, full_text, record, mapping))
        full_bytes = _kv_bytes(full_cache)
        row["arms"]["full"] = _arm_record(
            full_tokens, full_text, full_score, length, length,
            full_bytes, full_bytes, "native_kv_heads", None,
            None, timings["full_decode"],
            method={"implementation": "exact_chunked_full_kv"})
        # Full-KV reference prefix for the acceptance gate (no labels involved)
        ref_prefix_tokens = [int(t) for t in full_tokens[:h_ref]]

        # ---------------- QCC-768 static (baseline of the gate) ---------------
        def qcc_compile_decode(cfg, label):
            needed_anchor = (lexical_anchors(tokenizer, prompt_text, cfg)
                             if cfg.lex_cap > 0 else [])
            timer = Timer(device)
            indices = select_indices(scores, full_cache, length, cfg, needed_anchor)
            target = min(int(cfg.target_slots), length)
            cache = _gather_native_cache(full_cache, indices, length, device)
            kept = int(cache.get_seq_length())   # compiled width, before decode grows it
            compile_s = timer.stop()
            timer = Timer(device)
            tokens = _decode_native(model, cache, last_logits[0, -1], length,
                                    max_new, eos_ids, fw)
            decode_s = timer.stop()
            real = int(sum(len(set(row.tolist())) for layer in indices for row in layer))
            real_per_head = real / max(1, n_layers * kv_heads)
            logical = _native_logical_bytes(n_layers, kv_heads, round(real_per_head),
                                            head_dim, item_bytes)
            return {
                "tokens": tokens, "indices": indices, "cache": cache,
                "kept": int(kept), "real": real, "real_per_head": real_per_head,
                "logical": logical, "physical": _kv_bytes(cache),
                "compile_s": compile_s, "decode_s": decode_s, "anchors": needed_anchor,
                "target": target,
            }

        try:
            static = qcc_compile_decode(cfg768, "qcc768_static")
        except Exception as exc:  # keep the row alive; other arms still run
            row["arm_errors"]["qcc768_static"] = f"{type(exc).__name__}: {exc}"
            static = None
        static_tokens = static["tokens"] if static else []
        static_text = _decode(tokenizer, static_tokens)
        static_score = (float(lbm.score_record(task, static_text, record, mapping))
                        if static else None)
        if static is not None:
            row["arms"]["qcc768_static"] = _arm_record(
                static_tokens, static_text, static_score, static["kept"],
                static["real_per_head"], static["physical"], static["logical"],
                "native_kv_heads", True, static["compile_s"], static["decode_s"],
                method={"implementation": "observation_only_qcc_compile",
                        "budget": int(cfg768.budget),
                        "lex_cap": int(cfg768.effective_lex_cap),
                        "target_slots": int(cfg768.target_slots)})

        # ---------------- P0.2: static QCC pays the same prefix cost, accepts baseline
        if "static_qcc_prefix" in args.arms and static is not None:
            try:
                timer = Timer(device)
                h_ref_static = min(int(args.ref_tokens), len(full_tokens))
                ref_prefix_static = [int(t) for t in full_tokens[:h_ref_static]]
                cand_matches, ref_len = c1lib.prefix_agreement(
                    static_tokens, ref_prefix_static)
                base_matches, _ = c1lib.prefix_agreement(
                    static_tokens, ref_prefix_static)
                comparison_s = timer.stop()
                row["arms"]["static_qcc_prefix"] = _arm_record(
                    static_tokens, static_text, static_score, static["kept"],
                    static["real_per_head"], static["physical"], static["logical"],
                    "native_kv_heads", True, static["compile_s"], static["decode_s"],
                    method={"implementation": "static_qcc_plus_reference_prefix_cost",
                            "note": "computed the same h-token reference prefix cost as "
                                    "the gate but accepts only the baseline answer "
                                    "(net effect 0, pure cost control)"},
                    prefix_cost={
                        "h": int(h_ref_static),
                        "prefix_decode_steps": int(h_ref_static),
                        "shared_with_full_decode": True,
                        "comparison_s": comparison_s,
                        "candidate_prefix_matches": int(cand_matches),
                        "baseline_prefix_matches": int(base_matches),
                        "ref_len": int(ref_len),
                        "candidate_prefix_agree": (c1lib._f(cand_matches / ref_len)
                                                   if ref_len else None),
                        "baseline_prefix_agree": (c1lib._f(base_matches / ref_len)
                                                  if ref_len else None),
                        "decision": "baseline_only_forced_reject",
                        "accept": False,
                        "gated_source": "baseline",
                    },
                    cost={"additional_decodes": 0, "prefix_steps": int(h_ref_static)})
            except Exception as exc:
                row["arm_errors"]["static_qcc_prefix"] = f"{type(exc).__name__}: {exc}"

        # ---------------- QCC-768 + ref-prefix acceptance gate -----------------
        gate_record = None
        try:
            gate_record = _run_gate_arm(model, tokenizer, record, ctx, ids, length,
                                        args, cfg768, scores, full_cache, last_logits,
                                        full_tokens, full_first_logits, static,
                                        static_tokens, static_score, device, max_new,
                                        eos_ids, fw, mapping)
        except Exception as exc:
            row["arm_errors"]["qcc768_gate"] = f"{type(exc).__name__}: {exc}"
            print(f"[arm-error] qcc768_gate {task}/{record.get('_id')}: {exc}",
                  flush=True)
        if gate_record is not None:
            row["arms"]["qcc768_gate"] = gate_record

        # ---------------- QCC-3072 (optional) ----------------------------------
        if cfg3072 is not None and "qcc3072" in args.arms:
            try:
                big = qcc_compile_decode(cfg3072, "qcc3072")
                big_text = _decode(tokenizer, big["tokens"])
                row["arms"]["qcc3072"] = _arm_record(
                    big["tokens"], big_text,
                    float(lbm.score_record(task, big_text, record, mapping)),
                    big["kept"], big["real_per_head"], big["physical"], big["logical"],
                    "native_kv_heads", True, big["compile_s"], big["decode_s"],
                    method={"implementation": "observation_only_qcc_compile",
                            "budget": int(cfg3072.budget),
                            "lex_cap": int(cfg3072.effective_lex_cap),
                            "target_slots": int(cfg3072.target_slots),
                            "dilate": 1})
            except Exception as exc:
                row["arm_errors"]["qcc3072"] = f"{type(exc).__name__}: {exc}"

        # ---------------- M2: budget selection ---------------------------------
        if args.budget_select:
            try:
                row["arms"]["qcc_budget_select"] = run_budget_select_arm(
                    model, tokenizer, task, record, ids, scores, full_cache,
                    last_logits, length, prompt_text, args, cfg768,
                    ref_prefix_tokens, full_tokens, full_first_logits, max_new,
                    eos_ids, fw, device, mapping)
            except Exception as exc:
                row["arm_errors"]["qcc_budget_select"] = f"{type(exc).__name__}: {exc}"

        # ---------------- SnapKV: GQA-aware + expanded variants----------------
        snapkv_tokens_cache = {}
        expanded_arms = [("snapkv768", int(args.snapkv_capacity)),
                         ("snapkv192", int(args.snapkv192_capacity))]
        for arm_name, capacity in expanded_arms:
            if arm_name not in args.arms:
                continue
            try:
                timer = Timer(device)
                sk_cache, sk_logits, sk_meta = snapkv_ref.compile_snapkv_cache(
                    model, ids, capacity=int(capacity),
                    window=int(args.snapkv_window), kernel=int(args.snapkv_kernel),
                    pooling=str(args.snapkv_pooling),
                    prefill_chunk=int(cfg768.prefill_chunk))
                sk_kept = int(sk_cache.get_seq_length())
                sk_prefill = timer.stop()
                timer = Timer(device)
                with snapkv_ref.snapkv_decode_context(model, sk_cache):
                    sk_tokens = _decode_native(model, sk_cache, sk_logits[0, -1],
                                               length, max_new, eos_ids, fw)
                sk_decode = timer.stop()
                snapkv_tokens_cache[arm_name] = sk_tokens
                sk_text = _decode(tokenizer, sk_tokens)
                sk_score = float(lbm.score_record(task, sk_text, record, mapping))
                row["arms"][arm_name] = _arm_record(
                    sk_tokens, sk_text, sk_score, sk_kept, sk_kept,
                    int(sk_meta["retained_tensor_bytes"]),
                    _native_logical_bytes(n_layers, kv_heads, sk_kept, head_dim,
                                          item_bytes),
                    "per_query_head_expanded_gqa", False,
                    sk_prefill, sk_decode,
                    method={"implementation": "faithful_harness_reference",
                            "capacity_per_query_head": int(capacity),
                            "window_size": int(args.snapkv_window),
                            "kernel_size": int(args.snapkv_kernel),
                            "index_tensor_bytes": int(sk_meta["index_tensor_bytes"]),
                            "physical_kv_bytes": int(sk_meta["kv_tensor_bytes"]),
                            "prefill_s": sk_prefill,
                            "recent_inside_capacity": True, "anchors": False})
            except Exception as exc:
                row["arm_errors"][arm_name] = f"{type(exc).__name__}: {exc}"
        gqa_wanted = [arm for arm in ("snapkv_gqa", "snapkv_gqa_prefix")
                      if arm in args.arms]
        if gqa_wanted:
            try:
                timer = Timer(device)
                gqa_indices = snapkv_gqa_indices(
                    model, captured, full_cache, length,
                    capacity=int(args.snapkv_gqa_capacity),
                    window=int(args.snapkv_window), kernel=int(args.snapkv_kernel),
                    pooling=str(args.snapkv_pooling),
                    aggregate=str(args.snapkv_gqa_aggregate))
                gqa_cache = _gather_native_cache(full_cache, gqa_indices, length, device)
                gqa_kept = int(gqa_cache.get_seq_length())
                gqa_compile = timer.stop()
                timer = Timer(device)
                gqa_tokens = _decode_native(model, gqa_cache, last_logits[0, -1],
                                            length, max_new, eos_ids, fw)
                gqa_decode = timer.stop()
                gqa_text = _decode(tokenizer, gqa_tokens)
                gqa_score = float(lbm.score_record(task, gqa_text, record, mapping))
                real = int(sum(len(set(row.tolist())) for layer in gqa_indices
                               for row in layer))
                real_per_head = real / max(1, n_layers * kv_heads)
                gqa_bytes = _kv_bytes(gqa_cache)
                gqa_logical = _native_logical_bytes(
                    n_layers, kv_heads, round(real_per_head), head_dim, item_bytes)
                shared_method = {
                    "capacity_per_native_kv_head": int(args.snapkv_gqa_capacity),
                    "window_size": int(args.snapkv_window),
                    "kernel_size": int(args.snapkv_kernel),
                    "pooling": str(args.snapkv_pooling),
                    "aggregate_across_query_heads": str(args.snapkv_gqa_aggregate),
                    "note": "SnapKV recipe at KV-head granularity: query-head importance "
                            "aggregated within each GQA group, native KV heads retained "
                            "(no expanded duplication)"}
                if "snapkv_gqa" in args.arms:
                    row["arms"]["snapkv_gqa"] = _arm_record(
                        gqa_tokens, gqa_text, gqa_score, gqa_kept, real_per_head,
                        gqa_bytes, gqa_logical, "native_kv_heads", False,
                        gqa_compile, gqa_decode, physical_width=int(gqa_kept),
                        method={"implementation": "snapkv_gqa_aware_native_heads",
                                **shared_method})
                if "snapkv_gqa_prefix" in args.arms:
                    # P0.1 fair gated control: the SAME SnapKV-GQA candidate and the SAME
                    # reference-prefix gate as QCC-gate, at the same native bytes.
                    h_ref_gqa = min(int(args.ref_tokens), len(full_tokens))
                    ref_prefix_gqa = [int(t) for t in full_tokens[:h_ref_gqa]]
                    gqa_matches, gqa_ref_len = c1lib.prefix_agreement(
                        gqa_tokens, ref_prefix_gqa)
                    gqa_base_matches, _ = c1lib.prefix_agreement(
                        static_tokens, ref_prefix_gqa)
                    gqa_accept = bool(gqa_matches >= gqa_base_matches)
                    gqa_gated_tokens = gqa_tokens if gqa_accept else static_tokens
                    gqa_gated_text = _decode(tokenizer, gqa_gated_tokens)
                    row["arms"]["snapkv_gqa_prefix"] = _arm_record(
                        gqa_gated_tokens, gqa_gated_text,
                        float(lbm.score_record(task, gqa_gated_text, record, mapping)),
                        gqa_kept, real_per_head, gqa_bytes, gqa_logical,
                        "native_kv_heads", False, gqa_compile, gqa_decode,
                        physical_width=int(gqa_kept),
                        method={"implementation":
                                "snapkv_gqa_aware_native_heads_plus_ref_prefix_gate",
                                "gate": "ref-prefix",
                                "bytes_equal_to_qcc_gate": True,
                                "qcc_gate_target_slots":
                                    min(int(cfg768.target_slots), int(length)),
                                **shared_method},
                        gate={
                            "accept": gqa_accept,
                            "gated_source": ("candidate" if gqa_accept else "baseline"),
                            "ref_len": int(gqa_ref_len),
                            "ref_tokens_requested": int(args.ref_tokens),
                            "reference_prefix_token_ids": ref_prefix_gqa,
                            "candidate_prefix_matches": int(gqa_matches),
                            "baseline_prefix_matches": int(gqa_base_matches),
                            "candidate_prefix_agree": (c1lib._f(gqa_matches / gqa_ref_len)
                                                       if gqa_ref_len else None),
                            "baseline_prefix_agree": (c1lib._f(gqa_base_matches
                                                              / gqa_ref_len)
                                                      if gqa_ref_len else None),
                            "candidate": {"prediction": gqa_text,
                                          "score": _f(gqa_score)},
                            "baseline": {"prediction": static_text,
                                         "score": _f(static_score)},
                        },
                        cost={"additional_decodes": 0 if "snapkv_gqa" in args.arms
                              else 1,
                              "shared_decode_with_snapkv_gqa":
                                  "snapkv_gqa" in args.arms})
            except Exception as exc:
                for arm in gqa_wanted:
                    row["arm_errors"][arm] = f"{type(exc).__name__}: {exc}"

        # ---------------- P0.2: SnapKV candidate + same reference-prefix gate ---
        if "snapkv_prefix" in args.arms:
            try:
                timer = Timer(device)
                if "snapkv768" in snapkv_tokens_cache:
                    sk_tokens = snapkv_tokens_cache["snapkv768"]
                    sk_compile_extra = 0.0
                else:
                    sk_cache, sk_logits, sk_meta = snapkv_ref.compile_snapkv_cache(
                        model, ids, capacity=int(args.snapkv_capacity),
                        window=int(args.snapkv_window), kernel=int(args.snapkv_kernel),
                        pooling=str(args.snapkv_pooling),
                        prefill_chunk=int(cfg768.prefill_chunk))
                    with snapkv_ref.snapkv_decode_context(model, sk_cache):
                        sk_tokens = _decode_native(model, sk_cache, sk_logits[0, -1],
                                                   length, max_new, eos_ids, fw)
                    sk_compile_extra = timer.stop()
                h_ref_sk = min(int(args.ref_tokens), len(full_tokens))
                ref_prefix_sk = [int(t) for t in full_tokens[:h_ref_sk]]
                sk_cand_matches, sk_ref_len = c1lib.prefix_agreement(
                    sk_tokens, ref_prefix_sk)
                sk_base_matches, _ = c1lib.prefix_agreement(
                    static_tokens, ref_prefix_sk)
                sk_accept = bool(sk_cand_matches >= sk_base_matches)
                sk_gated_tokens = sk_tokens if sk_accept else static_tokens
                sk_gated_text = _decode(tokenizer, sk_gated_tokens)
                row["arms"]["snapkv_prefix"] = _arm_record(
                    sk_gated_tokens, sk_gated_text,
                    float(lbm.score_record(task, sk_gated_text, record, mapping)),
                    int(args.snapkv_capacity), int(args.snapkv_capacity),
                    _native_logical_bytes(n_layers * 4, kv_heads,
                                          int(args.snapkv_capacity), head_dim,
                                          item_bytes),
                    _native_logical_bytes(n_layers * 4, kv_heads,
                                          int(args.snapkv_capacity), head_dim,
                                          item_bytes),
                    "per_query_head_expanded_gqa", False,
                    round(sk_compile_extra, 4), 0.0,
                    method={"implementation": "snapkv_expanded_plus_ref_prefix_gate",
                            "snapkv_capacity": int(args.snapkv_capacity),
                            "gate": "ref-prefix",
                            "note": "SnapKV candidate decoded once and gated against "
                                    "the static QCC answer using the Full-KV prefix"},
                    gate={
                        "accept": sk_accept,
                        "gated_source": "candidate" if sk_accept else "baseline",
                        "ref_len": int(sk_ref_len),
                        "candidate_prefix_matches": int(sk_cand_matches),
                        "baseline_prefix_matches": int(sk_base_matches),
                        "candidate_prefix_agree": (c1lib._f(sk_cand_matches / sk_ref_len)
                                                   if sk_ref_len else None),
                        "baseline_prefix_agree": (c1lib._f(sk_base_matches / sk_ref_len)
                                                  if sk_ref_len else None),
                        "candidate": {"prediction": _decode(tokenizer, sk_tokens),
                                      "score": _f(float(lbm.score_record(
                                          task, _decode(tokenizer, sk_tokens),
                                          record, mapping)))},
                        "baseline": {"prediction": static_text,
                                     "score": _f(static_score)},
                    },
                    cost={"additional_decodes": 1 if sk_compile_extra else 0,
                          "snapkv_compile_s": round(sk_compile_extra, 4)})
            except Exception as exc:
                row["arm_errors"]["snapkv_prefix"] = f"{type(exc).__name__}: {exc}"

        # ---------------- published selectors ----------------------------------
        selector_policies = {arm: arm for arm in args.arms if arm in SELECTOR_ARMS}
        if "pyramid768" in args.arms:
            selector_policies["pyramid768"] = "pyramid"
        prepared = {}
        for arm_name, policy in selector_policies.items():
            try:
                timer = Timer(device)
                if policy == "pyramid":
                    record_stub = SimpleNamespace(lexical_positions=list(anchors))
                    indices = frontier.build_idxs(
                        "pyramid", scores, full_cache, record_stub,
                        int(cfg768.target_slots), int(cfg768.attention_sinks),
                        int(cfg768.recent_window), length, int(cfg768.pool), device,
                        dilate=int(cfg768.dilate), lex_cap=0, smooth_avg=0)
                    indices, pyramid_padding = ext.pad_idxs_uniform(
                        indices, padded_mode="cyclic", pad_globally=True)
                    anchors_consumed = False
                    method_meta = {"implementation": "frontier_topk_indices",
                                   "padding": pyramid_padding,
                                   "note": "published PyramidKV schedule; no anchor "
                                           "channel in this repo rule (anchors_consumed=false)"}
                else:
                    method_cfg = ext.MethodConfig(
                        budget=int(cfg768.target_slots),
                        nsink=int(cfg768.attention_sinks),
                        nrecent=int(cfg768.recent_window),
                        lex_cap=int(cfg768.effective_lex_cap),
                        dilate=int(cfg768.dilate), pool=int(cfg768.pool),
                        observation_window=int(cfg768.observation_window),
                        seed=int(args.seed), padding_mode="cyclic",
                        pad_globally=True)
                    indices = ext.build_idxs(policy, scores, full_cache, method_cfg,
                                             anchors=anchors)
                    anchors_consumed = True
                    method_meta = {"implementation": "kv_methods_ext_selector",
                                   "spec": ext.describe(policy)}
                indices = [idx.to(device) if hasattr(idx, "to") else idx
                           for idx in indices]
                cache = _gather_native_cache(full_cache, indices, length, device)
                kept = int(cache.get_seq_length())   # before decode grows it
                compile_s = timer.stop()
                timer = Timer(device)
                tokens = _decode_native(model, cache, last_logits[0, -1], length,
                                        max_new, eos_ids, fw)
                decode_s = timer.stop()
                real = int(ext.total_real_slots(indices))
                per_head_real = real / max(1, n_layers * kv_heads)
                prepared[arm_name] = {
                    "tokens": tokens, "cache": cache, "indices": indices,
                    "kept": int(kept),
                    "real": real, "per_head_real": per_head_real,
                    "physical": _kv_bytes(cache), "compile_s": compile_s,
                    "decode_s": decode_s, "anchors_consumed": anchors_consumed,
                    "method": method_meta,
                }
            except Exception as exc:
                row["arm_errors"][arm_name] = f"{type(exc).__name__}: {exc}"
                print(f"[arm-error] {arm_name} {task}/{record.get('_id')}: {exc}",
                      flush=True)
        for arm_name, data in prepared.items():
            text = _decode(tokenizer, data["tokens"])
            row["arms"][arm_name] = _arm_record(
                data["tokens"], text,
                float(lbm.score_record(task, text, record, mapping)),
                int(round(data["per_head_real"])), data["per_head_real"],
                data["physical"],
                _native_logical_bytes(n_layers, kv_heads,
                                      round(data["per_head_real"]), head_dim,
                                      item_bytes),
                "native_kv_heads_cyclic_padded", data["anchors_consumed"],
                data["compile_s"], data["decode_s"],
                physical_width=int(data["kept"]), method=data["method"],
                anchors_expected=int(len(anchors)))
    arm_time = 0.0
    for rec in row["arms"].values():
        arm_time += float(rec.get("compile_s") or 0.0)
        arm_time += float(rec.get("decode_s") or 0.0)
        arm_time += float(rec.get("prefill_s") or 0.0)
    timings["arm_total"] = round(arm_time, 4)
    timings["total"] = round(float(timings.get("prefill", 0.0)) + arm_time, 4)
    return row, None


_PROPER_RE = __import__("re").compile(
    r"[A-Z][A-Za-z0-9'’\-]{2,}(?:\s+[A-Z][A-Za-z0-9'’\-]{2,}){0,2}")
_NUM_RE = __import__("re").compile(r"\d{2,}")


def _token_offset_table(prompt_text, tokenizer, ids_count, config):
    """(token start offsets, question char start) or None when offsets do not align."""
    try:
        encoded = tokenizer(prompt_text, add_special_tokens=False,
                            return_offsets_mapping=True)
        offsets = encoded.offset_mapping
        if len(offsets) != ids_count:
            return None
        starts = [int(a) for a, _b in offsets]
    except Exception:
        return None
    question_token = max(0, ids_count - int(config.observation_window))
    question_char = int(offsets[question_token][0])
    return starts, question_char


def prefix_evidence_plans(prompt_text, tokenizer, ids_count, ref_prefix,
                          config, args, anchors, forced_list, mandatory_pins,
                          target, length):
    """Candidate pages around evidence names the *reference prefix* implies.

    The Full-KV reference prefix names proper nouns/numbers that are absent from the
    question; those strings index passages in the prompt body that the question's own
    lexical channel may miss.  This is a structural candidate source for the acceptance
    gate (label-free: the reference prefix is model-generated, the question is input).
    Only called on trigger-hit rows so the average replay work is unchanged.
    """
    import bisect as _bisect

    info = {"enabled": True, "n_generated": 0, "evidence_terms": [],
            "evidence_positions": [], "reason": None,
            "trigger_gated": True}
    parsed = _token_offset_table(prompt_text, tokenizer, ids_count, config)
    if parsed is None:
        info["reason"] = "token_offsets_unavailable"
        return [], info
    starts, question_char = parsed
    question = prompt_text[question_char:]
    question_lower = question.lower()
    ref_text = tokenizer.decode([int(t) for t in ref_prefix], skip_special_tokens=True)
    terms = [match.group(0) for match in _PROPER_RE.finditer(ref_text)]
    terms += [match.group(0) for match in _NUM_RE.finditer(ref_text)]
    unique_terms = []
    for term in terms:
        term = str(term).strip()
        if len(term) < 2 or term in unique_terms:
            continue
        if term.lower() in question_lower:
            continue
        unique_terms.append(term)
    body = prompt_text[:question_char]
    body_limit = max(1, ids_count - min(int(config.recent_window),
                                        max(1, ids_count - 1)))
    anchor_set = set(int(p) for p in anchors)
    forced_set = set(int(p) for p in forced_list)
    plans, seen = [], set()
    max_plans = int(args.prefix_candidates)
    page_size = int(args.prefix_page_size)
    for term in unique_terms:
        if len(plans) >= max_plans:
            break
        position = body.find(term)
        if position < 0:
            continue
        token = max(0, min(len(starts) - 1,
                           _bisect.bisect_right(starts, position) - 1))
        size = min(max(1, page_size), body_limit)
        start = max(0, min(token - size // 2, max(0, body_limit - size)))
        positions = list(range(start, start + size))
        added = sum(1 for pos in positions
                    if pos not in anchor_set and pos not in forced_set)
        if added <= 0:
            continue
        _accepted, dropped = c1lib.split_extras_by_capacity(
            positions, target, mandatory_pins, length)
        if dropped:
            continue
        key = tuple(positions)
        if key in seen:
            continue
        seen.add(key)
        plans.append({
            "source": f"prefix_evidence:{term[:32]}",
            "page_size": int(size),
            "span_start": int(start),
            "pages": [[int(start), int(size)]],
            "positions": positions,
            "added_count": int(added),
            "combo": False,
            "swap_count": 1,
            "attention_score": float("nan"),
        })
        info["evidence_terms"].append(term)
        info["evidence_positions"].append(int(token))
    info["n_generated"] = len(plans)
    if not plans:
        info["reason"] = "no_evidence_term_found_in_body"
    return plans, info


@torch.no_grad()
def _run_gate_arm(model, tokenizer, record, ctx, ids, length, args, cfg,
                  scores, full_cache, last_logits, full_tokens, full_first_logits,
                  static, static_tokens, static_score, device, max_new, eos_ids, fw,
                  mapping):
    """QCC-768 same-budget page swap selected by replay + ref-prefix acceptance gate.

    Also implements the M1 knobs: ``--candidate-max`` (d_out-quantile singles +
    complementary double pages) and ``--trigger-threshold`` (online observable
    feature; when the search is not triggered the arm returns the static baseline).
    """
    task = record.get("dataset")
    prompt_text = ctx["prompt_text"]
    target = min(int(cfg.target_slots), length)
    anchors = static["anchors"] if static else (
        lexical_anchors(tokenizer, prompt_text, cfg) if cfg.lex_cap > 0 else [])
    h_ref = min(int(args.ref_tokens), len(full_tokens))
    ref_prefix = [int(t) for t in full_tokens[:h_ref]]
    replay_ref_len = min(int(args.replay_prefix), len(full_tokens),
                         len(full_first_logits))
    if replay_ref_len < 1:
        raise RuntimeError("no Full-KV reference token available for replay")
    if static is None:
        raise RuntimeError("static QCC arm unavailable; gate baseline missing")
    base_indices = static["indices"]
    base_union = torch.zeros(length, dtype=torch.bool, device=device)
    for layer_index in base_indices:
        base_union[layer_index.reshape(-1)] = True
    forced_list = _forced_positions(length, cfg)
    forced_set = set(int(p) for p in forced_list)
    anchor_set = set(int(p) for p in anchors)
    c1args = SimpleNamespace(
        replay_suffix=int(args.replay_suffix), replay_prefix=int(args.replay_prefix),
        replay_chunk=int(args.replay_chunk), ref_tokens=int(args.ref_tokens),
        accept_mode=str(args.accept_mode), replay_ratio_beta=float(args.replay_ratio_beta),
        plan_tie_epsilon=float(args.plan_tie_epsilon),
        plan_tie_epsilon_mode=str(args.plan_tie_epsilon_mode),
        replay_dtype=str(args.replay_dtype), plans=int(args.plans),
        plan_page_sizes=[int(m) for m in args.plan_page_sizes],
        seed=int(args.seed), score_dtype=str(args.score_dtype),
        page_score_quantum=float(args.page_score_quantum),
        candidate_mode="single", swap_only_arm=False)
    mandatory_pins = c1lib.pinned_context(anchors, forced_list, length, target)
    capacity_room = max(0, target - len(mandatory_pins))
    page_sizes = [int(m) for m in c1args.plan_page_sizes if 0 < int(m) <= capacity_room]
    if not page_sizes:
        raise RuntimeError(f"no page size fits capacity_room={capacity_room}")
    plan_seed = int.from_bytes(hashlib.sha256(
        f"{int(args.seed)}|{task}|{record.get('_id')}".encode("utf-8")).digest()[:8],
        "big")
    rng = random.Random(plan_seed)
    c1lib._SELECTION_CONTEXT["anchors"] = list(anchors)
    c1lib._SELECTION_CONTEXT["forced"] = list(forced_list)
    c1lib._REPLAY_CAST["dtype"] = None
    width_log = c1lib.WidthLog()

    # ---- M1 online trigger: observable features only (no labels) -------------
    trigger_enabled = args.trigger_threshold is not None
    trigger_feature = str(args.trigger_feature)
    feature_value = None
    if trigger_enabled and trigger_feature == "recent_mass":
        window = min(int(cfg.recent_window), length)
        feature_value = float(torch.stack(
            [layer_scores[..., -window:].float().mean()
             for layer_scores in scores]).mean())
    elif trigger_enabled and trigger_feature == "anchor_coverage":
        retained, total = 0, 0
        for layer_index in base_indices:
            for head_row in layer_index:
                row_set = set(head_row.tolist())
                retained += sum(1 for position in anchors if position in row_set)
                total += len(anchors)
        feature_value = retained / max(1, total)

    timer = Timer(device)
    plans = c1lib.build_plan_pages(prompt_text, ids, scores, tokenizer, cfg, c1args,
                                   rng, anchors, forced_list, base_union,
                                   page_sizes=page_sizes)
    for plan_id, plan in enumerate(plans):
        plan["plan_id"] = plan_id
        plan["round"] = 1
    transformed = [_transform(layer_scores, length, cfg) for layer_scores in scores]
    tops = [torch.topk(tr, target, dim=-1).indices for tr in transformed]
    r = int(c1args.replay_suffix)
    suffix_ids = ids[:, length - r:]
    ref_tokens = torch.tensor(full_tokens[:replay_ref_len], dtype=torch.long,
                              device=device).view(1, -1)
    ref_probs = torch.softmax(
        torch.stack(full_first_logits[:replay_ref_len]).float(), dim=-1)

    replay_ctx = c1lib._replay_dtype_context(model, c1args, device)
    replay_info = replay_ctx.__enter__()
    trigger_info = None
    extra_plans = []
    try:
        d0 = c1lib.baseline_replay_divergence(
            model, full_cache, base_indices, c1args, cfg, length, ref_tokens,
            ref_probs, suffix_ids, device, width_log)
        if trigger_enabled:
            if trigger_feature == "d0":
                feature_value = float(d0["d_out"])
                fired = feature_value >= float(args.trigger_threshold)
            else:
                fired = feature_value <= float(args.trigger_threshold)
            trigger_info = {
                "enabled": True, "feature": trigger_feature,
                "feature_value": _f(feature_value),
                "threshold": float(args.trigger_threshold),
                "triggered": bool(fired),
                "rule": ("feature >= threshold" if trigger_feature == "d0"
                         else "feature <= threshold"),
            }
            if not fired:
                replay_ctx.__exit__(None, None, None)
                return _arm_record(
                    static_tokens, _decode(tokenizer, static_tokens), static_score,
                    int(static["kept"]), static["real_per_head"], static["physical"],
                    static["logical"], "native_kv_heads", True,
                    static["compile_s"], static["decode_s"],
                    physical_width=int(static["kept"]),
                    method={"implementation":
                            "qcc768_swap_plus_replay_ref_prefix_gate",
                            "accept_mode": str(c1args.accept_mode),
                            "search_skipped": "trigger_not_fired",
                            "trigger": trigger_info},
                    gate={"accept": False, "gated_source": "baseline",
                          "reason": "trigger_not_fired",
                          "ref_len": int(h_ref),
                          "d0": _f(d0["d_out"]),
                          "candidate_prefix_matches": None,
                          "baseline_prefix_matches": None},
                    trigger=trigger_info,
                    cost={"replay_candidates": 1, "answer_decodes": 0,
                          "saved_by_trigger": True})
        extras = [plan["positions"] for plan in plans]
        divergences = c1lib.douts_for_extras(
            model, full_cache, transformed, tops, extras, length, target, r,
            suffix_ids, ref_tokens, ref_probs, int(c1args.replay_chunk), device,
            width_log)
        for plan, diverg in zip(plans, divergences):
            plan["d_out"] = c1lib._f(diverg["d_out"])
            plan["d_mean"] = c1lib._f(diverg["d_mean"])

        # ---- M1 candidate cap: 8 d_out-quantile singles + 4 complementary ---
        m1_info = None
        doubles = []
        prefix_plans = []
        prefix_info = {
            "enabled": int(args.prefix_candidates) > 0,
            "trigger_gated": bool(trigger_info and trigger_info.get("triggered")),
            "n_generated": 0,
        }
        selection_pool = plans
        candidate_max = int(args.candidate_max)
        if candidate_max > 0:
            n_singles = min(8, candidate_max)
            n_doubles = min(4, max(0, candidate_max - n_singles))
            order = sorted(range(len(plans)),
                           key=lambda idx: (plans[idx]["d_out"],
                                            plans[idx]["plan_id"]))
            if n_singles <= 1:
                single_ranks = [order[0]] if order else []
            else:
                single_ranks = sorted({int(round(k * (len(order) - 1)
                                                / (n_singles - 1)))
                                       for k in range(n_singles)})
            singles = [plans[idx] for idx in single_ranks]
            doubles, double_ids, doubles_skipped = [], [], 0
            if n_doubles > 0 and len(order) > 1 and singles:
                base = singles[0]
                remaining = [plans[idx] for idx in order
                             if idx != single_ranks[0]]
                if n_doubles <= 1:
                    partner_ranks = [len(remaining) // 2] if remaining else []
                else:
                    partner_ranks = sorted({int(round(k * (len(remaining) - 1)
                                                      / (n_doubles - 1)))
                                            for k in range(n_doubles)})
                partners, union_extras = [], []
                for rank in partner_ranks:
                    if not remaining:
                        break
                    partner = remaining[min(rank, len(remaining) - 1)]
                    if int(partner["plan_id"]) == int(base["plan_id"]):
                        continue
                    union = c1lib.ordered_union(base["positions"],
                                                partner["positions"])
                    if len(union) <= len(base["positions"]):
                        continue
                    _accepted, dropped = c1lib.split_extras_by_capacity(
                        union, target, mandatory_pins, length)
                    if dropped:
                        doubles_skipped += 1
                        continue
                    partners.append(partner)
                    union_extras.append(union)
                if union_extras:
                    d_doubles = c1lib.douts_for_extras(
                        model, full_cache, transformed, tops, union_extras, length,
                        target, r, suffix_ids, ref_tokens, ref_probs,
                        int(c1args.replay_chunk), device, width_log)
                    for offset, (partner, union, diverg) in enumerate(
                            zip(partners, union_extras, d_doubles)):
                        plan_id = len(plans) + offset
                        doubles.append({
                            "plan_id": int(plan_id), "round": 1,
                            "source": ("m1_combo:" + str(base["source"]) + "+"
                                       + str(partner["source"])),
                            "page_size": int(base["page_size"]),
                            "span_start": int(base["span_start"]),
                            "pages": (c1lib.plan_pages_summary(base)
                                      + c1lib.plan_pages_summary(partner)),
                            "positions": list(union),
                            "positions_all": list(union),
                            "added_count": int(sum(
                                1 for position in union
                                if position not in anchor_set
                                and position not in forced_set)),
                            "d_out": c1lib._f(diverg["d_out"]),
                            "d_mean": c1lib._f(diverg["d_mean"]),
                            "combo": True, "swap_count": 2,
                            "kept_width": int(target),
                        })
                        double_ids.append(int(plan_id))
            selection_pool = singles + doubles
            m1_info = {
                "candidate_max": candidate_max,
                "n_plans_replayed": len(plans),
                "n_singles_selected": len(singles),
                "n_doubles": len(doubles),
                "single_plan_ids": [int(p["plan_id"]) for p in singles],
                "double_plan_ids": double_ids,
                "doubles_overflow_skipped": int(doubles_skipped),
                "rule": "d_out_quantile_singles + complementary_double_pages",
                "n_pool": len(selection_pool),
            }

        # ---- prefix-guided evidence candidates (trigger-hit rows only) ---------
        if prefix_info["enabled"] and prefix_info["trigger_gated"]:
            generated, detail = prefix_evidence_plans(
                prompt_text, tokenizer, length, ref_prefix, cfg, args, anchors,
                forced_list, mandatory_pins, target, length)
            prefix_info.update(detail)
            if generated:
                extras_prefix = [plan["positions"] for plan in generated]
                d_prefix = c1lib.douts_for_extras(
                    model, full_cache, transformed, tops, extras_prefix, length,
                    target, r, suffix_ids, ref_tokens, ref_probs,
                    int(c1args.replay_chunk), device, width_log)
                base_offset = len(plans) + len(doubles)
                for offset, (plan, diverg) in enumerate(zip(generated, d_prefix)):
                    plan["plan_id"] = int(base_offset + offset)
                    plan["round"] = 1
                    plan["d_out"] = c1lib._f(diverg["d_out"])
                    plan["d_mean"] = c1lib._f(diverg["d_mean"])
                    plan["kept_width"] = int(target)
                prefix_plans = generated
                selection_pool = selection_pool + prefix_plans
                prefix_info["plan_ids"] = [int(p["plan_id"]) for p in prefix_plans]
                prefix_info["n_added"] = len(prefix_plans)
        elif prefix_info["enabled"]:
            prefix_info["reason"] = "trigger_not_fired"
    finally:
        try:
            replay_ctx.__exit__(None, None, None)
        except Exception:
            pass
    replay_convert_s = round(float(replay_info.get("convert_s", 0.0))
                              + float(replay_info.get("restore_s", 0.0)), 4)
    chosen, selection_info = c1lib.select_plan_deterministic(
        selection_pool, float(c1args.plan_tie_epsilon),
        str(c1args.plan_tie_epsilon_mode))
    extras_chosen = [chosen.get("positions_all") or chosen["positions"]]
    cand_tokens, _sel_layers, _kept = c1lib.decode_plans(
        model, full_cache, transformed, tops, extras_chosen, length, target, r,
        suffix_ids, max_new, eos_ids, fw, device, width_log)
    cand_tokens = cand_tokens[0]
    cand_text = _decode(tokenizer, cand_tokens)
    cand_matches, ref_len = c1lib.prefix_agreement(cand_tokens, ref_prefix)
    base_matches, _ = c1lib.prefix_agreement(static_tokens, ref_prefix)
    accept, gate_detail = c1lib.decide_accept(
        str(c1args.accept_mode), d_c1=float(chosen["d_out"]), d0=d0["d_out"],
        beta=float(c1args.replay_ratio_beta), cand_matches=cand_matches,
        base_matches=base_matches, ref_len=ref_len)
    compile_s = timer.stop()
    timer = Timer(device)
    gated_tokens = cand_tokens if accept is not False else static_tokens
    gated_text = _decode(tokenizer, gated_tokens)
    gated_score = float(lbm.score_record(task, gated_text, record, mapping))
    decode_s = timer.stop()
    return _arm_record(
        gated_tokens, gated_text, gated_score, int(target),
        static["real_per_head"], static["physical"], static["logical"],
        "native_kv_heads", True, compile_s, decode_s,
        physical_width=int(static["kept"]),
        method={"implementation": "qcc768_swap_plus_replay_ref_prefix_gate",
                "accept_mode": str(c1args.accept_mode),
                "ref_tokens_requested": int(c1args.ref_tokens),
                "ref_len": int(ref_len),
                "plan_tie_epsilon": float(c1args.plan_tie_epsilon),
                "plans": len(plans), "candidate_mode": "single",
                "m1": m1_info, "trigger": trigger_info,
                "prefix_candidates": prefix_info},
        gate={
            "accept": None if accept is None else bool(accept),
            "gated_source": ("baseline" if accept is False else "candidate"),
            "ref_len": int(ref_len),
            "ref_tokens_requested": int(args.ref_tokens),
            "reference_prefix_token_ids": ref_prefix,
            "candidate_prefix_matches": int(cand_matches),
            "baseline_prefix_matches": int(base_matches),
            "candidate_prefix_agree": c1lib._f(cand_matches / ref_len) if ref_len else None,
            "baseline_prefix_agree": c1lib._f(base_matches / ref_len) if ref_len else None,
            "d0": c1lib._f(d0["d_out"]),
            "d_c1": c1lib._f(chosen["d_out"]),
            "replay_ratio": gate_detail.get("replay_ratio"),
            "replay_ratio_ok": gate_detail.get("replay_ratio_ok"),
            "ref_prefix_ok": gate_detail.get("ref_prefix_ok"),
            "selection": selection_info,
            "m1": m1_info,
            "trigger": trigger_info,
            "prefix_candidates": prefix_info,
        },
        candidate={
            "prediction": cand_text,
            "score": _f(float(lbm.score_record(task, cand_text, record, mapping))),
            "generated": int(len(cand_tokens)),
            "plan_id": int(chosen["plan_id"]),
            "plan_source": str(chosen["source"]),
            "page_size": int(chosen["page_size"]),
            "span_start": int(chosen["span_start"]),
            "pages": c1lib.plan_pages_summary(chosen),
            "added_count": int(chosen.get("added_count", 0)),
            "swap_count": int(len(c1lib.plan_pages_summary(chosen))),
            "d_out": c1lib._f(chosen["d_out"]),
        },
        static={
            "prediction": _decode(tokenizer, static_tokens),
            "score": _f(static_score),
            "kept_slots": int(static["kept"]),
        },
        cost={"replay_candidates": 1 + len(plans) + len(doubles)
              + len(prefix_plans),
              "answer_decodes": 2,
              "max_swap_count": 2 if (m1_info and m1_info.get("n_doubles")) else 1,
              "replay_dtype": str(c1args.replay_dtype),
              "replay_convert_s": replay_convert_s,
              "m1_candidate_cap": bool(m1_info),
              "trigger_enabled": bool(trigger_enabled),
              "prefix_candidates": prefix_info})


def budget_config(base_cfg, budget: int):
    """QCC config at a candidate total budget (kept ratio 1:2 below 3072)."""
    budget = int(budget)
    if budget >= 3072:
        attn, lex = 1536, 1536
    else:
        attn = max(1, int(round(budget / 3.0)))
        lex = max(0, budget - attn)
    return replace(base_cfg, budget=attn, lex_cap=lex, lex_cap_auto=False,
                   dilate=int(base_cfg.dilate))


@torch.no_grad()
def run_budget_select_arm(model, tokenizer, task, record, ids, scores, full_cache,
                          last_logits, length, prompt_text, args, cfg,
                          ref_prefix, full_tokens, full_first_logits, max_new,
                          eos_ids, fw, device, mapping):
    """M2 (fixed): evaluate QCC budgets and pick the smallest NON-INFERIOR one.

    Bug fixed: the previous rule picked the smallest budget whose prefix agreement tied
    with the best one, which is myopic when several budgets read ``0/0`` (it chose 384
    on 62/80 rows and lost 3.85 points).  The corrected rule:
      1) apply ``--budget-floor`` (default 768; 384 is never selected);
      2) use the **largest evaluated budget as the quality proxy reference**;
      3) drop budgets whose reference-prefix agreement is worse than the reference by
         more than ``--budget-prefix-margin``, or whose replay divergence (d_out) is
         worse by more than ``--budget-dout-margin`` (clearly-degraded budgets);
      4) among the remaining non-inferior budgets pick the smallest one.
    Every budget's compile/decode/d_out/cost and proxy margins are recorded.
    """
    floor = int(getattr(args, "budget_floor", 768))
    budgets = sorted({int(b) for b in args.budget_candidates
                      if floor <= int(b) <= 3072})
    if not budgets:
        budgets = [max(floor, 768)]
    prefix_margin = int(getattr(args, "budget_prefix_margin", 0))
    dout_margin = float(getattr(args, "budget_dout_margin", 0.0))
    r = int(args.replay_suffix)
    replay_len = min(int(args.replay_prefix), len(full_tokens),
                     len(full_first_logits))
    ref_tokens = (torch.tensor(full_tokens[:replay_len], dtype=torch.long,
                               device=device).view(1, -1) if replay_len else None)
    ref_probs = (torch.softmax(
        torch.stack(full_first_logits[:replay_len]).float(), dim=-1)
        if replay_len else None)
    suffix_ids = ids[:, length - r:]
    c1args = SimpleNamespace(replay_suffix=r)
    c1lib._REPLAY_CAST["dtype"] = None
    width_log = c1lib.WidthLog()
    per_budget = []
    for budget in budgets:
        timer = Timer(device)
        cfg_b = budget_config(cfg, budget)
        anchors = (lexical_anchors(tokenizer, prompt_text, cfg_b)
                   if cfg_b.lex_cap > 0 else [])
        indices = select_indices(scores, full_cache, length, cfg_b, anchors)
        cache = _gather_native_cache(full_cache, indices, length, device)
        kept = int(cache.get_seq_length())
        compile_s = timer.stop()
        timer = Timer(device)
        tokens = _decode_native(model, cache, last_logits[0, -1], length,
                                max_new, eos_ids, fw)
        decode_s = timer.stop()
        d_out = None
        if ref_tokens is not None:
            timer = Timer(device)
            try:
                divergence = c1lib.baseline_replay_divergence(
                    model, full_cache, indices, c1args, cfg_b, length, ref_tokens,
                    ref_probs, suffix_ids, device, width_log)
                d_out = c1lib._f(divergence["d_out"])
            except Exception:
                d_out = None
            compile_s = round(compile_s + timer.stop(), 4)
        text = _decode(tokenizer, tokens)
        matches, ref_len = c1lib.prefix_agreement(tokens, ref_prefix)
        per_budget.append({
            "budget": int(budget),
            "attn_budget": int(cfg_b.budget),
            "lex_cap": int(cfg_b.effective_lex_cap),
            "kept_slots": kept,
            "compile_s": compile_s,
            "decode_s": decode_s,
            "physical_kv_bytes": _kv_bytes(cache),
            "prefix_matches": int(matches),
            "ref_len": int(ref_len),
            "prefix_agree": _f(matches / ref_len) if ref_len else None,
            "d_out": d_out,
            "score": _f(float(lbm.score_record(task, text, record, mapping))),
            "prediction": text,
            "generated": int(len(tokens)),
        })
    reference = per_budget[-1]                       # largest evaluated budget
    ref_prefix_matches = int(reference["prefix_matches"])
    ref_d_out = reference.get("d_out")
    acceptable = []
    for item in per_budget:
        prefix_ok = int(item["prefix_matches"]) >= (ref_prefix_matches - prefix_margin)
        if ref_d_out is None or item.get("d_out") is None:
            dout_ok = True
            dout_ok_note = "d_out_unavailable"
        else:
            dout_ok = float(item["d_out"]) <= (float(ref_d_out) + dout_margin)
            dout_ok_note = None
        ok = bool(prefix_ok and dout_ok)
        item["acceptable"] = ok
        item["prefix_margin_used"] = int(item["prefix_matches"]) - ref_prefix_matches
        item["dout_margin_used"] = (None if item.get("d_out") is None or ref_d_out is None
                                    else _f(float(item["d_out"]) - float(ref_d_out)))
        item["non_inferior_reason"] = (
            "acceptable" if ok else (";".join(
                part for part in (
                    None if prefix_ok else
                    f"prefix_matches {item['prefix_matches']} < "
                    f"{ref_prefix_matches}-{prefix_margin}",
                    None if dout_ok else
                    f"d_out {item['d_out']} > {ref_d_out}+{dout_margin}") if part)))
        if ok:
            acceptable.append(item)
    if acceptable:
        chosen = min(acceptable, key=lambda item: item["budget"])
        chosen_reason = "smallest_non_inferior_budget"
    else:
        chosen = reference
        chosen_reason = "no_budget_non_inferior_falls_back_to_reference"
    return {
        "prediction": chosen["prediction"],
        "score": chosen["score"],
        "generated": chosen["generated"],
        "kept_slots": chosen["kept_slots"],
        "physical_width": chosen["kept_slots"],
        "real_slots": chosen["kept_slots"],
        "physical_kv_bytes": chosen["physical_kv_bytes"],
        "logical_kv_bytes": chosen["physical_kv_bytes"],
        "cache_layout": "native_kv_heads",
        "anchors_consumed": True,
        "compile_s": round(sum(item["compile_s"] for item in per_budget), 4),
        "decode_s": round(sum(item["decode_s"] for item in per_budget), 4),
        "method": {
            "implementation": "qcc_budget_select",
            "selection_rule": ("quality-proxy non-inferior first, then smallest budget "
                               "(largest evaluated budget is the proxy reference)"),
            "chosen_budget": int(chosen["budget"]),
            "chosen_attn_budget": int(chosen["attn_budget"]),
            "chosen_lex_cap": int(chosen["lex_cap"]),
            "chosen_reason": chosen_reason,
            "reference_budget": int(reference["budget"]),
            "reference_prefix_matches": int(ref_prefix_matches),
            "reference_d_out": ref_d_out,
            "budget_floor": int(floor),
            "prefix_margin": int(prefix_margin),
            "dout_margin": float(dout_margin),
            "budgets_evaluated": [int(item["budget"]) for item in per_budget],
            "per_budget": per_budget,
        },
        "cost": {"compiles": len(per_budget), "decodes": len(per_budget),
                 "replay_forwards": len(per_budget),
                 "selection_proxy": "ref_prefix_agreement + replay d_out"},
    }


# --------------------------------------------------------------------------- #
# analysis
# --------------------------------------------------------------------------- #
def _load_cpu_row_keys() -> dict:
    """(task,id) sets of the existing CPU comparison tables, if present."""
    result = {}
    base = REPO_ROOT / "artifacts" / "CPU_BYTE_FAIR"
    for table in ("sota_eq", "sota_fix"):
        keys = set()
        tasks = {}
        for path in sorted((base / table).glob("*.json")) if (base / table).exists() else []:
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            for entry in payload.get("rows") or []:
                key = (str(entry.get("task")), str(entry.get("id")))
                keys.add(key)
                tasks.setdefault(key[0], 0)
                tasks[key[0]] += 1
        if keys:
            result[table] = {"n": len(keys), "per_task": tasks}
    return result


def build_analysis(rows, args, cpu_keys) -> dict:
    arms = sorted({arm for row in rows for arm in row["arms"]})
    table = {}
    for arm in arms:
        entries = [row["arms"][arm] for row in rows if arm in row["arms"]]
        if not entries:
            continue
        table[arm] = {
            "n": len(entries),
            "mean_score": round(sum(e["score"] or 0.0 for e in entries) / len(entries), 4),
            "mean_kept_slots": round(sum(e["kept_slots"] for e in entries) / len(entries), 1),
            "mean_real_slots": round(sum(e["real_slots"] or 0 for e in entries)
                                     / len(entries), 1),
            "mean_physical_width": round(sum(e.get("physical_width",
                                                       e["kept_slots"]) for e in entries)
                                         / len(entries), 1),
            "mean_physical_kv_mib": round(sum(e["physical_kv_bytes"] for e in entries)
                                          / len(entries) / 2**20, 2),
            "mean_compile_s": round(sum(e["compile_s"] or 0 for e in entries)
                                    / len(entries), 4),
            "mean_decode_s": round(sum(e["decode_s"] or 0 for e in entries)
                                   / len(entries), 4),
            "anchors_consumed": entries[0].get("anchors_consumed"),
        }
    paired = {}
    gate_name = "qcc768_gate"
    for arm in arms:
        if arm == gate_name:
            continue
        diffs, wins, losses, ties = [], 0, 0, 0
        for row in rows:
            if arm not in row["arms"] or gate_name not in row["arms"]:
                continue
            a = row["arms"][arm].get("score")
            b = row["arms"][gate_name].get("score")
            if a is None or b is None:
                continue
            diff = float(a) - float(b)
            diffs.append(diff)
            if diff > 1e-9:
                wins += 1
            elif diff < -1e-9:
                losses += 1
            else:
                ties += 1
        if diffs:
            paired[arm] = {
                "n_pairs": len(diffs),
                "mean_diff_vs_qcc_gate": round(sum(diffs) / len(diffs), 6),
                "bootstrap95_ci": _bootstrap_ci(diffs),
                "wins": wins, "losses": losses, "ties": ties,
            }
    p1 = [row for row in rows
          if row["arms"].get("full", {}).get("score") is not None
          and row["arms"].get("qcc768_static", {}).get("score") is not None
          and (row["arms"]["full"]["score"] or 0.0) >= 0.5
          and (row["arms"]["qcc768_static"]["score"] or 0.0) < 0.5]
    non_p1 = [row for row in rows
              if row not in p1
              and row["arms"].get("qcc768_static", {}).get("score") is not None
              and (row["arms"]["qcc768_static"]["score"] or 0.0) >= 0.5]
    rescue = {}
    for arm in arms:
        if arm == "full":
            continue
        rescued = sum(1 for row in p1
                      if arm in row["arms"] and (row["arms"][arm].get("score") or 0.0) >= 0.5)
        harmed = sum(1 for row in non_p1
                     if arm in row["arms"] and (row["arms"][arm].get("score") or 0.0) < 0.5)
        rescue[arm] = {
            "n_p1": len(p1),
            "rescued": rescued,
            "rescue_rate": round(rescued / len(p1), 4) if p1 else None,
            "n_non_p1_qcc_correct": len(non_p1),
            "harmed": harmed,
            "harm_rate": round(harmed / len(non_p1), 4) if non_p1 else None,
        }
    # ---- P1 gate diagnostics: is a rescue-capable candidate in the pool, and does
    # the gate accept/reject it?  (offline analysis only; runtime is label-free) ----
    p1_rows = []
    for row in p1:
        gate_arm = (row.get("arms") or {}).get("qcc768_gate") or {}
        gate = gate_arm.get("gate") or {}
        candidate = gate_arm.get("candidate") or {}
        method = gate_arm.get("method") or {}
        m1 = method.get("m1") or {}
        prefix = method.get("prefix_candidates") or {}
        candidate_score = candidate.get("score")
        accepted_score = (row.get("arms") or {}).get("qcc768_gate", {}).get("score")
        p1_rows.append({
            "task": row.get("task"), "id": row.get("id"),
            "full_score": (row.get("arms") or {}).get("full", {}).get("score"),
            "static_score": (row.get("arms") or {}).get("qcc768_static", {}).get("score"),
            "gate_accept": gate.get("accept"),
            "gated_source": gate.get("gated_source"),
            "candidate_score": candidate_score,
            "accepted_score": accepted_score,
            "d0": gate.get("d0"), "d_c1": gate.get("d_c1"),
            "candidate_prefix_matches": gate.get("candidate_prefix_matches"),
            "baseline_prefix_matches": gate.get("baseline_prefix_matches"),
            "ref_len": gate.get("ref_len"),
            "m1_pool": m1.get("n_pool"),
            "prefix_enabled": bool(prefix.get("enabled")),
            "prefix_generated": int(prefix.get("n_generated") or 0),
            "chosen_plan_source": candidate.get("plan_source"),
            "chosen_plan_id": candidate.get("plan_id"),
        })
    n_reject = sum(1 for item in p1_rows if item["gate_accept"] is False)
    n_reject_rescue = sum(
        1 for item in p1_rows
        if item["gate_accept"] is False
        and item["candidate_score"] is not None
        and float(item["candidate_score"]) >= 0.5)
    n_candidate_rescue = sum(
        1 for item in p1_rows
        if item["candidate_score"] is not None
        and float(item["candidate_score"]) >= 0.5)
    n_accept_wrong = sum(
        1 for item in p1_rows
        if item["gate_accept"] is True
        and item["accepted_score"] is not None
        and float(item["accepted_score"]) < 0.5)
    p1_diagnostics = {
        "n_p1": len(p1_rows),
        "summary": {
            "gate_accepted": sum(1 for item in p1_rows
                                 if item["gate_accept"] is True),
            "gate_rejected": n_reject,
            "gate_rejected_but_candidate_correct": n_reject_rescue,
            "candidate_pool_contains_rescue": n_candidate_rescue,
            "gate_accepted_but_wrong": n_accept_wrong,
            "chosen_plan_from_prefix_evidence": sum(
                1 for item in p1_rows
                if str(item.get("chosen_plan_source") or "").startswith(
                    "prefix_evidence:")),
            "prefix_candidates_generated": sum(item["prefix_generated"]
                                               for item in p1_rows),
            "rows_with_prefix_candidates_enabled": sum(
                1 for item in p1_rows if item["prefix_enabled"]),
            "rows_m1_capped": sum(1 for item in p1_rows if item["m1_pool"]),
        },
        "reading": ("gate_rejected_but_candidate_correct = the pool HAD a rescue and "
                    "the gate declined it (gate-side loss); "
                    "candidate_pool_contains_rescue - gate_accepted = pool-side rescue "
                    "available but not deployed; 0 candidates correct on P1 = the pool "
                    "itself cannot rescue this row (candidate-generation problem)."),
        "rows": p1_rows,
    }

    our_keys = {(str(row["task"]), str(row["id"])) for row in rows}
    overlap = {}
    base = REPO_ROOT / "artifacts" / "CPU_BYTE_FAIR"
    for table_name in cpu_keys:
        keys = set()
        for path in sorted((base / table_name).glob("*.json")):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            for entry in payload.get("rows") or []:
                keys.add((str(entry.get("task")), str(entry.get("id"))))
        overlap_keys = our_keys & keys
        per_task = {}
        for task_name, _request_id in overlap_keys:
            per_task[task_name] = per_task.get(task_name, 0) + 1
        overlap[table_name] = {
            "cpu_n": len(keys), "gpu_n": len(our_keys),
            "n_overlap": len(overlap_keys),
            "per_task_overlap": per_task,
            "cpu_only": len(keys - our_keys), "gpu_only": len(our_keys - keys),
            "note": ("same row set" if keys == our_keys
                     else "row sets differ: compare only overlapping (task,id) pairs"),
        }
    byte_table = {arm: table[arm]["mean_physical_kv_mib"] for arm in table}
    byte_mapping = {
        "measured_field": "mean_physical_kv_mib (live KV tensors, bf16=2 bytes)",
        "note": ("QCC_Low_Compute_SOTA_Plan byte labels use a 2x convention relative to "
                 "the measured K+V payload (K and V counted as separate slot bytes): "
                 "measured 24 MiB <-> plan label 48 MiB; measured 96 MiB <-> plan label "
                 "192 MiB. The artifact always reports measured bytes; both are listed "
                 "here so the GQA-vs-expanded comparison cannot be mixed up."),
        "measured_mib": byte_table,
        "reference_states": {
            "native_768_native_gqa_qcc": byte_table.get("qcc768_static"),
            "snapkv_gqa_768_native_heads": byte_table.get("snapkv_gqa"),
            "snapkv_768_expanded_gqa": byte_table.get("snapkv768"),
            "snapkv_192_expanded_gqa": byte_table.get("snapkv192"),
            "qcc3072_native": byte_table.get("qcc3072"),
        },
        "layout_ratio_native_vs_expanded": (
            round(byte_table["snapkv768"] / byte_table["snapkv_gqa"], 2)
            if byte_table.get("snapkv768") and byte_table.get("snapkv_gqa") else None),
        "interpretation": ("snapkv_gqa vs snapkv768 isolates layout (same SnapKV "
                           "selection recipe, native vs expanded heads); "
                           "qcc768_gate vs snapkv_gqa isolates selection (same native "
                           "byte state, QCC+gate vs GQA-aware SnapKV)."),
    }
    return {
        "same_budget_table": table,
        "paired_vs_qcc768_gate": paired,
        "p1_rescue_harm": rescue,
        "row_set_overlap_with_cpu_tables": overlap,
        "byte_budget_mapping": byte_mapping,
        "p1_gate_diagnostics": p1_diagnostics,
        "p1_n": len(p1),
    }


# --------------------------------------------------------------------------- #
# suite / artifact
# --------------------------------------------------------------------------- #
def build_artifact(args, rows, skipped, provenance, analysis) -> dict:
    return {
        "schema": SCHEMA,
        "partial": False,
        "label": str(args.label),
        "model": str(args.model),
        "benchmark": "longbench",
        "evidence": bool(not args.tiny_random_model and not args.self_test),
        "conditions": dict(
            CONDITIONS_BASE,
            device=str(args.device), dtype=str(args.dtype),
            slots=int(args.budget),
            attention_budget=int(args.attn_budget),
            anchors=int(args.lex_cap),
            snapkv_capacity=int(args.snapkv_capacity),
            snapkv192_capacity=int(args.snapkv192_capacity),
            snapkv_gqa_capacity=int(args.snapkv_gqa_capacity),
            qcc3072=bool(args.qcc3072),
            qcc_blend=str(args.qcc_blend),
            blend_alpha=float(args.blend_alpha),
            decode="official_dataset2maxlen" if args.max_new is None else int(args.max_new),
            max_input_tokens=(int(args.max_input_tokens)
                              if args.max_input_tokens is not None else None),
        ),
        "config": {
            "arms": list(args.arms),
            "budget": int(args.budget),
            "attn_budget": int(args.attn_budget),
            "lex_cap": int(args.lex_cap),
            "observation_window": int(args.obs),
            "attention_sinks": int(args.nsink),
            "dilate": int(args.dilate),
            "pool": int(args.pool),
            "scoring": str(args.scoring),
            "prefill_chunk": int(args.prefill_chunk),
            "key_chunk": int(args.key_chunk),
            "replay_suffix": int(args.replay_suffix),
            "replay_prefix": int(args.replay_prefix),
            "replay_chunk": int(args.replay_chunk),
            "ref_tokens": int(args.ref_tokens),
            "accept_mode": str(args.accept_mode),
            "plans": int(args.plans),
            "plan_page_sizes": [int(m) for m in args.plan_page_sizes],
            "plan_tie_epsilon": float(args.plan_tie_epsilon),
            "snapkv_capacity": int(args.snapkv_capacity),
            "snapkv192_capacity": int(args.snapkv192_capacity),
            "snapkv_gqa_capacity": int(args.snapkv_gqa_capacity),
            "snapkv_gqa_aggregate": str(args.snapkv_gqa_aggregate),
            "snapkv_window": int(args.snapkv_window),
            "snapkv_kernel": int(args.snapkv_kernel),
            "snapkv_pooling": str(args.snapkv_pooling),
            "qcc3072_budget": int(args.qcc3072_budget),
            "qcc_blend": str(args.qcc_blend),
            "blend_alpha": float(args.blend_alpha),
            "prefix_candidates": int(args.prefix_candidates),
            "prefix_page_size": int(args.prefix_page_size),
            "candidate_max": int(args.candidate_max),
            "trigger_feature": str(args.trigger_feature),
            "trigger_threshold": (None if args.trigger_threshold is None
                                  else float(args.trigger_threshold)),
            "budget_select": bool(args.budget_select),
            "budget_candidates": [int(b) for b in args.budget_candidates],
            "budget_floor": int(args.budget_floor),
            "budget_prefix_margin": int(args.budget_prefix_margin),
            "budget_dout_margin": float(args.budget_dout_margin),
            "tasks": list(args.tasks) if args.tasks else None,
            "limit": int(args.limit) if args.limit is not None else None,
            "seed": int(args.seed),
        },
        "provenance": provenance,
        "analysis": analysis,
        "skipped_records": skipped,
        "rows": rows,
    }


def run_suite(model, tokenizer, args, cfg768, cfg3072, device, templates, maxlens,
              use_chat_template, eos_ids, fw, records, out_path, progress_path):
    rows, skipped = [], []
    done = set()
    if args.resume and Path(out_path).exists():
        try:
            previous = json.loads(Path(out_path).read_text(encoding="utf-8"))
            rows = [row for row in previous.get("rows", []) if row.get("arms")]
            skipped = list(previous.get("skipped_records") or [])
            done = {(str(row["task"]), str(row.get("id"))) for row in rows}
            print(f"[resume] {len(rows)} rows restored from {out_path}", flush=True)
        except Exception as exc:
            print(f"[resume] ignoring unreadable {out_path}: {exc!r}", flush=True)
    progress = Path(progress_path)
    progress.parent.mkdir(parents=True, exist_ok=True)
    handle = progress.open("w", encoding="utf-8", buffering=1)
    for row in rows:
        handle.write(json.dumps({"row": row["row"], "task": row["task"],
                                 "id": row.get("id"), "status": "done"}) + "\n")
    started = time.time()
    mapping = lbm.load_dataset2metric(args.cache_dir)
    try:
        for index, record in enumerate(records):
            key = (str(record.get("dataset")), str(record.get("_id")))
            if key in done:
                continue
            row, skip = run_row(model, tokenizer, record, index, args, cfg768,
                                cfg3072, device, templates, maxlens,
                                use_chat_template, eos_ids, fw, mapping)
            if row is None:
                skipped.append({"row": index, "task": key[0], "id": key[1],
                                **(skip or {})})
                continue
            rows.append(row)
            done.add(key)
            handle.write(json.dumps({"row": row["row"], "task": row["task"],
                                     "id": row.get("id"), "status": "done"}) + "\n")
            arms = " ".join(f"{name}={row['arms'][name].get('score')}"
                            for name in ("full", "qcc768_static", "qcc768_gate")
                            if name in row["arms"])
            print(f"[{index:>4d}] {row['task']:<16} L={row['prompt_tokens']:>6d} "
                  f"{arms} arms={len(row['arms'])} "
                  f"total_s={row['timings_s'].get('total')}", flush=True)
            if args.checkpoint_every and len(rows) % int(args.checkpoint_every) == 0:
                analysis = build_analysis(rows, args, _load_cpu_row_keys())
                artifact = build_artifact(args, rows, skipped,
                                          collect_provenance(model, device, args),
                                          analysis)
                artifact["partial"] = True
                atomic_write_json(Path(out_path), artifact)
                print(f"[checkpoint] {len(rows)} rows -> {out_path}", flush=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()
    except BaseException:
        analysis = build_analysis(rows, args, _load_cpu_row_keys())
        artifact = build_artifact(args, rows, skipped,
                                 collect_provenance(model, device, args), analysis)
        artifact["partial"] = True
        atomic_write_json(Path(out_path), artifact)
        handle.close()
        raise
    handle.close()
    analysis = build_analysis(rows, args, _load_cpu_row_keys())
    artifact = build_artifact(args, rows, skipped,
                              collect_provenance(model, device, args), analysis)
    atomic_write_json(Path(out_path), artifact)
    summary = {
        "out": str(out_path), "rows": len(rows), "skipped": len(skipped),
        "elapsed_s": round(time.time() - started, 2),
        "analysis": {key: analysis[key] for key in
                     ("same_budget_table", "p1_rescue_harm",
                      "row_set_overlap_with_cpu_tables")},
    }
    print(json.dumps({key: summary[key] for key in ("out", "rows", "skipped",
                                                    "elapsed_s")}, indent=1))
    return summary, artifact


# --------------------------------------------------------------------------- #
# self-test
# --------------------------------------------------------------------------- #
class _Checks:
    def __init__(self):
        self.rows = []

    def add(self, name, ok, detail=""):
        self.rows.append({"name": name, "ok": bool(ok), "detail": str(detail)})
        print(f"[CHECK {'ok' if ok else 'FAIL'}] {name}: {detail}", flush=True)

    @property
    def all_ok(self):
        return all(row["ok"] for row in self.rows)


def self_test_main(args) -> int:
    force_deterministic_math()
    device = torch.device("cpu")
    args.self_test = True
    args.device = "cpu"
    args.dtype = "float32"
    args.tasks = ["dummy"]
    args.limit = 1
    args.max_new = 8
    args.max_input_tokens = 32768
    args.plans = 16
    args.plan_page_sizes = [16, 32, 64, 128]
    args.replay_chunk = 8
    args.checkpoint_every = 0
    args.tiny_random_model = False
    args.model = "tiny-random-char-model"
    args.label = "sota-gpu-self-test"
    args.qcc3072 = True
    args.qcc3072_budget = 3072
    args.candidate_max = 12
    args.trigger_threshold = None
    args.trigger_feature = "d0"
    args.budget_select = True
    args.budget_candidates = [384, 768, 1536, 3072]
    args.arms = list(DEFAULT_ARMS) + ["qcc3072"]
    cfg768, cfg3072 = build_configs(args)
    tokenizer = c1lib.CharTokenizer()
    model = c1lib.tiny_model_cpu()
    prompt = c1lib.self_test_prompt()
    ids = torch.tensor([[ord(ch) for ch in prompt]], dtype=torch.long)
    record = {"dataset": "hotpotqa", "_id": "sota-self-test-0", "length": len(prompt),
              "answers": ["47"], "context": prompt, "input": ""}
    out_dir = Path(tempfile.mkdtemp(prefix="sota_gpu_self_test_"))
    out_path = out_dir / "sota_gpu_self_test.json"
    progress_path = out_dir / "sota_gpu_self_test.progress.jsonl"
    checks = _Checks()
    print("=" * 78)
    print("SOTA-GPU SELF-TEST (tiny RANDOM model, CPU: shapes/fields only, NOT evidence)")
    print("=" * 78)
    # fake templates/maxlens so run_row's real prompt path can be bypassed via a
    # pre-tokenised record: run_row uses harness.prompt_and_ids, so build a tiny
    # in-memory dataset entry and a char-tokenizer compatible prompt path.
    templates = {"hotpotqa": "{context}\n\nQuestion: {input}\nAnswer:"}
    record["context"] = prompt
    record["input"] = "What value is assigned to KX-7741?"
    # harness.prompt_and_ids requires a tokenizer with .apply_chat_template only when
    # use_chat_template is True; we run raw text.
    maxlens = {"hotpotqa": args.max_new}
    eos_ids = set()
    fw = harness.forward_kwargs_of(model)
    row, skip = run_row(model, tokenizer, record, 0, args, cfg768, cfg3072, device,
                        templates, maxlens, False, eos_ids, fw,
                        lbm.load_dataset2metric(None))
    fw = harness.forward_kwargs_of(model)
    checks.add("self-test row ran on CPU", row is not None and skip is None,
               f"skip={skip}")
    if row is None:
        print("SELF-TEST FAILED: row did not run")
        return 1
    arms = row["arms"]
    expected_arms = set(args.arms)
    missing = sorted(expected_arms - set(arms))
    checks.add("all requested arms produced a record", not missing,
               f"missing={missing} got={sorted(arms)}")
    required = ("prediction", "score", "kept_slots", "physical_kv_bytes",
                "logical_kv_bytes", "cache_layout", "anchors_consumed",
                "compile_s", "decode_s", "generated")
    bad = {arm: [key for key in required if key not in rec]
           for arm, rec in arms.items()}
    bad = {arm: keys for arm, keys in bad.items() if keys}
    checks.add("every arm has the required accounting fields", not bad, f"bad={bad}")
    gate = arms.get("qcc768_gate") or {}
    checks.add("QCC-768 gate arm records the label-free acceptance decision",
               isinstance(gate.get("gate"), dict)
               and gate["gate"].get("accept") in (True, False, None)
               and gate["gate"].get("gated_source") in ("candidate", "baseline")
               and int(gate["gate"].get("ref_len", 0)) > 0
               and isinstance(gate.get("candidate"), dict)
               and isinstance(gate.get("static"), dict),
               f"gate={ {k: gate.get('gate', {}).get(k) for k in ('accept','gated_source','ref_len')} }")
    sel_anchors = {arm: arms[arm].get("anchors_consumed")
                   for arm in ("adakev", "headkv", "cake", "rocketkv", "duoattention")}
    checks.add("anchor-channel selectors actually consumed the anchors",
               all(value is True for value in sel_anchors.values()),
               f"{sel_anchors}")
    gqa = arms.get("snapkv_gqa") or {}
    expanded = arms.get("snapkv768") or {}
    checks.add("GQA-aware SnapKV keeps native KV heads and avoids expanded duplication",
               gqa.get("cache_layout") == "native_kv_heads"
               and gqa.get("anchors_consumed") is False
               and int(gqa.get("kept_slots", 0)) > 0
               and int(gqa.get("physical_kv_bytes", 0)) > 0
               and int(gqa.get("physical_kv_bytes", 0))
               < int(expanded.get("physical_kv_bytes", 1)),
               f"gqa_layout={gqa.get('cache_layout')} "
               f"gqa_bytes={gqa.get('physical_kv_bytes')} "
               f"expanded_bytes={expanded.get('physical_kv_bytes')}")
    small = arms.get("snapkv192") or {}
    checks.add("snapkv192 expanded arm is a smaller-budget control",
               int(small.get("kept_slots", 0)) == int(args.snapkv192_capacity)
               and int(small.get("physical_kv_bytes", 0)) > 0
               and int(small.get("physical_kv_bytes", 0))
               < int(expanded.get("physical_kv_bytes", 1)),
               f"kept={small.get('kept_slots')} bytes={small.get('physical_kv_bytes')}")
    gate_arm = arms.get("qcc768_gate") or {}
    m1 = (gate_arm.get("method") or {}).get("m1") or {}
    checks.add("M1 candidate cap: <=candidate_max pool, singles+doubles recorded",
               int(m1.get("candidate_max", -1)) == int(args.candidate_max)
               and int(m1.get("n_singles_selected", 0)) > 0
               and int(m1.get("n_pool", 0))
               <= int(args.candidate_max)
               and int(m1.get("n_plans_replayed", 0)) == int(args.plans),
               f"m1={ {k: m1.get(k) for k in ('candidate_max','n_singles_selected','n_doubles','n_pool','doubles_overflow_skipped')} }")
    checks.add("M1 d_out-quantile singles are ordered and inside the replayed pool",
               m1.get("single_plan_ids")
               and all(0 <= int(pid) < int(args.plans) for pid in m1["single_plan_ids"])
               and m1["single_plan_ids"] == sorted(m1["single_plan_ids"]),
               f"single_ids={m1.get('single_plan_ids')} double_ids={m1.get('double_plan_ids')}")
    checks.add("M1 trigger interface is present and defaults to disabled",
               (gate_arm.get("method") or {}).get("trigger") is None
               and args.trigger_threshold is None,
               f"trigger={(gate_arm.get('method') or {}).get('trigger')}")
    gqa_prefix = arms.get("snapkv_gqa_prefix") or {}
    gqa = arms.get("snapkv_gqa") or {}
    checks.add("P0.1 snapkv_gqa_prefix: fair gated GQA-SnapKV at QCC-gate bytes",
               isinstance(gqa_prefix.get("gate"), dict)
               and gqa_prefix["gate"].get("accept") in (True, False)
               and gqa_prefix["gate"].get("gated_source") in ("candidate", "baseline")
               and gqa_prefix.get("cache_layout") == "native_kv_heads"
               and int(gqa_prefix["gate"].get("ref_len", 0)) > 0
               and int(gqa_prefix.get("physical_kv_bytes", -1))
               == int(gqa.get("physical_kv_bytes", -2))
               and int(gqa_prefix.get("physical_kv_bytes", -1))
               == int(arms.get("qcc768_static", {}).get("physical_kv_bytes", -3)),
               f"gate={ {k: gqa_prefix.get('gate', {}).get(k) for k in ('accept','gated_source','ref_len')} } "
               f"bytes={gqa_prefix.get('physical_kv_bytes')} qcc_bytes="
               f"{arms.get('qcc768_static', {}).get('physical_kv_bytes')}")
    checks.add("P0.1 snapkv_gqa_prefix output follows the ref-prefix decision",
               gqa_prefix.get("score") == (
                   gqa_prefix["gate"]["baseline"]["score"]
                   if gqa_prefix["gate"].get("gated_source") == "baseline"
                   else gqa_prefix["gate"]["candidate"]["score"])
               and int((gqa_prefix.get("cost") or {}).get("additional_decodes", -1)) == 0,
               f"source={gqa_prefix.get('gate', {}).get('gated_source')} "
               f"score={gqa_prefix.get('score')} cost={gqa_prefix.get('cost')}")

    budget_arm = arms.get("qcc_budget_select")
    floor = int(args.budget_floor)
    budgets = [int(b) for b in args.budget_candidates if int(b) >= floor]
    bm = (budget_arm or {}).get("method") or {}
    per_budget = bm.get("per_budget") or []
    checks.add("M2 budget-select respects the floor and records every budget",
               isinstance(budget_arm, dict)
               and sorted(int(item["budget"]) for item in per_budget) == sorted(budgets)
               and all(int(item["budget"]) >= floor for item in per_budget)
               and int(bm.get("chosen_budget", -1)) >= floor
               and int(bm.get("reference_budget", -1)) == max(budgets)
               and all("acceptable" in item and "prefix_margin_used" in item
                       and "dout_margin_used" in item for item in per_budget),
               f"chosen={bm.get('chosen_budget')} floor={floor} "
               f"budgets={bm.get('budgets_evaluated')}")
    checks.add("M2 budget-select uses non-inferiority (proxy margin) before size",
               bm.get("chosen_reason") in ("smallest_non_inferior_budget",
                                           "no_budget_non_inferior_falls_back_to_reference")
               and all(item.get("acceptable") in (True, False) for item in per_budget)
               and int(bm.get("prefix_margin", -1)) == int(args.budget_prefix_margin)
               and float(bm.get("dout_margin", -1.0)) == float(args.budget_dout_margin),
               f"reason={bm.get('chosen_reason')} ref_budget={bm.get('reference_budget')}")
    static_prefix = arms.get("static_qcc_prefix") or {}
    checks.add("P0.2 static_qcc_prefix: baseline-only gate with prefix cost recorded",
               (static_prefix.get("prefix_cost") or {}).get("decision")
               == "baseline_only_forced_reject"
               and int((static_prefix.get("prefix_cost") or {}).get("h", 0)) > 0
               and (static_prefix.get("prefix_cost") or {}).get("accept") is False
               and static_prefix.get("score") == (arms.get("qcc768_static") or {}).get("score"),
               f"prefix_cost={ {k: static_prefix.get('prefix_cost', {}).get(k) for k in ('h','accept','decision')} }")
    snapkv_prefix = arms.get("snapkv_prefix") or {}
    checks.add("P0.2 snapkv_prefix: ref-prefix gated candidate with consistent output",
               isinstance(snapkv_prefix.get("gate"), dict)
               and snapkv_prefix["gate"].get("accept") in (True, False)
               and snapkv_prefix["gate"].get("gated_source") in ("candidate", "baseline")
               and int(snapkv_prefix["gate"].get("ref_len", 0)) > 0
               and snapkv_prefix.get("score") == (
                   snapkv_prefix["gate"]["baseline"]["score"]
                   if snapkv_prefix["gate"].get("gated_source") == "baseline"
                   else snapkv_prefix["gate"]["candidate"]["score"]),
               f"gate={ {k: snapkv_prefix.get('gate', {}).get(k) for k in ('accept','gated_source','ref_len')} }")
    checks.add("QCC selection family is recorded (default observation-only)",
               (row.get("qcc_selection") or {}).get("blend") == "none"
               and (row.get("qcc_selection") or {}).get("scores_blended") is False,
               f"qcc_selection={row.get('qcc_selection')}")

    # ---- blend_lex QCC family (structural: mass channel) -----------------------
    blend_args = SimpleNamespace(**{**vars(args)})
    blend_args.qcc_blend = "sym"
    blend_args.blend_alpha = 0.5
    blend_args.prefix_candidates = 0
    blend_args.budget_select = False
    blend_args.qcc3072 = False
    blend_args.arms = [arm for arm in blend_args.arms if arm != "qcc3072"]
    blend_row, _blend_skip = run_row(model, tokenizer, record, 0, blend_args,
                                     cfg768, None, device, templates, maxlens,
                                     False, eos_ids, fw,
                                     lbm.load_dataset2metric(None))
    blend_sel = (blend_row or {}).get("qcc_selection") or {}
    checks.add("blend_lex QCC arm runs with the accumulated-attention mass channel",
               blend_sel.get("blend") == "sym"
               and blend_sel.get("scores_blended") is True
               and blend_sel.get("shipped_path") is True
               and "qcc768_static" in (blend_row or {}).get("arms", {})
               and "qcc768_gate" in (blend_row or {}).get("arms", {})
               and not {k: v for k, v in ((blend_row or {}).get("arm_errors") or {}).items()
                        if k.startswith("qcc")},
               f"qcc_selection={blend_sel} errors={(blend_row or {}).get('arm_errors')}")
    checks.add("blend mode keeps width/decode invariants",
               (blend_row or {}).get("arms", {}).get("qcc768_static", {}).get("kept_slots") == 768
               and (blend_row or {}).get("arms", {}).get("qcc768_gate", {}).get("kept_slots") == 768
               and (blend_row or {}).get("arms", {}).get("qcc768_gate", {}).get("gate", {})
               .get("accept") in (True, False),
               f"kept={ (blend_row or {}).get('arms', {}).get('qcc768_static', {}).get('kept_slots') }")

    # ---- prefix-guided candidate helper (evidence pages from ref prefix) ------
    prefix_prompt = ("Alice visited Paris last year and wrote about the harbour. "
                     "The bronze plate reads KX-7741 = 47. "
                     + "The archive records routine notes about the weather. " * 8
                     + "\nQuestion: Where did she go?")
    prefix_ids = [ord(ch) for ch in prefix_prompt]
    prefix_cfg_args = SimpleNamespace(prefix_candidates=2, prefix_page_size=16)
    plans_px, px_info = prefix_evidence_plans(
        prefix_prompt, tokenizer, len(prefix_ids),
        [ord(ch) for ch in "Paris"], cfg768, prefix_cfg_args,
        anchors=[], forced_list=[], mandatory_pins=[], target=768,
        length=len(prefix_ids))
    paris_token = prefix_prompt.index("Paris")
    checks.add("prefix-guided candidates locate evidence mentioned by the reference",
               px_info.get("n_generated", 0) >= 1
               and "Paris" in px_info.get("evidence_terms", [])
               and any(any(abs(int(pos) - paris_token) <= 3 for pos in plan["positions"])
                       for plan in plans_px),
               f"n={px_info.get('n_generated')} terms={px_info.get('evidence_terms')} "
               f"positions={px_info.get('evidence_positions')}")
    plans_blocked, blocked_info = prefix_evidence_plans(
        prefix_prompt, tokenizer, len(prefix_ids),
        [ord(ch) for ch in "Question"], cfg768, prefix_cfg_args,
        anchors=[], forced_list=[], mandatory_pins=[], target=768,
        length=len(prefix_ids))
    checks.add("prefix-guided candidates exclude terms already named in the question",
               blocked_info.get("n_generated") == 0,
               f"n={blocked_info.get('n_generated')} reason={blocked_info.get('reason')}")

    # ---- prefix candidates are trigger-gated end-to-end ----------------------
    triggered_prefix_args = SimpleNamespace(**{**vars(args)})
    triggered_prefix_args.trigger_threshold = 0.0
    triggered_prefix_args.trigger_feature = "d0"
    triggered_prefix_args.prefix_candidates = 2
    triggered_prefix_args.budget_select = False
    triggered_prefix_args.qcc3072 = False
    triggered_prefix_args.arms = [arm for arm in triggered_prefix_args.arms
                                  if arm != "qcc3072"]
    trig_prefix_row, _ = run_row(model, tokenizer, record, 0,
                                 triggered_prefix_args, cfg768, None, device,
                                 templates, maxlens, False, eos_ids, fw,
                                 lbm.load_dataset2metric(None))
    trig_gate = ((trig_prefix_row or {}).get("arms", {}).get("qcc768_gate") or {})
    trig_method = trig_gate.get("method") or {}
    prefix_meta = trig_method.get("prefix_candidates") or {}
    checks.add("prefix-guided candidates are only generated when the trigger fires",
               prefix_meta.get("enabled") is True
               and prefix_meta.get("trigger_gated") is True
               and trig_method.get("trigger", {}).get("triggered") is True
               and int((trig_method.get("m1") or {}).get("n_plans_replayed", 0))
               == int(args.plans),
               f"prefix_meta={ {k: prefix_meta.get(k) for k in ('enabled','trigger_gated','n_generated','n_added')} } "
               f"trigger={ (trig_method.get('trigger') or {}).get('triggered') }")

    # M1 trigger branches: fire when the observable feature crosses the threshold and
    # skip the search (static baseline) when it does not.
    for label, threshold, expect_fired in (("fire", 0.0, True),
                                           ("skip", 1e9, False)):
        trigger_args = SimpleNamespace(**{**vars(args)})
        trigger_args.trigger_threshold = float(threshold)
        trigger_args.trigger_feature = "d0"
        trigger_args.candidate_max = 4
        trigger_row, _ = run_row(model, tokenizer, record, 0, trigger_args, cfg768,
                                 cfg3072, device, templates, maxlens, False,
                                 eos_ids, fw, lbm.load_dataset2metric(None))
        trigger_arm = (trigger_row or {}).get("arms", {}).get("qcc768_gate") or {}
        trigger_method = trigger_arm.get("method") or {}
        trigger_info = trigger_method.get("trigger") or {}
        skipped = trigger_method.get("search_skipped")
        if expect_fired:
            checks.add("M1 trigger FIRE branch runs the search and records the feature",
                       trigger_info.get("triggered") is True
                       and trigger_info.get("feature_value") is not None
                       and skipped is None and trigger_arm.get("gate"),
                       f"trigger={ {k: trigger_info.get(k) for k in ('feature','feature_value','threshold','triggered')} }")
        else:
            checks.add("M1 trigger SKIP branch returns the static baseline",
                       trigger_info.get("triggered") is False
                       and skipped == "trigger_not_fired"
                       and trigger_arm["gate"].get("gated_source") == "baseline"
                       and trigger_arm["gate"].get("accept") is False,
                       f"triggered={trigger_info.get('triggered')} skipped={skipped} "
                       f"source={trigger_arm['gate'].get('gated_source')}")

    checks.add("PyramidKV arm is annotated as not consuming anchors",
               arms.get("pyramid768", {}).get("anchors_consumed") is False,
               f"pyramid anchors_consumed={arms.get('pyramid768', {}).get('anchors_consumed')}")
    checks.add("SnapKV arm reports expanded-GQA physical bytes",
               arms.get("snapkv768", {}).get("cache_layout") == "per_query_head_expanded_gqa"
               and int(arms.get("snapkv768", {}).get("physical_kv_bytes", 0)) > 0,
               f"layout={arms.get('snapkv768', {}).get('cache_layout')} "
               f"bytes={arms.get('snapkv768', {}).get('physical_kv_bytes')}")
    checks.add("QCC-3072 arm ran at a wider state",
               int(arms.get("qcc3072", {}).get("kept_slots", 0))
               > int(arms.get("qcc768_static", {}).get("kept_slots", 0)),
               f"qcc3072={arms.get('qcc3072', {}).get('kept_slots')} "
               f"qcc768={arms.get('qcc768_static', {}).get('kept_slots')}")
    checks.add("all kept widths are positive and bounded by the prompt",
               all(0 < int(rec["kept_slots"]) <= int(row["prompt_tokens"])
                   for rec in arms.values()),
               f"prompt_tokens={row['prompt_tokens']}")
    checks.add("scores are in [0, 1]", all(
        0.0 <= float(rec["score"]) <= 1.0 for rec in arms.values()
        if rec.get("score") is not None), "")
    # analysis block on the single synthetic row
    analysis = build_analysis([row], args, _load_cpu_row_keys())
    checks.add("analysis block contains the same-budget table + paired diffs + overlap",
               isinstance(analysis.get("same_budget_table"), dict)
               and isinstance(analysis.get("paired_vs_qcc768_gate"), dict)
               and "row_set_overlap_with_cpu_tables" in analysis
               and isinstance(analysis.get("byte_budget_mapping"), dict)
               and "snapkv_gqa_768_native_heads" in
               analysis["byte_budget_mapping"].get("reference_states", {})
               and isinstance(analysis.get("p1_gate_diagnostics"), dict)
               and "gate_rejected_but_candidate_correct" in
               analysis["p1_gate_diagnostics"].get("summary", {}),
               f"table_arms={sorted(analysis.get('same_budget_table', {}))}")
    checks.add("CPU path does not initialise CUDA", not torch.cuda.is_initialized(), "")
    print("=" * 78)
    print(json.dumps({"out": str(out_path), "arms": sorted(arms),
                      "checks": [{"name": c["name"], "ok": c["ok"]}
                                 for c in checks.rows]}, indent=1))
    print("=" * 78)
    if not checks.all_ok:
        failed = [c["name"] for c in checks.rows if not c["ok"]]
        print(f"SELF-TEST FAILED: {failed}")
        return 1
    print(f"SELF-TEST PASSED: {len(checks.rows)} CHECK rows true")
    return 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="SOTA GPU multi-arm comparison (QCC+gate vs 2024-26 selectors)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--model", default=None)
    parser.add_argument("--label", default=None)
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--budget", type=int, default=768)
    parser.add_argument("--attn-budget", type=int, default=256)
    parser.add_argument("--lex-cap", type=int, default=512)
    parser.add_argument("--obs", type=int, default=64)
    parser.add_argument("--nsink", type=int, default=4)
    parser.add_argument("--dilate", type=int, default=9)
    parser.add_argument("--pool", type=int, default=7)
    parser.add_argument("--scoring", default="last", choices=("last", "mean", "max"))
    parser.add_argument("--max-input-tokens", type=int, default=32768)
    parser.add_argument("--truncation", default="head_tail", choices=("head_tail", "skip"))
    parser.add_argument("--chat-template", default="auto", choices=("auto", "on", "off"))
    parser.add_argument("--prefill-chunk", type=int, default=8192)
    parser.add_argument("--key-chunk", type=int, default=4096)
    parser.add_argument("--max-new", type=int, default=None)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--progress", default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--checkpoint-every", type=int, default=20)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bfloat16",
                        choices=("bfloat16", "float16", "float32"))
    parser.add_argument("--attn-impl", default="sdpa")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--tiny-random-model", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    # arm list / gate
    parser.add_argument("--arms", nargs="+", default=list(DEFAULT_ARMS))
    parser.add_argument("--accept-mode", default="ref-prefix",
                        choices=("none", "replay-ratio", "ref-prefix", "combined"))
    parser.add_argument("--ref-tokens", type=int, default=4)
    parser.add_argument("--replay-ratio-beta", type=float, default=0.6)
    parser.add_argument("--replay-suffix", type=int, default=32)
    parser.add_argument("--replay-prefix", type=int, default=16)
    parser.add_argument("--replay-chunk", type=int, default=32)
    parser.add_argument("--plans", type=int, default=120)
    parser.add_argument("--plan-page-sizes", nargs="+", type=int,
                        default=[16, 32, 64, 128])
    parser.add_argument("--plan-tie-epsilon", type=float, default=1e-6)
    parser.add_argument("--plan-tie-epsilon-mode", default="abs", choices=("abs", "rel"))
    parser.add_argument("--replay-dtype", default="cache", choices=("cache", "float32"))
    parser.add_argument("--score-dtype", default="cache", choices=("cache", "float32"))
    parser.add_argument("--page-score-quantum", type=float, default=1e-6)
    # snapkv recipe
    parser.add_argument("--snapkv-capacity", type=int, default=768,
                        help="expanded SnapKV capacity per QUERY head (snapkv768 arm)")
    parser.add_argument("--snapkv192-capacity", type=int, default=192,
                        help="expanded SnapKV capacity per query head for the snapkv192 arm")
    parser.add_argument("--snapkv-gqa-capacity", type=int, default=768,
                        help="native-KV-head capacity for the GQA-aware SnapKV arm")
    parser.add_argument("--snapkv-gqa-aggregate", default="mean",
                        choices=("mean", "sum", "max"),
                        help="how query-head importance is aggregated within a GQA group")
    # M1: small candidate subset + online trigger
    parser.add_argument("--candidate-max", type=int, default=0,
                        help="M1: cap the decoded/considered gate candidates (e.g. 12 = 8 "
                             "d_out-quantile singles + 4 complementary double pages); "
                             "0 = historical full pool")
    parser.add_argument("--trigger-threshold", type=float, default=None,
                        help="M1: online trigger on an observable feature; search fires "
                             "only when triggered (default off; threshold from dev set)")
    parser.add_argument("--trigger-feature", default="d0",
                        choices=("d0", "recent_mass", "anchor_coverage"),
                        help="observable feature for --trigger-threshold: d0 (fire when "
                             ">= threshold), recent_mass/anchor_coverage (fire when "
                             "<= threshold)")
    # QCC selection family: observation-only (historical) vs shipped blend_lex
    parser.add_argument("--qcc-blend", default="none",
                        choices=("none", "sym", "mean", "union"),
                        help="QCC selection scores: none = observation+lex (current "
                             "sota_gpu), sym = shipped mass.blend_rank(obs, mass, alpha) "
                             "(the shipped blend_lex path), mean/union = "
                             "retention_blend.blend_scores; mass = accumulated-attention "
                             "over the whole prefill (retention_blend.prefill_with_mass)")
    parser.add_argument("--blend-alpha", type=float, default=0.5,
                        help="weight of the accumulated-attention ranking in the blend "
                             "(shipped RetentionConfig default 0.5)")
    # prefix-guided candidate generation (rescues plans absent from the attention pool)
    parser.add_argument("--prefix-candidates", type=int, default=0,
                        help="generate up to this many evidence-page candidates from the "
                             "Full-KV reference prefix (proper nouns/numbers not named in "
                             "the question); only generated when the M1 trigger fires")
    parser.add_argument("--prefix-page-size", type=int, default=32,
                        help="page size (tokens) for prefix-guided evidence candidates")
    # M2: budget selection
    parser.add_argument("--budget-select", action="store_true",
                        help="M2: evaluate QCC budgets 384/768/1536/3072 and pick the "
                             "smallest budget whose answer matches the best reference-"
                             "prefix agreement (recording every budget's cost)")
    parser.add_argument("--budget-candidates", nargs="+", type=int,
                        default=[384, 768, 1536, 3072])
    parser.add_argument("--budget-floor", type=int, default=768,
                        help="M2 fix: never select a budget below this floor "
                             "(default 768; the 384-slot myopic choice was the bug)")
    parser.add_argument("--budget-prefix-margin", type=int, default=0,
                        help="M2 fix: a budget is non-inferior when its reference-prefix "
                             "match count is within this margin of the upper-budget "
                             "reference (0 = must match exactly)")
    parser.add_argument("--budget-dout-margin", type=float, default=0.0,
                        help="M2 fix: acceptable replay divergence slack vs the "
                             "upper-budget reference (lower d_out is better)")
    parser.add_argument("--snapkv-window", type=int, default=32)
    parser.add_argument("--snapkv-kernel", type=int, default=5)
    parser.add_argument("--snapkv-pooling", default="avgpool", choices=("avgpool", "maxpool"))
    # optional wider QCC arm
    parser.add_argument("--qcc3072", action="store_true",
                        help="also run QCC at 3072 slots (attn=1536 + anchors=1536, dilate=1)")
    parser.add_argument("--qcc3072-budget", type=int, default=3072)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)
    if args.device == "cpu" and args.dtype != "float32":
        print(f"[sota] --device cpu -> forcing --dtype float32 (was {args.dtype})",
              flush=True)
        args.dtype = "float32"
    unknown = [arm for arm in args.arms
               if arm not in DEFAULT_ARMS + ["qcc3072"]]
    if unknown:
        parser.error(f"unknown arm(s) {unknown}; choose from "
                     f"{DEFAULT_ARMS + ['qcc3072']}")
    if args.qcc3072 and "qcc3072" not in args.arms:
        args.arms.append("qcc3072")
    if args.budget_select and "qcc_budget_select" not in args.arms:
        args.arms.append("qcc_budget_select")
    if args.self_test:
        return args
    if not args.model:
        parser.error("--model is required")
    if not args.out:
        parser.error("--out is required (or use --self-test)")
    if args.progress is None:
        args.progress = str(args.out) + ".progress.jsonl"
    if args.label is None:
        args.label = Path(str(args.model)).name
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    force_deterministic_math()
    if args.self_test:
        return self_test_main(args)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but torch.cuda.is_available() is False")
    cfg768, cfg3072 = build_configs(args)
    model, tokenizer = load_model_and_tokenizer(args)
    use_chat_template = resolve_use_chat_template(args, tokenizer)
    tasks, manifest, templates, maxlens, records = load_dataset(args)
    eos_ids = harness.eos_token_ids(model)
    fw = harness.forward_kwargs_of(model)
    print(f"[sota] model={args.model} label={args.label} device={device} "
          f"tasks={tasks} limit={args.limit} records={len(records)} "
          f"arms={args.arms} qcc3072={args.qcc3072}", flush=True)
    summary, _artifact = run_suite(model, tokenizer, args, cfg768, cfg3072, device,
                                   templates, maxlens, use_chat_template, eos_ids, fw,
                                   records, Path(args.out), Path(args.progress))
    print(json.dumps(summary["analysis"]["same_budget_table"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
