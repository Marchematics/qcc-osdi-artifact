"""Shared workload setup, deterministic splits, and bootstrap helpers for v21."""
from __future__ import annotations

import hashlib
import importlib.util
import os
from pathlib import Path
import sys

import numpy as np

from artifacts_v21 import initialize_cuda

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "source"
MIX = ("gov_report", "multi_news", "qasper")
QA = ("hotpotqa", "2wikimqa", "qasper", "narrativeqa")
NINE_TASK = (
    "hotpotqa", "2wikimqa", "qasper", "narrativeqa",
    "gov_report", "multi_news", "samsum", "triviaqa", "passage_retrieval_en",
)
CAPS = {"gov_report": 512, "multi_news": 512, "qasper": 128}


def setup(model_name: str, *, memory_fraction: float | None = None, max_input_tokens: int = 32768):
    initialize_cuda(memory_fraction=memory_fraction)
    for p in (SOURCE, SOURCE / "benchmarks", SOURCE / "experiments", SOURCE / "history"):
        s = str(p)
        if s not in sys.path:
            sys.path.insert(0, s)
    spec = importlib.util.spec_from_file_location("v19_harness", SOURCE / "experiments/sota_gpu_v3.frozen.py")
    g = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = g
    spec.loader.exec_module(g)
    model_args, _ = arm_config(g, model_name, 1536, max_input_tokens=max_input_tokens)
    model, tokenizer = g.load_model_and_tokenizer(model_args)
    return g, model, tokenizer, g.harness.eos_token_ids(model)


def arm_config(g, model_name: str, width: int, *, max_input_tokens: int = 32768):
    cache = Path(os.environ["V19_CACHE"])
    args = g.parse_args([
        "--model", str(cache / "models" / model_name), "--cache-dir", str(cache / "longbench"),
        "--out", "v21-unused.json", "--budget", str(width), "--attn-budget", str(width - width // 4),
        "--lex-cap", str(width // 4), "--dilate", "1", "--pool", "5", "--obs", "64",
        "--prefill-chunk", "4096", "--max-input-tokens", str(max_input_tokens), "--seed", "0",
    ])
    cfg, _ = g.build_configs(args)
    return args, cfg


def cases_for(g, tokenizer, args, cfg, tasks, split, *, stop_per_task=None, distinct=False, caps=None, raw_limit=None):
    cache = args.cache_dir
    chat = g.resolve_use_chat_template(args, tokenizer)
    templates = g.lbd.load_prompt_templates(cache)
    maximums = g.lbd.load_max_lengths(cache)
    cases, skipped = [], []
    seen = set()
    for task in tasks:
        taken = 0
        for row in g.lbd.load_records([task], cache, auto_download=False, limit=raw_limit):
            context = hashlib.sha256(row["context"].encode()).hexdigest()
            category = "calib" if int(context[:8], 16) / 0xffffffff < 0.30 else "test"
            if category != split or (distinct and context in seen):
                continue
            anonymous_id = hashlib.sha256(f"{task}|{row['_id']}".encode()).hexdigest()[:16]
            ctx, failure = g._prepare_ids(tokenizer, row, templates, chat, args, cfg)
            if failure:
                skipped.append({"task": task, "case_id": anonymous_id,
                                "context_sha16": context[:16], "reason": failure["reason"]})
                continue
            ctx["prompt_text"] = tokenizer.decode(ctx["ids"][0].tolist(), skip_special_tokens=False)
            cases.append(dict(task=task, context_sha256=context, case_id=anonymous_id,
                              ctx=ctx, record=row, cap=int((caps or {}).get(task, maximums[task]))))
            seen.add(context)
            taken += 1
            if stop_per_task and taken == stop_per_task:
                break
        if stop_per_task and taken != stop_per_task:
            raise ValueError(f"{split} cohort has {taken} unique {task} cases; requires {stop_per_task}")
    if len({x["context_sha256"][:16] for x in cases}) != len({x["context_sha256"] for x in cases}):
        raise RuntimeError("anonymized context digest collision")
    return cases, skipped


def anon(case):
    return {k: case[k] for k in ("task", "case_id", "cap")} | {
        "context_sha16": case["context_sha256"][:16], "prompt_len": case["ctx"]["prompt_tokens"]
    }


def score(g, tokenizer, case, tokens, metric):
    return float(g.lbm.score_record(case["task"], g._decode(tokenizer, tokens), case["record"], metric))


def paired(groups, *, rep=10000, seed=20261208):
    data = np.asarray([(sum(d), len(d)) for d in groups.values()], dtype=float)
    draw = np.random.default_rng(seed).integers(0, len(data), size=(rep, len(data)))
    samples = data[draw].sum(axis=1)
    return {"delta": float(data[:, 0].sum() / data[:, 1].sum()),
            "ci95": np.percentile(samples[:, 0] / samples[:, 1], [2.5, 97.5]).tolist(),
            "n_groups": len(groups), "n": int(data[:, 1].sum()), "n_boot": rep}


def paired_ratio(num_groups, den_groups, *, rep=10000, seed=20261208):
    keys = sorted(num_groups)
    if keys != sorted(den_groups):
        raise ValueError("mismatched groups in paired_ratio")
    num = np.asarray([(sum(num_groups[k]), len(num_groups[k])) for k in keys], dtype=float)
    den = np.asarray([(sum(den_groups[k]), len(den_groups[k])) for k in keys], dtype=float)
    draw = np.random.default_rng(seed).integers(0, len(keys), size=(rep, len(keys)))
    ns = num[draw].sum(axis=1)
    ds = den[draw].sum(axis=1)
    ratios = (ns[:, 0] / ns[:, 1]) / np.maximum(ds[:, 0] / ds[:, 1], 1e-12)
    point = (num[:, 0].sum() / num[:, 1].sum()) / max(den[:, 0].sum() / den[:, 1].sum(), 1e-12)
    return {"ratio": float(point),
            "ci95": np.percentile(ratios, [2.5, 97.5]).tolist(),
            "n_groups": len(keys), "n_boot": rep}
