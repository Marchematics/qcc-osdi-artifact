"""Controlled query-source study with the fixed published workloads."""
from __future__ import annotations
import argparse
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
import time
import json
import numpy as np
import torch
from artifacts_v21 import MIB, checkpoint, digest
from runtime._compiler import Cursor, _clone_winner, _gather, _prefill, _reference, advance
from runtime.compiler import Config, _combined, _features, _lexical, _pins, _pooled, _ranked_lex, _select
from runtime.lookahead import capture_queries
from runtime.paged_backend import PAGE, PhysicalPagedKVPool
from study_v21 import MIX, QA, anon, arm_config, cases_for, score, setup
from serial import paired


def preregistration(path, expected_sha):
    path=Path(path)
    if digest(path)!=expected_sha:
        raise ValueError("Configuration differs from the selected source package")
    registered=json.loads(path.read_text())
    return registered, Config(**registered['compiler'])


COHORTS = {
    "1a": ("Llama-3.2-1B-Instruct", 512, QA, 200, None, 555, 400),
    "1c": ("Qwen2.5-3B-Instruct", 1536, MIX, None, 60, 180, 180),
}

ARM_ORDER = (
    # Pure single-factor query-source swap under FIXED anchors, value weighting, pooling, start token, and paged backend:
    "fixed_prompt_q",       # alpha_ref=0.0, gamma=0.5, question-lex=0.08, kernel=5, decode from tok 1
    "fixed_pseudo_q",       # alpha_ref=0.25 (SnapKV-draft pseudo queries), gamma=0.5, question-lex=0.08, kernel=5, decode from tok 1
    "fixed_full_q",         # alpha_ref=0.25 (Exact Full-cache queries), gamma=0.5, question-lex=0.08, kernel=5, decode from tok 1
    # Pure single-factor query-source swap with zero value/lexical weighting (gamma=0, rho_lex=0):
    "bare_prompt_q",        # alpha_ref=0.0, gamma=0.0, rho_lex=0.0, kernel=5, decode from tok 1
    "bare_pseudo_q",        # alpha_ref=0.25 (SnapKV-draft pseudo queries), gamma=0.0, rho_lex=0.0, kernel=5, decode from tok 1
    "bare_full_q",          # alpha_ref=0.25 (Exact Full-cache queries), gamma=0.0, rho_lex=0.0, kernel=5, decode from tok 1
    # Stepwise factor completion to RefBase:
    "full_q_plus_val",      # bare_full_q + value norm gamma=0.5 (rho_lex=0.0), decode from tok 1
    "refbase_nocursor",     # exact RefBase S0 layout (+ question+ref lexical bridge rho=0.08), decode from tok 1
    "refbase_cursor",       # exact RefBase S0 layout + verified cursor continuation from h!
)


@torch.inference_mode()
def build_case_arms(g, model, tok, case, args, cfg, width: int, eos: set[int], settings: Config):
    cap = case["cap"]
    h = settings.horizon(cap, step_matched=False)
    ids = case["ctx"]["ids"].to(model.device)
    length = ids.shape[1]
    target = min(length, width)

    dense, first, obs = _prefill(model, ids, 32, cfg.prefill_chunk, h - 1 if target < length else 0, target < length)
    first_token = int(first.argmax())

    if target == length:
        out = {}
        for arm in ARM_ORDER:
            c_clone = _clone_winner(dense, dense, 0, length)
            out[arm] = (c_clone, [first_token], length, 0.0)
        del dense
        return out

    # 1. Prompt-only features (dense.seq_len == length)
    q_empty = [[] for _ in model.model.layers]
    feat_prompt = [(p, r, v) for p, r, v, _ in _features(g, model, dense, obs, q_empty, length)]

    # 2. SnapKV-draft 8-step pseudo-response queries (dense.seq_len still == length!)
    t_ps = time.perf_counter()
    snap_idx = g.snapkv_gqa_indices(
        model, obs, dense, length, capacity=target,
        window=32, kernel=args.snapkv_kernel,
        pooling=args.snapkv_pooling, aggregate=args.snapkv_gqa_aggregate,
    )
    draft_cache = _gather(dense, [x[None] for x in snap_idx], length)
    draft_cursor = Cursor(draft_cache, [first_token], length, {})
    with capture_queries(model) as q_pseudo:
        advance(model, draft_cursor, h, eos)
    del draft_cursor, draft_cache
    torch.cuda.synchronize()
    pseudo_s = time.perf_counter() - t_ps
    feat_pseudo = [(p, r, v) for p, r, v, _ in _features(g, model, dense, obs, q_pseudo, length)]

    # 3. Exact Full-reference 8-step queries in-place on dense (matching compiler_v19.py RefBase verbatim!)
    t_rf = time.perf_counter()
    with capture_queries(model) as q_full:
        ref_tokens, _ = _reference(model, dense, first, length, h, eos)
    torch.cuda.synchronize()
    full_s = time.perf_counter() - t_rf
    feat_full = [(p, r, v) for p, r, v, _ in _features(g, model, dense, obs, q_full, length)]

    question_lex, bridge_lex = _lexical(case, tok, ref_tokens)
    pins_none = _pins(length, target)
    pins_q_only = _pins(length, target, question_lex[:int(target * settings.rho_lex)])
    pins_q_bridge = _pins(length, target, _ranked_lex(question_lex, bridge_lex)[:int(target * settings.rho_lex)])

    cfg_prompt_val = replace(settings, alpha_ref=0.0)
    cfg_prompt_bare = replace(settings, alpha_ref=0.0, gamma=0.0, rho_lex=0.0)
    cfg_ref_bare = replace(settings, gamma=0.0, rho_lex=0.0)
    cfg_ref_val = replace(settings, rho_lex=0.0)

    def gather_layout(feats, c_obj, pins):
        scores = [_pooled(_combined(p, r, v, c_obj), 5) for p, r, v in feats]
        sel = [_select(s, target, pins) for s in scores]
        return _gather(dense, [x[None] for x in sel], length)

    prepared = {}
    specs = [
        ("fixed_prompt_q", feat_prompt, cfg_prompt_val, pins_q_only, 0.0, False),
        ("fixed_pseudo_q", feat_pseudo, settings, pins_q_only, pseudo_s, False),
        ("fixed_full_q", feat_full, settings, pins_q_only, full_s, False),
        ("bare_prompt_q", feat_prompt, cfg_prompt_bare, pins_none, 0.0, False),
        ("bare_pseudo_q", feat_pseudo, cfg_ref_bare, pins_none, pseudo_s, False),
        ("bare_full_q", feat_full, cfg_ref_bare, pins_none, full_s, False),
        ("full_q_plus_val", feat_full, cfg_ref_val, pins_none, full_s, False),
        ("refbase_nocursor", feat_full, settings, pins_q_bridge, full_s, False),
        ("refbase_cursor", feat_full, settings, pins_q_bridge, full_s, True),
    ]
    for arm, feats, c_obj, pins, look_s, use_cursor in specs:
        t0 = time.perf_counter()
        cache = gather_layout(feats, c_obj, pins)
        if use_cursor:
            cur = Cursor(cache, [first_token], length, {})
            advance(model, cur, len(ref_tokens), eos)
            toks = list(cur.tokens)
            committed = _clone_winner(cur.cache, dense, 0, target + len(toks) - 1)
            next_pos = cur.next_position
            del cur
        else:
            toks = [first_token]
            committed = _clone_winner(cache, dense, 0, target)
            next_pos = length
        del cache
        torch.cuda.synchronize()
        prep_s = look_s + (time.perf_counter() - t0)
        prepared[arm] = (committed, toks, next_pos, prep_s)

    del dense, obs, feat_prompt, feat_pseudo, feat_full
    return prepared


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cohort", choices=COHORTS)
    p.add_argument("--freeze", required=True)
    p.add_argument("--freeze-sha", required=True)
    opt = p.parse_args()
    freeze = Path(opt.freeze)
    registered, settings = preregistration(freeze, opt.freeze_sha)
    model_name, width, tasks, raw_limit, stop_per_task, n, groups = COHORTS[opt.cohort]
    g, model, tok, eos = setup(model_name)
    args, cfg = arm_config(g, model_name, width)
    cases, skipped = cases_for(
        g, tok, args, cfg, tasks, "test",
        stop_per_task=stop_per_task, distinct=stop_per_task is not None, raw_limit=raw_limit,
    )
    if set(registered["calibration_context_sha256"]) & {c["context_sha256"] for c in cases}:
        raise RuntimeError("ablation cohort overlaps calibration")
    if (len(cases), len({c["context_sha256"] for c in cases})) != (n, groups):
        raise RuntimeError("unexpected cohort size")
    metric = g.lbm.load_dataset2metric(args.cache_dir)

    c = model.config
    head_dim = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    page_bytes = (
        2 * c.num_hidden_layers * c.num_key_value_heads * head_dim * PAGE
        * next(model.parameters()).element_size()
    )
    bytes_budget = (2 if opt.cohort == "1c" else 1) * 2 ** 30
    largest = max(min(x["ctx"]["prompt_tokens"], width) + x["cap"] + 8 for x in cases)
    blocks = max(bytes_budget // page_bytes, 16 * PhysicalPagedKVPool.blocks_needed(largest))
    pool = PhysicalPagedKVPool(model, blocks, max_batch=16)

    name = f"ablation_query_{opt.cohort}"
    rows = []
    with torch.inference_mode(), pool.install(model):
        for start in range(0, len(cases), 16):
            batch_cases = cases[start:start + 16]
            per_case_arms = [
                build_case_arms(g, model, tok, case, args, cfg, width, eos, settings)
                for case in batch_cases
            ]
            for arm in ARM_ORDER:
                active = {}
                for rid, (case, prepared) in enumerate(zip(batch_cases, per_case_arms)):
                    cache, toks, next_pos, prep_s = prepared.pop(arm)
                    row = anon(case) | dict(arm=arm, width=width, prep_s=prep_s, decode_s=0.0, initial_prefix=len(toks))
                    if toks[-1] in eos or len(toks) >= case["cap"]:
                        del cache
                        row.update(gen_len=len(toks), status="ok", score=score(g, tok, case, toks, metric))
                        rows.append(row)
                        continue
                    cap_slots = min(case["ctx"]["prompt_tokens"], width) + case["cap"] - 1
                    pool.commit(rid, cache, next_pos, cap_slots)
                    del cache
                    active[rid] = (case, toks, row)
                torch.cuda.synchronize()
                while active:
                    rids = list(active)
                    t0 = time.perf_counter()
                    nxt = pool.decode(model, rids, [active[i][1][-1] for i in rids]).argmax(-1).tolist()
                    dt = time.perf_counter() - t0
                    for i, token in zip(rids, nxt):
                        case, toks, row = active[i]
                        toks.append(token)
                        row["decode_s"] += dt
                        if token in eos or len(toks) >= case["cap"]:
                            pool.release(i)
                            del active[i]
                            row.update(gen_len=len(toks), status="ok", score=score(g, tok, case, toks, metric))
                            rows.append(row)
            finished = min(start + 16, len(cases))
            checkpoint(name, "running", rows=rows, n_rows=finished, cohort=opt.cohort, model=model_name, width=width)
            print(name, finished, "/", len(cases), flush=True)

    lookup = {(r["case_id"], r["arm"]): r for r in rows}
    arm_summary = {}
    for arm in ARM_ORDER:
        ar = [r for r in rows if r["arm"] == arm]
        by_task = defaultdict(list)
        for r in ar:
            by_task[r["task"]].append(r["score"])
        arm_summary[arm] = {
            "n": len(ar),
            "mean_score": float(np.mean([r["score"] for r in ar])),
            "mean_prep_s": float(np.mean([r["prep_s"] for r in ar])),
            "mean_decode_s": float(np.mean([r["decode_s"] for r in ar])),
            "per_task": {t: float(np.mean(vs)) for t, vs in sorted(by_task.items())},
        }
    key_pairs = [
        ("fixed_full_q", "fixed_prompt_q"),
        ("fixed_full_q", "fixed_pseudo_q"),
        ("fixed_pseudo_q", "fixed_prompt_q"),
        ("bare_full_q", "bare_prompt_q"),
        ("bare_full_q", "bare_pseudo_q"),
        ("bare_pseudo_q", "bare_prompt_q"),
        ("full_q_plus_val", "bare_full_q"),
        ("refbase_nocursor", "full_q_plus_val"),
        ("refbase_cursor", "refbase_nocursor"),
        ("refbase_cursor", "fixed_full_q"),
        ("refbase_cursor", "bare_prompt_q"),
    ]
    paired_cis = {}
    for a, b in key_pairs:
        grp = defaultdict(list)
        for r in [x for x in rows if x["arm"] == a]:
            grp[r["context_sha16"]].append(r["score"] - lookup[r["case_id"], b]["score"])
        paired_cis[f"{a}_vs_{b}"] = paired(grp)

    checkpoint(
        name, "verified", rows=rows, n_rows=len(cases), cohort=opt.cohort, model=model_name,
        width=width, arm_summary=arm_summary, paired_cis=paired_cis,
        test_config_sha256=digest(freeze), skipped=skipped,
    )


if __name__ == "__main__":
    main()
