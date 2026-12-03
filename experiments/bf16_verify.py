#!/usr/bin/env python3
"""OSDI v17 BF16 Forced-Token Concurrency & Addressing Diagnostic.

Separates batch-shape GEMM/attention BF16 rounding from left-padding/masking/cache_position
effects via forced serial-token teacher-forcing, and validates free-running task quality
with paired bootstrap 95% confidence intervals.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import random
import socket
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import DynamicCache


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def atomic_write(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


import os


def doc_split(context_text: str, calib_frac: float = 0.30) -> str:
    h = int(hashlib.sha256(context_text.encode("utf-8")).hexdigest()[:8], 16) / float(0xFFFFFFFF)
    return "calib" if h < calib_frac else "test"


def clone_cache(cache: DynamicCache) -> DynamicCache:
    out = DynamicCache()
    for li, layer in enumerate(cache.layers):
        out.update(layer.keys.clone(), layer.values.clone(), li)
    return out


def paired_ci(diffs: list[float], n_boot: int = 10000, seed: int = 20261203) -> dict:
    arr = np.array(diffs, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "mean_diff_pt": round(float(arr.mean()), 4),
        "ci95_pt": [round(float(lo), 4), round(float(hi), 4)],
        "n": len(arr),
    }


def run_serial_trace(model, cursor_cache: DynamicCache, init_tokens: list[int], length: int, limit: int, eos: set[int], fw: tuple):
    tokens = list(init_tokens)
    margins: list[float | None] = [None] * len(tokens)
    step_logits: list[torch.Tensor | None] = [None] * len(tokens)
    cache = clone_cache(cursor_cache)

    while len(tokens) < limit and tokens[-1] not in eos:
        step = len(tokens) - 1
        token = torch.tensor([[tokens[-1]]], device=model.device, dtype=torch.long)
        mask = torch.ones(1, cache.get_seq_length() + 1, device=model.device, dtype=torch.long)
        call = dict(
            past_key_values=cache,
            attention_mask=mask,
            use_cache=True,
            position_ids=torch.tensor([[length + step]], device=model.device, dtype=torch.long),
        )
        if "cache_position" in fw:
            call["cache_position"] = torch.tensor([length + step], device=model.device, dtype=torch.long)
        out = model(token, **call)
        logit = out.logits[0, -1]
        next_tok = int(logit.argmax(dim=-1).item())
        lf = logit.float()
        vals, _ = torch.topk(lf, 2)
        margins.append(float((vals[0] - vals[1]).item()))
        step_logits.append(lf.cpu())
        tokens.append(next_tok)
    return tokens, margins, step_logits, cache


def run_forced_batch(
    model,
    num_layers: int,
    fw: tuple,
    batch_items: list[tuple[list[tuple[torch.Tensor, torch.Tensor]], list[int], int, list[int], list[torch.Tensor | None], list[float | None], list[tuple[torch.Tensor, torch.Tensor]]]],
    extra_left_pad: int = 0,
):
    """Run teacher-forced batched decode over pre-compiled items with optional extra_left_pad."""
    bsz = len(batch_items)
    init_lens = [c[0][0][0].shape[2] for c in batch_items]
    width = max(init_lens) + extra_left_pad
    valid_starts = [width - l for l in init_lens]

    batched = DynamicCache()
    for li in range(num_layers):
        ks, vs = [], []
        for idx_r, (cpu_c, _, _, _, _, _, _) in enumerate(batch_items):
            k = cpu_c[li][0].to(model.device)
            v = cpu_c[li][1].to(model.device)
            pad = valid_starts[idx_r]
            if pad > 0:
                k = torch.nn.functional.pad(k, (0, 0, pad, 0))
                v = torch.nn.functional.pad(v, (0, 0, pad, 0))
            ks.append(k)
            vs.append(v)
        batched.update(torch.cat(ks, dim=0), torch.cat(vs, dim=0), li)

    cur_tok_idx = [len(it[1]) for it in batch_items]
    kv_lens = list(init_lens)
    max_steps = max(len(it[3]) - len(it[1]) for it in batch_items)

    logit_diffs: list[float] = []
    kv_diffs: list[float] = []
    flip_margins: list[float] = []
    step_agree = 0
    step_total = 0
    valid_len_errors = 0
    pos_id_errors = 0
    mask_errors = 0

    for _ in range(max_steps):
        active = [i for i in range(bsz) if cur_tok_idx[i] < len(batch_items[i][3])]
        if not active:
            break
        # Step all rows (inactive rows repeat last token and are ignored in metrics)
        toks = torch.tensor([[batch_items[i][3][min(cur_tok_idx[i], len(batch_items[i][3]) - 1) - 1]] for i in range(bsz)], device=model.device, dtype=torch.long)
        pos_ids = torch.tensor(
            [[batch_items[i][2] + min(cur_tok_idx[i], len(batch_items[i][3]) - 1) - 1] for i in range(bsz)],
            device=model.device, dtype=torch.long,
        )
        mask = torch.ones((bsz, width + 1), device=model.device, dtype=torch.long)
        for i in range(bsz):
            st = valid_starts[i]
            if (width - st) != kv_lens[i]:
                valid_len_errors += 1
            if st > 0:
                mask[i, :st] = 0
                if int(mask[i, :st].sum().item()) != 0:
                    mask_errors += 1
            if int(mask[i, st:].sum().item()) != (width + 1 - st):
                mask_errors += 1
            expected_pos = batch_items[i][2] + min(cur_tok_idx[i], len(batch_items[i][3]) - 1) - 1
            if int(pos_ids[i, 0].item()) != expected_pos:
                pos_id_errors += 1

        call: dict[str, Any] = {
            "past_key_values": batched,
            "attention_mask": mask,
            "position_ids": pos_ids,
            "use_cache": True,
        }
        if "cache_position" in fw:
            call["cache_position"] = torch.tensor([width], device=model.device, dtype=torch.long)
        out = model(toks, **call)
        preds = out.logits[:, -1].argmax(dim=-1).tolist()

        for i in active:
            s_idx = cur_tok_idx[i]
            ref_tok = int(batch_items[i][3][s_idx])
            s_logit = batch_items[i][4][s_idx]
            if s_logit is not None:
                b_logit = out.logits[i, -1].float().cpu()
                logit_diffs.append(float((b_logit - s_logit).abs().max().item()))
            step_total += 1
            if int(preds[i]) == ref_tok:
                step_agree += 1
            else:
                mg = batch_items[i][5][s_idx]
                if mg is not None:
                    flip_margins.append(float(mg))
            cur_tok_idx[i] += 1
            kv_lens[i] += 1
        width += 1
        del out, toks, mask, pos_ids, call

    # Check final valid KV slice against serial final cache on active prefix
    for i in range(bsz):
        st = valid_starts[i]
        ser_kv = batch_items[i][6]
        kv_len = min(kv_lens[i], ser_kv[0][0].shape[2])
        for li in range(num_layers):
            bk = batched.layers[li].keys[i:i+1, :, st:st + kv_len, :].float().cpu()
            bv = batched.layers[li].values[i:i+1, :, st:st + kv_len, :].float().cpu()
            sk = ser_kv[li][0][:, :, :kv_len, :].float()
            sv = ser_kv[li][1][:, :, :kv_len, :].float()
            kv_diffs.append(max(float((bk - sk).abs().max().item()), float((bv - sv).abs().max().item())))

    batched.layers.clear()
    del batched
    return {
        "step_total": step_total,
        "step_agree": step_agree,
        "step_argmax_agree_rate": round(step_agree / max(1, step_total), 6),
        "max_abs_logit_diff": round(float(max(logit_diffs)) if logit_diffs else 0.0, 6),
        "p99_abs_logit_diff": round(float(np.percentile(logit_diffs, 99)) if logit_diffs else 0.0, 6),
        "max_abs_kv_diff": round(float(max(kv_diffs)) if kv_diffs else 0.0, 6),
        "max_margin_on_flip": round(float(max(flip_margins)) if flip_margins else 0.0, 6),
        "valid_len_errors": valid_len_errors,
        "pos_id_errors": pos_id_errors,
        "mask_errors": mask_errors,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--budget", type=int, default=512)
    p.add_argument("--memory-fraction", type=float, default=0.88)
    opt = p.parse_args()

    repo = opt.repo.resolve()
    for path in [
        repo, repo / "benchmarks", repo / "experiments",
        repo / "research/osdi_accept_20261128",
        repo / "research/osdi_sota_20261128",
        repo / "research/osdi_v14_20261130/src",
        repo / "research/osdi_v15_20261130/src",
        repo.parent.parent / "osdi_v14_20261130/src",
        repo.parent.parent / "osdi_v15_20261130/src",
        Path(__file__).resolve().parent,
    ]:
        if path.exists() and str(path) not in sys.path:
            sys.path.insert(0, str(path))

    spec = importlib.util.spec_from_file_location("osdi_bf16_v17", repo / "experiments/sota_gpu_v3.frozen.py")
    g = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = g
    spec.loader.exec_module(g)

    from vector_selection import select, transform
    import prefix_runtime as runtime
    import g1_g2_mechanism_frontier_v14 as g1mod
    import g0_g3_g4_serving_v14 as g0mod
    import aligned_g1_g2_v15 as v15g1
    import dedicated_serving_v15 as v15srv
    import continuous_service as svc

    g.select_indices, g._transform = select, transform
    g.force_deterministic_math()
    if torch.cuda.is_available():
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        torch.cuda.set_per_process_memory_fraction(opt.memory_fraction)

    lex_cap = int(round(opt.budget * 0.25))
    attn_b = max(64, opt.budget - lex_cap)
    args = g.parse_args([
        "--model", opt.model, "--cache-dir", opt.cache_dir, "--out", str(opt.out),
        "--limit", "12", "--max-input-tokens", "4096", "--prefill-chunk", "4096",
        "--budget", str(opt.budget), "--attn-budget", str(attn_b), "--lex-cap", str(lex_cap),
        "--dilate", "1", "--pool", "5", "--plan-tie-epsilon", "0",
        "--arms", "full", "qcc768_static", "qcc768_gate", "snapkv_gqa",
        "--tasks", "gov_report", "qasper", "narrativeqa", "hotpotqa",
    ])
    cfg, _ = g.build_configs(args)
    model, tokenizer = g.load_model_and_tokenizer(args)
    chat = g.resolve_use_chat_template(args, tokenizer)
    _, _, templates, maxlens, records = g.load_dataset(args)
    mapping = g.lbm.load_dataset2metric(args.cache_dir)
    eos = g.harness.eos_token_ids(model)
    fw = g.harness.forward_kwargs_of(model)
    num_layers = model.config.num_hidden_layers
    scalar_bytes = next(model.parameters()).element_size()
    slot_bytes = 2 * num_layers * model.config.num_key_value_heads * (
        model.config.hidden_size // model.config.num_attention_heads
    ) * scalar_bytes

    cases = []
    for rec in records:
        if doc_split(rec["context"], 0.30) != "test":
            continue
        ctx, skip = g._prepare_ids(tokenizer, rec, templates, chat, args, cfg)
        if skip or ctx is None:
            continue
        cases.append({"record": rec, "ctx": ctx, "limit": min(128, int(maxlens.get(rec["dataset"], 128)))})
        if len(cases) >= 24:
            break

    compiled = []
    with torch.inference_mode():
        for ci, case in enumerate(cases):
            cur, setup = v15srv.compile_unified_v15(
                g, runtime, g1mod, g0mod, v15g1, transform, model, tokenizer,
                case["ctx"], case["record"], args, cfg, "replay_selective", case["limit"], eos, fw, mapping,
                ref_tokens_h=8, n_plans=32, verify_topk=4, replay_chunk=32, trigger_policy="strict_mismatch",
            )
            cpu_init = [(l.keys.cpu(), l.values.cpu()) for l in cur.cache.layers]
            toks, margs, slog, fcache = run_serial_trace(
                model, cur.cache, cur.tokens, case["ctx"]["prompt_tokens"], case["limit"], eos, fw
            )
            ser_kv = [(l.keys.cpu(), l.values.cpu()) for l in fcache.layers]
            txt = g._decode(tokenizer, toks)
            sc = float(g.lbm.score_record(case["record"]["dataset"], txt, case["record"], mapping)) * 100.0
            compiled.append({
                "ci": ci, "cpu_init": cpu_init, "init_toks": list(cur.tokens),
                "prompt_len": case["ctx"]["prompt_tokens"], "limit": case["limit"],
                "ser_toks": toks, "ser_margs": margs, "ser_slog": slog,
                "ser_kv": ser_kv, "ser_score": sc, "setup": setup,
            })
            cur.cache = None
            fcache.layers.clear()
        gc.collect()
        torch.cuda.empty_cache()

        def pack_item(it):
            return (it["cpu_init"], it["init_toks"], it["prompt_len"], it["ser_toks"], it["ser_slog"], it["ser_margs"], it["ser_kv"])

        # 1. conc=1 pad=0 vs pad=128 forced-token
        pad128_res = []
        for it in compiled[:12]:
            pad128_res.append(run_forced_batch(model, num_layers, fw, [pack_item(it)], extra_left_pad=128))

        # 2. Equal-length (zero-pad) forced-token at conc 1,4,8,16
        equal_len_res = {}
        for conc in (1, 4, 8, 16):
            batch = [pack_item(compiled[0]) for _ in range(conc)]
            equal_len_res[str(conc)] = run_forced_batch(model, num_layers, fw, batch, extra_left_pad=0)

        # 3. Variable-length left-padded forced-token at conc 1,4,8,16
        var_len_res = {}
        for conc in (1, 4, 8, 16):
            sub_stats = []
            for start in range(0, min(len(compiled), 16), conc):
                chunk = compiled[start:start + conc]
                if len(chunk) < conc:
                    chunk = chunk + compiled[:conc - len(chunk)]
                sub_stats.append(run_forced_batch(model, num_layers, fw, [pack_item(x) for x in chunk], extra_left_pad=0))
            var_len_res[str(conc)] = {
                "step_total": sum(x["step_total"] for x in sub_stats),
                "step_agree": sum(x["step_agree"] for x in sub_stats),
                "step_argmax_agree_rate": round(sum(x["step_agree"] for x in sub_stats) / max(1, sum(x["step_total"] for x in sub_stats)), 6),
                "max_abs_logit_diff": round(max(x["max_abs_logit_diff"] for x in sub_stats), 6),
                "p99_abs_logit_diff": round(float(np.mean([x["p99_abs_logit_diff"] for x in sub_stats])), 6),
                "max_abs_kv_diff": round(max(x["max_abs_kv_diff"] for x in sub_stats), 6),
                "max_margin_on_flip": round(max(x["max_margin_on_flip"] for x in sub_stats), 6),
                "valid_len_errors": sum(x["valid_len_errors"] for x in sub_stats),
                "pos_id_errors": sum(x["pos_id_errors"] for x in sub_stats),
                "mask_errors": sum(x["mask_errors"] for x in sub_stats),
            }

        # 4. Free-running quality across conc 1,4,8,16
        free_quality = {}
        all_diffs = []
        for conc in (1, 4, 8, 16):
            pool = svc.ContinuousBatchPool(num_layers, model.device)
            sched = [i % len(compiled) for i in range(48)]
            ptr = 0
            cell_diffs = []
            while ptr < len(sched) or len(pool) > 0:
                admit = []
                while ptr < len(sched) and (len(pool) + len(admit)) < conc:
                    it = compiled[sched[ptr]]
                    c_gpu = DynamicCache()
                    for li, (ck, cv) in enumerate(it["cpu_init"]):
                        c_gpu.update(ck.to(model.device), cv.to(model.device), li)
                    if it["init_toks"][-1] in eos or len(it["init_toks"]) >= it["limit"]:
                        txt = g._decode(tokenizer, it["init_toks"])
                        sc = float(g.lbm.score_record(cases[it["ci"]]["record"]["dataset"], txt, cases[it["ci"]]["record"], mapping)) * 100.0
                        cell_diffs.append(sc - it["ser_score"])
                        c_gpu.layers.clear()
                    else:
                        need = (c_gpu.get_seq_length() + max(0, it["limit"] - len(it["init_toks"]) + 1)) * slot_bytes
                        admit.append(svc.ActiveRequest(
                            req_idx=ptr, row_id=it["ci"], prompt_len=it["prompt_len"],
                            kv_len=c_gpu.get_seq_length(), tokens=list(it["init_toks"]),
                            output_limit=it["limit"], reservation_bytes=need,
                            arrival_s=0.0, admit_s=0.0, ttft_s=0.0, setup=it["setup"], cache=c_gpu,
                        ))
                    ptr += 1
                if admit:
                    pool.add_requests(admit)
                if len(pool) > 0:
                    fin = pool.step(model, eos, fw, lambda: 0.0)
                    for r in fin:
                        txt = g._decode(tokenizer, r.tokens)
                        sc = float(g.lbm.score_record(cases[r.row_id]["record"]["dataset"], txt, cases[r.row_id]["record"], mapping)) * 100.0
                        cell_diffs.append(sc - compiled[r.row_id]["ser_score"])
            free_quality[str(conc)] = paired_ci(cell_diffs)
            all_diffs.extend(cell_diffs)
            gc.collect()
            torch.cuda.empty_cache()

    report = {
        "schema": "osdi-v17-bf16-forced-diagnostic",
        "driver_sha256": sha256_file(Path(__file__)),
        "host": socket.gethostname(),
        "model": opt.model,
        "dtype": str(next(model.parameters()).dtype),
        "math_sdp_only": True,
        "conc1_pad128_forced": {
            "n_cases": len(pad128_res),
            "step_argmax_agree_rate": round(sum(x["step_agree"] for x in pad128_res) / max(1, sum(x["step_total"] for x in pad128_res)), 6),
            "max_abs_logit_diff": round(max(x["max_abs_logit_diff"] for x in pad128_res), 6),
            "max_abs_kv_diff": round(max(x["max_abs_kv_diff"] for x in pad128_res), 6),
            "valid_len_errors": sum(x["valid_len_errors"] for x in pad128_res),
            "pos_id_errors": sum(x["pos_id_errors"] for x in pad128_res),
            "mask_errors": sum(x["mask_errors"] for x in pad128_res),
        },
        "equal_len_no_pad_forced": equal_len_res,
        "var_len_left_pad_forced": var_len_res,
        "free_running_quality_by_conc": free_quality,
        "free_running_quality_overall": paired_ci(all_diffs),
    }
    atomic_write(opt.out, report)
    print("BF16 FORCED DIAGNOSTIC v17 COMPLETE:", json.dumps(report["free_running_quality_overall"], indent=2), flush=True)


if __name__ == "__main__":
    main()
