"""h3c GPU 3: Paired 128K->1M TPOT & State Growth (<=5%) + Solvable Chat-Templated Stratified Retrieval."""
from __future__ import annotations

import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from h3c_1m_v21 import (
    MIB, clopper_pearson, decode_greedy, load_1m_model, prefill_chunked, qcc_select_and_prune,
)

MODEL = ""
OUT_TPOT = Path("timing.json")
OUT_RET = Path("retrieval.json")


def paired_ratio_ci(num: list[float], den: list[float], rep: int = 10000, seed: int = 20261209) -> dict:
    a = np.asarray(num, dtype=float)
    b = np.asarray(den, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(rep, len(a)))
    ratios = a[idx].mean(axis=1) / np.maximum(b[idx].mean(axis=1), 1e-12)
    return {
        "ratio": float(a.mean() / max(b.mean(), 1e-12)),
        "ci95": np.percentile(ratios, [2.5, 97.5]).tolist(),
        "n": len(a),
    }


def build_chat_trial(tok, length: int, category: str, rng: random.Random):
    filler = (
        "Archival log entry: neutral background text describing routine telemetry, "
        "warehouse inventory checks, and seasonal climate observations without secret codes. "
    )
    filler_ids = tok(filler, add_special_tokens=False).input_ids
    n_needles = 1 if category == "single_key" else (4 if category == "multi_key" else 3)
    names = [f"Vault-{rng.randrange(10**6):06d}" for _ in range(n_needles)]
    codes = [f"{rng.randrange(10**8):08d}" for _ in range(n_needles)]

    if category == "cross_segment":
        alias = f"Alias-{rng.randrange(10**5):05d}"
        target_idx = rng.randrange(n_needles)
        snippets = [f" Alias {alias} refers to {names[target_idx]}. "]
        for nm, cd in zip(names, codes):
            snippets.append(f" The access code for {nm} is {cd}. ")
        expected = codes[target_idx]
        q_str = f"What is the 8-digit access code for {alias}? Reply with only the 8-digit code."
    else:
        snippets = [f" The access code for {nm} is {cd}. " for nm, cd in zip(names, codes)]
        target_idx = rng.randrange(n_needles)
        expected = codes[target_idx]
        q_str = f"What is the 8-digit access code for {names[target_idx]}? Reply with only the 8-digit code."

    snip_ids = [tok(s, add_special_tokens=False).input_ids for s in snippets]
    head_str = "<|im_start|>user\nRead the following archival log carefully:\n"
    tail_str = f"\n\nQuestion: {q_str}<|im_end|>\n<|im_start|>assistant\n"
    head_ids = tok(head_str, add_special_tokens=False).input_ids
    tail_ids = tok(tail_str, add_special_tokens=False).input_ids

    avail = length - len(head_ids) - len(tail_ids) - sum(len(x) for x in snip_ids)
    seg = max(1, avail // (len(snip_ids) + 1))
    body = []
    for s_id in snip_ids:
        reps = seg // len(filler_ids) + 1
        body.extend((filler_ids * reps)[:seg])
        body.extend(s_id)
    rem = max(0, length - len(head_ids) - len(tail_ids) - len(body))
    reps = rem // len(filler_ids) + 1
    body.extend((filler_ids * reps)[:rem])
    full_ids = head_ids + body[:length - len(head_ids) - len(tail_ids)] + tail_ids
    return full_ids, tail_ids, expected


def run_part1_tpot_and_state(model, tok, rng: random.Random):
    lengths = [131072, 262144, 524288, 1_000_000]
    budget = 2048
    n_trials = 5
    decode_steps = 64
    by_len = {}

    for L_ctx in lengths:
        rows = []
        for t in range(n_trials):
            ids, q_ids, _ = build_chat_trial(tok, L_ctx, "single_key", rng)
            inp = torch.tensor([ids], device=model.device, dtype=torch.long)
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            dense, first, obs = prefill_chunked(model, inp, obs_win=32, chunk=512)
            torch.cuda.synchronize()
            prefill_s = time.perf_counter() - t0
            torch.cuda.empty_cache()

            t1 = time.perf_counter()
            compact, qcc_kv_b, qcc_meta_b = qcc_select_and_prune(model, dense, obs, len(ids), budget, len(q_ids))
            torch.cuda.synchronize()
            sel_s = time.perf_counter() - t1

            _, qcc_dec_s = decode_greedy(model, compact, first, len(ids), decode_steps, -1)
            del compact
            torch.cuda.empty_cache()

            full_kv_b = sum((x.keys.numel() + x.values.numel()) * x.keys.element_size() for x in dense.layers)
            _, full_dec_s = decode_greedy(model, dense, first, len(ids), decode_steps, -1)
            del dense
            torch.cuda.empty_cache()

            qcc_tpot_ms = (qcc_dec_s * 1000.0) / (decode_steps - 1)
            full_tpot_ms = (full_dec_s * 1000.0) / (decode_steps - 1)
            rows.append({
                "trial": t, "length": len(ids), "budget": budget,
                "prefill_s": prefill_s, "select_s": sel_s,
                "qcc_tpot_ms": qcc_tpot_ms, "full_tpot_ms": full_tpot_ms,
                "speedup": full_tpot_ms / max(qcc_tpot_ms, 1e-9),
                "qcc_kv_mib": qcc_kv_b / MIB, "qcc_meta_mib": qcc_meta_b / MIB,
                "qcc_total_state_mib": (qcc_kv_b + qcc_meta_b) / MIB,
                "full_kv_mib": full_kv_b / MIB,
                "peak_vram_mib": torch.cuda.max_memory_allocated() / MIB,
            })
            print(f"[TPOT L={L_ctx} {t+1}/{n_trials}] qcc={qcc_tpot_ms:.2f}ms full={full_tpot_ms:.2f}ms "
                  f"({rows[-1]['speedup']:.2f}x) state={rows[-1]['qcc_total_state_mib']:.2f}MiB", flush=True)

        by_len[str(L_ctx)] = {
            "rows": rows,
            "qcc_tpot_ms_mean": float(np.mean([r["qcc_tpot_ms"] for r in rows])),
            "full_tpot_ms_mean": float(np.mean([r["full_tpot_ms"] for r in rows])),
            "speedup_ci": paired_ratio_ci([r["full_tpot_ms"] for r in rows], [r["qcc_tpot_ms"] for r in rows]),
            "qcc_total_state_mib": rows[0]["qcc_total_state_mib"],
            "qcc_kv_mib": rows[0]["qcc_kv_mib"],
            "qcc_meta_mib": rows[0]["qcc_meta_mib"],
            "full_kv_mib": rows[0]["full_kv_mib"],
        }

    s128 = by_len["131072"]["qcc_total_state_mib"]
    s1m = by_len["1000000"]["qcc_total_state_mib"]
    out = {
        "schema": "osdi-v21/h3c_1m_tpot_state_growth",
        "status": "verified",
        "model": "Qwen2.5-0.5B-Instruct (YaRN factor=32)",
        "budget": budget,
        "decode_steps": decode_steps,
        "state_growth_128k_to_1m_pct": float(100.0 * (s1m - s128) / s128),
        "by_length": by_len,
    }
    OUT_TPOT.parent.mkdir(parents=True, exist_ok=True)
    OUT_TPOT.write_text(json.dumps(out, indent=2))
    print("SAVED", OUT_TPOT, flush=True)


def run_part2_retrieval(model, tok, rng: random.Random):
    cats = ["single_key", "multi_key", "cross_segment"]
    configs = [(32768, 1536, 50), (131072, 2048, 50)]
    all_res = {}

    for L_ctx, budget, n_per_cat in configs:
        rows = []
        for cat in cats:
            for t in range(n_per_cat):
                ids, q_ids, expected = build_chat_trial(tok, L_ctx, cat, rng)
                inp = torch.tensor([ids], device=model.device, dtype=torch.long)
                dense, first, obs = prefill_chunked(model, inp, obs_win=32, chunk=1024)
                torch.cuda.empty_cache()
                compact, qcc_kv_b, qcc_meta_b = qcc_select_and_prune(model, dense, obs, len(ids), budget, len(q_ids))
                qcc_toks, _ = decode_greedy(model, compact, first, len(ids), 16, tok.eos_token_id)
                qcc_ok = expected in tok.decode(qcc_toks, skip_special_tokens=True)
                del compact

                full_kv_b = sum((x.keys.numel() + x.values.numel()) * x.keys.element_size() for x in dense.layers)
                full_toks, _ = decode_greedy(model, dense, first, len(ids), 16, tok.eos_token_id)
                full_ok = expected in tok.decode(full_toks, skip_special_tokens=True)
                del dense
                torch.cuda.empty_cache()

                rows.append({
                    "category": cat, "trial": t, "length": len(ids), "budget": budget,
                    "qcc_ok": qcc_ok, "full_ok": full_ok,
                    "qcc_total_state_mib": (qcc_kv_b + qcc_meta_b) / MIB,
                    "full_kv_mib": full_kv_b / MIB,
                })
            kq = sum(r["qcc_ok"] for r in rows if r["category"] == cat)
            kf = sum(r["full_ok"] for r in rows if r["category"] == cat)
            print(f"[RET L={L_ctx} {cat}] qcc={kq}/{n_per_cat} full={kf}/{n_per_cat}", flush=True)

        by_cat = {}
        for cat in cats:
            rs = [r for r in rows if r["category"] == cat]
            kq = sum(r["qcc_ok"] for r in rs)
            kf = sum(r["full_ok"] for r in rs)
            n = len(rs)
            by_cat[cat] = {
                "n": n, "qcc_correct": kq, "qcc_acc": kq / n, "qcc_ci95": clopper_pearson(kq, n),
                "full_correct": kf, "full_acc": kf / n, "full_ci95": clopper_pearson(kf, n),
            }
        tot_n = len(rows)
        tot_q = sum(r["qcc_ok"] for r in rows)
        tot_f = sum(r["full_ok"] for r in rows)
        all_res[str(L_ctx)] = {
            "length": L_ctx, "budget": budget, "n": tot_n,
            "qcc_correct": tot_q, "qcc_acc": tot_q / tot_n, "qcc_ci95": clopper_pearson(tot_q, tot_n),
            "full_correct": tot_f, "full_acc": tot_f / tot_n, "full_ci95": clopper_pearson(tot_f, tot_n),
            "qcc_total_state_mib": rows[0]["qcc_total_state_mib"],
            "full_kv_mib": rows[0]["full_kv_mib"],
            "by_category": by_cat,
        }
        OUT_RET.write_text(json.dumps({"schema": "osdi-v21/h3c_retrieval_solvable", "status": "running", "by_length": all_res}, indent=2))

    OUT_RET.write_text(json.dumps({"schema": "osdi-v21/h3c_retrieval_solvable", "status": "verified", "by_length": all_res}, indent=2))
    print("SAVED", OUT_RET, flush=True)


def main():
    model, tok = load_1m_model(MODEL, rope_factor=32.0)
    rng = random.Random(20261209)
    run_part1_tpot_and_state(model, tok, rng)
    run_part2_retrieval(model, tok, rng)


if __name__ == "__main__":
    main()
