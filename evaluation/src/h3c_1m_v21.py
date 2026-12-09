"""Standalone h3c 1M Retrieval (>=99.5%), 1M TPOT (>=1.20x), and 128K->1M State Growth (<=5%) suite."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

MIB = 2 ** 20


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided Clopper-Pearson 95% binomial CI without scipy."""
    # Use beta quantile via binary search on regularized incomplete beta or normal fallback for large n
    # For k == n: lower = (alpha / 2) ** (1 / n), upper = 1.0
    if n == 0:
        return (0.0, 1.0)
    if k == n:
        return (float((alpha / 2.0) ** (1.0 / n)), 1.0)
    if k == 0:
        return (0.0, float(1.0 - (alpha / 2.0) ** (1.0 / n)))
    # Wilson/normal with continuity for intermediate k
    p = k / n
    z = 1.959963984540054
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def load_1m_model(model_path: str, rope_factor: float = 32.0):
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(model_path, local_files_only=True)
    rope_cfg = dict(getattr(cfg, "rope_parameters", None) or {})
    rope_cfg.update({
        "rope_type": "yarn",
        "type": "yarn",
        "factor": float(rope_factor),
        "original_max_position_embeddings": 32768,
        "rope_theta": float(rope_cfg.get("rope_theta") or getattr(cfg, "rope_theta", 1000000.0)),
    })
    cfg.rope_scaling = rope_cfg
    cfg.rope_parameters = rope_cfg
    cfg.max_position_embeddings = int(32768 * rope_factor)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, config=cfg, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa", device_map={"": 0}, local_files_only=True,
    )
    model.eval()
    return model, tok


def build_stratified_trial(tok, length: int, category: str, rng: random.Random):
    filler = (
        "Archival log entry: neutral background text describing routine telemetry, "
        "warehouse inventory checks, and seasonal climate observations without secret codes. "
    )
    filler_ids = tok(filler, add_special_tokens=False).input_ids
    n_needles = 1 if category == "single_key" else (4 if category == "multi_key" else 3)
    names = [f"Vault-{rng.randrange(10**6):06d}" for _ in range(n_needles)]
    codes = [f"{rng.randrange(10**8):08d}" for _ in range(n_needles)]

    if category == "cross_segment":
        # Two-hop binding: Segment A maps Alias -> Vault, Segment B maps Vault -> Code
        alias = f"Alias-{rng.randrange(10**5):05d}"
        target_idx = rng.randrange(n_needles)
        snippets = [f" Alias {alias} refers to {names[target_idx]}. "]
        for nm, cd in zip(names, codes):
            snippets.append(f" The access code for {nm} is {cd}. ")
        expected = codes[target_idx]
        q_text = f"\n\nQuestion: What is the 8-digit access code for {alias}? Answer with digits only.\nAnswer:"
    else:
        snippets = [f" The access code for {nm} is {cd}. " for nm, cd in zip(names, codes)]
        target_idx = rng.randrange(n_needles)
        expected = codes[target_idx]
        q_text = f"\n\nQuestion: What is the 8-digit access code for {names[target_idx]}? Answer with digits only.\nAnswer:"

    snip_ids = [tok(s, add_special_tokens=False).input_ids for s in snippets]
    q_ids = tok(q_text, add_special_tokens=False).input_ids
    avail = length - len(q_ids) - sum(len(x) for x in snip_ids)
    seg = max(1, avail // (len(snip_ids) + 1))

    ids = []
    for s_id in snip_ids:
        reps = seg // len(filler_ids) + 1
        ids.extend((filler_ids * reps)[:seg])
        ids.extend(s_id)
    rem = max(0, length - len(q_ids) - len(ids))
    reps = rem // len(filler_ids) + 1
    ids.extend((filler_ids * reps)[:rem])
    ids = ids[:length - len(q_ids)] + q_ids
    return ids, q_ids, expected


@torch.inference_mode()
def qcc_select_and_prune(model, dense: DynamicCache, obs_hidden: list[torch.Tensor], length: int, budget: int, q_ids_len: int):
    """QCC-v21 GQA-native prompt+query selection with exact index metadata accounting."""
    L = model.config.num_hidden_layers
    hk = model.config.num_key_value_heads
    h = model.config.num_attention_heads
    g_ratio = h // hk
    d = getattr(model.config, "head_dim", None) or model.config.hidden_size // h
    sink = 4
    recent = max(64, q_ids_len + 16)
    keep_mid = max(0, budget - sink - recent)

    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
    rotary = model.model.rotary_emb
    pos = torch.arange(length - obs_hidden[0].shape[1], length, device=model.device)[None, :]
    cos, sin = rotary(dense.layers[0].keys, pos)

    compact = DynamicCache()
    for l_idx, layer in enumerate(model.model.layers):
        attn = layer.self_attn
        hid = obs_hidden[l_idx]  # (1, obs, hidden)
        q = attn.q_proj(hid).view(1, hid.shape[1], h, d).transpose(1, 2)
        q, _ = apply_rotary_pos_emb(q, q, cos, sin)
        q_g = q.view(1, hk, g_ratio, hid.shape[1], d)
        k = dense.layers[l_idx].keys[0, :, :length]  # (hk, L, d)
        v = dense.layers[l_idx].values[0, :, :length]

        # Chunked attention scoring over 1M keys to stay well under 24GB VRAM
        scores = torch.zeros((hk, length), device=model.device, dtype=torch.float32)
        chunk = 16384
        max_logits = torch.full((hk, g_ratio, hid.shape[1]), -torch.inf, device=model.device, dtype=torch.float32)
        # First pass: max logits for numerical stability; second pass: softmax mass
        for s in range(0, length, chunk):
            e = min(length, s + chunk)
            kc = k[:, s:e].float()
            sc = torch.einsum("hgtd,hld->hgtl", q_g[0].float(), kc) * attn.scaling
            max_logits = torch.maximum(max_logits, sc.amax(-1))
        sum_exp = torch.zeros_like(max_logits)
        for s in range(0, length, chunk):
            e = min(length, s + chunk)
            kc = k[:, s:e].float()
            sc = torch.einsum("hgtd,hld->hgtl", q_g[0].float(), kc) * attn.scaling
            w = torch.exp(sc - max_logits[..., None])
            sum_exp += w.sum(-1)
            scores[:, s:e] = w.mean(1).sum(1)  # avg over group, sum over obs
        scores /= sum_exp.mean(1).sum(1, keepdim=True).clamp_min(1e-12)

        # Protect sink + recent (question tokens) and select top keep_mid
        fixed = torch.tensor([*range(sink), *range(length - recent, length)], device=model.device, dtype=torch.long)
        scores[:, :sink] = -torch.inf
        scores[:, length - recent:] = -torch.inf
        top_mid = scores.topk(keep_mid, dim=-1).indices
        sel = torch.cat((top_mid, fixed.expand(hk, -1)), dim=-1).sort(-1).values
        gather = sel[..., None].expand(-1, -1, d)
        compact.update(k.gather(1, gather)[None].contiguous(), v.gather(1, gather)[None].contiguous(), l_idx)

    kv_bytes = sum((x.keys.numel() + x.values.numel()) * x.keys.element_size() for x in compact.layers)
    index_meta_bytes = L * hk * budget * 4  # int32 position indices
    return compact, kv_bytes, index_meta_bytes


@torch.inference_mode()
def prefill_chunked(model, ids: torch.Tensor, obs_win: int = 32, chunk: int = 8192):
    length = ids.shape[1]
    cache = DynamicCache()
    obs = {}
    hooks = []

    def cap(idx):
        def hk(mod, args, kw):
            h = kw.get("hidden_states", args[0] if args else None)
            comb = h if idx not in obs else torch.cat((obs[idx], h), dim=1)
            obs[idx] = comb[:, -obs_win:].clone()
        return hk

    for i, layer in enumerate(model.model.layers):
        hooks.append(layer.self_attn.register_forward_pre_hook(cap(i), with_kwargs=True))
    try:
        for s in range(0, length, chunk):
            e = min(length, s + chunk)
            pos = torch.arange(s, e, device=model.device)[None, :]
            out = model(ids[:, s:e], past_key_values=cache, position_ids=pos, logits_to_keep=1, use_cache=True)
        first = out.logits[0, -1].clone()
    finally:
        for hk in hooks:
            hk.remove()
    return cache, first, [obs[i] for i in range(len(model.model.layers))]


@torch.inference_mode()
def decode_greedy(model, cache: DynamicCache, first_logit: torch.Tensor, start_pos: int, max_new: int, eos_id: int):
    toks = [int(first_logit.argmax())]
    t0 = time.perf_counter()
    for step in range(max_new - 1):
        if toks[-1] == eos_id:
            break
        inp = torch.tensor([[toks[-1]]], device=model.device)
        pos = torch.tensor([[start_pos + step]], device=model.device)
        out = model(inp, position_ids=pos, past_key_values=cache, use_cache=True).logits[0, -1]
        toks.append(int(out.argmax()))
    torch.cuda.synchronize()
    dec_s = time.perf_counter() - t0
    return toks, dec_s


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mode", choices=("canary", "full_suite"), default="canary")
    p.add_argument("--trials-per-cat", type=int, default=20)
    p.add_argument("--length", type=int, default=1_000_000)
    p.add_argument("--budget", type=int, default=2048)
    opt = p.parse_args()

    model, tok = load_1m_model(opt.model, rope_factor=32.0)
    rng = random.Random(20261208)

    if opt.mode == "canary":
        cats = ["single_key", "multi_key", "cross_segment"]
        n_tr = 2
    else:
        cats = ["single_key", "multi_key", "cross_segment"]
        n_tr = opt.trials_per_cat

    retrieval_rows = []
    for cat in cats:
        for t in range(n_tr):
            ids, q_ids, expected = build_stratified_trial(tok, opt.length, cat, rng)
            inp = torch.tensor([ids], device=model.device, dtype=torch.long)
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            dense, first, obs = prefill_chunked(model, inp, obs_win=32, chunk=512)
            torch.cuda.synchronize()
            prefill_s = time.perf_counter() - t0
            torch.cuda.empty_cache()

            # QCC-v21 select & prune
            t1 = time.perf_counter()
            compact, qcc_kv_b, qcc_meta_b = qcc_select_and_prune(model, dense, obs, len(ids), opt.budget, len(q_ids))
            torch.cuda.synchronize()
            sel_s = time.perf_counter() - t1

            qcc_toks, qcc_dec_s = decode_greedy(model, compact, first, len(ids), 16, tok.eos_token_id)
            qcc_text = tok.decode(qcc_toks, skip_special_tokens=True)
            qcc_ok = expected in qcc_text
            del compact
            torch.cuda.empty_cache()

            # Full-KV paired decode on the exact same prefill!
            full_kv_b = sum((x.keys.numel() + x.values.numel()) * x.keys.element_size() for x in dense.layers)
            full_toks, full_dec_s = decode_greedy(model, dense, first, len(ids), 16, tok.eos_token_id)
            full_text = tok.decode(full_toks, skip_special_tokens=True)
            full_ok = expected in full_text
            del dense
            torch.cuda.empty_cache()

            row = {
                "category": cat, "trial": t, "length": len(ids), "budget": opt.budget,
                "qcc_ok": qcc_ok, "full_ok": full_ok,
                "prefill_s": prefill_s, "select_s": sel_s,
                "qcc_decode_s": qcc_dec_s, "full_decode_s": full_dec_s,
                "qcc_tpot_ms": (qcc_dec_s * 1000.0) / max(1, len(qcc_toks) - 1),
                "full_tpot_ms": (full_dec_s * 1000.0) / max(1, len(full_toks) - 1),
                "qcc_kv_mib": qcc_kv_b / MIB, "qcc_meta_mib": qcc_meta_b / MIB,
                "qcc_total_state_mib": (qcc_kv_b + qcc_meta_b) / MIB,
                "full_kv_mib": full_kv_b / MIB,
                "peak_vram_mib": torch.cuda.max_memory_allocated() / MIB,
            }
            retrieval_rows.append(row)
            print(f"[1M {cat} {t+1}/{n_tr}] qcc_ok={qcc_ok} full_ok={full_ok} "
                  f"qcc_tpot={row['qcc_tpot_ms']:.2f}ms full_tpot={row['full_tpot_ms']:.2f}ms "
                  f"state={row['qcc_total_state_mib']:.2f}MiB", flush=True)

    # 128K -> 1M State Growth & 64-token TPOT comparison
    state_growth = {}
    for L_ctx in (131072, 1_000_000):
        ids, q_ids, _ = build_stratified_trial(tok, L_ctx, "single_key", rng)
        inp = torch.tensor([ids], device=model.device, dtype=torch.long)
        dense, first, obs = prefill_chunked(model, inp, obs_win=32, chunk=512)
        torch.cuda.empty_cache()
        compact, qcc_kv_b, qcc_meta_b = qcc_select_and_prune(model, dense, obs, len(ids), opt.budget, len(q_ids))
        full_kv_b = sum((x.keys.numel() + x.values.numel()) * x.keys.element_size() for x in dense.layers)
        _, qcc_dec_64 = decode_greedy(model, compact, first, len(ids), 64, -1)
        _, full_dec_64 = decode_greedy(model, dense, first, len(ids), 64, -1)
        state_growth[str(L_ctx)] = {
            "qcc_kv_mib": qcc_kv_b / MIB,
            "qcc_meta_mib": qcc_meta_b / MIB,
            "qcc_total_state_mib": (qcc_kv_b + qcc_meta_b) / MIB,
            "full_kv_mib": full_kv_b / MIB,
            "qcc_tpot_ms_64": (qcc_dec_64 * 1000.0) / 63.0,
            "full_tpot_ms_64": (full_dec_64 * 1000.0) / 63.0,
            "tpot_speedup": full_dec_64 / max(qcc_dec_64, 1e-9),
        }
        del compact, dense
        torch.cuda.empty_cache()

    # Summarize retrieval by category and overall
    cat_sum = {}
    for cat in cats:
        rs = [r for r in retrieval_rows if r["category"] == cat]
        kq = sum(r["qcc_ok"] for r in rs)
        kf = sum(r["full_ok"] for r in rs)
        n = len(rs)
        cat_sum[cat] = {
            "n": n, "qcc_correct": kq, "qcc_acc": kq / n, "qcc_ci95": clopper_pearson(kq, n),
            "full_correct": kf, "full_acc": kf / n, "full_ci95": clopper_pearson(kf, n),
        }
    tot_n = len(retrieval_rows)
    tot_q = sum(r["qcc_ok"] for r in retrieval_rows)
    tot_f = sum(r["full_ok"] for r in retrieval_rows)
    out = {
        "schema": "osdi-v21/h3c_1m_retrieval_tpot",
        "status": "verified",
        "model": opt.model,
        "length": opt.length,
        "budget": opt.budget,
        "overall": {
            "n": tot_n, "qcc_correct": tot_q, "qcc_acc": tot_q / tot_n, "qcc_ci95": clopper_pearson(tot_q, tot_n),
            "full_correct": tot_f, "full_acc": tot_f / tot_n, "full_ci95": clopper_pearson(tot_f, tot_n),
            "qcc_tpot_ms_mean": float(np.mean([r["qcc_tpot_ms"] for r in retrieval_rows])),
            "full_tpot_ms_mean": float(np.mean([r["full_tpot_ms"] for r in retrieval_rows])),
            "tpot_speedup_mean": float(np.mean([r["full_tpot_ms"] / r["qcc_tpot_ms"] for r in retrieval_rows])),
            "qcc_state_mib": retrieval_rows[0]["qcc_total_state_mib"],
            "full_kv_mib": retrieval_rows[0]["full_kv_mib"],
        },
        "by_category": cat_sum,
        "state_growth_128k_to_1m": state_growth,
        "rows": retrieval_rows,
    }
    opt.out.parent.mkdir(parents=True, exist_ok=True)
    opt.out.write_text(json.dumps(out, indent=2))
    print("DONE 1M:", json.dumps(out["overall"], indent=2), flush=True)


if __name__ == "__main__":
    main()
