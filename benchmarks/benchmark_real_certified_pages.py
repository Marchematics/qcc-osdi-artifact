#!/usr/bin/env python3
"""Real-model paging gate: certificate selectivity versus an empirical oracle.

A native Full-KV forward captures real post-RoPE Q/K/V. For each layer we then
compare:
  1. the current sound geometric certificate;
  2. a greedy oracle that is allowed to inspect exact page contributions.

If the oracle also needs most pages, bounded working sets are not present in
that workload. If the oracle is sparse while the certificate scans everything,
the bottleneck is page discovery/certification rather than attention itself.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from qcc_transformer.certified_paged_attention import CertifiedPagedKVBank
from qcc_transformer.hf_paged import _apply_rope


def _encode(tokenizer, text: str, add_special_tokens: bool) -> list[int]:
    return tokenizer(
        text,
        add_special_tokens=add_special_tokens,
        return_attention_mask=False,
    )["input_ids"]


def build_retrieval_ids(tokenizer, target_tokens: int) -> torch.Tensor:
    """Keep the queried old fact near the beginning and the query at the end."""
    prefix = _encode(
        tokenizer,
        "Persistent memory log.\n"
        "Record KEY0007: the immutable value is V0007 and the owner is TEAM0.\n",
        True,
    )
    query = _encode(
        tokenizer,
        "\nQuestion: What immutable value belongs to KEY0007?\nAnswer:",
        False,
    )
    distractor_text = "\n".join(
        f"Record KEY{i:04d}: value V{i:04d}, owner TEAM{i % 7}."
        for i in range(48)
        if i != 7
    )
    distractor_text += (
        "\nLong-running agents preserve tool outputs, identifiers, plans, "
        "ordinary conversation, and intermediate results. Old content can "
        "become relevant again after many unrelated turns."
    ) * 40
    middle = _encode(tokenizer, distractor_text, False)

    if len(prefix) + len(query) > target_tokens:
        raise ValueError("target_tokens is too small for fixed retrieval scaffold")
    need = target_tokens - len(prefix) - len(query)
    if len(middle) < need:
        reps = math.ceil(need / max(len(middle), 1))
        middle = (middle * reps)[:need]
    else:
        middle = middle[:need]
    ids = prefix + middle + query
    return torch.tensor(ids, dtype=torch.long).unsqueeze(0)


def capture_attention_inputs(model, ids):
    captures: dict[int, tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]] = {}
    handles = []
    for idx, layer in enumerate(model.model.layers):
        def make_hook(i):
            def hook(module, args, kwargs):
                hidden = kwargs.get("hidden_states")
                if hidden is None:
                    hidden = args[0]
                pe = kwargs.get("position_embeddings")
                if pe is None:
                    raise RuntimeError("model did not supply position_embeddings")
                captures[i] = (
                    hidden.detach().cpu(),
                    (pe[0].detach().cpu(), pe[1].detach().cpu()),
                )
            return hook
        handles.append(
            layer.self_attn.register_forward_pre_hook(make_hook(idx), with_kwargs=True)
        )
    try:
        with torch.no_grad():
            out = model(ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return out.logits.detach().cpu(), captures


def project_layer(attn, hidden_cpu, position_embeddings, num_heads, num_kv_heads):
    hidden = hidden_cpu.to(attn.q_proj.weight.device)
    batch, tokens, _ = hidden.shape
    head_dim = int(getattr(attn, "head_dim", attn.q_proj.out_features // num_heads))
    q = attn.q_proj(hidden).view(batch, tokens, num_heads, head_dim)
    k = attn.k_proj(hidden).view(batch, tokens, num_kv_heads, head_dim)
    v = attn.v_proj(hidden).view(batch, tokens, num_kv_heads, head_dim)
    q_norm = getattr(attn, "q_norm", None)
    k_norm = getattr(attn, "k_norm", None)
    v_norm = getattr(attn, "v_norm", None)
    if q_norm is not None:
        q = q_norm(q)
    if k_norm is not None:
        k = k_norm(k)
    if v_norm is not None:
        v = v_norm(v)
    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)
    cos = position_embeddings[0].to(q.device)
    sin = position_embeddings[1].to(q.device)
    q, k = _apply_rope(q, k, cos, sin)
    return q.cpu(), k.cpu(), v.cpu(), head_dim


def exact_page_partitions(
    query: torch.Tensor,
    history_k: torch.Tensor,
    history_v: torch.Tensor,
    current_k: torch.Tensor,
    current_v: torch.Tensor,
    *,
    page_size: int,
    scale: float,
):
    qh, dim = query.shape
    kvh = history_k.shape[0]
    if qh % kvh:
        raise ValueError("query heads must divide KV heads")
    group = qh // kvh
    hk = history_k.repeat_interleave(group, dim=0).float()
    hv = history_v.repeat_interleave(group, dim=0).float()
    ck = current_k.repeat_interleave(group, dim=0).float()
    cv = current_v.repeat_interleave(group, dim=0).float()
    q = query.float()

    hist_logits = torch.einsum("hd,htd->ht", q, hk) * scale
    current_logits = torch.einsum("hd,hd->h", q, ck) * scale
    global_max = torch.maximum(hist_logits.amax(dim=-1), current_logits)
    hist_w = torch.exp(hist_logits - global_max[:, None])
    current_w = torch.exp(current_logits - global_max)

    page_z = []
    page_num = []
    for start in range(0, history_k.shape[1], page_size):
        end = min(history_k.shape[1], start + page_size)
        w = hist_w[:, start:end]
        page_z.append(w.sum(dim=-1))
        page_num.append(torch.einsum("ht,htd->hd", w, hv[:, start:end]))
    page_z = torch.stack(page_z, dim=0)  # [pages, heads]
    page_num = torch.stack(page_num, dim=0)  # [pages, heads, value_dim]

    current_num = current_w[:, None] * cv
    full_z = current_w + page_z.sum(dim=0)
    full_num = current_num + page_num.sum(dim=0)
    full_out = full_num / full_z[:, None]
    return page_z, page_num, current_w, current_num, full_z, full_out


def greedy_oracle_curve(
    page_z: torch.Tensor,
    page_num: torch.Tensor,
    current_z: torch.Tensor,
    current_num: torch.Tensor,
    full_out: torch.Tensor,
    fractions: list[float],
):
    """Greedy output oracle, vectorized over remaining candidate pages.

    This is intentionally an oracle: it may inspect exact page contributions.
    Its purpose is to measure whether a small working set exists at all, before
    asking a practical predictor to discover it.
    """
    pages = int(page_z.shape[0])
    scale = max(
        float(torch.linalg.vector_norm(full_out, dim=-1).max().item()),
        1e-8,
    )
    thresholds = {f: f * scale for f in fractions}
    achieved: dict[float, int | None] = {f: None for f in fractions}
    remaining = torch.ones(pages, dtype=torch.bool)
    z = current_z.clone()
    num = current_num.clone()

    def error(cur_z: torch.Tensor, cur_num: torch.Tensor) -> float:
        out = cur_num / cur_z[:, None]
        return float(
            torch.linalg.vector_norm(full_out - out, dim=-1).max().item()
        )

    for step in range(pages + 1):
        e = error(z, num)
        for f, threshold in thresholds.items():
            if achieved[f] is None and e <= threshold:
                achieved[f] = step
        if step == pages:
            break

        ids = torch.nonzero(remaining, as_tuple=False).flatten()
        cand_z = z[None, :] + page_z.index_select(0, ids)
        cand_num = num[None, :, :] + page_num.index_select(0, ids)
        cand_out = cand_num / cand_z[:, :, None]
        cand_error = torch.linalg.vector_norm(
            full_out[None, :, :] - cand_out,
            dim=-1,
        ).amax(dim=-1)
        winner = int(torch.argmin(cand_error).item())
        pid = int(ids[winner].item())
        remaining[pid] = False
        z = z + page_z[pid]
        num = num + page_num[pid]

    rows = []
    for f in fractions:
        count = pages if achieved[f] is None else int(achieved[f])
        rows.append({
            "fraction": f,
            "pages": count,
            "page_fraction": count / pages if pages else 0.0,
        })
    return rows


def historical_mass_stats(page_z: torch.Tensor):
    mass = page_z / page_z.sum(dim=0, keepdim=True).clamp_min(1e-30)
    participation = 1.0 / (mass.square().sum(dim=0).clamp_min(1e-30))
    counts_90 = []
    for head in range(mass.shape[1]):
        vals = torch.sort(mass[:, head], descending=True).values
        counts_90.append(
            int((torch.cumsum(vals, dim=0) < 0.9).sum().item()) + 1
        )
    return {
        "mean_effective_pages": float(participation.mean().item()),
        "max_effective_pages": float(participation.max().item()),
        "mean_pages_for_90pct_history_mass": sum(counts_90) / len(counts_90),
        "max_pages_for_90pct_history_mass": max(counts_90),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--page-size", type=int, default=16)
    ap.add_argument(
        "--fractions",
        nargs="+",
        type=float,
        default=[0.001, 0.01, 0.05, 0.1, 0.25],
    )
    ap.add_argument("--out", default="artifacts/real-certified-pages.json")
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    model.eval()
    ids = build_retrieval_ids(tokenizer, args.tokens)

    logits, captures = capture_attention_inputs(model, ids)
    config = model.config
    num_heads = int(config.num_attention_heads)
    num_kv_heads = int(getattr(config, "num_key_value_heads", num_heads))

    result = {
        "model": args.model,
        "workload": "old-fact-retrieval",
        "tokens": int(ids.shape[1]),
        "page_size": args.page_size,
        "layers": [],
        "native_last_logit_norm": float(
            torch.linalg.vector_norm(logits[:, -1]).item()
        ),
    }

    for idx, layer in enumerate(model.model.layers):
        hidden, pe = captures[idx]
        q, k, v, head_dim = project_layer(
            layer.self_attn,
            hidden,
            pe,
            num_heads,
            num_kv_heads,
        )
        query = q[0, :, -1, :]
        history_k = k[0, :, :-1, :]
        history_v = v[0, :, :-1, :]
        ck = k[0, :, -1, :]
        cv = v[0, :, -1, :]
        scale = float(getattr(layer.self_attn, "scaling", head_dim**-0.5))

        (
            page_z,
            page_num,
            current_z,
            current_num,
            _full_z,
            full_out,
        ) = exact_page_partitions(
            query,
            history_k,
            history_v,
            ck,
            cv,
            page_size=args.page_size,
            scale=scale,
        )
        oracle = greedy_oracle_curve(
            page_z,
            page_num,
            current_z,
            current_num,
            full_out,
            args.fractions,
        )

        bank = CertifiedPagedKVBank(
            page_size=args.page_size,
            resident_token_budget=args.page_size,
            cold_device="cpu",
            resident_device="cpu",
        )
        bank.append(history_k, history_v)
        output_scale = max(
            float(torch.linalg.vector_norm(full_out, dim=-1).max().item()),
            1e-8,
        )
        cert_rows = []
        for frac in args.fractions:
            epsilon = frac * output_scale
            approx, report = bank.attend_decode(
                query,
                ck,
                cv,
                epsilon=epsilon,
                min_recent_pages=0,
            )
            true_errors = torch.linalg.vector_norm(
                full_out - approx,
                dim=-1,
            )
            cert_rows.append({
                "fraction": frac,
                "epsilon": epsilon,
                "certified": report.certified,
                "pages_touched": len(report.active_page_ids),
                "total_pages": bank.page_count,
                "page_fraction": (
                    len(report.active_page_ids) / bank.page_count
                    if bank.page_count else 0.0
                ),
                "max_true_head_error": float(true_errors.max().item()),
                "max_bound": report.max_head_error_upper_bound,
            })

        result["layers"].append({
            "layer": idx,
            "head_dim": head_dim,
            "pages": bank.page_count,
            "mass": historical_mass_stats(page_z),
            "certificate": cert_rows,
            "greedy_oracle": oracle,
        })

    aggregate = []
    for frac in args.fractions:
        cert = [
            next(x for x in layer["certificate"] if x["fraction"] == frac)
            for layer in result["layers"]
        ]
        oracle = [
            next(x for x in layer["greedy_oracle"] if x["fraction"] == frac)
            for layer in result["layers"]
        ]
        aggregate.append({
            "fraction": frac,
            "certificate_mean_page_fraction": sum(
                x["page_fraction"] for x in cert
            ) / len(cert),
            "certificate_max_page_fraction": max(
                x["page_fraction"] for x in cert
            ),
            "oracle_mean_page_fraction": sum(
                x["page_fraction"] for x in oracle
            ) / len(oracle),
            "oracle_max_page_fraction": max(
                x["page_fraction"] for x in oracle
            ),
            "oracle_min_page_fraction": min(
                x["page_fraction"] for x in oracle
            ),
            "all_certified": all(x["certified"] for x in cert),
        })
    result["aggregate"] = aggregate
    result["mass_aggregate"] = {
        "mean_effective_pages": sum(
            layer["mass"]["mean_effective_pages"]
            for layer in result["layers"]
        ) / len(result["layers"]),
        "mean_pages_for_90pct_history_mass": sum(
            layer["mass"]["mean_pages_for_90pct_history_mass"]
            for layer in result["layers"]
        ) / len(result["layers"]),
    }

    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({
        "aggregate": aggregate,
        "mass_aggregate": result["mass_aggregate"],
    }, indent=2))


if __name__ == "__main__":
    main()
