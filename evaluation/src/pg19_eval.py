"""PG19 static-selection evaluation at the published context and cache budgets."""
from pathlib import Path
import gc
import json
import numpy as np
import torch
import torch.nn.functional as F

def eval_nll_window(model, cache, cont_ids: torch.Tensor, start_pos: int, fw: tuple) -> float:
    """Compute exact mean token NLL over cont_ids conditioned on `cache`."""
    loss_sum = 0.0
    n_tok = int(cont_ids.shape[1])
    for step in range(n_tok - 1):
        tok = cont_ids[:, step:step + 1]
        pos = torch.tensor([[start_pos + step]], device=cont_ids.device, dtype=torch.long)
        mask = torch.ones((1, cache.get_seq_length() + 1), device=cont_ids.device, dtype=torch.long)
        call = dict(past_key_values=cache, attention_mask=mask, position_ids=pos, use_cache=True)
        if "cache_position" in fw:
            call["cache_position"] = torch.tensor([start_pos + step], device=cont_ids.device, dtype=torch.long)
        out = model(tok, **call)
        target = cont_ids[:, step + 1]
        loss_sum += float(F.cross_entropy(out.logits[:, -1, :].float(), target).item())
        del out
    return loss_sum / max(1, n_tok - 1)

def run_128k_nll(g, model, tokenizer, data_dir: Path, opt) -> dict:
    """Run 128K multi-document NLL evaluation on PG19."""
    fw = g.harness.forward_kwargs_of(model)
    # Find text files in data_dir/pg19
    pg19_files = sorted(list((data_dir / "pg19").rglob("*.txt")) + list((data_dir / "pg19").rglob("*.jsonl")))
    if not pg19_files:
        raise FileNotFoundError(f"No PG19 files found in {data_dir / 'pg19'}")

    docs = []
    for p in pg19_files:
        if p.suffix == ".jsonl":
            for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.strip():
                    obj = json.loads(line)
                    txt = obj.get("text", "")
                    if len(txt) > 50000:
                        docs.append((p.name, txt))
        else:
            txt = p.read_text(encoding="utf-8", errors="ignore")
            if len(txt) > 50000:
                docs.append((p.name, txt))
        if len(docs) >= opt.n_docs * 2:
            break

    # Tokenize and select documents >= context_len + eval_tokens
    rows = []
    total_need = opt.context_len + opt.eval_tokens
    args = g.parse_args([
        "--model", opt.model, "--cache-dir", opt.cache_dir, "--out", str(opt.out),
        "--budget", str(opt.nll_budget), "--attn-budget", str(opt.nll_budget - 256), "--lex-cap", "256",
        "--dilate", "1", "--pool", "1", "--scoring", "mean",
        "--prefill-chunk", str(opt.prefill_chunk), "--max-input-tokens", str(opt.context_len),
    ])
    cfg, _ = g.build_configs(args)

    with torch.inference_mode():
        for doc_name, txt in docs:
            if len(rows) >= opt.n_docs:
                break
            ids = tokenizer(txt, return_tensors="pt", add_special_tokens=True).input_ids
            if ids.shape[1] < total_need:
                continue
            prompt_ids = ids[:, :opt.context_len].to(model.device)
            cont_ids = ids[:, opt.context_len:total_need].to(model.device)
            length = opt.context_len

            with g.fixed_rope_length(model, length):
                dense, first, obs = g.prefill_capture(model, prompt_ids, cfg.observation_window, cfg.prefill_chunk)
                full_kv_bytes = g._kv_bytes(dense)

                # QCC static (budget <= 10% Full)
                scores = g.observation_scores(model, obs, dense, length, cfg)
                qcc_idx = g.select_indices(scores, dense, length, cfg, [])
                qcc_cache = g._gather_native_cache(dense, qcc_idx, length, model.device)
                qcc_kv_bytes = g._kv_bytes(qcc_cache)

                # Native SnapKV (same budget)
                snap_idx = g.snapkv_gqa_indices(
                    model, obs, dense, length, capacity=opt.nll_budget,
                    window=args.snapkv_window, kernel=args.snapkv_kernel,
                    pooling=args.snapkv_pooling, aggregate=args.snapkv_gqa_aggregate,
                )
                snap_cache = g._gather_native_cache(dense, snap_idx, length, model.device)
                snap_kv_bytes = g._kv_bytes(snap_cache)

                nll_qcc = eval_nll_window(model, qcc_cache, cont_ids, length, fw)
                del qcc_cache
                nll_snap = eval_nll_window(model, snap_cache, cont_ids, length, fw)
                del snap_cache
                nll_full = eval_nll_window(model, dense, cont_ids, length, fw)
                del dense, obs, scores
                gc.collect()
                torch.cuda.empty_cache()

            rows.append({
                "doc": doc_name,
                "context_len": length,
                "eval_tokens": opt.eval_tokens,
                "full_kv_bytes": full_kv_bytes,
                "qcc_kv_bytes": qcc_kv_bytes,
                "snap_kv_bytes": snap_kv_bytes,
                "state_ratio": round(qcc_kv_bytes / max(1, full_kv_bytes), 5),
                "nll_full": round(nll_full, 5),
                "nll_qcc": round(nll_qcc, 5),
                "nll_snap": round(nll_snap, 5),
                "ratio_qcc_full": round(nll_qcc / max(1e-9, nll_full), 5),
                "ratio_snap_full": round(nll_snap / max(1e-9, nll_full), 5),
            })
            print(f"[128K doc {len(rows)}/{opt.n_docs}] full={nll_full:.4f} qcc={nll_qcc:.4f} ({nll_qcc/nll_full:.4f}x) snap={nll_snap:.4f} ({nll_snap/nll_full:.4f}x)", flush=True)

    # Bootstrap 95% CI on mean(nll_qcc)/mean(nll_full)
    nf = np.array([r["nll_full"] for r in rows])
    nq = np.array([r["nll_qcc"] for r in rows])
    ns = np.array([r["nll_snap"] for r in rows])
    rng = np.random.default_rng(20261128)
    idx = rng.integers(0, len(rows), size=(5000, len(rows)))
    rq = nq[idx].mean(axis=1) / nf[idx].mean(axis=1)
    rs = ns[idx].mean(axis=1) / nf[idx].mean(axis=1)
    return {
        "context_len": opt.context_len,
        "budget": opt.nll_budget,
        "n_docs": len(rows),
        "state_ratio_of_full": round(float(np.mean([r["state_ratio"] for r in rows])), 5),
        "nll_full_mean": round(float(nf.mean()), 5),
        "nll_qcc_mean": round(float(nq.mean()), 5),
        "nll_snap_mean": round(float(ns.mean()), 5),
        "qcc_over_full_ratio": round(float(nq.mean() / nf.mean()), 5),
        "qcc_over_full_ci95": [round(float(np.percentile(rq, 2.5)), 5), round(float(np.percentile(rq, 97.5)), 5)],
        "snap_over_full_ratio": round(float(ns.mean() / nf.mean()), 5),
        "snap_over_full_ci95": [round(float(np.percentile(rs, 2.5)), 5), round(float(np.percentile(rs, 97.5)), 5)],
        "rows": rows,
    }
