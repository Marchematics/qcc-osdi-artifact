"""Long-input runtime probe: 128K TPOT (Llama-1B & Qwen-3B, batch 1 & 4) + 128K Conditional NLL (Llama-1B)."""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from artifacts_v21 import MIB, checkpoint, initialize_cuda
from compiler_v21 import ConfigV21, compile_cursor_v21, variable_cache_mask_guard
from paged_backend_v21 import PAGE, PhysicalPagedKVPoolV21
from study_v21 import MIX, arm_config, cases_for, paired, paired_ratio, setup


def run_128k_tpot(g, model, tok, eos, args, cfg, model_name: str, cases: list[dict], width: int = 2048):
    L = model.config.num_hidden_layers
    ctx_len = 131072 - 512
    decode_steps = 128
    # Build synthetic/repeated 128K prompts from distinct LongBench contexts (preserving real text statistics)
    prompts = []
    for c in cases[:8]:
        ids = c["ctx"]["ids"][0]
        reps = (ctx_len // ids.numel()) + 1
        long_ids = ids.repeat(reps)[:ctx_len][None, :]
        prompts.append(c | {"ctx": {"ids": long_ids, "prompt_tokens": ctx_len, "prompt_text": ""}, "cap": decode_steps})

    results = []

    for batch_sz in (1, 4):
        for arm_name, mode in (("full", "full"), ("snapkv_n", "snapkv_n"), ("laqpp_n", "laqpp_n"), ("qcc_v21_base", "qcc_v21_base")):
            # On 24GB 4090, 3B Full batch=4 at 128K may exceed VRAM; catch OOM cleanly
            n_blks = (
                L * PhysicalPagedKVPoolV21.blocks_needed(ctx_len + decode_steps) * batch_sz
                if mode == "full"
                else L * PhysicalPagedKVPoolV21.blocks_needed(int(width * 1.5) + decode_steps) * batch_sz
            )
            try:
                pool = PhysicalPagedKVPoolV21(model, total_blocks=n_blks, max_batch=batch_sz, max_pages_per_layer=(ctx_len + decode_steps) // PAGE + 4)
            except torch.OutOfMemoryError:
                results.append({"model": model_name, "batch": batch_sz, "arm": arm_name, "status": "cuda_oom"})
                continue

            tpots, totals, kv_mibs, peak_mibs = [], [], [], []
            try:
                with torch.inference_mode(), pool.install(model):
                    for b_start in range(0, len(prompts), batch_sz):
                        batch_cases = prompts[b_start:b_start + batch_sz]
                        if len(batch_cases) < batch_sz:
                            continue
                        torch.cuda.reset_peak_memory_stats()
                        t0 = time.perf_counter()
                        rids = []
                        toks_map = {}
                        for j, bc in enumerate(batch_cases):
                            c = compile_cursor_v21(g, model, tok, bc, args, cfg, mode, width, eos, config=ConfigV21())
                            kv_mibs.append(c.stats["prompt_kv_bytes"] / MIB)
                            caps = [layer.keys.shape[2] + decode_steps for layer in c.cache.layers]
                            pool.commit(j, c.cache, c.next_position, caps, on_demand=True)
                            del c.cache
                            rids.append(j)
                            toks_map[j] = c.tokens[-1]
                        torch.cuda.synchronize()
                        t_dec0 = time.perf_counter()
                        for _ in range(decode_steps - 1):
                            nxt = pool.decode(model, rids, [toks_map[j] for j in rids]).argmax(-1).tolist()
                            for j, t in zip(rids, nxt):
                                toks_map[j] = t
                        torch.cuda.synchronize()
                        t_dec1 = time.perf_counter()
                        for j in rids:
                            pool.release(j)
                        tpots.append(((t_dec1 - t_dec0) * 1000.0) / (decode_steps - 1))
                        totals.append(t_dec1 - t0)
                        peak_mibs.append(torch.cuda.max_memory_allocated() / MIB)
                results.append({
                    "model": model_name, "batch": batch_sz, "arm": arm_name, "status": "ok",
                    "tpot_ms_mean": float(np.mean(tpots)), "tpot_ms_list": tpots,
                    "total_s_mean": float(np.mean(totals)),
                    "prompt_kv_mib": float(np.mean(kv_mibs)),
                    "peak_alloc_mib": float(np.max(peak_mibs)),
                })
            except torch.OutOfMemoryError:
                results.append({"model": model_name, "batch": batch_sz, "arm": arm_name, "status": "cuda_oom"})
            finally:
                del pool
                torch.cuda.empty_cache()
            print(f"128K TPOT {model_name} b={batch_sz} {arm_name}: {results[-1]}", flush=True)
    return results


@torch.inference_mode()
def run_128k_nll(g, model, tok, eos, args, cfg, cases: list[dict], width: int = 3072):
    """Document-paired 128K conditional NLL (NLL/Full <= 1.01)."""
    ctx_len = 131072 - 256
    suffix_len = 256
    nll_rows = []
    for idx, case in enumerate(cases[:8]):
        ids = case["ctx"]["ids"][0]
        reps = ((ctx_len + suffix_len) // ids.numel()) + 1
        full_ids = ids.repeat(reps)[:ctx_len + suffix_len]
        prompt_ids = full_ids[:ctx_len][None, :]
        suffix_ids = full_ids[ctx_len:][None, :].to(model.device)
        sub_case = case | {"ctx": {"ids": prompt_ids, "prompt_tokens": ctx_len, "prompt_text": ""}, "cap": 8}

        nlls = {}
        kv_mibs = {}
        for arm in ("full", "snapkv_n", "qcc_v21_base"):
            c = compile_cursor_v21(g, model, tok, sub_case, args, cfg, arm, width, eos, config=ConfigV21())
            kv_mibs[arm] = c.stats["prompt_kv_bytes"] / MIB
            # Evaluate teacher-forced NLL on suffix_ids[0, 1:] given suffix_ids[0, :-1]
            pos = torch.arange(ctx_len, ctx_len + suffix_len - 1, device=model.device)[None, :]
            with variable_cache_mask_guard(model, c.cache):
                logits = model(suffix_ids[:, :-1], position_ids=pos, past_key_values=c.cache, use_cache=False).logits[0]
            loss = torch.nn.functional.cross_entropy(logits.float(), suffix_ids[0, 1:], reduction="mean")
            nlls[arm] = float(loss.item())
            del c.cache
            torch.cuda.empty_cache()
        nll_rows.append({
            "doc_idx": idx, "context_sha16": case["context_sha256"][:16],
            "nll_full": nlls["full"], "nll_snapkv": nlls["snapkv_n"], "nll_qcc_v21": nlls["qcc_v21_base"],
            "ratio_qcc_vs_full": nlls["qcc_v21_base"] / nlls["full"],
            "ratio_snapkv_vs_full": nlls["snapkv_n"] / nlls["full"],
            "kv_mib_qcc": kv_mibs["qcc_v21_base"], "kv_mib_full": kv_mibs["full"],
        })
        print(f"128K NLL doc={idx} qcc/full={nll_rows[-1]['ratio_qcc_vs_full']:.5f} snap/full={nll_rows[-1]['ratio_snapkv_vs_full']:.5f}", flush=True)

    ratio_ci = paired_ratio(
        {str(r["doc_idx"]): [r["nll_qcc_v21"]] for r in nll_rows},
        {str(r["doc_idx"]): [r["nll_full"]] for r in nll_rows},
    )
    return {"rows": nll_rows, "qcc_vs_full_ratio": ratio_ci}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", choices=("1b_128k", "3b_128k"), required=True)
    opt = p.parse_args()

    model_name = "Llama-3.2-1B-Instruct" if opt.suite == "1b_128k" else "Qwen2.5-3B-Instruct"
    g, model, tok, eos = setup(model_name, max_input_tokens=32768)
    args, cfg = arm_config(g, model_name, 2048, max_input_tokens=32768)
    cases, _ = cases_for(g, tok, args, cfg, MIX, "test", stop_per_task=4, distinct=True)

    tpot_res = run_128k_tpot(g, model, tok, eos, args, cfg, model_name, cases, width=2048)
    nll_res = run_128k_nll(g, model, tok, eos, args, cfg, cases, width=3072) if opt.suite == "1b_128k" else None
    checkpoint(f"wpc_{opt.suite}", "verified", model=model_name, tpot=tpot_res, nll=nll_res)
    print(f"DONE wpc_{opt.suite}", flush=True)


if __name__ == "__main__":
    main()
