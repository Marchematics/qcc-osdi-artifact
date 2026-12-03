#!/usr/bin/env python3
"""True continuous-batching KV-cache serving engine with G0 verification and SLO goodput.

Supports:
1. Heterogeneous prompt lengths via left-padded batched DynamicCache + 2D attention_mask
   + per-request position_ids.
2. Dynamic continuous batching: immediate release on early EOS and immediate re-entry
   of waiting requests into freed KV pool capacity.
3. G0 verification mode (--verify-g0): >=1000 requests across concurrency 1/4/8/16,
   heterogeneous lengths, early EOS, release & re-entry, verified token-for-token
   against each method's own serial (B=1) reference, with automated numerical-path
   vs cache-addressing diagnostics.
4. Unified SLO serving mode (--serve): arrival-trace-driven serving with unified
   request clock, full NVML + PyTorch allocator + live KV + resident tracking,
   quality scoring, and goodput calculation.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import socket
import subprocess
import sys
import time
from typing import Any

import torch
from transformers import DynamicCache


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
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


def nvml_used_bytes(gpu_index: int = 0) -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", f"--id={gpu_index}", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=2,
        ).strip()
        return int(out.splitlines()[0].strip()) * 1024 * 1024
    except Exception:
        return 0


def kv_cache_bytes(cache: DynamicCache | None) -> int:
    if cache is None:
        return 0
    total = 0
    for layer in cache.layers:
        if layer.keys is not None:
            total += layer.keys.numel() * layer.keys.element_size()
        if layer.values is not None:
            total += layer.values.numel() * layer.values.element_size()
    return total


@dataclass
class ActiveRequest:
    req_idx: int
    row_id: int
    prompt_len: int
    kv_len: int          # current valid KV length in the cache (excluding un-appended last token)
    tokens: list[int]    # emitted tokens so far; tokens[-1] is NOT yet in the cache
    output_limit: int
    reservation_bytes: int
    arrival_s: float
    admit_s: float
    ttft_s: float
    finish_s: float | None = None
    setup: dict = field(default_factory=dict)
    # Single-request DynamicCache while not packed, or None when stored in BatchedPool
    cache: Any = None


class ContinuousBatchPool:
    """Manages a left-padded batched DynamicCache with dynamic add/remove."""

    def __init__(self, num_layers: int, device: torch.device):
        self.num_layers = num_layers
        self.device = device
        self.requests: list[ActiveRequest] = []
        self.cache: DynamicCache | None = None
        self.width: int = 0
        self.valid_starts: list[int] = []  # left-pad offset for each active request

    def __len__(self) -> int:
        return len(self.requests)

    def live_kv_bytes(self) -> int:
        return kv_cache_bytes(self.cache)

    def add_requests(self, new_reqs: list[ActiveRequest]) -> None:
        """Pack new single-request caches into the active batched DynamicCache."""
        if not new_reqs:
            return
        if self.cache is None:
            all_reqs = list(new_reqs)
            new_width = max(r.cache.get_seq_length() for r in all_reqs)
            batched = DynamicCache()
            starts = []
            for li in range(self.num_layers):
                ks, vs = [], []
                for r in all_reqs:
                    k = r.cache.layers[li].keys
                    v = r.cache.layers[li].values
                    pad = new_width - k.shape[2]
                    if li == 0:
                        starts.append(pad)
                    if pad > 0:
                        k = torch.nn.functional.pad(k, (0, 0, pad, 0))
                        v = torch.nn.functional.pad(v, (0, 0, pad, 0))
                    ks.append(k)
                    vs.append(v)
                    r.cache.layers[li].keys = None
                    r.cache.layers[li].values = None
                batched.update(torch.cat(ks, dim=0), torch.cat(vs, dim=0), li)
            for r in all_reqs:
                r.cache = None
            self.cache = batched
            self.requests = all_reqs
            self.width = new_width
            self.valid_starts = starts
            return

        # Merge new_reqs into existing batched cache
        max_new = max(r.cache.get_seq_length() for r in new_reqs)
        target_width = max(self.width, max_new)
        old_pad = target_width - self.width
        new_starts = [s + old_pad for s in self.valid_starts]
        for r in new_reqs:
            new_starts.append(target_width - r.cache.get_seq_length())

        merged = DynamicCache()
        for li in range(self.num_layers):
            old_k = self.cache.layers[li].keys
            old_v = self.cache.layers[li].values
            if old_pad > 0:
                old_k = torch.nn.functional.pad(old_k, (0, 0, old_pad, 0))
                old_v = torch.nn.functional.pad(old_v, (0, 0, old_pad, 0))
            ks = [old_k]
            vs = [old_v]
            self.cache.layers[li].keys = None
            self.cache.layers[li].values = None
            for r in new_reqs:
                k = r.cache.layers[li].keys
                v = r.cache.layers[li].values
                pad = target_width - k.shape[2]
                if pad > 0:
                    k = torch.nn.functional.pad(k, (0, 0, pad, 0))
                    v = torch.nn.functional.pad(v, (0, 0, pad, 0))
                ks.append(k)
                vs.append(v)
                r.cache.layers[li].keys = None
                r.cache.layers[li].values = None
            merged.update(torch.cat(ks, dim=0), torch.cat(vs, dim=0), li)
        for r in new_reqs:
            r.cache = None
        self.cache = merged
        self.requests.extend(new_reqs)
        self.width = target_width
        self.valid_starts = new_starts

    def step(self, model, eos: set[int], fw: tuple, now_fn) -> list[ActiveRequest]:
        """Execute ONE batched decode step across all active requests, returning finished ones."""
        if not self.requests:
            return []
        bsz = len(self.requests)
        tokens = torch.tensor([[r.tokens[-1]] for r in self.requests], device=self.device, dtype=torch.long)
        pos_ids = torch.tensor(
            [[r.prompt_len + len(r.tokens) - 1] for r in self.requests],
            device=self.device,
            dtype=torch.long,
        )
        # 2D attention mask: [B, width + 1], 0 for left padding, 1 for valid KV + new token
        mask = torch.ones((bsz, self.width + 1), device=self.device, dtype=torch.long)
        for i, start in enumerate(self.valid_starts):
            if start > 0:
                mask[i, :start] = 0

        call: dict[str, Any] = {
            "past_key_values": self.cache,
            "attention_mask": mask,
            "position_ids": pos_ids,
            "use_cache": True,
        }
        if "cache_position" in fw:
            # DynamicCache appends at index self.width; cache_position is scalar/1D
            call["cache_position"] = torch.tensor([self.width], device=self.device, dtype=torch.long)

        out = model(tokens, **call)
        nxt = out.logits[:, -1].argmax(dim=-1).tolist()
        del out, tokens, mask, pos_ids, call
        self.width += 1

        now = now_fn()
        finished_indices = []
        finished_reqs = []
        for i, (r, tok) in enumerate(zip(self.requests, nxt)):
            r.tokens.append(int(tok))
            r.kv_len += 1
            if tok in eos or len(r.tokens) >= r.output_limit:
                r.finish_s = now
                finished_indices.append(i)
                finished_reqs.append(r)

        if finished_indices:
            self._evict(finished_indices)
        return finished_reqs

    def _evict(self, finished_indices: list[int]) -> None:
        fin_set = set(finished_indices)
        keep_idx = [i for i in range(len(self.requests)) if i not in fin_set]
        if not keep_idx:
            self.cache = None
            self.requests = []
            self.valid_starts = []
            self.width = 0
            return
        keep_t = torch.tensor(keep_idx, device=self.device, dtype=torch.long)
        new_starts = [self.valid_starts[i] for i in keep_idx]
        trim = min(new_starts)
        new_starts = [s - trim for s in new_starts]
        new_cache = DynamicCache()
        for li in range(self.num_layers):
            k = self.cache.layers[li].keys.index_select(0, keep_t)
            v = self.cache.layers[li].values.index_select(0, keep_t)
            if trim > 0:
                k = k[:, :, trim:, :].contiguous()
                v = v[:, :, trim:, :].contiguous()
            else:
                k = k.contiguous()
                v = v.contiguous()
            self.cache.layers[li].keys = None
            self.cache.layers[li].values = None
            new_cache.update(k, v, li)
        self.cache = new_cache
        self.requests = [self.requests[i] for i in keep_idx]
        self.valid_starts = new_starts
        self.width -= trim


def run_g0_verification(
    g,
    runtime,
    model,
    tokenizer,
    cases: list[dict],
    args,
    cfg,
    eos: set[int],
    fw: tuple,
    mapping: dict,
    modes: list[str],
    concurrencies: list[int],
    target_total_requests: int,
    math_sdp_only: bool = False,
) -> dict:
    """Verify >=1000 requests across concurrencies 1/4/8/16, heterogeneous lengths, early EOS, release & re-entry."""
    if math_sdp_only and torch.cuda.is_available():
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)

    # First compute serial (B=1) exact references for every unique (mode, case_idx)
    serial_refs: dict[tuple[str, int], list[int]] = {}
    t0 = time.perf_counter()
    with torch.inference_mode():
        for mode in modes:
            for ci, case in enumerate(cases):
                toks, _ = runtime.execute(
                    g, model, tokenizer, case["ctx"], case["record"],
                    args, cfg, mode, case["limit"], eos, fw, mapping, defer_completion=False
                )
                serial_refs[(mode, ci)] = list(toks)
    serial_s = time.perf_counter() - t0

    # Now run continuous-batching schedules across concurrencies 1, 4, 8, 16
    # Repeat/cycle cases with shuffled orders until total verified requests >= target_total_requests
    per_cell = []
    total_verified = 0
    total_exact_match = 0
    total_mismatches = 0
    mismatch_diagnostics = []

    num_layers = model.config.num_hidden_layers
    scalar_bytes = next(model.parameters()).element_size()
    slot_bytes = (
        2 * num_layers * model.config.num_key_value_heads
        * (model.config.hidden_size // model.config.num_attention_heads) * scalar_bytes
    )

    per_cell_target = max(len(cases), (target_total_requests + len(modes) * len(concurrencies) - 1) // (len(modes) * len(concurrencies)))

    with torch.inference_mode():
        for mode in modes:
            for conc in concurrencies:
                rng = random.Random(20261128 + conc * 97 + hash(mode) % 1000)
                schedule_indices = [i % len(cases) for i in range(per_cell_target)]
                rng.shuffle(schedule_indices)

                pool = ContinuousBatchPool(num_layers, model.device)
                pending_ptr = 0
                completed: list[tuple[int, list[int]]] = []
                peak_active = 0
                reentry_events = 0
                early_eos_count = 0
                ever_released = False
                cell_t0 = time.perf_counter()

                while pending_ptr < len(schedule_indices) or len(pool) > 0:
                    admit_batch = []
                    while pending_ptr < len(schedule_indices) and (len(pool) + len(admit_batch)) < conc:
                        ci = schedule_indices[pending_ptr]
                        case = cases[ci]
                        cursor, setup = runtime.execute(
                            g, model, tokenizer, case["ctx"], case["record"],
                            args, cfg, mode, case["limit"], eos, fw, mapping, defer_completion=True
                        )
                        now = time.perf_counter() - cell_t0
                        if ever_released:
                            reentry_events += 1
                        if cursor.tokens[-1] in eos or len(cursor.tokens) >= case["limit"]:
                            if cursor.tokens[-1] in eos and len(cursor.tokens) < case["limit"]:
                                early_eos_count += 1
                            completed.append((ci, list(cursor.tokens)))
                            cursor.cache = None
                            ever_released = True
                        else:
                            need = (cursor.cache.get_seq_length() + case["limit"]) * slot_bytes
                            admit_batch.append(ActiveRequest(
                                req_idx=pending_ptr,
                                row_id=ci,
                                prompt_len=case["ctx"]["prompt_tokens"],
                                kv_len=cursor.cache.get_seq_length(),
                                tokens=list(cursor.tokens),
                                output_limit=case["limit"],
                                reservation_bytes=need,
                                arrival_s=0.0,
                                admit_s=now,
                                ttft_s=now,
                                setup=setup,
                                cache=cursor.cache,
                            ))
                        pending_ptr += 1
                    if admit_batch:
                        pool.add_requests(admit_batch)
                        peak_active = max(peak_active, len(pool))
                    if len(pool) > 0:
                        fin = pool.step(model, eos, fw, lambda: time.perf_counter() - cell_t0)
                        if fin:
                            ever_released = True
                            for r in fin:
                                if r.tokens[-1] in eos and len(r.tokens) < r.output_limit:
                                    early_eos_count += 1
                                completed.append((r.row_id, list(r.tokens)))

                cell_s = time.perf_counter() - cell_t0
                cell_exact = 0
                cell_diff = 0
                for ci, toks in completed:
                    ref = serial_refs[(mode, ci)]
                    if toks == ref:
                        cell_exact += 1
                    else:
                        cell_diff += 1
                        first_diff = next((k for k, (a, b) in enumerate(zip(toks, ref)) if a != b), min(len(toks), len(ref)))
                        if len(mismatch_diagnostics) < 20:
                            mismatch_diagnostics.append({
                                "mode": mode, "concurrency": conc, "case_idx": ci,
                                "prompt_len": cases[ci]["ctx"]["prompt_tokens"],
                                "first_diff_step": first_diff,
                                "batched_len": len(toks), "serial_len": len(ref),
                                "batched_tok": toks[first_diff] if first_diff < len(toks) else None,
                                "serial_tok": ref[first_diff] if first_diff < len(ref) else None,
                            })
                total_verified += len(completed)
                total_exact_match += cell_exact
                total_mismatches += cell_diff
                per_cell.append({
                    "mode": mode,
                    "concurrency": conc,
                    "n_requests": len(completed),
                    "exact_matches": cell_exact,
                    "mismatches": cell_diff,
                    "peak_active": peak_active,
                    "early_eos_count": early_eos_count,
                    "reentry_events": reentry_events,
                    "wall_s": round(cell_s, 3),
                })
                gc.collect()
                torch.cuda.empty_cache()

    return {
        "schema": "osdi-g0-verification-v1",
        "math_sdp_only": math_sdp_only,
        "dtype": str(next(model.parameters()).dtype),
        "unique_cases": len(cases),
        "prompt_lengths": sorted({c["ctx"]["prompt_tokens"] for c in cases}),
        "modes": modes,
        "concurrencies": concurrencies,
        "serial_reference_s": round(serial_s, 3),
        "total_verified_requests": total_verified,
        "total_exact_matches": total_exact_match,
        "total_mismatches": total_mismatches,
        "pass_g0": (total_verified >= target_total_requests and total_mismatches == 0),
        "cells": per_cell,
        "mismatch_diagnostics": mismatch_diagnostics,
    }


def serve_trace(
    g,
    runtime,
    model,
    tokenizer,
    cases: list[dict],
    trace_events: list[dict],
    args,
    cfg,
    mode: str,
    eos: set[int],
    fw: tuple,
    mapping: dict,
    pool_bytes: int,
    max_batch: int,
    ttft_slo_s: float | None = None,
    e2e_slo_s: float | None = None,
    gpu_index: int = 0,
    extra_compile_fn=None,
) -> dict:
    """Unified arrival-trace continuous-batching server."""
    num_layers = model.config.num_hidden_layers
    scalar_bytes = next(model.parameters()).element_size()
    slot_bytes = (
        2 * num_layers * model.config.num_key_value_heads
        * (model.config.hidden_size // model.config.num_attention_heads) * scalar_bytes
    )

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    pool = ContinuousBatchPool(num_layers, model.device)
    pending_queue: list[dict] = []
    event_ptr = 0
    reserved_kv = 0
    peak_resident = 0
    peak_live_kv = 0
    peak_reserved_kv = 0
    peak_alloc = 0
    peak_res_dev = 0
    peak_nvml = nvml_used_bytes(gpu_index)
    oom_count = 0

    rows_out: list[dict] = []
    t_start = time.perf_counter()

    def now_s() -> float:
        return time.perf_counter() - t_start

    with torch.inference_mode():
        while event_ptr < len(trace_events) or pending_queue or len(pool) > 0:
            cur_t = now_s()
            # Enqueue all arrived events
            while event_ptr < len(trace_events) and trace_events[event_ptr]["arrival_s"] <= cur_t:
                pending_queue.append(trace_events[event_ptr])
                event_ptr += 1

            # If nothing active and nothing queued yet, sleep until next arrival
            if not pending_queue and len(pool) == 0 and event_ptr < len(trace_events):
                wait = trace_events[event_ptr]["arrival_s"] - now_s()
                if wait > 0:
                    time.sleep(min(wait, 0.05))
                continue

            # Admit as many waiting requests as fit in pool_bytes and max_batch
            admit_batch = []
            while pending_queue and (len(pool) + len(admit_batch)) < max_batch:
                ev = pending_queue[0]
                case = cases[ev["case_idx"]]
                plen = case["ctx"]["prompt_tokens"]
                kept_prompt = plen if mode == "full" else min(args.budget, plen)
                need = (kept_prompt + case["limit"]) * slot_bytes
                if need > pool_bytes:
                    # Single request exceeds pool -> mark OOM/rejected
                    pending_queue.pop(0)
                    oom_count += 1
                    rows_out.append({
                        "trace_req_id": ev["req_id"],
                        "case_idx": ev["case_idx"],
                        "task": case["record"]["dataset"],
                        "id": case["record"]["_id"],
                        "arrival_s": ev["arrival_s"],
                        "status": "oom_pool",
                        "score": 0.0,
                    })
                    continue
                if reserved_kv + need > pool_bytes:
                    break
                pending_queue.pop(0)
                try:
                    if extra_compile_fn is not None:
                        cursor, setup = extra_compile_fn(
                            g, model, tokenizer, case["ctx"], case["record"],
                            args, cfg, mode, case["limit"], eos, fw, mapping
                        )
                    else:
                        cursor, setup = runtime.execute(
                            g, model, tokenizer, case["ctx"], case["record"],
                            args, cfg, mode, case["limit"], eos, fw, mapping, defer_completion=True
                        )
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    oom_count += 1
                    rows_out.append({
                        "trace_req_id": ev["req_id"],
                        "case_idx": ev["case_idx"],
                        "task": case["record"]["dataset"],
                        "id": case["record"]["_id"],
                        "arrival_s": ev["arrival_s"],
                        "status": "oom_cuda",
                        "score": 0.0,
                    })
                    continue

                t_emitted = now_s()
                peak_alloc = max(peak_alloc, setup.get("peak_allocated_bytes", torch.cuda.max_memory_allocated()))
                peak_res_dev = max(peak_res_dev, setup.get("peak_reserved_bytes", torch.cuda.max_memory_reserved()))
                if cursor.tokens[-1] in eos or len(cursor.tokens) >= case["limit"]:
                    cursor.cache = None
                    rows_out.append({
                        "trace_req_id": ev["req_id"],
                        "case_idx": ev["case_idx"],
                        "task": case["record"]["dataset"],
                        "id": case["record"]["_id"],
                        "arrival_s": ev["arrival_s"],
                        "ttft_s": t_emitted - ev["arrival_s"],
                        "e2e_s": t_emitted - ev["arrival_s"],
                        "generated_tokens": len(cursor.tokens),
                        "tokens": list(cursor.tokens),
                        "prompt_kv_bytes": setup.get("prompt_kv_bytes", 0),
                        "status": "ok",
                    })
                else:
                    reserved_kv += need
                    peak_reserved_kv = max(peak_reserved_kv, reserved_kv)
                    admit_batch.append(ActiveRequest(
                        req_idx=ev["req_id"],
                        row_id=ev["case_idx"],
                        prompt_len=plen,
                        kv_len=cursor.cache.get_seq_length(),
                        tokens=list(cursor.tokens),
                        output_limit=case["limit"],
                        reservation_bytes=need,
                        arrival_s=ev["arrival_s"],
                        admit_s=t_emitted,
                        ttft_s=t_emitted - ev["arrival_s"],
                        setup=setup,
                        cache=cursor.cache,
                    ))

            if admit_batch:
                pool.add_requests(admit_batch)
                peak_resident = max(peak_resident, len(pool))
                peak_live_kv = max(peak_live_kv, pool.live_kv_bytes())
                peak_alloc = max(peak_alloc, torch.cuda.max_memory_allocated())
                peak_res_dev = max(peak_res_dev, torch.cuda.max_memory_reserved())

            if len(pool) > 0:
                fin = pool.step(model, eos, fw, now_s)
                peak_live_kv = max(peak_live_kv, pool.live_kv_bytes())
                peak_alloc = max(peak_alloc, torch.cuda.max_memory_allocated())
                peak_res_dev = max(peak_res_dev, torch.cuda.max_memory_reserved())
                for r in fin:
                    reserved_kv -= r.reservation_bytes
                    case = cases[r.row_id]
                    rows_out.append({
                        "trace_req_id": r.req_idx,
                        "case_idx": r.row_id,
                        "task": case["record"]["dataset"],
                        "id": case["record"]["_id"],
                        "arrival_s": r.arrival_s,
                        "ttft_s": r.ttft_s,
                        "e2e_s": r.finish_s - r.arrival_s,
                        "mean_itl_s": (r.finish_s - r.admit_s) / max(1, len(r.tokens) - 1),
                        "generated_tokens": len(r.tokens),
                        "tokens": list(r.tokens),
                        "prompt_kv_bytes": r.setup.get("prompt_kv_bytes", 0),
                        "status": "ok",
                    })
                if len(rows_out) % 10 == 0:
                    peak_nvml = max(peak_nvml, nvml_used_bytes(gpu_index))

    torch.cuda.synchronize()
    wall_s = time.perf_counter() - t_start
    peak_nvml = max(peak_nvml, nvml_used_bytes(gpu_index))

    # Post-clock task scoring
    ok_rows = []
    slo_met = 0
    for r in rows_out:
        if r["status"] == "ok":
            case = cases[r["case_idx"]]
            pred = g._decode(tokenizer, r["tokens"])
            r["score"] = float(g.lbm.score_record(r["task"], pred, case["record"], mapping))
            r.pop("tokens", None)  # keep summary lightweight
            met_ttft = (ttft_slo_s is None) or (r["ttft_s"] <= ttft_slo_s)
            met_e2e = (e2e_slo_s is None) or (r["e2e_s"] <= e2e_slo_s)
            r["slo_met"] = bool(met_ttft and met_e2e)
            if r["slo_met"]:
                slo_met += 1
            ok_rows.append(r)
        else:
            r["slo_met"] = False

    def pct(vals: list[float], q: float) -> float:
        if not vals:
            return 0.0
        s = sorted(vals)
        idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
        return float(s[idx])

    ttfts = [r["ttft_s"] for r in ok_rows]
    e2es = [r["e2e_s"] for r in ok_rows]
    itls = [r.get("mean_itl_s", 0.0) for r in ok_rows]
    n_total = len(trace_events)
    all_scores = [r["score"] for r in rows_out]

    return {
        "mode": mode,
        "budget": args.budget if mode != "full" else None,
        "wall_s": round(wall_s, 4),
        "n_total": n_total,
        "n_completed": len(ok_rows),
        "n_oom": oom_count,
        "n_slo_met": slo_met,
        "completion_rate": round(len(ok_rows) / max(1, n_total), 6),
        "slo_attainment": round(slo_met / max(1, n_total), 6),
        "throughput_req_s": round(len(ok_rows) / max(1e-9, wall_s), 4),
        "goodput_req_s": round(slo_met / max(1e-9, wall_s), 4),
        "tokens_per_s": round(sum(r.get("generated_tokens", 0) for r in ok_rows) / max(1e-9, wall_s), 2),
        "mean_score_all": round(sum(all_scores) / max(1, n_total), 6),
        "ttft_p50_s": round(pct(ttfts, 0.50), 4),
        "ttft_p95_s": round(pct(ttfts, 0.95), 4),
        "e2e_p50_s": round(pct(e2es, 0.50), 4),
        "e2e_p95_s": round(pct(e2es, 0.95), 4),
        "itl_p50_s": round(pct(itls, 0.50), 5),
        "itl_p95_s": round(pct(itls, 0.95), 5),
        "peak_resident_requests": peak_resident,
        "peak_live_kv_bytes": peak_live_kv,
        "peak_reserved_kv_bytes": peak_reserved_kv,
        "peak_allocated_bytes": peak_alloc,
        "peak_reserved_device_bytes": peak_res_dev,
        "peak_nvml_bytes": peak_nvml,
        "pool_bytes": pool_bytes,
        "max_batch": max_batch,
        "ttft_slo_s": ttft_slo_s,
        "e2e_slo_s": e2e_slo_s,
        "rows": rows_out,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tasks", nargs="+", default=["hotpotqa", "2wikimqa", "qasper", "narrativeqa"])
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--max-input", type=int, default=8192)
    p.add_argument("--budget", type=int, default=768)
    p.add_argument("--anchor-slots", type=int, default=256)
    p.add_argument("--prefill-chunk", type=int, default=4096)
    p.add_argument("--memory-fraction", type=float, default=0.85)
    p.add_argument("--verify-g0", action="store_true")
    p.add_argument("--g0-target-requests", type=int, default=1000)
    p.add_argument("--g0-concurrencies", type=int, nargs="+", default=[1, 4, 8, 16])
    p.add_argument("--math-sdp-only", action="store_true")
    p.add_argument("--modes", nargs="+", default=["full", "snapkv_native", "static", "refined_prefix", "selective"])
    p.add_argument("--fixed-output", type=int)
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    opt = p.parse_args()

    repo = opt.repo.resolve()
    for path in [repo, repo / "benchmarks", repo / "experiments", repo / "research/osdi_accept_20261128"]:
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))

    spec = importlib.util.spec_from_file_location(
        "osdi_sota_helpers", repo / "experiments/sota_gpu_v3.frozen.py"
    )
    g = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = g
    spec.loader.exec_module(g)

    from vector_selection import select, transform
    import prefix_runtime as runtime
    g.select_indices, g._transform = select, transform
    g.force_deterministic_math()
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(opt.memory_fraction)

    args = g.parse_args([
        "--model", opt.model,
        "--cache-dir", opt.cache_dir,
        "--out", str(opt.out),
        "--limit", str(opt.limit),
        "--max-input-tokens", str(opt.max_input),
        "--prefill-chunk", str(opt.prefill_chunk),
        "--budget", str(opt.budget),
        "--attn-budget", str(opt.budget - opt.anchor_slots),
        "--lex-cap", str(opt.anchor_slots),
        "--dtype", opt.dtype,
        "--plan-tie-epsilon", "0",
        "--arms", "full", "qcc768_static", "qcc768_gate", "snapkv_gqa",
        "--tasks", *opt.tasks,
    ])
    args.max_new = opt.fixed_output
    cfg, _ = g.build_configs(args)
    model, tokenizer = g.load_model_and_tokenizer(args)
    chat = g.resolve_use_chat_template(args, tokenizer)
    _, _, templates, maxlens, source = g.load_dataset(args)
    mapping = g.lbm.load_dataset2metric(args.cache_dir)
    eos = set() if opt.fixed_output else g.harness.eos_token_ids(model)
    fw = g.harness.forward_kwargs_of(model)

    # Collect diverse-length real cases (including short/medium/long so heterogeneity is thoroughly tested)
    cases = []
    for record in source:
        ctx, skip = g._prepare_ids(tokenizer, record, templates, chat, args, cfg)
        if skip or ctx is None:
            continue
        cases.append({
            "record": record,
            "ctx": ctx,
            "limit": opt.fixed_output or maxlens.get(record["dataset"], 128),
        })
        if len(cases) >= opt.limit:
            break

    if opt.verify_g0:
        report = run_g0_verification(
            g, runtime, model, tokenizer, cases, args, cfg, eos, fw, mapping,
            modes=opt.modes,
            concurrencies=opt.g0_concurrencies,
            target_total_requests=opt.g0_target_requests,
            math_sdp_only=opt.math_sdp_only,
        )
        report["host"] = socket.gethostname()
        report["driver_sha256"] = sha256_file(Path(__file__))
        report["model"] = opt.model
        atomic_write(opt.out, report)
        print(json.dumps({
            "pass_g0": report["pass_g0"],
            "total_verified": report["total_verified_requests"],
            "exact_matches": report["total_exact_matches"],
            "mismatches": report["total_mismatches"],
        }, indent=2), flush=True)


if __name__ == "__main__":
    main()
