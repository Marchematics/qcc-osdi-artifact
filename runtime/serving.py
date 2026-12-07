from __future__ import annotations

import argparse
from collections import defaultdict, deque
from dataclasses import dataclass
import gzip
import json
import os
from pathlib import Path
import subprocess
import threading
import time

import numpy as np
import torch

from runtime._support import MIB
from runtime.compiler import Config
from runtime.paged_backend import PhysicalPagedKVPool
from runtime.workloads import anon, score

MODEL = "Qwen2.5-3B-Instruct"
ARMS = {
    "full": ("full", 0),
    "static_n_1536": ("static", 1536), "static_n_3072": ("static", 3072),
    "snapkv_n_1536": ("snapkv", 1536), "snapkv_n_2304": ("snapkv", 2304),
    "snapkv_n_3072": ("snapkv", 3072), "laqpp_n_1536": ("laqpp", 1536),
    "laqpp_n_2304": ("laqpp", 2304), "laqpp_n_3072": ("laqpp", 3072),
    "qcc_refbase_1536": ("refbase", 1536), "qcc_refattn_1536": ("fullref_attn", 1536),
    "qcc_residual_1536": ("residual", 1536), "qcc_replay_1536": ("replay", 1536),
    "qcc_replay_2304": ("replay", 2304),
}
SECONDARY = {"static_n_3072", "snapkv_n_2304", "laqpp_n_2304", "qcc_replay_2304"}
MAX_BATCH = 32


class MemorySampler:
    """Sample only the selected physical card, outside the serving thread."""
    def __init__(self):
        self.card = os.environ["QCC_PHYSICAL_GPU"]
        self.latest = self.trace_peak = self.peak_bytes = 0
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _read(self):
        return MIB * int(subprocess.check_output([
            "nvidia-smi", "--id=" + self.card, "--query-gpu=memory.used",
            "--format=csv,noheader,nounits"], text=True, timeout=3).strip())

    def _run(self):
        while not self.stop.wait(0.10):
            try:
                measured = self._read()
            except (subprocess.SubprocessError, ValueError):
                continue
            self.latest = measured
            self.trace_peak = max(self.trace_peak, measured)
            self.peak_bytes = max(self.peak_bytes, measured)

    def __enter__(self):
        self.latest = self._read()
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()

    def reset_peak(self):
        self.peak_bytes = self.latest


@dataclass
class Live:
    case: dict
    row: dict
    tokens: list[int]
    stamps: list[float]
    initial_prefix: int


def arrival_schedule(n, rate, kind, seed):
    if n == 1:
        return [0.0]
    if kind == "steady":
        return (np.arange(n) / rate).tolist()
    rng = np.random.default_rng(seed)
    gaps = rng.gamma(shape=0.25, scale=4.0, size=n - 1)
    gaps *= ((n - 1) / rate) / gaps.sum()
    return [0.0, *np.cumsum(gaps).tolist()]


def _percentile(x, p):
    return float(np.percentile(x, p)) if len(x) else None


def _status(rid, index, case, arrival, common):
    return common | anon(case) | dict(
        req_id=rid, case_idx=index, arrival_s=arrival, status=None, gen_len=0,
        score=0.0, search_invoked=False, accepted=False, base_matches=None,
        win_matches=None, admitted_steps=0, layout_digest_ok=None,
        winner_storage_exclusive_ok=None, ttft_tok1_s=None, ttft_commit_s=None,
        compile_stall_s=None, itl_p50_s=None, itl_p95_s=None, itl_p99_s=None,
        itl_max_s=None, e2e_s=None, prefill_s=None, ref_or_draft_s=None,
        select_s=None, rank_s=None, verify_s=None, pool_copy_s=None, decode_s=0.0,
        token_timestamps_s=[])


@torch.inference_mode()
def trace(g, model, tokenizer, eos, pool, conf, metric, cases, indices, arrivals,
          arm, tag, sampler, settings, *, max_batch=MAX_BATCH, pool_override=None):
    from runtime.compiler import compile_cursor

    active_pool = pool_override if pool_override is not None else pool
    mode, width = ARMS[arm]
    args, cfg = conf[width or 1536]
    common = tag | {"arm": arm}
    pending = deque(enumerate(zip(indices, arrivals)))
    results = {}
    active = {}
    measured = {
        "physical_pool_mib": active_pool.physical_bytes / MIB,
        "pool_usable_payload_mib": active_pool.payload_bytes / MIB,
        "model_idle_mib": active_pool.model_idle_mib,
        "peak_active_blocks_mib": 0.0,
        "peak_reserved_blocks_mib": 0.0,
        "peak_compile_scratch_mib": 0.0,
        "peak_torch_alloc_mib": 0.0,
        "peak_resident_requests": 0,
    }
    sampler.trace_peak = sampler.latest
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()

    def update_pool():
        unit = active_pool.payload_bytes / active_pool.num_blocks / MIB
        active_blocks = sum(active_pool.blocks_needed(x.length) for x in active_pool.residents.values())
        measured["peak_active_blocks_mib"] = max(measured["peak_active_blocks_mib"], active_blocks * unit)
        measured["peak_reserved_blocks_mib"] = max(
            measured["peak_reserved_blocks_mib"],
            (active_pool.num_blocks - len(active_pool.free)) * unit,
        )
        measured["peak_resident_requests"] = max(measured["peak_resident_requests"], len(active_pool.residents))

    def finish(item, outcome):
        row = item.row
        times = np.diff(item.stamps)
        row.update(
            status=outcome, gen_len=len(item.tokens), token_timestamps_s=item.stamps,
            itl_p50_s=_percentile(times, 50), itl_p95_s=_percentile(times, 95),
            itl_p99_s=_percentile(times, 99), itl_max_s=float(max(times)) if len(times) else None,
            e2e_s=item.stamps[-1] - row["arrival_s"] if outcome == "ok" else None,
        )
        results[row["req_id"]] = item

    while pending or active:
        now = time.perf_counter() - started
        admitted = False
        if pending and len(active) < max_batch:
            rid, (index, arrival) = pending[0]
            case = cases[index]
            if arrival is None:
                arrival = now
            if arrival <= now:
                kept = case["ctx"]["prompt_tokens"]
                if width:
                    kept = min(kept, width)
                capacity = kept + case["cap"] - 1
                need = active_pool.blocks_needed(capacity)
                r = _status(rid, index, case, arrival, common)
                item = Live(case, r, [], [], 0)
                if need > active_pool.num_blocks:
                    pending.popleft()
                    finish(item, "pool_reject")
                elif need <= len(active_pool.free):
                    pending.popleft()
                    admitted = True

                    def emit_first(token, stamp):
                        item.tokens.append(token)
                        item.stamps.append(stamp - started)
                        r["ttft_tok1_s"] = item.stamps[0] - arrival

                    try:
                        c = compile_cursor(
                            g, model, tokenizer, case, args, cfg, mode, width, eos,
                            on_first=emit_first, nvml=sampler, config=settings,
                        )
                        r.update(c.stats)
                        r["phase_compile_peak_mib"] = max(
                            c.stats[k] or 0 for k in c.stats
                            if k.endswith("_peak_mib") and "nvml" not in k
                        )
                        measured["peak_compile_scratch_mib"] = max(
                            measured["peak_compile_scratch_mib"],
                            r["phase_compile_peak_mib"] - r["model_idle_mib"],
                        )
                        measured["peak_torch_alloc_mib"] = max(
                            measured["peak_torch_alloc_mib"], r["phase_compile_peak_mib"],
                        )
                        tc = time.perf_counter()
                        if c.tokens[-1] not in eos and len(c.tokens) < case["cap"]:
                            active_pool.commit(rid, c.cache, c.next_position, capacity)
                            update_pool()
                        del c.cache
                        torch.cuda.synchronize()
                        handoff = time.perf_counter()
                        r["pool_copy_s"] = handoff - tc
                        r["ttft_commit_s"] = handoff - started - arrival
                        r["compile_stall_s"] = r["ttft_commit_s"] - r["ttft_tok1_s"]
                        item.tokens = c.tokens
                        item.initial_prefix = len(c.tokens)
                        item.stamps.extend([handoff - started] * (len(c.tokens) - 1))
                        if rid in active_pool.residents:
                            active[rid] = item
                        else:
                            finish(item, "ok")
                    except torch.OutOfMemoryError:
                        if rid in active_pool.residents:
                            active_pool.release(rid)
                        finish(item, "cuda_oom")
                    finally:
                        if "c" in locals():
                            del c
        if active:
            order = list(active)
            step = time.perf_counter()
            try:
                predicted = active_pool.decode(
                    model, order, [active[i].tokens[-1] for i in order],
                ).argmax(-1).tolist()
            except torch.OutOfMemoryError:
                for rid in order:
                    if rid in active_pool.residents:
                        active_pool.release(rid)
                    finish(active.pop(rid), "cuda_oom")
                continue
            end = time.perf_counter()
            measured["peak_torch_alloc_mib"] = max(
                measured["peak_torch_alloc_mib"], torch.cuda.max_memory_allocated() / MIB,
            )
            update_pool()
            for rid, token in zip(order, predicted):
                item = active[rid]
                item.tokens.append(token)
                item.stamps.append(end - started)
                item.row["decode_s"] += end - step
                item.row["admitted_steps"] += 1
                if token in eos or len(item.tokens) >= item.case["cap"]:
                    finish(item, "ok")
                    active_pool.release(rid)
                    del active[rid]
        elif not admitted and pending and pending[0][1][1] is not None:
            time.sleep(min(0.02, max(0.0, pending[0][1][1] - (time.perf_counter() - started))))

    wall = time.perf_counter() - started
    measured["peak_torch_alloc_mib"] = max(
        measured["peak_torch_alloc_mib"], torch.cuda.max_memory_allocated() / MIB,
    )
    measured["peak_nvml_mib"] = sampler.trace_peak / MIB
    if active_pool.residents or len(active_pool.free) != active_pool.num_blocks:
        raise RuntimeError("serving left allocations in the shared paged pool")
    rows = []
    for rid, item in sorted(results.items()):
        if item.row["status"] == "ok":
            item.row["score"] = score(g, tokenizer, item.case, item.tokens, metric)
        rows.append(item.row)
    return rows, measured | {"wall_s": wall, "offline_scoring_s": time.perf_counter() - started - wall}


def coresident_pause_stats(rows: list[dict]) -> dict:
    trs = sorted([r for r in rows if r["status"] == "ok" and r["token_timestamps_s"]], key=lambda x: x["req_id"])
    adm = [
        (r["req_id"], r["token_timestamps_s"][0] - (r.get("prefill_s") or 0.0), r["arrival_s"] + r["ttft_commit_s"])
        for r in trs
    ]
    co_pauses, pure_steps, affected = [], [], 0
    for r in trs:
        rid = r["req_id"]
        t_handoff = r["arrival_s"] + r["ttft_commit_s"]
        stamps = r["token_timestamps_s"]
        hit = False
        for idx in range(1, len(stamps)):
            t0, t1 = stamps[idx - 1], stamps[idx]
            if t1 <= t_handoff + 1e-9:
                continue
            dt = t1 - t0
            if any(oj != rid and a_s < t1 - 1e-6 and a_e > t0 + 1e-6 for oj, a_s, a_e in adm):
                co_pauses.append(dt)
                hit = True
            else:
                pure_steps.append(dt)
        if hit:
            affected += 1
    return {
        "co_paused_requests": affected,
        "co_pause_events": len(co_pauses),
        "pure_decode_itl_p95_s": _percentile(pure_steps, 95),
        "co_pause_p95_s": _percentile(co_pauses, 95),
        "co_pause_max_s": float(max(co_pauses)) if co_pauses else 0.0,
    }


def trace_summary(rows, timing, slo, target, stream_itl_caps=None):
    out = dict(timing)
    ok = [r for r in rows if r["status"] == "ok"]
    n = len(rows)
    wall = timing["wall_s"]
    out.update(
        n_total=n,
        n_completed=len(ok),
        n_pool_reject=sum(r["status"] == "pool_reject" for r in rows),
        n_cuda_oom=sum(r["status"] == "cuda_oom" for r in rows),
        completion_rate=len(ok) / n,
        mean_score_all=sum(r["score"] for r in rows) / n,
        mean_score_ok=sum(r["score"] for r in ok) / len(ok) if ok else None,
        throughput_req_s=len(ok) / wall,
        search_invoked_rate=sum(r["search_invoked"] for r in rows) / n,
        accept_rate=sum(r["accepted"] for r in rows) / n,
        unique_accepted_contexts=len({r["context_sha16"] for r in rows if r["accepted"]}),
    )
    out.update(coresident_pause_stats(rows))
    for m in ("ttft_tok1_s", "ttft_commit_s", "compile_stall_s", "itl_p50_s", "itl_p95_s",
              "itl_p99_s", "itl_max_s", "e2e_s"):
        for p in (50, 95):
            out[f"{m}_p{p}"] = _percentile([r[m] for r in ok if r[m] is not None], p)
    for name, s in slo.items():
        for m in ("ttft_tok1_s", "ttft_commit_s"):
            count = sum(r[m] <= s["ttft_s"] and r["e2e_s"] <= s["e2e_s"] for r in ok)
            out[f"goodput_{name}_{m}"] = count / wall
        if stream_itl_caps and name in stream_itl_caps:
            cap_itl = stream_itl_caps[name]
            scount = sum(
                r["ttft_commit_s"] <= s["ttft_s"]
                and r["e2e_s"] <= s["e2e_s"]
                and (r["itl_p99_s"] or 0.0) <= cap_itl
                for r in ok
            )
            out[f"goodput_stream_{name}"] = scount / wall
    for name, threshold in target.items():
        out[f"quality_qualified_throughput_{name}"] = (
            out["throughput_req_s"] if out["mean_score_all"] >= threshold else 0.0
        )
        out[f"request_threshold_throughput_{name}"] = sum(r["score"] >= threshold for r in ok) / wall
    return out

