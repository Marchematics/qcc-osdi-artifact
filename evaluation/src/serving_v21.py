"""Equal-total-VRAM, chunked-prefill-interleaved, on-demand paged serving engine (v21)."""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
import os
import subprocess
import threading
import time

import numpy as np
import torch

from artifacts_v21 import MIB
from compiler_v21 import ConfigV21, compile_cursor_v21
from paged_backend_v21 import PAGE, PhysicalPagedKVPoolV21, PoolExhaustedError
from study_v21 import MIX, anon, arm_config, paired, paired_ratio, score

MODEL = "Qwen2.5-3B-Instruct"
MAX_BATCH = 32

ARMS_V21 = {
    "full": ("full", 0),
    "snapkv_n_1536": ("snapkv_n", 1536),
    "snapkv_n_2304": ("snapkv_n", 2304),
    "snapkv_n_3072": ("snapkv_n", 3072),
    "snapkv_n_3072_comp": ("snapkv_n", 3072),
    "laqpp_orig_1536": ("laqpp_orig", 1536),
    "laqpp_orig_3072": ("laqpp_orig", 3072),
    "laqpp_n_1536": ("laqpp_n", 1536),
    "laqpp_n_2304": ("laqpp_n", 2304),
    "laqpp_n_3072": ("laqpp_n", 3072),
    "laqpp_n_3072_comp": ("laqpp_n", 3072),
    "dge_1536": ("dge", 1536),
    "deferkv_1536": ("deferkv", 1536),
    "qcc_v21_base_1024": ("qcc_v21_base", 1024),
    "qcc_v21_base_1536": ("qcc_v21_base", 1536),
    "qcc_v21_replay_1024": ("qcc_v21_replay", 1024),
    "qcc_v21_replay_1536": ("qcc_v21_replay", 1536),
}


class MemorySampler:
    """Sample only the selected physical card at 10 Hz outside the serving thread."""

    def __init__(self):
        self.card = os.environ["V21_PHYSICAL_GPU"]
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


def arrival_schedule(n: int, rate: float, kind: str, seed: int) -> list[float]:
    if n == 1:
        return [0.0]
    if kind == "steady":
        return (np.arange(n) / rate).tolist()
    rng = np.random.default_rng(seed)
    gaps = rng.gamma(shape=0.25, scale=4.0, size=n - 1)
    gaps *= ((n - 1) / rate) / gaps.sum()
    return [0.0, *np.cumsum(gaps).tolist()]


def _percentile(x, p: float):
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


def make_flat_pool(model, total_blocks: int, physical_target_bytes: int, model_idle_mib: float) -> PhysicalPagedKVPoolV21:
    pool = PhysicalPagedKVPoolV21(model, total_blocks=total_blocks, max_batch=MAX_BATCH)
    rem = max(0, physical_target_bytes - pool.payload_bytes)
    pool.reserved_remainder = torch.empty(rem, device=model.device, dtype=torch.uint8)
    pool.physical_bytes = pool.payload_bytes + pool.reserved_remainder.numel()
    pool.model_idle_mib = model_idle_mib
    return pool


@torch.inference_mode()
def trace_v21(
    g, model, tokenizer, eos, pool: PhysicalPagedKVPoolV21, conf: dict, metric, cases, indices, arrivals,
    arm: str, tag: dict, sampler: MemorySampler, settings: ConfigV21, *,
    max_batch: int = MAX_BATCH, on_demand: bool = True, interleave_prefill: bool = True,
    arm_map: dict | None = None,
):
    arm_table = arm_map or ARMS_V21
    mode, width = arm_table[arm]
    args, cfg = conf[width or 1536]
    common = tag | {"arm": arm}
    pending = deque(enumerate(zip(indices, arrivals)))
    results = {}
    active: dict[int, Live] = {}
    L = model.config.num_hidden_layers

    measured = {
        "physical_pool_mib": pool.physical_bytes / MIB,
        "pool_usable_payload_mib": pool.payload_bytes / MIB,
        "model_idle_mib": pool.model_idle_mib,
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
        unit = pool.unit_block_bytes / MIB
        measured["peak_active_blocks_mib"] = max(measured["peak_active_blocks_mib"], pool.active_blocks() * unit)
        measured["peak_reserved_blocks_mib"] = max(measured["peak_reserved_blocks_mib"], pool.reserved_blocks() * unit)
        measured["peak_resident_requests"] = max(measured["peak_resident_requests"], len(pool.residents))

    def finish(item: Live, outcome: str):
        row = item.row
        times = np.diff(item.stamps)
        row.update(
            status=outcome, gen_len=len(item.tokens), token_timestamps_s=item.stamps,
            itl_p50_s=_percentile(times, 50), itl_p95_s=_percentile(times, 95),
            itl_p99_s=_percentile(times, 99), itl_max_s=float(max(times)) if len(times) else None,
            e2e_s=item.stamps[-1] - row["arrival_s"] if outcome == "ok" else None,
        )
        results[row["req_id"]] = item

    def step_decode():
        if not active:
            return
        order = list(active)
        step = time.perf_counter()
        try:
            predicted = pool.decode(model, order, [active[i].tokens[-1] for i in order]).argmax(-1).tolist()
        except PoolExhaustedError:
            # Cleanly preempt the most recently admitted request to free pages for older residents.
            victim_rid = order[-1]
            if victim_rid in pool.residents:
                pool.release(victim_rid)
            finish(active.pop(victim_rid), "pool_preempt")
            if active:
                order = list(active)
                predicted = pool.decode(model, order, [active[i].tokens[-1] for i in order]).argmax(-1).tolist()
            else:
                return
        except torch.OutOfMemoryError:
            for rid in order:
                if rid in pool.residents:
                    pool.release(rid)
                finish(active.pop(rid), "cuda_oom")
            return
        end = time.perf_counter()
        measured["peak_torch_alloc_mib"] = max(measured["peak_torch_alloc_mib"], torch.cuda.max_memory_allocated() / MIB)
        update_pool()
        for rid, token in zip(order, predicted):
            item = active[rid]
            item.tokens.append(token)
            item.stamps.append(end - started)
            item.row["decode_s"] += end - step
            item.row["admitted_steps"] += 1
            if token in eos or len(item.tokens) >= item.case["cap"]:
                finish(item, "ok")
                pool.release(rid)
                del active[rid]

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
                cap_toks = kept + case["cap"] - 1
                # Estimate blocks needed at admission (with 1-page headroom per layer if on_demand).
                init_blocks = L * pool.blocks_needed(kept + 16) if on_demand else L * pool.blocks_needed(cap_toks)
                min_decode_headroom = L * 2 if on_demand else 0
                if init_blocks > pool.num_blocks:
                    pending.popleft()
                    r = _status(rid, index, case, arrival, common)
                    finish(Live(case, r, [], [], 0), "pool_reject")
                elif init_blocks + min_decode_headroom <= len(pool.free):
                    pending.popleft()
                    admitted = True
                    r = _status(rid, index, case, arrival, common)
                    item = Live(case, r, [], [], 0)

                    def emit_first(token, stamp):
                        item.tokens.append(token)
                        item.stamps.append(stamp - started)
                        r["ttft_tok1_s"] = item.stamps[0] - arrival

                    try:
                        c = compile_cursor_v21(
                            g, model, tokenizer, case, args, cfg, mode, width, eos,
                            config=settings, on_first=emit_first,
                            on_prefill_chunk=step_decode if interleave_prefill else None,
                            nvml=sampler,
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
                            layer_caps = [layer.keys.shape[2] + (case["cap"] - len(c.tokens)) for layer in c.cache.layers]
                            pool.commit(rid, c.cache, c.next_position, layer_caps, on_demand=on_demand)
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
                        if rid in pool.residents:
                            active[rid] = item
                        else:
                            finish(item, "ok")
                    except PoolExhaustedError:
                        if rid in pool.residents:
                            pool.release(rid)
                        finish(item, "pool_reject")
                    except torch.OutOfMemoryError:
                        if rid in pool.residents:
                            pool.release(rid)
                        finish(item, "cuda_oom")
                    finally:
                        if "c" in locals():
                            del c

        if active:
            step_decode()
        elif not admitted and pending and pending[0][1][1] is not None:
            time.sleep(min(0.02, max(0.0, pending[0][1][1] - (time.perf_counter() - started))))

    wall = time.perf_counter() - started
    measured["peak_torch_alloc_mib"] = max(measured["peak_torch_alloc_mib"], torch.cuda.max_memory_allocated() / MIB)
    measured["peak_nvml_mib"] = sampler.trace_peak / MIB
    if pool.residents or len(pool.free) != pool.num_blocks:
        raise RuntimeError("serving left allocations in the shared paged pool")
    rows = []
    for rid, item in sorted(results.items()):
        if item.row["status"] == "ok":
            item.row["score"] = score(g, tokenizer, item.case, item.tokens, metric)
        rows.append(item.row)
    return rows, measured | {"wall_s": wall, "offline_scoring_s": time.perf_counter() - started - wall}


def trace_summary_v21(rows: list[dict], timing: dict, slo: dict) -> dict:
    out = dict(timing)
    ok = [r for r in rows if r["status"] == "ok"]
    n = len(rows)
    wall = timing["wall_s"]
    out.update(
        n_total=n,
        n_completed=len(ok),
        n_pool_reject=sum(r["status"] == "pool_reject" for r in rows),
        n_pool_preempt=sum(r["status"] == "pool_preempt" for r in rows),
        n_cuda_oom=sum(r["status"] == "cuda_oom" for r in rows),
        completion_rate=len(ok) / n,
        mean_score_all=sum(r["score"] for r in rows) / n,
        mean_score_ok=sum(r["score"] for r in ok) / len(ok) if ok else None,
        throughput_req_s=len(ok) / wall,
        search_invoked_rate=sum(r["search_invoked"] for r in rows) / n,
        accept_rate=sum(r["accepted"] for r in rows) / n,
    )
    for m in ("ttft_tok1_s", "ttft_commit_s", "compile_stall_s", "itl_p50_s", "itl_p95_s", "itl_p99_s", "itl_max_s", "e2e_s"):
        for p in (50, 95):
            out[f"{m}_p{p}"] = _percentile([r[m] for r in ok if r[m] is not None], p)
    for name, s in slo.items():
        for m in ("ttft_tok1_s", "ttft_commit_s"):
            count = sum(r[m] <= s["ttft_s"] and r["e2e_s"] <= s["e2e_s"] for r in ok)
            out[f"goodput_{name}_{m}"] = count / wall
        # Unified streaming SLO: Ready <= ttft_s, E2E <= e2e_s, and max ITL <= ttft_s (2.223s for medium).
        scount = sum(
            r["ttft_commit_s"] <= s["ttft_s"] and r["e2e_s"] <= s["e2e_s"] and (r["itl_max_s"] or 0.0) <= s["ttft_s"]
            for r in ok
        )
        out[f"goodput_stream_max_{name}"] = scount / wall
        strict_count = sum(
            r["ttft_commit_s"] <= s["ttft_s"] and r["e2e_s"] <= s["e2e_s"] and (r["itl_max_s"] or 0.0) <= 0.50
            for r in ok
        )
        out[f"goodput_stream_strict_{name}"] = strict_count / wall
    return out
