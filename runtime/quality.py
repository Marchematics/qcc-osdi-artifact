"""Sixteen-request paged evaluation panels."""
import time
import torch
from runtime.workloads import anon, score

def run_panel(g, model, tok, eos, pool, cases, metric, compiler, arm, mode, w, a, c):
    from runtime.compiler import compile_cursor

    rows = []
    active = {}

    def drain():
        while active:
            rids = list(active)
            start = time.perf_counter()
            nxt = pool.decode(model, rids, [active[i][1].tokens[-1] for i in rids]).argmax(-1).tolist()
            dt = time.perf_counter() - start
            for i, token in zip(rids, nxt):
                case, cursor, row = active[i]
                cursor.tokens.append(token)
                row["decode_s"] += dt
                if token in eos or len(cursor.tokens) >= case["cap"]:
                    pool.release(i)
                    del active[i]
                    finish(case, cursor, row)

    def finish(case, cursor, row):
        row.update(
            gen_len=len(cursor.tokens),
            status="ok",
            score=score(g, tok, case, cursor.tokens, metric),
            total_s=row["compile_s"] + row["decode_s"] + row["pool_copy_s"],
        )
        rows.append(row)

    for rid, case in enumerate(cases):
        prompt = case["ctx"]["prompt_tokens"]
        cap = case["cap"]
        width = prompt if mode == "full" else min(prompt, w)
        capacity = width + cap - 1
        pages = pool.blocks_needed(capacity)
        if pages > pool.num_blocks:
            raise ValueError("prompt exceeds the isolated evaluation pool")
        if not pool.free_rows or pages > len(pool.free):
            drain()
        cursor = compile_cursor(
            g, model, tok, case, a, c, mode, w, eos,
            config=compiler, step_matched=arm.endswith("_h8"),
        )
        row = anon(case) | dict(arm=arm, width=w, decode_s=0.0, pool_copy_s=0.0, **cursor.stats)
        if cursor.tokens[-1] in eos or len(cursor.tokens) >= cap:
            del cursor.cache
            finish(case, cursor, row)
            continue
        started = time.perf_counter()
        pool.commit(rid, cursor.cache, cursor.next_position, capacity)
        del cursor.cache
        torch.cuda.synchronize()
        row["pool_copy_s"] = time.perf_counter() - started
        active[rid] = (case, cursor, row)
    drain()
    return rows

