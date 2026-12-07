"""Official workload preparation and document split."""
import hashlib

def cases_for(g, tokenizer, args, cfg, tasks, split, *, stop_per_task=None, distinct=False, caps=None, raw_limit=None):
    cache = args.cache_dir
    chat = g.resolve_use_chat_template(args, tokenizer)
    templates = g.lbd.load_prompt_templates(cache)
    maximums = g.lbd.load_max_lengths(cache)
    cases, skipped = [], []
    seen = set()
    for task in tasks:
        taken = 0
        for row in g.lbd.load_records([task], cache, auto_download=False, limit=raw_limit):
            context = hashlib.sha256(row["context"].encode()).hexdigest()
            category = "calib" if int(context[:8], 16) / 0xffffffff < 0.30 else "test"
            if category != split or (distinct and context in seen):
                continue
            anonymous_id = hashlib.sha256(f"{task}|{row['_id']}".encode()).hexdigest()[:16]
            ctx, failure = g._prepare_ids(tokenizer, row, templates, chat, args, cfg)
            if failure:
                skipped.append({"task": task, "case_id": anonymous_id,
                                "context_sha16": context[:16], "reason": failure["reason"]})
                continue
            # Matching token text for lexical offset calculations is precomputed
            # before starting the serving clock.
            ctx["prompt_text"] = tokenizer.decode(ctx["ids"][0].tolist(), skip_special_tokens=False)
            cases.append(dict(task=task, context_sha256=context, case_id=anonymous_id,
                              ctx=ctx, record=row, cap=int((caps or {}).get(task, maximums[task]))))
            seen.add(context)
            taken += 1
            if stop_per_task and taken == stop_per_task:
                break
        if stop_per_task and taken != stop_per_task:
            raise ValueError(f"{split} cohort has {taken} unique {task} cases; requires {stop_per_task}")
    if len({x["context_sha256"][:16] for x in cases}) != len({x["context_sha256"] for x in cases}):
        raise RuntimeError("anonymized context digest collision")
    return cases, skipped


def anon(case):
    return {k: case[k] for k in ("task", "case_id", "cap")} | {
        "context_sha16": case["context_sha256"][:16], "prompt_len": case["ctx"]["prompt_tokens"]
    }


def score(g, tokenizer, case, tokens, metric):
    return float(g.lbm.score_record(case["task"], g._decode(tokenizer, tokens), case["record"], metric))

