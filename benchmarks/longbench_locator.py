"""Locate the LongBench jsonl files, in either layout the project actually uses.

`experiments/env.sh` points QCC_LONGBENCH_DIR at a directory whose jsonl files sit directly inside it, while
`benchmarks/longbench_data.py` describes the same variable as a cache root that may hold a `data/`
subdirectory.  The engine benchmark only looked in `data/`, so `PROMPT_SOURCE=longbench` - the mode the review
asks for, real documents instead of a repeated sentence - would have exited with "no data" on the standard
layout, before any measurement ran.

This lives in its own module so it can be tested without importing the vLLM benchmark, which needs a GPU stack
and a pile of module-level configuration.
"""
from __future__ import annotations

import glob
import os

ENV = "QCC_LONGBENCH_DIR"
FALLBACK = "~/.cache/qcc/longbench"


def longbench_files() -> tuple[str, list[str]]:
    """``(root, files)`` for the first root that holds any jsonl, else raise SystemExit."""
    roots = [os.environ.get(ENV, ""), os.path.expanduser(FALLBACK)]
    for root in roots:
        if not root:
            continue
        files = []
        for pattern in ("*.jsonl", os.path.join("data", "*.jsonl")):
            files.extend(sorted(glob.glob(os.path.join(root, pattern))))
        if files:
            return root, files
    raise SystemExit(f"PROMPT_SOURCE=longbench but no LongBench jsonl found under {roots!r} "
                     "(looked for *.jsonl and data/*.jsonl)")
