"""CPU pilot for metadata-only bounded working-set selection.

This is a layer/query functional experiment, not an LM quality guarantee.
It compares metadata selection with explicit fallback. The selector never
uses exact full attention mass for making decisions.

The oracle values printed by optional analysis are diagnostic only and must
not be used by the selector.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from qcc_transformer.bounded_working_set_selector import (
    PageMeta,
    select_pages,
)


def build_metadata(keys: torch.Tensor, values: torch.Tensor, page_size: int):
    pages = []
    for pid, start in enumerate(range(0, keys.shape[0], page_size)):
        k = keys[start:start + page_size].float()
        v = values[start:start + page_size].float()
        mu = k.mean(0)
        radius = float(torch.linalg.vector_norm(k - mu, dim=-1).max())
        pages.append(PageMeta(
            page_id=pid,
            mu=mu,
            radius=radius,
            n=k.shape[0],
            value_bound=float(torch.linalg.vector_norm(v, dim=-1).max()),
        ))
    return pages


def run(seed=0, tokens=128, dim=16, page_size=16, budget=4):
    torch.manual_seed(seed)
    keys = torch.randn(tokens, dim)
    values = torch.randn(tokens, dim)
    query = torch.randn(dim)
    pages = build_metadata(keys, values, page_size)

    result = {}
    for eps in (0.01, 0.1, 1.0):
        selected = select_pages(
            query,
            pages,
            [],
            scale=dim ** -0.5,
            epsilon=eps,
            budget_pages=budget,
        )
        result[str(eps)] = {
            "selected_pages": list(selected.selected_pages),
            "fallback": selected.fallback,
            "reason": selected.reason,
            "omitted_mass_upper_bound": selected.omitted_mass_upper_bound,
            "output_error_upper_bound": selected.output_error_upper_bound,
            "total_pages": len(pages),
            "tokens_per_page": page_size,
        }
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="artifacts/bounded_selector_budget_pilot.json")
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(run(), indent=2))
    print(out)
