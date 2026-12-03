"""How much of a reported accuracy is the lenient scorer's doing?

The review flags that ``score_prediction`` counts an answer correct whenever the right number appears anywhere
in the output, so a model that emits a plausible-looking list and then the right value scores the same as one
that answers directly.  This re-scores archived predictions under stricter rules without re-running anything:

  lenient        the expected value appears anywhere in the output  (the historical rule)
  first_number   the FIRST number the model emits is the expected value (single-item families)
  strict_set     the multiset of the first len(expected) numbers equals the expected values.  Order is NOT
                 required: on the multi-item needles artifacts the models emit exactly the right four numbers in
                 a different order, and an order-sensitive rule rejects those, which would have manufactured a
                 20-point "inflation" that does not exist.  What the stricter rule does reject is a model whose
                 ANSWERS are other numbers that merely mention the right one somewhere.

Everything is computed from the stored ``prediction`` and ``expected`` fields, so the comparison is against the
same generations the original numbers came from.
"""
from __future__ import annotations

import argparse, json, re
from pathlib import Path

NUM = re.compile(r"-?\d+(?:\.\d+)?")


def numbers(text: str) -> list[str]:
    return NUM.findall(text or "")


def strip_leading_zeros(token: str) -> str:
    return token.lstrip("+").lstrip("0") or "0"


def expected_values(record: dict) -> list[str]:
    raw = record.get("expected")
    if raw is None:
        raw = record.get("references") or record.get("missing")
    if isinstance(raw, (list, tuple)):
        return [strip_leading_zeros(str(x)) for x in raw]
    if isinstance(raw, str):
        found = NUM.findall(raw)
        return [strip_leading_zeros(x) for x in found] or [strip_leading_zeros(raw)]
    return []


def classify(record: dict) -> dict:
    want = expected_values(record)
    got = [strip_leading_zeros(x) for x in numbers(record.get("prediction") or "")]
    if not want:
        return {"verdict": "no_ground_truth"}
    lenient = all(w in got for w in want)
    first = bool(got) and got[0] == want[0] and all(w in got for w in want[1:])
    from collections import Counter
    prefix = Counter(got[: len(want)]) == Counter(want)
    return {
        "verdict": "ok",
        "lenient": lenient,
        "first_number": first,
        "ordered_prefix": prefix,
        "recorded": bool(record.get("correct")),
        "want": want,
        "got_head": got[:4],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--min-records", type=int, default=20)
    ap.add_argument("--out")
    a = ap.parse_args()

    rows, disagreements = [], []
    for path in a.paths:
        try:
            doc = json.load(open(path, encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(doc, dict) or not isinstance(doc.get("records"), list):
            continue
        usable = [r for r in doc["records"]
                  if isinstance(r, dict) and classify(r)["verdict"] == "ok"]
        if len(usable) < a.min_records:
            continue
        agg = {k: 0 for k in ("lenient", "first_number", "ordered_prefix", "recorded")}
        for record in usable:
            verdict = classify(record)
            for key in agg:
                agg[key] += bool(verdict[key])
        n = len(usable)
        rows.append({"artifact": Path(path).name, "n": n,
                     **{f"{k}_rate": round(v / n, 4) for k, v in agg.items()}})
        for record in usable:
            verdict = classify(record)
            if verdict["lenient"] and not verdict["ordered_prefix"]:
                disagreements.append({"artifact": Path(path).name,
                                      "expected": verdict["want"], "got_head": verdict["got_head"],
                                      "new_prompt_start": verdict["got_head"][:1]})
    rows.sort(key=lambda r: -(r["lenient_rate"] - r["ordered_prefix_rate"]))
    out = {"schema": "qcc-strict-rescore-v1", "artifacts": rows,
           "lenient_minus_strict_examples": disagreements[:20],
           "totals": {
               "artifacts": len(rows),
               "records": sum(r["n"] for r in rows),
               "lenient_rate": round(sum(r["lenient_rate"] * r["n"] for r in rows)
                                     / max(1, sum(r["n"] for r in rows)), 4),
               "ordered_prefix_rate": round(sum(r["ordered_prefix_rate"] * r["n"] for r in rows)
                                            / max(1, sum(r["n"] for r in rows)), 4)}}
    print(json.dumps(out["totals"], indent=1))
    for row in rows[:10]:
        print(f"  {row['artifact']:<44} n={row['n']:<5} lenient={row['lenient_rate']:.3f} "
              f"strict={row['ordered_prefix_rate']:.3f} delta={row['lenient_rate']-row['ordered_prefix_rate']:+.3f}")
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
