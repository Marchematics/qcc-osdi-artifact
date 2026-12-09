# Answer-guided cache evaluation

This directory contains the layer-adaptive compiler, parallel prefix verifier, native-head paged runtime, and the quality and serving workloads. Install the requirements from the repository root. Prepare `models/` and the official LongBench files under one cache directory.

```bash
python evaluation/run.py quality 3b_qa --cache /path/to/cache --gpu 0 --out out/qa
python evaluation/run.py quality 3b_9task --cache /path/to/cache --gpu 0 --out out/nine
python evaluation/run.py quality 7b_16k --cache /path/to/cache --gpu 0 --out out/qa7b
python evaluation/run.py service tight_640m --cache /path/to/cache --gpu 0 --out out/tight
python evaluation/run.py service vramcap_1g --cache /path/to/cache --gpu 0 --out out/service
python evaluation/run.py timing128k 1b_128k --cache /path/to/cache --gpu 0 --out out/128k
python evaluation/run.py timing1m --cache /path/to/cache --gpu 0 --out out/million
```

Use a dedicated RTX 4090 with at least 20 GiB free. The launcher pins deterministic settings and records the selected device and input configuration. `configs/` supplies the compiler parameters, arrival seeds, rates, and deadlines. Each output directory must be new.

The primary compiler allocates different widths across layers and carries the early Full-generated answer. The three prefix controls use uniform widths. The million-token workload measures decode time and retained state on Qwen2.5-0.5B with positional scaling. Source modules retain the names used by the workload drivers.

## Fixed-width comparisons and PG19

```bash
python evaluation/serial.py 1b_qa --cache /path/to/cache --gpu 0 --out out/serial1b
python evaluation/serial.py 3b_qa --cache /path/to/cache --gpu 0 --out out/serial3b
python evaluation/serial.py 3b_long --cache /path/to/cache --gpu 0 --out out/seriallong
python evaluation/serial.py 7b_4k --cache /path/to/cache --gpu 0 --out out/serial7b
python evaluation/run.py nll128k --cache /path/to/cache --gpu 0 --out out/pg19
```

The serial cohorts use `configs/default.json` at the repository root, with a fixed eight-token reference, 64 proposals, and four candidate checks. Their question counts are 555/423/180/166. Input caps are 32K/32K/32K/4K. PG19 uses 12,288 retained slots and the static mean-observation selector. Data preparation is described in `benchmarks/README-longbench.md`.

## Query-source controls

```bash
python evaluation/run.py queries 1a --cache /path/to/cache --gpu 0 --out out/query1b
python evaluation/run.py queries 1c --cache /path/to/cache --gpu 0 --out out/query3b
```

These controls fix the scoring settings, layer widths, and decoding start. They compare prompt, compressed-draft, and Full-reference queries on the 555-question 1B QA and 180-document 3B long-output cohorts. The same driver also records the value, anchor, and prefix-reuse comparisons.

## Candidate evaluation and continuous batching

```bash
python evaluation/ranking.py qa1b --cache /path/to/cache --gpu 0 --out out/ranking1b.json
python evaluation/ranking.py qa7b4k --cache /path/to/cache --gpu 0 --out out/ranking7b4k.json
python evaluation/ranking.py qa7b16k --cache /path/to/cache --gpu 0 --out out/ranking7b16k.json
python evaluation/ranking.py mixed3b --cache /path/to/cache --gpu 0 --out out/ranking3b.json
```

The first command runs the original serial candidate comparison at 512 slots, with eight reference tokens, 64 proposals, and one/four generation checks. The two 7B commands use the same aligned driver at 4K/16K input caps, 512/1,024 slots and 48/64 proposals. Their stored results are in `results/ranking_extensions.json`. The mixed-3B command uses the rectangular continuous-batching entry with five 32-request traces, 1,536-slot rankers, 3,072-slot wider controls, four checks, a 1.10 GiB logical admission reservation, and maximum batch 24. The packaged source retains the entry defaults for document selection and 64 proposals. Both use natural EOS and official task output caps.

| Paper measurement | Entry | Stored result |
|---|---|---|
| Aligned 1B ranking | `evaluation/ranking.py qa1b` | `results/ranking_studies.json:aligned_1b` |
| Aligned 7B ranking | `evaluation/ranking.py qa7b4k` / `qa7b16k` | `results/ranking_extensions.json` |
| Mixed 3B ranking and service | `evaluation/ranking.py mixed3b` | `results/ranking_studies.json:mixed_3b` |
| Native-page budget grids | `evaluation/run.py quality` | `results/measurements.json:quality` |
| Native-page streaming | `evaluation/run.py service` | `results/measurements.json:serving` |

The 1B timing field sums recorded phases. The 3B throughput field uses whole-trace wall time. `selection/` contains the original ranking, generation-check, and batching implementations. The launcher and package were checked statically; no model evaluation is run during packaging.

`selection/SOURCES.json` maps the recorded driver hashes to the packaged files. Module descriptions are removed for the anonymous package; executable AST nodes are unchanged.
