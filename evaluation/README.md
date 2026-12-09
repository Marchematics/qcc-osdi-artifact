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
