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
