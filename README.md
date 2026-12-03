# QCC: Query-Compiled KV Caches for Long-Context LLM Serving

Code artifact for the paper *"QCC: Query-Compiled KV Caches for Long-Context LLM Serving"*.

## Layout

- `qcc/`: Core KV selection, paging, and cache retention modules.
- `benchmarks/`: LongBench and synthetic retrieval evaluation loaders.
- `experiments/`: Runnable drivers for mechanism evaluation, continuous-batching serving, output-horizon crossover profiling, and batched execution verification.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Download checkpoints (e.g., `Llama-3.2-1B-Instruct`, `Qwen2.5-3B-Instruct`, `Qwen2.5-7B-Instruct`) and LongBench datasets into `cache/models/` and `cache/longbench/`.

## Quick Start

```bash
# 1. Step-aligned mechanism evaluation (Llama-3.2-1B)
CUBLAS_WORKSPACE_CONFIG=:4096:8 python experiments/aligned_g1_g2_v15.py \
  --repo . --model cache/models/Llama-3.2-1B-Instruct \
  --cache-dir cache/longbench --out out/aligned_1b.json \
  --split test --budget 512 --verify-topks 1 4

# 2. Dedicated continuous-batching serving (Qwen2.5-3B)
CUBLAS_WORKSPACE_CONFIG=:4096:8 python experiments/serving_eval.py \
  --repo . --model cache/models/Qwen2.5-3B-Instruct \
  --cache-dir cache/longbench --out out/serving_3b.json \
  --tasks gov_report multi_news qasper --split test --case-count 24 \
  --budget 1536 --trigger-policy strict_mismatch --verify-topk 4 --pool-gib 1.10

# 3. Controlled output-horizon crossover sweep (Llama-3.2-1B)
CUBLAS_WORKSPACE_CONFIG=:4096:8 python experiments/horizon_crossover.py \
  --repo . --model cache/models/Llama-3.2-1B-Instruct \
  --cache-dir cache/longbench --out out/crossover_1b.json

# 4. Batched execution verification
CUBLAS_WORKSPACE_CONFIG=:4096:8 python experiments/bf16_verify.py \
  --repo . --model cache/models/Llama-3.2-1B-Instruct \
  --cache-dir cache/longbench --out out/bf16_verify.json
```

## License

MIT License. See [LICENSE](LICENSE).
