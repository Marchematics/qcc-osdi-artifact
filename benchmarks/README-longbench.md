# LongBench data

Prepare the official dataset on the CUDA host:

```bash
python -m benchmarks.longbench_data --cache-dir /path/to/cache/longbench --prune-archive
```

The cache contains `data/<task>.jsonl`, `dataset2prompt.json`, `dataset2maxlen.json`, and `dataset2metric.json`. The evaluation uses these official templates, output limits, and task scores. Model checkpoints go under `/path/to/cache/models/<model-name>`.

For the PG19 evaluation, place the official test texts in `/path/to/cache/pg19/` as text files or JSONL records with a `text` field. The evaluator takes the first eight sufficiently long records in sorted file order, uses 131,072 prompt tokens and 256 continuation tokens, and scores 255 conditional predictions.
