# QCC

QCC compiles a long prompt's KV cache into selected original entries and a partial answer that generation can resume. It uses the resident full cache for lookahead, preserves native grouped-query storage, and supports optional model-based replay. The runtime continues from the resulting cursor in physical KV pages.

## Setup

Use Linux, Python 3.10--3.14, and one CUDA GPU. The pinned PyTorch wheels require a CUDA-13-compatible driver. The evaluated runtime uses PyTorch 2.14.1, Transformers 5.20.1, and Triton 3.8.0.

```bash
pip install -r requirements.txt
```

Prepare the model checkpoint and the official LongBench cache, including its prompt and output-length metadata. Dataset preparation is described in `benchmarks/README-longbench.md`.

## Answer-guided evaluation

The layer-adaptive compiler, parallel prefix verifier, and updated physical-page workloads are in [evaluation/](evaluation/README.md).

## Additional evaluation

Expose one GPU with `CUDA_VISIBLE_DEVICES`. Run the four-task quality comparison:

```bash
python -m runtime.run --model cache/models/Llama-3.2-1B-Instruct \
  --data-dir cache/longbench --slots 512 --out out/quality.json
```

Run the four-trace mixed-task service workload with a physical page pool:

```bash
python -m runtime.run --service --model cache/models/Qwen2.5-3B-Instruct \
  --data-dir cache/longbench --slots 1536 --pool-mib 1024 \
  --memory-fraction 0.48 --physical-gpu 0 --out out/service.json
```

`--modes` selects Full, Static, native SnapKV, LAQ++, QCC base, or QCC replay. `configs/default.json` contains compiler parameters, arrival rates, and latency targets. Quality evaluation uses sixteen-request panels and sizes its pool to fit the longest offered Full request. Service keeps the requested pool fixed. Results include task scores, execution phases, and service measurements.

The `runtime/` directory contains cache compilation, the paged backend, and the shared evaluation interface. Existing `experiments/` and `benchmarks/` provide the additional mechanism and long-context studies.

## License

MIT. The vendored SnapKV implementation retains its Apache-2.0 license in `benchmarks/licenses/SnapKV-LICENSE`.
