"""Evaluate QCC quality or its physical-pool service on a CUDA worker."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import subprocess
from importlib.metadata import version
import time

ROOT = Path(__file__).resolve().parents[1]
MODES = ('full', 'static', 'snapkv', 'laqpp', 'refbase', 'replay')


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--data-dir', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--service', action='store_true')
    p.add_argument('--slots', type=int, default=512)
    p.add_argument('--input-cap', type=int, default=32768)
    p.add_argument('--raw-limit', type=int, default=200)
    p.add_argument('--pool-mib', type=int, default=1024)
    p.add_argument('--memory-fraction', type=float, default=0.88)
    p.add_argument('--physical-gpu', default='0', help='nvidia-smi GPU index or UUID')
    p.add_argument('--modes', nargs='+', choices=MODES, default=list(MODES))
    p.add_argument('--config', type=Path, default=ROOT / 'configs/default.json')
    a = p.parse_args()
    if len(set(a.modes)) != len(a.modes):
        p.error('modes must be unique')
    if min(a.slots, a.input_cap, a.raw_limit, a.pool_mib) <= 0:
        p.error('sizes and limits must be positive')
    if not 0 < a.memory_fraction <= 1:
        p.error('memory-fraction must be in (0, 1]')
    if not a.model.is_dir() or not a.data_dir.is_dir():
        p.error('model and data-dir must be prepared directories')
    return a


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w') as out:
        json.dump(obj, out, indent=2, allow_nan=False)
        out.write('\n')
        out.flush()
        os.fsync(out.fileno())
    tmp.replace(path)


def load_harness():
    for path in (ROOT, ROOT / 'benchmarks', ROOT / 'experiments'):
        sys.path.insert(0, str(path))
    path = ROOT / 'experiments/sota_gpu_v3.frozen.py'
    spec = importlib.util.spec_from_file_location('qcc_harness', path)
    if spec is None or spec.loader is None:
        raise ImportError(f'Cannot load evaluation harness: {path}')
    g = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = g
    spec.loader.exec_module(g)
    return g


def configuration(g, opt, slots):
    args = g.parse_args([
        '--model', str(opt.model), '--cache-dir', str(opt.data_dir),
        '--out', str(opt.out), '--budget', str(slots),
        '--attn-budget', str(slots - slots // 4), '--lex-cap', str(slots // 4),
        '--dilate', '1', '--pool', '5', '--obs', '64',
        '--prefill-chunk', '4096', '--max-input-tokens', str(opt.input_cap), '--seed', '0',
    ])
    cfg, _ = g.build_configs(args)
    return args, cfg


def main():
    opt = arguments()
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    os.environ['QCC_PHYSICAL_GPU'] = opt.physical_gpu
    import numpy as np
    import torch
    from runtime.compiler import Config, compile_cursor
    from runtime.paged_backend import PAGE, PhysicalPagedKVPool
    from runtime.workloads import anon, cases_for, score

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Expose exactly one CUDA GPU through CUDA_VISIBLE_DEVICES')
    torch.cuda.set_per_process_memory_fraction(opt.memory_fraction)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(1)
    actual_uuid = str(getattr(torch.cuda.get_device_properties(0), 'uuid', '')).lower().removeprefix('gpu-')
    sampled_uuid = subprocess.check_output(['nvidia-smi', '--id='+opt.physical_gpu,
        '--query-gpu=uuid', '--format=csv,noheader'], text=True, timeout=5).strip().lower().removeprefix('gpu-')
    if not actual_uuid or actual_uuid != sampled_uuid:
        raise ValueError('--physical-gpu must identify the CUDA-visible GPU by UUID')
    os.environ['QCC_PHYSICAL_GPU'] = 'GPU-' + sampled_uuid
    settings = json.loads(opt.config.read_text())
    for name in ('mid', 'high'):
        rate = settings['rates_rps'][name]
        if not isinstance(rate, (int, float)) or not math.isfinite(rate) or rate <= 0:
            raise ValueError('Arrival rates must be finite and positive')
    if len(settings['arrival_seeds']) < 2:
        raise ValueError('Service requires at least two arrival seeds')
    for limits in settings['slo'].values():
        if any(not math.isfinite(v) or v <= 0 for v in limits.values()):
            raise ValueError('Latency targets must be finite and positive')
    compiler = Config(**settings['compiler'])
    g = load_harness()
    args, cfg = configuration(g, opt, opt.slots)
    model, tokenizer = g.load_model_and_tokenizer(args)
    eos = g.harness.eos_token_ids(model)
    metric = g.lbm.load_dataset2metric(args.cache_dir)
    tasks = ('gov_report', 'multi_news', 'qasper') if opt.service else (
        'hotpotqa', '2wikimqa', 'qasper', 'narrativeqa')
    cases, skipped = cases_for(
        g, tokenizer, args, cfg, tasks, 'test',
        stop_per_task=36 if opt.service else None,
        distinct=opt.service, raw_limit=None if opt.service else opt.raw_limit,
    )
    if not cases:
        raise ValueError('No test cases in the prepared dataset')
    result = {'status': 'running', 'model': opt.model.name, 'tasks': tasks, 'modes': opt.modes,
              'raw_limit': None if opt.service else opt.raw_limit,
              'expected_request_executions': len(opt.modes) * (144 if opt.service else len(cases)),
              'software': {k: version(k) for k in ('torch', 'transformers', 'triton')},
              'gpu': torch.cuda.get_device_name(0), 'gpu_uuid': actual_uuid,
              'settings': settings, 'memory_fraction': opt.memory_fraction, 'compiler': asdict(compiler), 'slots': opt.slots, 'input_cap': opt.input_cap,
              'pool_mib': opt.pool_mib, 'skipped': skipped, 'rows': []}

    def make_pool():
        idle = torch.cuda.memory_allocated() / 2**20
        c = model.config
        dim = getattr(c, 'head_dim', c.hidden_size // c.num_attention_heads)
        block_bytes = 2 * c.num_hidden_layers * c.num_key_value_heads * dim * 2 * PAGE
        budget = opt.pool_mib * 2**20
        blocks = budget // block_bytes
        if blocks < 1:
            raise ValueError('Pool cannot hold a single KV page')
        pool = PhysicalPagedKVPool(model, num_blocks=blocks)
        pool.reserved_remainder = torch.empty(budget - pool.payload_bytes,
                                             device=model.device, dtype=torch.uint8)
        pool.physical_bytes = budget
        pool.model_idle_mib = idle
        return pool

    with torch.inference_mode():
        if opt.service:
            from runtime import serving
            serving.ARMS = {m: (m, 0 if m == 'full' else opt.slots) for m in opt.modes}
            conf = {opt.slots: (args, cfg), 1536: configuration(g, opt, 1536)}
            permutation = {task: np.random.default_rng(18030 + j).permutation(
                [i for i, c in enumerate(cases) if c['task'] == task]).tolist()
                for j, task in enumerate(tasks)}
            result['traces'] = []
            with serving.MemorySampler() as sampler:
                calibration, _ = cases_for(g, tokenizer, args, cfg, tasks, 'calib', stop_per_task=1, distinct=True)
                warm_pool = make_pool()
                with warm_pool.install(model):
                    for mode in opt.modes:
                        serving.trace(g, model, tokenizer, eos, warm_pool, conf, metric,
                            [calibration[0] | {'cap': 10}], [0], [0.0], mode,
                            {'trace_id': 'warmup'}, sampler, compiler)
                del warm_pool
                torch.cuda.empty_cache()
                for li, load in enumerate(('mid', 'high')):
                    rate = settings['rates_rps'][load]
                    for si, seed in enumerate(settings['arrival_seeds'][:2]):
                        indices = [i for task in tasks for i in permutation[task][si*12:(si+1)*12]]
                        np.random.default_rng(seed+(li+1)*100).shuffle(indices)
                        arrivals = serving.arrival_schedule(36, rate, 'steady', seed+(li+1)*1000)
                        if len(indices) != len(arrivals) or not indices:
                            raise ValueError('Trace workload and arrival schedule must have equal positive lengths')
                        tag = {'trace_id': f'{load}-steady-{seed}', 'seed': seed, 'rate': rate}
                        trace_result = dict(tag, arms={})
                        for mode in opt.modes:
                            torch.cuda.empty_cache()
                            pool = make_pool()
                            with pool.install(model):
                                rows, timing = serving.trace(g, model, tokenizer, eos, pool,
                                    conf, metric, cases, indices, arrivals, mode, tag,
                                    sampler, compiler)
                            trace_result['arms'][mode] = serving.trace_summary(
                                rows, timing, settings['slo'], settings['quality_targets'])
                            result['rows'].extend(rows)
                            del pool
                            save(opt.out, result | {'current_trace': trace_result})
                        result['traces'].append(trace_result)
                        save(opt.out, result)
        else:
            from runtime.quality import run_panel
            c = model.config
            dim = getattr(c, 'head_dim', c.hidden_size // c.num_attention_heads)
            page_bytes = 2 * c.num_hidden_layers * c.num_key_value_heads * dim * 2 * PAGE
            largest = max((c['ctx']['prompt_tokens'] if 'full' in opt.modes
                           else min(c['ctx']['prompt_tokens'], opt.slots)) + c['cap'] - 1
                          for c in cases)
            required = ((largest + PAGE - 1) // PAGE) * page_bytes
            opt.pool_mib = max(opt.pool_mib, (required + 2**20 - 1) // 2**20)
            result['pool_mib'] = opt.pool_mib
            pool = make_pool()
            with pool.install(model):
                for mode in opt.modes:
                    for offset in range(0, len(cases), 16):
                        result['rows'].extend(run_panel(g, model, tokenizer, eos, pool,
                            cases[offset:offset+16], metric, compiler, mode, mode,
                            opt.slots, args, cfg))
                        save(opt.out, result)

    if len(result['rows']) != result['expected_request_executions']:
        raise RuntimeError('Incomplete request execution count')
    result['status'] = 'completed'
    save(opt.out, result)


if __name__ == '__main__':
    main()
