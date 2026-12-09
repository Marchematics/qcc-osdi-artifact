#!/usr/bin/env python3
"""Entry points for the recorded serial candidate-ranking protocols."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cohort',choices=['qa1b','qa7b4k','qa7b16k','mixed3b'])
    parser.add_argument('--cache',type=Path,required=True)
    parser.add_argument('--gpu',type=int,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if args.gpu<0:
        parser.error('--gpu must be nonnegative')
    root=Path(__file__).resolve().parent
    cache=args.cache.expanduser().resolve()
    if not cache.is_dir():
        parser.error('The prepared cache directory does not exist')
    if args.out.exists():
        parser.error('Use a new output path')
    env=os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=str(args.gpu),CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONHASHSEED='0',TOKENIZERS_PARALLELISM='false')
    input_cap={'qa7b4k':'4096','qa7b16k':'16384'}.get(args.cohort,'32768')
    proposal_count='48' if args.cohort=='qa7b4k' else '64'
    shared=['--repo',str(root/'source'),'--cache-dir',str(cache),'--out',str(args.out.resolve()),'--split','test','--max-input',input_cap,'--ref-tokens','8','--plans',proposal_count]
    if args.cohort=='qa1b':
        command=[sys.executable,str(root/'selection/aligned_g1_g2_v15.py'),*shared,
            '--model',str(cache/'models/Llama-3.2-1B-Instruct'),'--budget','512','--verify-topks','1','4']
    elif args.cohort.startswith('qa7b'):
        budget,higher=('512',['768','1024']) if args.cohort=='qa7b4k' else ('1024',['1536','2048'])
        command=[sys.executable,str(root/'selection/aligned_g1_g2_v15.py'),*shared,
            '--model',str(cache/'models/Qwen2.5-7B-Instruct'),'--budget',budget,
            '--higher-budgets',*higher,'--verify-topks','1','4']
    else:
        command=[sys.executable,str(root/'selection/service.py'),*shared,
            '--model',str(cache/'models/Qwen2.5-3B-Instruct'),'--workload-name','mixed3b',
            '--tasks','gov_report','multi_news','qasper','--budget','1536','--auto-large-budget','3072',
            '--pool-gib','1.10','--max-batch','24','--n-traces','5','--reqs-per-trace','32',
            '--rates-rps','0.25','0.5','0.75','1.0','1.25','--verify-topk','4','--trigger-policy','strict_mismatch',
            '--gpu-index',str(args.gpu),'--arm-specs','full:full:0',
            'static_prefix_1536:static_prefix:1536','snapkv_prefix_1536:snapkv_prefix:1536',
            'static_prefix_3072:static_prefix:3072','snapkv_prefix_3072:snapkv_prefix:3072',
            'residual_sel_1536:residual_selective_skip0:1536','replay_sel_1536:replay_selective:1536']
    # The launcher only delegates after explicit invocation with a prepared cache.
    subprocess.run(command,cwd=root/'selection',env=env,check=True)


if __name__=='__main__':
    main()
