#!/usr/bin/env python3
"""Entry points for the answer-guided compiler and its published workloads."""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['quality','service','timing128k','timing1m','nll128k','queries'])
    p.add_argument('suite',nargs='?')
    p.add_argument('--cache',type=Path,required=True,help='Directory containing models/ and longbench/')
    p.add_argument('--gpu',type=int,choices=range(4),required=True)
    p.add_argument('--out',type=Path,required=True,help='New output directory')
    a=p.parse_args()
    valid={'quality':['1b_qa','3b_qa','3b_long','7b_16k','3b_9task'],
           'service':['tight_640m','vramcap_1g','pool_2g','saturation','short_qa'],
           'timing128k':['1b_128k','3b_128k'],'timing1m':[None],'nll128k':[None],'queries':['1a','1c']}
    if a.suite not in valid[a.command]:
        p.error(f'Choose a suite from {valid[a.command]}')
    root=Path(__file__).resolve().parent;cache=a.cache.resolve();out=a.out.resolve()
    if out.exists():
        p.error('Output directory already exists; choose a new directory')
    raw=subprocess.check_output(['nvidia-smi','-i',str(a.gpu),'--query-gpu=uuid,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip()
    uuid,free,util=(v.strip() for v in raw.split(','))
    if not uuid.startswith('GPU-') or int(free)<20480 or int(util)>=15:
        p.error('The selected GPU needs at least 20 GiB free and low utilization')
    model_files=sorted((cache/'models').glob('*/config.json'))
    if not model_files or not (cache/'longbench').is_dir():
        p.error('Prepare models/ and the official longbench/ cache first')
    out.mkdir(parents=True)
    os.environ.update(CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=uuid,
        CUBLAS_WORKSPACE_CONFIG=':4096:8',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
        V21_TASK=str(root),V21_JOB_DIR=str(out),V19_CACHE=str(cache),
        V21_PHYSICAL_GPU=str(a.gpu),V21_PREFLIGHT_FREE_MIB=free,V21_PREFLIGHT_UTIL=util,
        PYTHONDONTWRITEBYTECODE='1')
    files={f.relative_to(root).as_posix():hashlib.sha256(f.read_bytes()).hexdigest()
           for d in ['src','source'] for f in (root/d).rglob('*.py')}
    (out/'source_manifest.json').write_text(json.dumps({'source_commit':'public-source','paths':files},indent=2))
    inputs={f.relative_to(cache).as_posix():hashlib.sha256(f.read_bytes()).hexdigest() for f in model_files}
    (root/'input_manifest.json').write_text(json.dumps({'model_configs':inputs},indent=2))
    for rel in ['src','source','source/benchmarks','source/experiments','source/history']:
        sys.path.insert(0,str(root/rel))
    sys.path.insert(0,str(root.parent))
    cfg=root/'configs/compiler.json'
    if a.command=='queries':
        qcfg=root/'configs/query_sources.json'
        sys.argv=['query_source_study',a.suite,'--freeze',str(qcfg),'--freeze-sha',hashlib.sha256(qcfg.read_bytes()).hexdigest()]
        importlib.import_module('query_source_study').main()
        return
    if a.command=='nll128k':
        from types import SimpleNamespace
        m=importlib.import_module('pg19_eval')
        study=importlib.import_module('study_v21')
        g,model,tok,_=study.setup('Llama-3.2-1B-Instruct')
        selection=importlib.import_module('vector_selection')
        g.select_indices,g._transform=selection.select,selection.transform
        opt=SimpleNamespace(model=str(cache/'models/Llama-3.2-1B-Instruct'),
            cache_dir=str(cache/'longbench'),out=out/'nll.json',context_len=131072,
            eval_tokens=256,n_docs=8,nll_budget=12288,prefill_chunk=4096)
        result=m.run_128k_nll(g,model,tok,cache,opt)
        opt.out.write_text(json.dumps(result,indent=2))
        return
    if a.command=='timing1m':
        m=importlib.import_module('h3c_1m_tpot_and_retrieval_v21')
        m.OUT_TPOT=out/'timing.json'
        model,tok=m.load_1m_model(str(cache/'models/Qwen2.5-0.5B-Instruct'),rope_factor=32.0)
        import torch
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
        torch.use_deterministic_algorithms(True)
        m.run_part1_tpot_and_state(model,tok,random.Random(20261209))
        return
    if a.command=='timing128k':
        m=importlib.import_module('run_wp_c_longctx_v21')
        name='Llama-3.2-1B-Instruct' if a.suite=='1b_128k' else 'Qwen2.5-3B-Instruct'
        g,model,tok,eos=m.setup(name,max_input_tokens=32768)
        args,cfg=m.arm_config(g,name,2048,max_input_tokens=32768)
        cases,_=m.cases_for(g,tok,args,cfg,m.MIX,'test',stop_per_task=4,distinct=True)
        timing=m.run_128k_tpot(g,model,tok,eos,args,cfg,name,cases,width=2048)
        m.checkpoint('timing_'+a.suite,'verified',model=name,tpot=timing)
        return
    module={'quality':'run_wp_a_v21','service':'run_wp_b_v21','timing128k':'run_wp_c_longctx_v21'}[a.command]
    args=([a.suite,'--config-json',str(cfg)] if a.command=='quality' else
          [a.suite,'--freeze',str(root/'configs/service.json'),'--config-json',str(cfg)] if a.command=='service' else ['--suite',a.suite])
    sys.argv=[module,*args]
    importlib.import_module(module).main()


if __name__=='__main__':
    main()
