#!/usr/bin/env python3
"""Fixed-width serial-compiler cohorts used for the wider-cache comparisons."""
import argparse
from collections import defaultdict
from dataclasses import asdict
import numpy as np
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
QA=('hotpotqa','2wikimqa','qasper','narrativeqa')
COHORTS={
    '1b_qa':('Llama-3.2-1B-Instruct',512,768,QA,200,None,32768,555,400),
    '3b_qa':('Qwen2.5-3B-Instruct',1536,2304,QA,150,None,32768,423,308),
    '3b_long':('Qwen2.5-3B-Instruct',1536,3072,('gov_report','multi_news','qasper'),None,60,32768,180,180),
    '7b_4k':('Qwen2.5-7B-Instruct',512,768,QA,60,None,4096,166,131),
}



def paired(groups, *, rep=10000, seed=20261203):
    # Context resampling keeps all questions/repetitions within each sampled context.
    data = np.asarray([(sum(d), len(d)) for d in groups.values()], dtype=float)
    draw = np.random.default_rng(seed).integers(0, len(data), size=(rep, len(data)))
    samples = data[draw].sum(axis=1)
    return {"delta": float(data[:, 0].sum() / data[:, 1].sum()),
            "ci95": np.percentile(samples[:, 0] / samples[:, 1], [2.5, 97.5]).tolist(),
            "n_groups": len(groups), "n": int(data[:, 1].sum()), "n_boot": rep}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('cohort',choices=COHORTS)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--gpu',type=int,choices=range(4),required=True)
    p.add_argument('--out',type=Path,required=True)
    opt=p.parse_args()
    if opt.out.exists():p.error('Choose a new output directory')
    uuid,free,util=(s.strip() for s in subprocess.check_output(['nvidia-smi','-i',str(opt.gpu),'--query-gpu=uuid,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True).split(','))
    if not uuid.startswith('GPU-') or int(free)<20480 or int(util)>=15:p.error('Use an idle GPU with at least 20 GiB free')
    os.environ.update(CUDA_VISIBLE_DEVICES=uuid,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUBLAS_WORKSPACE_CONFIG=':4096:8',QCC_PHYSICAL_GPU=uuid,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    sys.path.insert(0,str(ROOT))
    import torch
    from runtime.compiler import Config
    from runtime.paged_backend import PAGE,PhysicalPagedKVPool
    from runtime.quality import run_panel
    from runtime.run import configuration,load_harness,save
    from runtime.workloads import cases_for
    torch.cuda.set_per_process_memory_fraction(.88)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.set_num_threads(1)
    model_name,width,wider,tasks,raw_limit,stop_n,cap,n,groups=COHORTS[opt.cohort]
    common=SimpleNamespace(model=opt.cache/'models'/model_name,data_dir=opt.cache/'longbench',out=opt.out/'quality.json',input_cap=32768)
    g=load_harness();load_args,_=configuration(g,common,1536)
    model,tok=g.load_model_and_tokenizer(load_args);eos=g.harness.eos_token_ids(model)
    settings=json.loads((ROOT/'configs/default.json').read_text());compiler=Config(**settings['compiler'])
    args,cfg=configuration(g,common,width);args.max_input_tokens=cap
    cases,skips=cases_for(g,tok,args,cfg,tasks,'test',raw_limit=raw_limit,stop_per_task=stop_n,distinct=stop_n is not None)
    if (len(cases),len({c['context_sha256'] for c in cases}))!=(n,groups):raise ValueError('Prepared data does not match the published cohort')
    modes=('full','static','snapkv','laqpp','refbase','fullref_attn','residual','replay')
    specs={m:(m,width) for m in modes}
    specs|={f'{m}_{wider}':(m,wider) for m in ('snapkv','laqpp')}
    conf={w:configuration(g,common,w) for _,w in specs.values()}
    for a,_ in conf.values():a.max_input_tokens=cap
    metric=g.lbm.load_dataset2metric(args.cache_dir);c=model.config
    dim=getattr(c,'head_dim',None) or c.hidden_size//c.num_attention_heads
    page_bytes=2*c.num_hidden_layers*c.num_key_value_heads*dim*PAGE*next(model.parameters()).element_size()
    pool_bytes=(2 if opt.cohort in ('3b_qa','3b_long') else 1)*2**30
    largest=max(c['ctx']['prompt_tokens']+c['cap']-1 for c in cases)
    pool=PhysicalPagedKVPool(model,max(pool_bytes//page_bytes,PhysicalPagedKVPool.blocks_needed(largest)),max_batch=16)
    rows=[];labels=list(specs);opt.out.mkdir(parents=True)
    with torch.inference_mode(),pool.install(model):
        for start in range(0,len(cases),16):
            k=(start//16)%len(labels)
            for arm in labels[k:]+labels[:k]:
                mode,w=specs[arm];a,cfg=conf[w]
                rows.extend(run_panel(g,model,tok,eos,pool,cases[start:start+16],metric,compiler,arm,mode,w,a,cfg))
            save(opt.out/'quality.json',{'status':'running','cohort':opt.cohort,'rows':rows,'skipped':skips,'compiler':asdict(compiler)})
    by_arm=defaultdict(list)
    for row in rows:by_arm[row['arm']].append(row)
    summary={arm:{'n':len(rs),'mean_score':sum(r['score'] for r in rs)/len(rs),'mean_prompt_kv_mib':sum(r['prompt_kv_bytes']/2**20 for r in rs)/len(rs),'mean_total_s':sum(r['total_s'] for r in rs)/len(rs)} for arm,rs in by_arm.items()}
    lookup={(r['case_id'],r['arm']):r for r in rows};intervals={}
    for anchor in ('refbase','replay'):
        for other in specs:
            if anchor==other:continue
            grouped=defaultdict(list)
            for row in by_arm[anchor]:grouped[row['context_sha16']].append(row['score']-lookup[row['case_id'],other]['score'])
            intervals[anchor+'_vs_'+other]=paired(grouped)
    save(opt.out/'quality.json',{'status':'complete','cohort':opt.cohort,'rows':rows,'arm_summary':summary,'paired_cis':intervals,'skipped':skips,'compiler':asdict(compiler)})


if __name__=='__main__':main()
