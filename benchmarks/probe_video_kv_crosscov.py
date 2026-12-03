#!/usr/bin/env python3
"""E2: covariance-aware KV probe on captured real post-RoPE Q/K/V.

Training-free; no checkpoint changes. First-order mode is a NON-DEPLOYABLE
oracle/diagnostic because it reads original KV. Two-prototype mode stores only
fixed-count synthetic KV and log-count weights.

Capture .npz must contain q,k,v and optionally k_current,v_current.
Flat arrays [tokens,d] or [heads,tokens,d]. Historical K/V are assumed to be
flattened frame-major [time,height,width]. Evaluation q must be held out from
any q_recent used for selection. The demo self-test is NOT a model result.
"""
import argparse
import json
import math
import numpy as np


def head(x, h):
    x=np.asarray(x)
    if x.ndim==4: x=x[0,h]
    elif x.ndim==3: x=x[h]
    if x.ndim!=2: raise ValueError(f"Expected [N,D], got {x.shape}")
    return x.astype(np.float32)


def attention(q,k,v,scale,logmass=None):
    z=(q@k.T)*scale
    if logmass is not None: z=z+logmass[None,:]
    z-=z.max(-1,keepdims=True)
    e=np.exp(z)
    return (e@v)/np.maximum(e.sum(-1,keepdims=True),1e-30)


def blocks(t,h,w,bh,bw):
    out=[]
    for ti in range(t):
        for y in range(0,h,bh):
            for x in range(0,w,bw):
                ix=[ti*h*w+yy*w+xx for yy in range(y,min(h,y+bh))
                    for xx in range(x,min(w,x+bw))]
                out.append(np.asarray(ix,dtype=np.int64))
    return out


def select_block(t,h,w,budget):
    # Leave ~6% of the prototype slots to split high-covariance blocks.
    target=budget-max(1,budget//16)
    options=[]
    for bh in range(1,h+1):
        for bw in range(1,w+1):
            n=t*math.ceil(h/bh)*math.ceil(w/bw)
            if n<=target: options.append((-n,abs(math.log(bh/bw)),bh,bw))
    if not options: raise ValueError("budget smaller than number of frames")
    return min(options)[2:]


def rank1(dk,dv):
    # Matrix-free power iteration for leading singular pair of Cov(K,V).
    d=dk.shape[1]
    if len(dk)<2: return (0.,np.zeros(d),np.zeros(d))
    v=dv[int(np.argmax(np.linalg.norm(dv,axis=1)))].copy()
    v/=max(np.linalg.norm(v),1e-12)
    for _ in range(8):
        u=dk.T@(dv@v)/len(dk); u/=max(np.linalg.norm(u),1e-12)
        v=dv.T@(dk@u)/len(dk); v/=max(np.linalg.norm(v),1e-12)
    cu=dk.T@(dv@v)/len(dk)
    s=float(np.linalg.norm(cu))
    return s,cu/max(s,1e-12),v


def output_metrics(y,t):
    d=y-t
    byquery=np.linalg.norm(d,axis=-1)/np.maximum(np.linalg.norm(t,axis=-1),1e-8)
    return {"rmse":float(np.sqrt(np.mean(d*d))),
            "reference_rms":float(np.sqrt(np.mean(t*t))),
            "rel_l2":float(np.linalg.norm(d)/max(np.linalg.norm(t),1e-12)),
            "p95":float(np.quantile(byquery,.95)),
            "cos":float(np.sum(y*t)/max(np.linalg.norm(y)*np.linalg.norm(t),1e-12))}


def probe(q,k,v,shape,budget,kcur=None,vcur=None):
    t,h,w=shape; d=k.shape[1]
    if len(k)!=t*h*w or len(k)!=len(v):
        raise ValueError("Historical keys must be T*H*W frame-major")
    scale=1/math.sqrt(d)
    bh,bw=select_block(t,h,w,budget)
    cells=blocks(t,h,w,bh,bw)
    records=[]
    for ix in cells:
        ki,vi=k[ix],v[ix]
        mk,mv=ki.mean(0),vi.mean(0)
        dk,dv=ki-mk,vi-mv
        s,u,z=rank1(dk,dv)
        records.append((ix,mk,mv,dk,dv,s,u,z))
    mk=np.stack([r[1] for r in records])
    mv=np.stack([r[2] for r in records])
    lm=np.log(np.asarray([len(r[0]) for r in records],np.float32))

    def evaluate(K,V,M):
        if kcur is not None:
            K=np.concatenate([K,kcur]);V=np.concatenate([V,vcur])
            M=np.concatenate([M,np.zeros(len(kcur),np.float32)])
        return attention(q,K,V,scale,M)

    fK=np.concatenate([k,kcur]) if kcur is not None else k
    fV=np.concatenate([v,vcur]) if vcur is not None else v
    teacher=attention(q,fK,fV,scale)
    pooled=evaluate(mk,mv,lm)
    results={"mean_2d":output_metrics(pooled,teacher)}

    # True first-order numerator: sum_i (q dot deltaK_i) * deltaV_i.
    # Denominator's first-order term is zero, numerator's generally is NOT.
    logits=q@mk.T*scale+lm[None,:]
    if kcur is not None:
        logits=np.concatenate([logits,q@kcur.T*scale],axis=1)
    logits-=logits.max(-1,keepdims=True)
    p=np.exp(logits);p/=p.sum(-1,keepdims=True)
    delta=np.zeros_like(teacher)
    for i,(ix,_,__,dk,dv,*_) in enumerate(records):
        corr=((q@dk.T)*scale)@dv/len(ix)
        delta+=p[:,i,None]*corr
    first=pooled+delta
    results["first_order_DIAGNOSTIC_NOT_COMPRESSED"]=output_metrics(first,teacher)
    results["cross_cov_rms"]=float(np.sqrt(np.mean(delta**2)))
    results["cross_cov_alignment"]=float(np.sum(delta*(teacher-pooled))/
                                         max(np.linalg.norm(delta)*np.linalg.norm(teacher-pooled),1e-12))

    # Fixed size paired sigma-KV; 2 states in a split cell, 1 elsewhere.
    # +/- sqrt(s)*u and +/- sqrt(s)*z reproduce rank-1 cross covariance.
    ranks=sorted(range(len(records)),key=lambda i:records[i][5],reverse=True)
    marked=set(ranks[:max(0,min(budget-len(records),len(records)))])
    aK,aV,weights=[],[],[]
    for i,(ix,centerK,centerV,dk,dv,s,u,z) in enumerate(records):
        if i in marked and len(ix)>1:
            shift=math.sqrt(max(s,0))
            for sign in [-1.,1.]:
                aK.append(centerK+sign*shift*u)
                aV.append(centerV+sign*shift*z)
                weights.append(len(ix)/2)
        else:
            aK.append(centerK);aV.append(centerV);weights.append(len(ix))
    aK=np.asarray(aK,np.float32);aV=np.asarray(aV,np.float32)
    out=evaluate(aK,aV,np.log(np.asarray(weights,np.float32)))
    # Equal-BUDGET comparison: split real tokens along the same covariance
    # direction, storing two real subset centroids per selected spatial cell.
    bK,bV,bweight=[],[],[]
    for i,(ix,centerK,centerV,dk,dv,s,u,z) in enumerate(records):
        if i in marked and len(ix)>1:
            order=np.argsort(dk@u)
            halfway=len(ix)//2
            for chosen in (order[:halfway],order[halfway:]):
                bK.append(k[ix[chosen]].mean(0))
                bV.append(v[ix[chosen]].mean(0))
                bweight.append(len(chosen))
        else:
            bK.append(centerK);bV.append(centerV);bweight.append(len(ix))
    out_raw=evaluate(np.asarray(bK,np.float32),
                     np.asarray(bV,np.float32),
                     np.log(np.asarray(bweight,np.float32)))
    results["raw_split_same_slots"]=output_metrics(out_raw,teacher)
    results["raw_split_same_slots"]["stored_kv_pairs"]=len(bK)
    results["sigma_pair"]=output_metrics(out,teacher)
    results["sigma_pair"]["stored_kv_pairs"]=len(aK)
    results["sigma_pair"]["byte_ratio_vs_full_F32"]=float(2*len(k)*d/
                                                           ((2*d+1)*len(aK)))
    return {"dimensions":{"q":list(q.shape),"history_k":list(k.shape)},
            "frame_grid":[t,h,w],"block_hw":[bh,bw],
            "prototypes":{"base":len(records),"budget":budget,"used":len(aK)},
            "results":results,
            "restrictions":["Full first-order diagnostic reads entire original K/V and does not save memory.",
                            "Sigma pair is only tested at attention-output level.",
                            "No online generation, video quality, or wall-clock speed measured."]}


def self_test():
    rng=np.random.default_rng(21); t,h,w,d=2,4,4,16
    k=np.empty((t*h*w,d),np.float32);v=np.empty_like(k)
    for n,ix in enumerate(blocks(t,h,w,2,2)):
        a=rng.normal(0,.3,d);b=rng.normal(0,.3,d)
        direction=rng.normal(size=d);direction/=np.linalg.norm(direction)
        vec=rng.normal(size=d);vec/=np.linalg.norm(vec)
        residual=rng.normal(0,.15,len(ix))
        k[ix]=a+residual[:,None]*direction[None,:]*3
        v[ix]=b+residual[:,None]*vec[None,:]*3
    q=rng.normal(size=(64,d)).astype(np.float32)
    r=probe(q,k,v,(t,h,w),budget=12)
    a=r["results"]["mean_2d"]["rel_l2"]
    b=r["results"]["first_order_DIAGNOSTIC_NOT_COMPRESSED"]["rel_l2"]
    assert b<a and r["results"]["cross_cov_rms"]>1e-6, r
    print(json.dumps({"synthetic_math_test":"PASS","mean":a,"first_order":b}))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--capture",help="real .npz containing q,k,v and optional k_current,v_current")
    ap.add_argument("--frames",type=int,default=12)
    ap.add_argument("--height",type=int,default=30)
    ap.add_argument("--width",type=int,default=52)
    ap.add_argument("--budget",type=int,default=512)
    ap.add_argument("--head",type=int,default=0)
    ap.add_argument("--q-limit",type=int,default=128)
    ap.add_argument("--out")
    ap.add_argument("--self-test",action="store_true")
    a=ap.parse_args()
    if a.self_test: return self_test()
    if not a.capture: ap.error("--capture real_data.npz is required")
    with np.load(a.capture) as z:
        q,k,v=(head(z[n],a.head) for n in ("q","k","v"))
        kc=head(z["k_current"],a.head) if "k_current" in z else None
        vc=head(z["v_current"],a.head) if "v_current" in z else None
    if (kc is None)!=(vc is None): raise ValueError("both current arrays required")
    r=probe(q[:a.q_limit],k,v,(a.frames,a.height,a.width),a.budget,kc,vc)
    r["source"]=a.capture;r["head"]=a.head
    s=json.dumps(r,indent=2)
    print(s)
    if a.out:
        from pathlib import Path
        Path(a.out).parent.mkdir(parents=True,exist_ok=True)
        Path(a.out).write_text(s)


if __name__=="__main__":
    main()
