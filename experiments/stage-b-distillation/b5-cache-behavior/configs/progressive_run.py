"""Frozen development schedule. Separate screening, routing controls and held-out generation."""
from collections import defaultdict
import json
import os
from pathlib import Path
import random
from statistics import mean
import sys

from data.fresh12 import TASKS
from fit_sweep import fit
from fresh_teacher import read,metadata
from label_sweep import subset
from measure.durable import atomic_binary
from sweep_recovery import record_arm, stage_manifest, write
from measure.stats import bootstrap_ci, paired_bootstrap_ratio_ci
from prepare_depth import sha
from run_depth import A0, HERE, LLAMA, Resctrl, acquire, check_host, swap
from sweep_routes import fit_router
from train.sweep import candidates, random_control, shortlist

SEED=1234


def key(config):
    return '-'.join(map(str,config))


def load(path):
    return json.loads(path.read_text())


def schedule():
    all_arms=candidates()
    dense=[x for x in all_arms if x[3:5]==(1,1)]
    return dense


def profiles(winner):
    return [x for x in candidates() if x[:3]==winner[:3] and x[5] in ('cluster','shared')]


def matched(config):
    q,w,b,_,layers,_=config
    return q,w,b,1,layers,'shared'


def bank_config(config):
    # The neural predictor learns the oracle's training assignments.
    return (*config[:-1],'domain') if config[-1]=='neural' else config


def fit_arm(work,config):
    q,w,b,k,depth,policy=config
    data=work/'labels/train'/f'{b}.jsonl'
    base=work/key((q,w,b,'base'))
    fit(base,(q,w,b,1,0,'base'),data)
    train=read(data)
    assignments,select=fit_router(train,k,policy)
    # Both oracle and neural selector access exactly the same domain-trained bank.
    trained=bank_config(config)
    bankdir=work/key(trained)
    fit(bankdir,trained,data,base,assignments)
    bank=bankdir/'bank.bin'
    model=load(base/'complete.json')
    if sha(bank)!=load(bankdir/'complete.json')['sha256'] or sha(Path(model['path']))!=model['sha256']:
        raise ValueError('changed GGUF or bank')
    if model['estimated_active_bytes']>84*2**20:
        raise ValueError('over active weight budget')
    return model,bank,select


def screen(work,config,validation):
    name=key(config)
    out=work/('screen-'+name)
    if (out/'summary.json').exists():
        return load(out/'summary.json')
    print('screen',name,flush=True)
    rc=Resctrl()
    check_host(rc)
    model,bank,select=fit_arm(work,config)
    k,depth=config[3:5]
    assignments={r['id']:select(r) for r in validation}
    controls={'main':assignments}
    if k>1:
        controls['random']=random_control(assignments,seed=SEED)
    os.environ.update(DRAFT_BANK=str(bank),DRAFT_LAYERS=str(depth))
    probe=work/'specialist_probe'
    small={next(r['id'] for r in validation if r['domain']==d) for d in TASKS}
    data=work/'labels/validation/rows.jsonl'
    extra=dict(**metadata(rc),model=model,config=config,seed=SEED,assignments=controls,
               repeats=5,ways=[4,14],batch=1,root_schema=(rc.root/'schemata').read_text(),
               swap_start=swap(),sampler='teacher-forced argmax',specialist_bytes=bank.stat().st_size//k)
    manifest=stage_manifest(out,extra=extra,
        files=[bank,probe,data,Path(__file__),A0,HERE/'specialist_bank.h',HERE/'draft_probe.cpp',
               HERE/'run_depth.py',HERE/'sweep_routes.py',LLAMA/'build/bin/libllama.so'])
    cells=defaultdict(list)
    predictions={}
    rng=random.Random(SEED)
    with atomic_binary(out/'metrics.jsonl') as metrics,atomic_binary(out/'raw.jsonl') as raw:
        for repeat in range(5):
            ordered=validation.copy()
            rng.shuffle(ordered)
            arms=[(a,w) for a in controls for w in (4,14)]
            rng.shuffle(arms)
            for arm,ways in arms:
                check_host(rc)
                traces=[dict(id=r['id'],domain=r['domain'],tokens=r['tokens'],prompt_n=r['prompt_n'],
                             prompt=r['prompt'],route=controls[arm][r['id']]) for r in ordered
                        if ways==14 or r['id'] in small]
                def run_arm(items,emit,log):
                    acquire(rc,probe,log,model,items,ways,repeat,emit)
                previous=None
                for row in record_arm(out,f'{arm}-{ways}-{repeat}',traces,run_arm):
                    i=row['id']
                    route=controls[arm][i]
                    row.update(arm=arm,route=route,switch=previous!=route)
                    previous=route
                    raw.write((json.dumps(row)+'\n').encode())
                    pred=row.pop('predicted')
                    if predictions.setdefault((i,route),pred)!=pred:
                        raise ValueError('argmax changed across repeated request')
                    metrics.write((json.dumps(row)+'\n').encode())
                    if row['state']=='warm':
                        cells[arm,ways,i].append(row)
    check_host(rc)
    result={}
    ids=sorted(assignments)
    for arm in controls:
        def values(field,ways=14,keys=ids):
            return [mean(x[field] for x in cells[arm,ways,i]) for i in keys]
        if any(len(cells[arm,w,i])!=5 for w,keys in [(14,ids),(4,small)] for i in keys):
            raise ValueError('missing repeats')
        score=[x/y for x,y in zip(values('top1_matches'),values('positions'))]
        mbm='decode_mbm_B_per_token'
        paired=sorted(small)
        result[arm]=dict(score=bootstrap_ci(score),by_prompt=dict(zip(ids,score)),
            latency_us=bootstrap_ci(values('decode_us_per_token')),
            prefill_us=bootstrap_ci(values('prefill_us')),
            occupancy=bootstrap_ci(values('decode_end_llc_bytes')),
            mbm=bootstrap_ci(values(mbm)),traffic_ratio=paired_bootstrap_ratio_ci(
                values(mbm,14,paired),values(mbm,4,paired)),used=len(set(controls[arm].values())))
    if k>1:
        result['delta_vs_random']=bootstrap_ci([result['main']['by_prompt'][i]-
              result['random']['by_prompt'][i] for i in ids])
    manifest['extra']['swap_end']=swap()
    write(out/'manifest.json',manifest)
    write(out/'summary.json',result)
    return result


def run(work):
    labels=work/'labels'
    for split in ('train','validation','test'):
        where=labels/split
        if sha(where/'rows.jsonl')!=load(where/'complete.json')['sha256']:
            raise ValueError('teacher file mismatch')
    train=read(labels/'train/rows.jsonl')
    validation=read(labels/'validation/rows.jsonl')
    for b in {x[2] for x in candidates()}:
        if subset(train,b)!=read(labels/'train'/f'{b}.jsonl'):
            raise ValueError('nested budget changed')
    scores={}
    def advance(stage,configs,eligible):
        for config in configs:
            r=screen(work,config,validation)['main']
            if r['traffic_ratio'][2]<1:
                scores[config]=(r['score'][0],r['latency_us'][0])
        ranked=shortlist({c:scores[c] for c in configs if c in scores and eligible(c)},len(configs))
        write(work/(stage+'.json'),dict(candidates=configs,ranked=ranked,winner=ranked[0]))
        print(stage,ranked[0],flush=True)
        return ranked[0]
    winner=advance('profile',schedule(),lambda c:True)
    multi=advance('specialists',profiles(winner),lambda c:c[3]>1)
    routing=[(*multi[:-1],r) for r in ('cluster','neural','domain')]
    final=advance('routing',routing,lambda c:c[-1]!='domain')
    from final_sweep import compare
    compare(work,final,matched(final))


if __name__=='__main__':
    run(Path(sys.argv[1]))
