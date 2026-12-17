"""Local synchronous pipe timing of greedy GPU and sequential speculation."""
import json
from pathlib import Path
import random
import subprocess as sp
import sys
import time
from statistics import mean
from measure.draft_cache import GROUP_NAME, sample
from measure.durable import atomic_binary
from sweep_recovery import record_arm, stage_manifest, write
from measure.stats import paired_bootstrap_ratio_ci, bootstrap_ci
from fresh_teacher import TARGET, read, metadata
from run_depth import Resctrl, check_host, prime_counters, swap, HERE
from train.sweep import random_control


def collect(rc,work,log_path,arm,inputs,model,bank,router,repeat):
    check_host(rc)
    cmd=[sys.executable,'-m','measure.exec_in_group',rc.root/GROUP_NAME/'tasks',
         '--','taskset','-c','0-5',work/'live_sweep',TARGET]
    if model:
        cmd.extend([model['path'],bank])
    with log_path.open('x') as err, sp.Popen(
            cmd,stdin=sp.PIPE,stdout=sp.PIPE,text=True,stderr=err) as proc:
        try:
            ready=json.loads(proc.stdout.readline())
            if ready['draft_bytes']!=(model['stored_tensor_bytes'] if model else 0):
                raise ValueError('draft size changed')
            prime_counters(rc)
            for state,item in [('first',inputs[0])]+[('warm',r) for r in inputs]:
                before=swap()
                start=sample(rc)
                t=time.perf_counter_ns()
                route=router(item) if router else 0
                selection=(time.perf_counter_ns()-t)/1e6
                request=dict(prompt=item['prompt'],prompt_n=item['prompt_n'],route=route)
                print(json.dumps(request),file=proc.stdin,flush=True)
                pre=json.loads(proc.stdout.readline())
                middle=sample(rc)
                print('go',file=proc.stdin,flush=True)
                gen=json.loads(proc.stdout.readline())
                ms=(time.perf_counter_ns()-t)/1e6
                end=sample(rc)
                if not gen['tokens'] or not 0<=gen['accepted']<=gen['proposed']:
                    raise ValueError('unexpected generation')
                yield dict(id=item['id'],domain=item['domain'],repeat=repeat,arm=arm,route=route,
                           state=state,client_ms=ms,router_ms=selection,counters=[start,middle,end],
                           swap_start=before,swap_end=swap(),**pre,**gen)
            proc.stdin.close()
            if proc.wait(timeout=30):
                raise RuntimeError('generation worker failed')
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    check_host(rc)


def compare(work,final,baseline):
    from progressive_run import fit_arm
    import os
    rc=Resctrl()
    check_host(rc)
    rows=read(work/'labels/test/rows.jsonl')
    model,bank,router=fit_arm(work,final)
    shared,control,_=fit_arm(work,baseline)
    os.environ['DRAFT_LAYERS']=str(final[4])
    picked={r['id']:router(r) for r in rows}
    shuffled=random_control(picked,seed=1234)
    arms={'target':(None,None,None),'shared':(shared,control,None),
          'selected':(model,bank,router),'random':(model,bank,lambda r:shuffled[r['id']])}
    out=work/'final'
    if (out/'summary.json').exists():
        return
    stage_manifest(out,files=[TARGET,bank,control,work/'live_sweep',
        HERE/'live_sweep.cpp',Path(__file__),work/'labels/test/rows.jsonl',HERE/'sweep_routes.py'],
        extra=dict(metadata(rc),config=final,model=model,seed=1234,gamma=4,cap=64,repeats=5,
                   target_format='Q4_K_M',sampler='argmax',batch=1,selected=picked,random=shuffled))
    rng=random.Random(1234)
    cells={}
    with atomic_binary(out/'metrics.jsonl') as log:
        for repeat in range(5):
            order=list(arms)
            rng.shuffle(order)
            ordered=rows.copy()
            rng.shuffle(ordered)
            for arm in order:
                def run_arm(items,emit,log_path):
                    for row in collect(rc,work,log_path,arm,items,*arms[arm],repeat):
                        emit(row)
                for r in record_arm(out,f'{repeat}-{arm}',ordered,run_arm):
                    log.write((json.dumps(r)+'\n').encode())
                    if r['state']=='warm':
                        cells[arm,r['id'],repeat]=r
    report={}
    for arm in arms:
        obs=[cells[arm,r['id'],i] for r in rows for i in range(5)]
        same=[r['tokens']==cells['target',r['id'],r['repeat']]['tokens'] for r in obs]
        def times(name,field):
            return [mean(cells[name,r['id'],j][field] for j in range(5)) for r in rows]
        proposed=sum(r['proposed'] for r in obs)
        report[arm]=dict(exact_token_sequences=sum(same),requests=len(obs),
            draft_acceptance=sum(r['accepted'] for r in obs)/proposed if proposed else None,
            prefill_ms=bootstrap_ci(times(arm,'prefill_ms')),decode_ms=bootstrap_ci(times(arm,'decode_ms')),
            client_ms=bootstrap_ci(times(arm,'client_ms')),p95_ms=sorted(r['client_ms'] for r in obs)[284],
            paired_client_ratio=paired_bootstrap_ratio_ci(times('target','client_ms'),times(arm,'client_ms')),
            swap_requests=sum(r['swap_start']!=r['swap_end'] for r in obs))
    write(out/'summary.json',report)
