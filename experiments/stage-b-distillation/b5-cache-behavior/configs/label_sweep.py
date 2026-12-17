"""Greedy teacher labels for the staged sweep. Restartable at request boundaries."""
from collections import Counter
import json
from pathlib import Path
import subprocess as sp
import sys
from urllib.request import Request, urlopen

from data.fresh12 import TASKS, WINDOW, validate_splits
from data.fresh_guard import _normalize
from fresh_teacher import GREEDY, PORT, TARGET, driver, host, metadata, model_layout, observation, read
from measure.durable import atomic_binary, recover_jsonl, sync_dir, sync_file
from measure.manifest import write_manifest
from sweep_recovery import write
from prepare_depth import sha
from run_depth import GROUP_NAME, Resctrl, check_host
from train.sweep import BUDGETS


def quotas(budget):
    q,rem=divmod(budget,len(TASKS))
    return {d:q+(i<rem) for i,d in enumerate(TASKS)}


def subset(rows,budget):
    """Keep complete examples except the last answer prefix in each domain."""
    need=quotas(budget)
    result=[]
    for r in rows:
        domain=r['domain']
        n=min(need[domain],len(r['tokens']))
        if n:
            result.append(dict(id=r['id'],domain=domain,prompt=r['prompt'],
                               prefix=r['prefix'],tokens=r['tokens'][:n]))
            need[domain]-=n
    if any(need.values()):
        raise ValueError(f'not enough distinct supervision: {need}')
    return result


def infer(rc,row,settings):
    prompt=row['prompt']
    req=Request(f'http://127.0.0.1:{PORT}/tokenize',
                data=json.dumps(dict(content=prompt,add_special=True,parse_special=True)).encode(),
                headers={'Content-Type':'application/json'})
    with urlopen(req,timeout=30) as reply:
        prefix=json.load(reply)['tokens']
    before=host(rc)
    result=observation(driver._post_completion(PORT,dict(settings,prompt=prompt)),'none:0')
    after=host(rc)
    if result['prompt_n']!=len(prefix) or len(result['tokens'])<2:
        raise ValueError(row['id'])
    return dict(row,prefix=prefix,**result),dict(id=row['id'],before=before,after=after,
        prefill_ms=result['prompt_ms'],decode_ms=result['predicted_ms'])


def verify_inputs(folder,files,info,settings):
    if info['extra']['sampler']!=settings:
        raise ValueError('changed sampler')
    for path,entry in zip(files,info['files'],strict=True):
        digest=sha(path)
        if digest==entry['sha256']:
            continue
        # The one in-progress sweep began before durable writes were enabled.
        # Its original source and both exact hashes stay beside the run.
        upgrade=folder/'recovery/label-upgrade.json'
        if path==Path(__file__) and upgrade.is_file():
            record=json.loads(upgrade.read_text())
            if (record['old']==entry['sha256']==sha(upgrade.parent/'label_sweep.original.py')
                    and record['new']==digest):
                continue
        raise ValueError(f'changed input on resume: {path}')


def publish_budgets(out,records,done):
    for budget in BUDGETS:
        marker=out/f'{budget}.jsonl'
        if not marker.exists() and all(done[k]>=n for k,n in quotas(budget).items()):
            chosen=subset(records,budget)
            with atomic_binary(marker) as f:
                for x in chosen:
                    f.write((json.dumps(x)+'\n').encode())
            print(budget,len(chosen),sha(marker),flush=True)


def label(folder,split,inputs,held):
    rc=Resctrl()
    check_host(rc)
    out=folder/'labels'/split
    training=split=='train'
    limit=quotas(max(BUDGETS))
    settings=dict(GREEDY,seed=1234,n_predict=192 if training else 64)
    server=driver.build_server_cmd(llama_server=str(driver.DEFAULT_LLAMA_SERVER),target=TARGET,
        draft=None,port=PORT,draft_threads=6,item=driver.parse_plan('none:0:all')[0])+['-t','6','-tb','6']
    cmd=[sys.executable,'-m','measure.exec_in_group',rc.root/GROUP_NAME/'tasks','--','taskset','-c','0-5',*server]
    files=[TARGET,driver.DEFAULT_LLAMA_SERVER,folder/(split+'.jsonl'),Path(__file__),
           Path('src/data/progressive.py'),Path('src/data/fresh_guard.py')]
    if not (out/'manifest.json').exists():
        out.mkdir(exist_ok=True,parents=True)
        sync_dir(out.parent.parent)
        sync_dir(out.parent)
        info=write_manifest(out,run_id=folder.name+'-'+split,files=files,
            extra=dict(**metadata(rc),sampler=settings,server=server,Q4_K_M=model_layout(TARGET)))
    else:
        info=json.loads((out/'manifest.json').read_text())
        verify_inputs(folder,files,info,settings)
    if info['files'][0]['sha256']!='d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785':
        raise ValueError('unexpected target')
    dest=out/'rows.jsonl'
    completed=(out/'complete.json').exists()
    if completed and sha(dest)!=json.loads((out/'complete.json').read_text())['sha256']:
        raise ValueError('completed label file changed')
    records=read(dest) if completed else recover_jsonl(dest)
    known={x['id'] for x in records}
    if len(known)!=len(records) or not known.issubset({r['id'] for r in inputs}):
        raise ValueError('invalid saved label IDs')
    done=Counter()
    for x in records:
        done[x['domain']]+=len(x['tokens'])
    avoid={_normalize(x['content']) for x in held+records}
    if training:
        publish_budgets(out,records,done)
    if completed:
        return records
    metrics=recover_jsonl(out/'metrics.jsonl')
    if training:
        known.update(m['id'] for m in metrics if m['rejected'])
    # If a crash occurred between the two writes, replay the uncommitted request.
    committed=[m for m in metrics if m['rejected'] or m['id'] in known]
    if len(committed)!=len(metrics):
        with atomic_binary(out/'metrics.jsonl') as f:
            for m in committed:
                f.write((json.dumps(m)+'\n').encode())
    if not driver._port_free(PORT):
        raise RuntimeError('busy port')
    with (out/'server.log').open('ab') as err, (out/'metrics.jsonl').open('a',buffering=1) as log, dest.open('a',buffering=1) as f:
        sync_dir(out)
        proc=sp.Popen(cmd,stdout=err,stderr=err,start_new_session=True)
        try:
            error=driver._wait_for_health(proc,PORT,lambda:False)
            if error:
                raise RuntimeError(error)
            for item in inputs:
                d=item['domain']
                if item['id'] in known or training and done[d]>=limit[d]:
                    continue
                row,metric=infer(rc,item,settings)
                normalized=_normalize(row['content'])
                collision=not normalized or normalized in avoid
                if training:
                    row['text']=row['prompt']+row['content']
                    normalized_text=' '+_normalize(row['text'])+' '
                    collision |= any(' '+_normalize(e['content'])+' ' in normalized_text for e in held)
                print(json.dumps(dict(metric,rejected=collision)),file=log)
                sync_file(log)
                if collision:
                    if training:
                        continue
                    raise ValueError('duplicate held-out answer '+row['id'])
                avoid.add(normalized)
                print(json.dumps(row,ensure_ascii=False),file=f)
                sync_file(f)
                records.append(row)
                done[d]+=len(row['tokens'])
                if training:
                    publish_budgets(out,records,done)
        finally:
            driver._stop_server(proc)
    if training:
        subset(records,max(BUDGETS))
        validate_splits(records,held,**WINDOW)
    elif len(records)!=60:
        raise ValueError('incomplete held-out split')
    write(out/'complete.json',dict(sha256=sha(dest),size=len(records),tokens=done))
    return records


def main(folder):
    train,val,test=[read(folder/(n+'.jsonl')) for n in ('train','validation','test')]
    validate_splits(train,val+test,**WINDOW)
    if len({x['group'] for x in train+val+test})!=len(train+val+test):
        raise ValueError('duplicate source group')
    validation=label(folder,'validation',val,[])
    held=validation+label(folder,'test',test,validation)
    label(folder,'train',train,held)


if __name__=='__main__':
    main(Path(sys.argv[1]))
