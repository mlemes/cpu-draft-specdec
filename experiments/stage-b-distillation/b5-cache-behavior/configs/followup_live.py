"""Journal direct client runs without resctrl reads in the timed request."""
import hashlib
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import time

from fresh_teacher import TARGET, host, metadata, read
from run_depth import GROUP_NAME, HERE, Resctrl, check_host
from sweep_recovery import record_arm, stage_manifest, write

OLD = Path('/mnt/hdd1/cpu-draft-specdec/runs/progressive-20261216')
BASE = OLD/'Q8_0-1536-1000000-base'
SHARED = OLD/'Q8_0-1536-1000000-1-6-shared/bank.bin'
SELECTED = OLD/'Q8_0-1536-1000000-6-6-cluster/bank.bin'


def live(rc, binary, bank, select, cap, items, emit, log, *, gamma=None):
    check_host(rc)
    tasks = rc.root/GROUP_NAME/'tasks'
    cmd = [sys.executable, '-m', 'measure.exec_in_group', tasks, '--',
           'taskset', '-c', '0-5', binary, TARGET]
    if bank:
        cmd.extend([BASE/'shared.gguf', bank])
    with log.open('x') as err, sp.Popen(cmd, stdin=sp.PIPE, stdout=sp.PIPE,
            stderr=err, text=True, env=dict(os.environ, DRAFT_LAYERS='6')) as proc:
        try:
            ready = json.loads(proc.stdout.readline())
            if ready['draft_bytes'] != (139587072 if bank else 0):
                raise ValueError(ready)
            for state, item in [('first', items[0])] + [('warm', x) for x in items]:
                members = {p.name for p in Path(f'/proc/{proc.pid}/task').iterdir()}
                if set(tasks.read_text().split()) != members:
                    raise RuntimeError('worker escaped control group')
                before = host(rc)
                request = dict(prompt=item['prompt'], prompt_n=item.get('prompt_n', 0),
                               cap=cap, direct=True, text=True, diagnose_at=item.get('at', -1))
                if gamma is not None:
                    request['gamma'] = gamma
                start = time.perf_counter_ns()
                request['route'] = select(item)
                routed = time.perf_counter_ns()
                print(json.dumps(request), file=proc.stdin, flush=True)
                line = proc.stdout.readline()
                stop = time.perf_counter_ns()
                result = json.loads(line)
                if gamma is not None and result.get('gamma') != gamma:
                    raise ValueError('worker block length mismatch')
                text = json.loads(proc.stdout.readline())
                after = host(rc)
                emit(dict(id=item['id'], domain=item['domain'], state=state,
                          route=request['route'], client_ms=(stop-start)/1e6,
                          router_ms=(routed-start)/1e6, before=before, after=after,
                          text=text, **result))
            proc.stdin.close()
            if proc.wait(timeout=30):
                raise RuntimeError(log)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    check_host(rc)


def verify_models():
    old = json.loads((OLD/'final/manifest.json').read_text())
    for entry, path in zip([*old['files'][:3], old['extra']['model']],
                            [TARGET, SELECTED, SHARED, BASE/'shared.gguf'], strict=True):
        with Path(path).open('rb') as f:
            if str(path) != entry['path'] or hashlib.file_digest(f, 'sha256').hexdigest() != entry['sha256']:
                raise ValueError(f'changed model {path}')
    return old['extra']['model']


def diagnose(root):
    rc = Resctrl()
    check_host(rc)
    model = verify_models()
    out = root/'diagnosis'
    raw = OLD/'final/metrics.jsonl'
    prompts = OLD/'labels/test/rows.jsonl'
    files = [TARGET, SELECTED, SHARED, BASE/'shared.gguf', raw, prompts, root/'live_sweep',
             HERE/'live_sweep.cpp', Path(__file__)]
    extra = metadata(rc)
    extra.update(model=model, gamma=4, cap=64, sampler='greedy', seed=1234)
    stage_manifest(out, files, extra)
    by_id = {r['id']:r for r in read(prompts)}
    rows = [r for r in read(raw) if r['repeat']==0 and r['state']=='warm']
    ref = {r['id']:r['tokens'] for r in rows if r['arm']=='target'}
    results = []
    for arm, bank in [('shared', SHARED), ('selected', SELECTED), ('random', SELECTED)]:
        items = []
        for row in rows:
            key = row['id']
            if row['arm']==arm and row['tokens'] != ref[key]:
                at = next(i for i,(a,b) in enumerate(zip(ref[key], row['tokens'])) if a!=b)
                items.append(dict(by_id[key], at=at, route=row['route'], actual=row['tokens']))
        records = record_arm(out, arm, items, lambda *args: live(
            rc, root/'live_sweep', bank, lambda x:x['route'], 64, *args))
        for item, record in zip(items, records[1:], strict=True):
            at, key, probe = item['at'], item['id'], record['probe']
            ok = (item['actual'][:at+1]==record['tokens'][:at+1] and
                  probe['live']['first']==item['actual'][at] and probe['sequential']['first']==ref[key][at])
            results.append(dict(arm=arm, id=key, at=at, reproduced=ok,
                                batch_sufficient=ok and probe['batch']['first']==probe['live']['first'], **probe))
        print(arm, len(items), 'first differences probed', flush=True)
    write(out/'summary.json', results)


if __name__=='__main__':
    diagnose(Path(sys.argv[1]))
