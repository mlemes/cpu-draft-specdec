"""Replay held-out greedy prefixes against the selected Q8_0 final-layer FFN."""
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import sys

from data.fresh12 import validate_splits, WINDOW, TASKS
from fresh_teacher import read, metadata
from measure.manifest import write_manifest
from prepare_depth import sha
from run_depth import A0, HERE, LLAMA, Resctrl, acquire, check_host, swap
from train.prompt_router import PromptRouter
from train_specialists import COUNTS, SEED


def routes(fit, k, train, evaluation):
    prompts = [r['prompt'] for r in train]
    router = PromptRouter.fit(prompts,k,seed=SEED)
    mapping = dict(zip([r['id'] for r in train],router.predict(prompts)))
    if mapping != json.loads((fit/f'routes-{k}.json').read_text()):
        raise ValueError('router changed')
    labels = router.predict([r['prompt'] for r in evaluation])
    return dict(zip([r['id'] for r in evaluation], labels))


def main(folder):
    rc = Resctrl()
    check_host(rc)
    fit = folder/'fit'
    model = json.loads((fit/'inventory.json').read_text())
    if sha(Path(model['path'])) != model['sha256'] or model['estimated_active_bytes'] > 84*2**20:
        raise ValueError('model changed or over budget')
    train_path = folder/'labels/train.jsonl'
    test_path = folder/'labels/evaluation.jsonl'
    train, test = read(train_path), read(test_path)
    validate_splits(train,test,**WINDOW)
    if Counter(x['domain'] for x in test) != dict.fromkeys(TASKS,5):
        raise ValueError('incomplete development set')
    assignments = {k:routes(fit,k,train,test) for k in COUNTS}
    banks = {k:fit/f'bank-{k}.bin' for k in COUNTS}
    stride = 3*512*1536*34//32
    for k,path in banks.items():
        data = path.read_bytes()
        if len(data)!=k*stride or len({data[i:i+stride] for i in range(0,len(data),stride)})!=k:
            raise ValueError('missing or duplicate specialist')
    run = datetime.now(timezone.utc).strftime('specialists-%Y%m%dT%H%M%SZ')
    raw = folder/run
    raw.mkdir()
    out = HERE.parent/'results'/run
    binary = folder/'specialist_probe'
    files = [train_path,test_path,fit/'manifest.json',folder/'labels/manifest.json',binary,A0,
             HERE/'draft_probe.cpp',HERE/'specialist_bank.h',HERE/'run_depth.py',Path(__file__),
             Path('src/train/prompt_router.py'),Path('src/data/fresh_guard.py'),LLAMA/'build/bin/libllama.so',
             LLAMA/'build/bin/libggml-cpu.so',*banks.values()]
    meta = dict(**metadata(rc),raw=str(raw),model=model,seed=SEED,assignments=assignments,repeats=5,
                root_schema=(rc.root/'schemata').read_text(),swap_start=swap(),batch=1,repack=False,
                format='Q8_0',sampler='argmax, teacher forced',specialist_bytes=stride,ways=[4,14],
                control='first prompt per workload at 4 ways',phase='collecting')
    manifest = write_manifest(out,run_id=run,files=files,extra=meta)
    print(out,flush=True)
    rng = random.Random(SEED)
    control = {next(r['id'] for r in test if r['domain']==d) for d in TASKS}
    with (out/'metrics.jsonl').open('x',buffering=1) as metrics, (raw/'predictions.jsonl').open('x',buffering=1) as log:
        for repeat in range(5):
            ordered = test.copy()
            rng.shuffle(ordered)
            arms = [(ways,k) for ways in (4,14) for k in COUNTS]
            rng.shuffle(arms)
            for ways,k in arms:
                check_host(rc)
                os.environ['DRAFT_BANK'] = str(banks[k])
                traces = [dict(id=r['id'],domain=r['domain'],tokens=r['tokens'],prompt=r['prompt'],
                               prompt_n=r['prompt_n'],route=assignments[k][r['id']])
                          for r in ordered if ways==14 or r['id'] in control]
                previous = None

                def emit(row):
                    nonlocal previous
                    route = assignments[k][row['id']]
                    row.update(k=k,route=route,switch=route!=previous)
                    previous = route
                    print(json.dumps(row),file=log)
                    row.pop('predicted')
                    print(json.dumps(row),file=metrics)

                acquire(rc,binary,raw/f'{repeat}-{ways}-{k}.log',model,traces,ways,repeat,emit)
            print('repeat',repeat+1,flush=True)
    check_host(rc)
    manifest['extra'].update(phase='complete',swap_end=swap())
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
