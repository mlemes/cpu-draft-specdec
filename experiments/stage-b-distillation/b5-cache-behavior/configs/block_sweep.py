"""Paired block-length experiment using the shared Q8 draft and fresh target."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
import time

from data.fresh12 import TASKS
from followup_live import BASE, OLD, SHARED, TARGET, live, verify_models
from followup_run import CAP, SEED, answers, report
from fresh_teacher import metadata, read
from measure.block_lengths import GAMMAS, REPEATS, plan, summarize_counters
from measure.followup import score
from prepare_depth import sha
from run_depth import A0, HERE, LLAMA, ROOT, Resctrl, check_host
from sweep_recovery import record_arm, stage_manifest, write


def acquire(out, rc, prompts):
    results = defaultdict(list)
    for repeat, arm, gamma, items in plan(prompts, SEED):
        name = f'{repeat}-{arm}'

        def collect(part, emit, log):
            print('start', name, time.time_ns(), len(part), flush=True)
            live(rc, out/'live_sweep', SHARED if gamma else None, lambda item: 0,
                 CAP, part, emit, log, gamma=gamma)

        records = record_arm(out, name, items, collect)
        for row, item in zip(records[1:], items, strict=True):
            if (row['gamma'] != gamma or row['domain'] != item['domain']
                    or (not row['ended'] and len(row['tokens']) != CAP)):
                raise ValueError(f'invalid response in {name}')
            status = score(row['domain'], item['material'], row['text'], row['ended'])
            results[arm].append(dict(row, repeat=repeat, completion=status))
    return results


def main(root):
    out = root/'block-lengths'
    rc = Resctrl()
    check_host(rc)
    model = verify_models()
    test = root/'test.jsonl'
    parent = root/'final/manifest.json'
    if not any(e['path'] == str(test) and e['sha256'] == sha(test)
               for e in json.loads(parent.read_text())['files']):
        raise ValueError('test prompt digest changed')
    prompts = read(test)
    if (Counter(x['domain'] for x in prompts) != dict.fromkeys(TASKS, 30)
            or len({x['id'] for x in prompts}) != 360):
        raise ValueError('incorrect test set')
    labels = OLD/'labels/train/rows.jsonl'
    files = [test, parent, TARGET, BASE/'shared.gguf', SHARED, labels, A0,
             LLAMA/'build/bin/libllama.so', out/'live_sweep', Path(__file__),
             HERE/'build_followup.sh', HERE/'live_sweep.cpp', HERE/'specialist_bank.h', HERE/'followup_live.py',
             HERE/'followup_run.py', HERE/'sweep_recovery.py', HERE/'run_block_sweep.sh',
             ROOT/'src/measure/block_lengths.py', ROOT/'src/measure/followup.py']
    extra = metadata(rc)
    extra.update(model=model, gamma=GAMMAS, seed=SEED, sampler='greedy', cap=CAP,
                 batch=1, repeats=REPEATS, specialized_ffns=6, active_experts=1,
                 timing='local route to ID reply, excluding counters and detokenization',
                 counter_scope='resctrl group, whole request including prefill, not weight residency')
    stage_manifest(out, files, extra)
    results = acquire(out, rc, prompts)
    collisions = answers(results['target'][:360], read(labels))
    write(out/'answer_overlap.json', collisions)
    if collisions:
        raise ValueError('possible answer exposure')
    write(out/'cache.json', {a: summarize_counters(rows) for a, rows in results.items()})
    report(out, results, comparisons=('g2','g6'), control='g4')
    print('complete', out/'summary.json', flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
