"""Resume after training. Validation precedes every use of the final set."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
from statistics import mean
import sys
import time

from data.fresh_guard import _normalize
from followup_cache import controls, screen
from followup_live import (OLD, BASE, SHARED, SELECTED, TARGET, HERE, Resctrl, check_host,
                           live, metadata, read, record_arm, stage_manifest, verify_models, write)
from measure.followup import first_difference, score
from measure.stats import paired_bootstrap_ratio_ci as ratio
from prepare_depth import sha
from run_depth import LLAMA, ROOT
from train.prompt_router import PromptRouter
from train.sweep import random_control

CAP = 256
SEED = 1234


def answers(rows, old):
    # Flag exposure to a full normalized answer, including inside teacher prompts.
    known = set()
    for r in old:
        known.add(_normalize(r['content']))
    corpus = '\n'.join(' '+_normalize(r['text'])+' ' for r in old)
    return [r['id'] for r in rows if (value:=_normalize(r['text'])) and
            (value in known or ' '+value+' ' in corpus)]


def observe(root, rc, split, model, banks, route):
    reference = split=='validation'
    out = root/('reference' if reference else 'final')
    prompts = root/(split+'.jsonl')
    rows = read(prompts)
    if len(rows)!=360 or set(Counter(x['domain'] for x in rows).values())!={30}:
        raise ValueError('wrong prompt counts')
    arms = {'target':(None,lambda r:0)}
    if not reference:
        shuffled = random_control({r['id']:route(r) for r in rows},seed=SEED)
        arms.update(shared=(SHARED, lambda r:0), original=(SELECTED,route),
                    balanced=(banks,route), shuffled=(banks,lambda r:shuffled[r['id']]))
    repeats = 1 if reference else 5
    extra = metadata(rc)
    extra.update(model=model, sampler='greedy', seed=SEED, cap=CAP, repeats=repeats,
                 gamma=0 if reference else 4, arms=list(arms), batch=1,
                 timing='route to local ID reply, excluding counter reads and detokenization')
    files = [prompts,TARGET,root/'live_sweep',HERE/'live_sweep.cpp',HERE/'specialist_bank.h',
             HERE/'followup_live.py',Path(__file__),ROOT/'src/measure/followup.py',
             LLAMA/'build/bin/libllama.so',OLD/'labels/train/rows.jsonl']
    if not reference:
        files += [BASE/'shared.gguf',SHARED,SELECTED,banks,root/'allocation/router.json',
                  root/'cache/summary.json',ROOT/'src/train/prompt_router.py']
    stage_manifest(out, files, extra)
    rng = random.Random(SEED)
    result = defaultdict(list)
    for repeat in range(repeats):
        items, order = rows.copy(), list(arms)
        if not reference:
            rng.shuffle(items)
            rng.shuffle(order)
        for arm in order:
            name = arm if reference else f'{repeat}-{arm}'
            bank, select = arms[arm]
            def collect(part, emit, log):
                print('start',name,time.time_ns(),len(part),flush=True)
                live(rc,root/'live_sweep',bank,select,CAP,part,emit,log)
                print('worker exit',name,time.time_ns(),flush=True)
            data = record_arm(out,name,items,collect)
            for r,item in zip(data[1:],items,strict=True):
                if not r['ended'] and len(r['tokens'])!=CAP:
                    raise ValueError('truncated worker reply')
                status = score(r['domain'],item['material'],r['text'],r['ended'])
                result[arm].append(dict(r,repeat=repeat,completion=status))
    collisions = answers(result['target'][:360],read(OLD/'labels/train/rows.jsonl'))
    write(out/'answer_overlap.json',collisions)
    if collisions:
        raise ValueError('possible answer exposure, withhold aggregate results')
    if reference:
        write(out/'completion.json',Counter(r['completion'] for r in result['target']))
        return [dict(item,**{k:r[k] for k in ('tokens','prompt_n')})
                for item,r in zip(rows,result['target'],strict=True)]
    report(out,result)


def report(out, results, *, comparisons=('shared','original','shuffled'), control='balanced'):
    summary = {}
    refs = results['target']
    flagged = {(r['repeat'],r['id']) for rows in results.values() for r in rows
               if r.get('after_restart') or r['before']['swap']!=r['after']['swap']}
    ids = sorted({r['id'] for r in refs})
    times = {}
    audit = []
    for arm in sorted(results, key=lambda a:a!='target'):
        rows = results[arm]
        exact, durations = Counter(), defaultdict(list)
        clean = []
        by_domain = defaultdict(list)
        for ref,r in zip(refs,rows,strict=True):
            key = (r['repeat'],r['id'])
            if key!=(ref['repeat'],ref['id']):
                raise ValueError('unpaired requests')
            delta = first_difference(ref['tokens'],r['tokens'])
            if delta is None and ref['ended']==r['ended']:
                exact[r['id']] += 1
            durations[r['id']].append(r['client_ms'])
            if key not in flagged:
                clean.append(r['client_ms'])
            by_domain[r['domain']].append(r)
            audit.append(dict(arm=arm,repeat=r['repeat'],id=r['id'],first_difference=delta,
                              completion=r['completion'],ended=r['ended'],length=len(r['tokens'])))
        if set(durations)!=set(ids) or any(len(t)!=5 for t in durations.values()):
            raise ValueError('need all five repeats')
        times[arm] = [mean(durations[i]) for i in ids]
        matched = [j for j,i in enumerate(ids) if exact[i]==5]
        def metrics(group):
            lengths = [len(x['tokens']) for x in group]
            proposals = sum(x['proposed'] for x in group)
            return dict(requests=len(group), mean_tokens=mean(lengths),
                        completions=Counter(x['completion'] for x in group),
                        exact_all_five=sum(exact[i]==5 for i in {x['id'] for x in group}),
                        prefill_ms=mean(x['prefill_ms'] for x in group),
                        decode_ms=mean(x['decode_ms'] for x in group),
                        client_ms=mean(x['client_ms'] for x in group),
                        p95_ms=sorted(x['client_ms'] for x in group)[(95*len(group)-1)//100],
                        client_tokens_per_s=1000*sum(lengths)/sum(x['client_ms'] for x in group),
                        acceptance=sum(x['accepted'] for x in group)/proposals if proposals else None)
        summary[arm] = dict(**metrics(rows), by_domain={d:metrics(g) for d,g in by_domain.items()},
            target_over_arm_ci=ratio(times['target'],times[arm]),
            matched_only_ratio=(sum(times['target'][j] for j in matched) /
                                sum(times[arm][j] for j in matched)) if matched else None,
            routes_first_repeat=Counter(r['route'] for r in rows if r['repeat']==0),
            exact_requests=sum(exact.values()),greedy_gate=len(matched)==len(ids),
            clean_requests=len(clean), clean_ms=mean(clean) if clean else None,
            restart_rows=sum(bool(r.get('after_restart')) for r in rows),
            unavailable_boundaries=sum(r[t]['mbm_llc'] is None for r in rows for t in ('before','after')))
    for a in comparisons:
        summary[f'{a}_over_{control}_ci'] = ratio(times[a],times[control])
    write(out/'agreement.json',audit)
    write(out/'summary.json',summary)


def main(root):
    rc = Resctrl()
    check_host(rc)
    model = verify_models()
    bank = root/'balanced/bank.bin'
    if sha(bank)!=json.loads(bank.with_name('complete.json').read_text())['sha256']:
        raise ValueError('bank checksum')
    router = PromptRouter(**json.loads((root/'allocation/router.json').read_text()))
    def route(row):
        return router.predict([row['prompt']])[0]
    models = controls(root)
    validation = observe(root,rc,'validation',model,bank,route)
    screen(root,rc,models,validation,route)
    observe(root,rc,'test',model,bank,route)
    print('complete',root/'final/summary.json',flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]))
