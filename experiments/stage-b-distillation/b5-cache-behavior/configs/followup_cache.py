"""Isolate width and quantization on frozen bases. Probe CAT separately from live timing."""
from collections import defaultdict
import json
import os
from pathlib import Path
import random
from statistics import mean
import subprocess

from followup_live import OLD, BASE, SHARED, SELECTED, read
from fresh_teacher import metadata
from measure.durable import sync_dir
from measure.stats import paired_bootstrap_ratio_ci
from prepare_depth import QUANT, inventory, sha
from run_depth import A0, HERE, acquire, check_host
from sweep_recovery import record_arm, stage_manifest, write


def controls(root):
    out = root/'controls'
    sources = {1536:'Q8_0', 2048:'Q6_K', 3072:'Q4_K_M'}
    paths = {w: OLD/f'{q}-{w}-1000000-base' for w,q in sources.items()}
    files = [QUANT, Path(__file__)]
    for path in paths.values():
        files.extend([path/'shared-f16.gguf',path/'complete.json',path/'manifest.json'])
    stage_manifest(out, files, dict(widths=sources))
    models = {}
    data_hash = sha(OLD/'labels/train/1000000.jsonl')
    for width, path in paths.items():
        if json.loads((path/'manifest.json').read_text())['files'][0]['sha256']!=data_hash:
            raise ValueError('different training corpus')
        original = json.loads((path/'complete.json').read_text())
        for q in dict.fromkeys([sources[width], 'Q4_K_M']+(['Q6_K'] if width==1536 else [])):
            key = f'{width}-{q}'
            dest = out/(key+'.gguf')
            if not dest.exists():
                tmp = out/'quantizing.gguf'
                with (out/(key+'.log')).open('a') as log:
                    subprocess.run([QUANT,path/'shared-f16.gguf',tmp,q,'4'],
                                   stdout=log,stderr=log,check=True)
                with tmp.open('rb') as f:
                    os.fsync(f.fileno())
                tmp.replace(dest)
                sync_dir(out)
            model = inventory(dest)
            if q==sources[width] and model['sha256']!=original['sha256']:
                raise ValueError('failed to reconstruct '+key)
            if model['map_sha256']!=original['map_sha256']:
                raise ValueError('changed vocabulary')
            models[key] = model
    write(out/'inventory.json',models)
    return models


def screen(root, rc, models, validation, router):
    out = root/'cache'
    traces = [dict(id=r['id'], domain=r['domain'], prompt=r['prompt'], prompt_n=r['prompt_n'],
                   tokens=r['tokens'][:64], route=router(r)) for r in validation]
    if min(len(t['tokens']) for t in traces)<2:
        raise ValueError('short validation trace')
    banks = dict(shared=SHARED, original=SELECTED, balanced=root/'balanced/bank.bin')
    models = dict(models, **dict.fromkeys(banks, inventory(BASE/'shared.gguf')))
    files = [A0,HERE/'draft_probe.cpp',HERE/'specialist_bank.h',HERE/'run_depth.py',Path(__file__),
             root/'draft_probe',root/'specialist_probe',root/'validation.jsonl',
             root/'reference/target.jsonl',root/'allocation/router.json',*banks.values()]
    extra = metadata(rc)
    extra.update(models=models, seed=1234, repeats=5, ways=[4,14], sampler='teacher-forced argmax',
                 max_positions=64, batch=1, root_schema=(rc.root/'schemata').read_text())
    stage_manifest(out, files, extra)
    cells = defaultdict(list)
    predictions = {}
    rng = random.Random(1234)
    # First three round-robin rows per domain cover each instruction variant.
    small = {r['id'] for r in traces[:36]}
    for repeat in range(5):
        order = traces.copy()
        rng.shuffle(order)
        arms = [(a,w) for a in models for w in (4,14)]
        rng.shuffle(arms)
        for arm, ways in arms:
            check_host(rc)
            bank = banks.get(arm)
            binary = root/('specialist_probe' if bank else 'draft_probe')
            if bank:
                os.environ.update(DRAFT_BANK=str(bank), DRAFT_LAYERS='6')
            items = [dict(t,route=t['route'] if bank and arm!='shared' else 0)
                     for t in order if ways==14 or t['id'] in small]
            def collect(part,emit,log):
                acquire(rc,binary,log,models[arm],part,ways,repeat,emit)
            rows = record_arm(out,f'{arm}-{ways}-{repeat}',items,collect)
            for row in rows[1:]:
                key = (arm,row['id'])
                if predictions.setdefault(key,row['predicted'])!=row['predicted']:
                    raise ValueError('unstable teacher-forced predictions')
                cells[arm,ways,row['id']].append(row)
            print('cache',repeat,arm,ways,len(rows)-1,flush=True)
    check_host(rc)
    result = {}
    for arm,m in models.items():
        def traffic(ways):
            return [mean(x['decode_mbm_B_per_token'] for x in cells[arm,ways,i]) for i in sorted(small)]
        ci = paired_bootstrap_ratio_ci(traffic(14),traffic(4))
        warm = [x for t in traces for x in cells[arm,14,t['id']]]
        result[arm] = dict(traffic_ratio_ci=ci,
            eligible=ci[2]<1 and m['estimated_five_token_union_max_bytes']<=84*2**20,
            top1=mean(x['top1_matches']/x['positions'] for x in warm),
            decode_us_per_token=mean(x['decode_us_per_token'] for x in warm),
            end_group_occupancy_B=mean(x['decode_end_llc_bytes'] for x in warm),
            restarted=sum(bool(x.get('after_restart')) for x in warm),
            swap_flags=sum(x['swap_start']!=x['swap_end'] for x in warm))
    write(out/'summary.json',result)
    if any(not result[a]['eligible'] for a in banks):
        raise ValueError('cache eligibility failed, withholding live comparison')
