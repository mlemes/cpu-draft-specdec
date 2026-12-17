"""Freeze the old inference router. Balance training by answer token count only."""
from collections import Counter
import json
from pathlib import Path
import sys

from fit_sweep import fit
from followup_live import OLD, BASE, SELECTED, read, verify_models
from measure.followup import coverage
from prepare_depth import sha
from sweep_recovery import stage_manifest, write
from train.prompt_router import PromptRouter, _similarity

DATA = OLD/'labels/train/1000000.jsonl'
K = 6


def balance(rows, router):
    k = len(router.centers)
    total = sum(len(r['tokens']) for r in rows)
    scores = {}
    for row in rows:
        point = router._vector(row['prompt'])
        scores[row['id']] = [_similarity(point, c) for c in router.centers]
    def priority(row):
        a,b = sorted(scores[row['id']], reverse=True)[:2]
        return b-a, row['id']

    labels, loads = {}, [0]*k
    for row in sorted(rows, key=priority):
        key = row['id']
        available = [i for i,n in enumerate(loads) if k*n<total]
        route = max(available, key=scores[key].__getitem__)
        labels[key] = route
        loads[route] += len(row['tokens'])
    return labels, loads


def prepare(root):
    verify_models()
    old = json.loads((SELECTED.parent/'manifest.json').read_text())
    if sha(DATA)!=old['files'][0]['sha256']:
        raise ValueError('changed labels')
    out = root/'allocation'
    files = [DATA, root/'validation.jsonl', root/'test.jsonl', Path(__file__),
             Path(__file__).with_name('followup_data.py'), SELECTED.with_name('routes.json')]
    stage_manifest(out, files, dict(seed=1234, k=K, min_train=30, min_validation=5))
    rows = read(DATA)
    router = PromptRouter.fit([r['prompt'] for r in rows], K)
    natural = dict(zip([r['id'] for r in rows], router.predict([r['prompt'] for r in rows])))
    if natural!=json.loads(SELECTED.with_name('routes.json').read_text()):
        raise ValueError('router drift')
    routes, loads = balance(rows, router)
    validation = router.predict([r['prompt'] for r in read(root/'validation.jsonl')])
    coverage(list(routes.values()), validation, K)
    report = dict(before=Counter(natural.values()), after=Counter(routes.values()),
                  supervised_tokens=loads, validation=Counter(validation),
                  reassigned=sum(routes[i]!=t for i,t in natural.items()))
    print(report, flush=True)
    write(out/'counts.json', report)
    write(out/'router.json', dict(idf=router.idf, centers=router.centers))
    fit(root/'balanced', ('Q8_0',1536,1000000,K,6,'cluster'), DATA, BASE, routes)


if __name__=='__main__':
    prepare(Path(sys.argv[1]))
