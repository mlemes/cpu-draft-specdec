"""Paired, prompt-level analysis of the learned routing pilot."""
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean
import sys

from fresh_teacher import read
from measure.stats import bootstrap_ci, paired_bootstrap_ratio_ci
from train_specialists import COUNTS

MIB = 2**20


def summarize(run):
    meta = json.loads((run/'manifest.json').read_text())['extra']
    if meta['phase'] != 'complete':
        raise ValueError('incomplete run')
    raw = Path(meta['raw'])
    folder = raw.parent
    test = {r['id']:r for r in read(folder/'labels/evaluation.jsonl')}
    train = {r['id']:r for r in read(folder/'labels/train.jsonl')}
    cells = defaultdict(list)
    first = defaultdict(list)
    predictions = {}
    swaps = []
    raw_rows = read(raw/'predictions.jsonl')
    metrics = read(run/'metrics.jsonl')
    for r, public in zip(raw_rows,metrics,strict=True):
        pred = r.pop('predicted')
        key = r['id']
        k = r['k']
        tokens = test[key]['tokens']
        if r != public or len(pred)!=len(tokens) or r['top1_matches']!=sum(a==b for a,b in zip(pred,tokens)):
            raise ValueError('counter or trace mismatch')
        if r['route']!=meta['assignments'][str(k)][key] or pred != predictions.setdefault((k,key),pred):
            raise ValueError('route or argmax mismatch between repeats')
        if r['swap_start']!=r['swap_end']:
            swaps.append((k,key,r['repeat']))
        if r['state']=='first':
            first[k,r['ways']].append(r)
        else:
            cells[k,r['ways'],key].append(r)
    if len(metrics)!=1850 or any(sorted(r['repeat'] for r in c)!=list(range(5))
                                 for c in [*cells.values(),*first.values()]):
        raise ValueError('unpaired repeats')
    report = dict(swap_during_request=swaps,arms={})
    control = sorted(key for k,w,key in cells if w==4 and k==1)
    if len({test[key]['domain'] for key in control})!=12:
        raise ValueError('invalid control')
    ids = sorted(test)

    def values(k,field,ways=14,keys=ids):
        return [mean(r[field] for r in cells[k,ways,i]) for i in keys]

    def scores(k):
        return [100*m/len(test[i]['tokens']) for i,m in zip(ids,values(k,'top1_matches'))]

    def traffic(k,ways,keys):
        return [v/MIB for v in values(k,'decode_mbm_B_per_token',ways,keys)]

    for k in COUNTS:
        def routing(rows,mapping):
            table = defaultdict(Counter)
            for i,r in rows.items():
                table[r['domain']][mapping[i]] += 1
            return dict(by_domain=table,used=len(set(mapping.values())),counts=Counter(mapping.values()))

        fit = json.loads((folder/f'fit/routes-{k}.json').read_text())
        warm = [r for i in ids for r in cells[k,14,i]]
        t = values(k,'decode_us_per_token')
        report['arms'][k] = dict(
            train=routing(train,fit), evaluation=routing(test,meta['assignments'][str(k)]),
            matches=int(sum(values(k,'top1_matches'))),positions=sum(len(r['tokens']) for r in test.values()),
            macro_agreement_pct=bootstrap_ci(scores(k)),
            delta_pp_vs_1=bootstrap_ci([x-y for x,y in zip(scores(k),scores(1))]),
            by_domain_pct={d:mean(v for i,v in zip(ids,scores(k)) if test[i]['domain']==d)
                           for d in sorted({r['domain'] for r in test.values()})},
            warm_decode_us=bootstrap_ci(t),time_ratio_vs_1=paired_bootstrap_ratio_ci(t,values(1,'decode_us_per_token')),
            warm_prefill_us=bootstrap_ci(values(k,'prefill_us')),
            warm_mbm_mib=bootstrap_ci(traffic(k,14,ids)),
            warm_llc_mib=bootstrap_ci([v/MIB for v in values(k,'decode_end_llc_bytes')]),
            control_4_mib=bootstrap_ci(traffic(k,4,control)),control_14_mib=bootstrap_ci(traffic(k,14,control)),
            control_ratio=paired_bootstrap_ratio_ci(traffic(k,14,control),traffic(k,4,control)),
            first_decode_us=mean(r['decode_us_per_token'] for r in first[k,14]),
            first_prefill_us=mean(r['prefill_us'] for r in first[k,14]),
            switches=sum(r['switch'] for r in warm))
    return report


if __name__=='__main__':
    out = Path(sys.argv[1])
    (out/'summary.json').write_text(json.dumps(summarize(out),indent=2)+'\n')
