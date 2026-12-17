"""Interleave the Q4/3072 and Q8/1536 extensions after the five-arm acquisition."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
import gguf
import os
import random
from statistics import mean
import sys
import time

from data.fresh12 import TASKS
from fit_sweep import fit
from fit_joint import fit_joint
from train.joint_router import JointRouter
from followup_fit import DATA, balance
from followup_live import BASE, OLD, SHARED, TARGET, verify_models
from expert_live import live
from measure.expert_interaction import agreement_contrast
from followup_run import CAP, SEED, report
from fresh_teacher import metadata, read
from measure.followup import coverage, score
from measure.stats import paired_bootstrap_ratio_ci, bootstrap_ci
from prepare_depth import sha
from progressive_run import load
from run_depth import A0, HERE, ROOT, Resctrl, acquire, check_host
from sweep_recovery import record_arm, stage_manifest, write
from train.expert_extension import COUNTS, paired_order
from train.prompt_router import PromptRouter

PRIOR = ('target', 'shared', 'original', 'balanced', 'shuffled')
REPEATS = range(5)
WIDE = OLD/'Q4_K_M-3072-1000000-base'
ALL_COUNTS = (1,6,*COUNTS)


@dataclass(frozen=True)
class Bank:
    path: Path
    model: dict
    router: PromptRouter | JointRouter | None
    k: int

    def route(self, row):
        return self.router.predict([row['prompt']])[0] if self.router else 0


def suffix_bytes(model):
    tensors = {t.name:t for t in gguf.GGUFReader(model['path']).tensors}
    suffix = [tensors[f'blk.{i}.ffn_{op}.weight'] for i in range(6,12)
              for op in ('gate','up','down')]
    if any(t.tensor_type.name not in ('Q4_K','Q6_K','Q8_0') for t in suffix):
        raise ValueError('unsupported FFN encoding')
    return sum(t.n_bytes for t in suffix)



def check_parent(root):
    """Pin acquisition inputs and require the previous controller to have finished."""
    summary = load(root/'final/summary.json')
    if any(summary[a]['requests'] != 1800 for a in PRIOR):
        raise ValueError('incomplete parent study')
    for stage in ('reference','final'):
        if load(root/stage/'answer_overlap.json') != []:
            raise ValueError('possible answer exposure')
    entries = {}
    for stage in ('allocation','cache','final'):
        for entry in load(root/stage/'manifest.json')['files']:
            path = Path(entry['path'])
            if entries.setdefault(path,entry['sha256']) != entry['sha256']:
                raise ValueError(f'conflicting parent digests for {path}')
    for path, digest in entries.items():
        if sha(path) != digest:
            raise ValueError(f'changed input {path}')
    return verify_models()


def train_banks(root, out, models, rows, validation):
    """Use identical train IDs and the same inference router at matched K."""
    banks = {}
    strides = {q:suffix_bytes(m) for q,m in models.items()}
    for k in ALL_COUNTS:
        if k==1:
            router = None
            routes = {r['id']:0 for r in rows}
            if routes!=load(SHARED.with_name('routes.json')):
                raise ValueError('shared assignment drift')
            loads = [sum(len(r['tokens']) for r in rows)]
            natural, val = [0]*len(rows), [0]*len(validation)
        else:
            path = root/'allocation/router.json' if k==6 else out/f'router-{k}.json'
            if not path.exists():
                fitted = PromptRouter.fit([r['prompt'] for r in rows], k, seed=SEED)
                write(path, dict(idf=fitted.idf, centers=fitted.centers))
            router = PromptRouter(**load(path))
            if len(router.centers)!=k:
                raise ValueError('wrong router size')
            routes, loads = balance(rows, router)
            if k==6 and routes!=load(root/'balanced/routes.json'):
                raise ValueError('balanced assignment drift')
            natural = router.predict([r['prompt'] for r in rows])
            val = router.predict([r['prompt'] for r in validation])
        coverage(list(routes.values()), val, k, min_validation=0)
        counts = Counter(val)
        low = [i for i in range(k) if counts[i]<5]
        stats = dict(supervised_tokens=loads, train=Counter(routes.values()),
                     natural_train=Counter(natural), validation=[counts[i] for i in range(k)],
                     under_five=low, diagnostic_only=bool(low),
                     reassigned=sum(routes[r['id']]!=t for r,t in zip(rows,natural,strict=True)))
        for q,base,width in [('Q8_0',BASE,1536),('Q4_K_M',WIDE,3072)]:
            if q=='Q8_0' and k in (1,6):
                continue  # These two arms were already acquired.
            arm = f'k{k}' if q=='Q8_0' else f'q4-k{k}'
            folder = out/arm
            folder.mkdir(exist_ok=True)
            write(folder/'router.json',dict(idf=router.idf,centers=router.centers) if router else None)
            write(folder/'counts.json',stats)
            print('fit',arm,stats,flush=True)
            fit(folder,(q,width,1000000,k,6,'cluster' if k>1 else 'shared'),DATA,base,routes)
            bank = folder/'bank.bin'
            if sha(bank)!=load(folder/'complete.json')['sha256'] or bank.stat().st_size!=k*strides[q]:
                raise ValueError('expert bank mismatch')
            banks[arm] = Bank(bank,models[q],router,k)
    return banks


def joint_banks(root, out, models, rows, validation):
    """Joint policy and suffix adaptation starts at the same base and centroids."""
    result = {}
    for quant,base,width,prefix in [('Q8_0',BASE,1536,'q8'),('Q4_K_M',WIDE,3072,'q4')]:
        stride = suffix_bytes(models[quant])
        for k in ALL_COUNTS[1:]:
            centroids = root/'allocation/router.json' if k==6 else out/f'router-{k}.json'
            arm = f'joint-{prefix}-k{k}'
            folder = out/arm
            print('joint fit',arm,flush=True)
            router = fit_joint(folder,DATA,base,centroids,k,width,quant)
            history = load(folder/'routes.json')
            if history['ids']!=[r['id'] for r in rows] or len(history['epochs'])!=2:
                raise ValueError('incomplete joint training')
            visits = [set() for _ in range(k)]
            loads = [0]*k
            for epoch in history['epochs']:
                for r,j in zip(rows,epoch,strict=True):
                    if type(j)!=int or not 0<=j<k:
                        raise ValueError('invalid joint route')
                    visits[j].add(r['id'])
                    loads[j] += len(r['tokens'])
            val = router.predict([r['prompt'] for r in validation])
            coverage([j for j,ids in enumerate(visits) for _ in ids],val,k,min_validation=0)
            counts = Counter(val)
            low = [j for j in range(k) if counts[j]<5]
            write(folder/'counts.json',dict(validation=[counts[j] for j in range(k)],
                  train_distinct=[len(ids) for ids in visits],tokens_two_epochs=loads,
                  under_five=low,diagnostic_only=bool(low)))
            path = folder/'bank.bin'
            if path.stat().st_size!=k*stride:
                raise ValueError('wrong joint bank size')
            result[arm] = Bank(path,models[quant],router,k)
    return result


def independent_arm(arm, k):
    if arm.startswith('joint-q4-'):
        return f'q4-k{k}'
    return 'balanced' if k==6 else f'k{k}'


def paired_validation(root, folder, scores, banks):
    """Estimate the interaction on matched validation prefixes, separately from live agreement."""
    for name in ('shared','balanced'):
        by_id = defaultdict(list)
        for i in REPEATS:
            for row in read(root/'cache'/f'{name}-14-{i}.jsonl')[1:]:
                by_id[row['id']].append(row['top1_matches']/row['positions'])
        if any(len(v)!=5 for v in by_id.values()):
            raise ValueError('missing parent cache repeat')
        scores[name] = {key:mean(values) for key,values in by_id.items()}
    contrasts = {}
    for k in ALL_COUNTS[1:]:
        q8 = 'balanced' if k==6 else f'k{k}'
        q4 = f'q4-k{k}'
        stats = load(banks[q4].path.with_name('counts.json'))
        contrasts[k] = dict(diagnostic_only=stats['diagnostic_only'],**agreement_contrast(
            scores['q4-k1'],scores[q4],scores['shared'],scores[q8]))
    write(folder/'agreement_contrasts.json',contrasts)
    joint = {}
    for arm,bank in banks.items():
        if arm.startswith('joint-'):
            other = independent_arm(arm,bank.k)
            if scores[other].keys()!=scores[arm].keys():
                raise ValueError('unpaired joint prompts')
            joint[arm] = dict(independent=other,top1_gain_pp=bootstrap_ci([
                100*(scores[arm][i]-scores[other][i]) for i in sorted(scores[arm])]))
    write(folder/'joint_contrasts.json',joint)


def screen_counts(root, out, rc, banks, validation):
    """Use the same 36 paired and 360 full-allocation cache traces as K=6."""
    folder = out/'cache'
    binary = root/'specialist_probe'
    reference = root/'reference/target.jsonl'
    items, _ = paired_order(validation,read(reference),repeat=0)
    traces = [dict(id=r['id'],domain=r['domain'],prompt=r['prompt'],
                   prompt_n=t['prompt_n'],tokens=t['tokens'][:64])
              for r,t in zip(items,read(reference)[1:],strict=True)]
    small = {t['id'] for t in traces[:36]}
    routes = {a:{t['id']:bank.route(t) for t in traces} for a,bank in banks.items()}
    files = [out/'manifest.json', A0, binary, reference, root/'validation.jsonl',
             BASE/'shared.gguf', WIDE/'shared.gguf']
    files.extend(root/'cache'/f'{a}-14-{i}.jsonl' for a in ('shared','balanced') for i in REPEATS)
    for bank in banks.values():
        files.extend([bank.path,bank.path.with_name('router.json'),bank.path.with_name('counts.json')])
    extra = metadata(rc)
    extra.update(models={a:b.model for a,b in banks.items()},seed=SEED,repeats=5,ways=[4,14],
                 batch=1,max_positions=64,sampler='teacher-forced argmax',
                 root_schema=(rc.root/'schemata').read_text())
    stage_manifest(folder,files,extra)
    cells = defaultdict(list)
    predictions = {}
    rng = random.Random(SEED)
    for repeat in REPEATS:
        order = traces.copy()
        rng.shuffle(order)
        arms = [(arm,w) for arm in banks for w in (4,14)]
        rng.shuffle(arms)
        for arm,ways in arms:
            check_host(rc)
            os.environ.update(DRAFT_BANK=str(banks[arm].path),DRAFT_LAYERS='6')
            inputs = [dict(t, route=routes[arm][t['id']]) for t in order
                      if ways==14 or t['id'] in small]
            def collect(part,emit,log):
                acquire(rc,binary,log,banks[arm].model,part,ways,repeat,emit)
            data = record_arm(folder,f'{arm}-{ways}-{repeat}',inputs,collect)
            for r in data[1:]:
                key = (arm,r['id'])
                if predictions.setdefault(key,r['predicted'])!=r['predicted']:
                    raise ValueError('unstable cache predictions')
                cells[arm,ways,r['id']].append(r)
            print('cache',repeat,arm,ways,len(inputs),flush=True)
    check_host(rc)
    results, scores = {}, {}
    for arm in banks:
        def traffic(ways):
            return [mean(x['decode_mbm_B_per_token'] for x in cells[arm,ways,i]) for i in sorted(small)]
        ci = paired_bootstrap_ratio_ci(traffic(14),traffic(4))
        warm = [r for t in traces for r in cells[arm,14,t['id']]]
        scores[arm] = {t['id']:mean(x['top1_matches']/x['positions'] for x in cells[arm,14,t['id']])
                     for t in traces}
        results[arm] = dict(traffic_ratio_ci=ci,
            eligible=ci[2]<1 and banks[arm].model['estimated_five_token_union_max_bytes']<=84*2**20,
            top1=mean(x['top1_matches']/x['positions'] for x in warm),
            decode_us_per_token=mean(x['decode_us_per_token'] for x in warm),
            end_group_occupancy_B=mean(x['decode_end_llc_bytes'] for x in warm),
            restarted=sum(bool(x.get('after_restart')) for x in warm),
            swap_flags=sum(x['swap_start']!=x['swap_end'] for x in warm))
    if not all(r['eligible'] for r in results.values()):
        raise ValueError('failed traffic or active weight gate')
    paired_validation(root,folder,scores,banks)
    write(folder/'summary.json',results)


def compare(root, out, rc, banks):
    folder = out/'final'
    prompts = read(root/'test.jsonl')
    sources = [root/'final'/f'{i}-{a}.jsonl' for i in REPEATS for a in PRIOR]
    files = [out/'cache/manifest.json',out/'cache/summary.json',root/'test.jsonl',
             TARGET,BASE/'shared.gguf',WIDE/'shared.gguf',root/'live_sweep',*sources]
    for bank in banks.values():
        files.extend([bank.path,bank.path.with_name('router.json')])
    extra = metadata(rc)
    extra.update(models={a:b.model for a,b in banks.items()},seed=SEED,cap=CAP,gamma=4,repeats=5,batch=1,sampler='greedy',
                 reused_arms=PRIOR,counts={a:b.k for a,b in banks.items()},active_experts=1,specialized_ffns=6,
                 timing='local route through ID reply, counters and detokenization excluded')
    stage_manifest(folder,files,extra)
    results = defaultdict(list)
    for repeat in REPEATS:
        journals = {a:read(root/'final'/f'{repeat}-{a}.jsonl') for a in PRIOR}
        items, order = paired_order(prompts,journals['target'],repeat=repeat,arms=banks)
        for arm in order:
            def collect(part,emit,log):
                print('start',repeat,arm,time.time_ns(),len(part),flush=True)
                live(rc,root/'live_sweep',banks[arm],CAP,part,emit,log)
            journals[arm] = record_arm(folder,f'{repeat}-{arm}',items,collect)
        for arm, records in journals.items():
            ordered,_ = paired_order(prompts,records,repeat=repeat)
            if ordered!=items:
                raise ValueError('unpaired prompts')
            for r,item in zip(records[1:],items,strict=True):
                if r['domain']!=item['domain'] or (not r['ended'] and len(r['tokens'])!=CAP):
                    raise ValueError('invalid worker reply')
                status = score(r['domain'],item['material'],r['text'],r['ended'])
                results[arm].append(dict(r,repeat=repeat,completion=status))

    # Compare against the balanced six-expert bank with all repeats grouped by ID.
    ids = sorted(t['id'] for t in prompts)
    def durations(arm):
        times = defaultdict(list)
        for r in results[arm]:
            times[r['id']].append(r['client_ms'])
        return [mean(times[i]) for i in ids]

    comparison = {}
    for arm,bank in banks.items():
        counts = Counter(r['route'] for r in results[arm] if r['repeat']==0)
        stats = load(bank.path.with_name('counts.json'))
        comparison[arm] = dict(validation=stats['validation'],test=[counts[i] for i in range(bank.k)],
            diagnostic_only=stats['diagnostic_only'],bank_bytes=bank.path.stat().st_size,
            balanced6_over_arm_ci=paired_bootstrap_ratio_ci(durations('balanced'),durations(arm)))
        if arm.startswith('joint-'):
            other = independent_arm(arm,bank.k)
            comparison[arm].update(independent=other,
                independent_over_joint_ci=paired_bootstrap_ratio_ci(durations(other),durations(arm)))
            if other in banks:
                comparison[arm]['diagnostic_only'] |= load(
                    banks[other].path.with_name('counts.json'))['diagnostic_only']
        if arm.startswith('q4-'):
            q8 = {1:'shared',6:'balanced'}.get(bank.k,f'k{bank.k}')
            if any(a['route']!=b['route'] for a,b in zip(results[q8],results[arm],strict=True)):
                raise ValueError('mismatched Q4/Q8 inference assignments')
            comparison[arm]['same_k_q8_over_q4_ci'] = paired_bootstrap_ratio_ci(
                durations(q8),durations(arm))
    write(folder/'expert_counts.json',comparison)
    report(folder,results)


def main(root):
    rc = Resctrl()
    check_host(rc)
    models = {'Q8_0':check_parent(root),'Q4_K_M':load(WIDE/'complete.json')}
    wide = models['Q4_K_M']
    if (wide['path']!=str(WIDE/'shared.gguf') or sha(WIDE/'shared.gguf')!=wide['sha256']
            or wide['sha256']!=load(root/'controls/inventory.json')['3072-Q4_K_M']['sha256']
            or wide['map_sha256']!=models['Q8_0']['map_sha256']
            or sha(DATA)!=load(WIDE/'manifest.json')['files'][0]['sha256']):
        raise ValueError('Q4 checkpoint or training data drift')
    out = root/'expert-counts'
    files = [Path(__file__),DATA,BASE/'shared.pt',HERE/'fit_sweep.py',HERE/'followup_fit.py',
             HERE/'followup_live.py',HERE/'followup_run.py',HERE/'run_depth.py',
             HERE/'sweep_recovery.py',ROOT/'src/train/expert_extension.py',
             ROOT/'src/train/prompt_router.py',ROOT/'src/measure/followup.py',
             root/'validation.jsonl',root/'test.jsonl',root/'final/manifest.json',
             root/'final/summary.json',root/'cache/manifest.json']
    files.extend([WIDE/'shared.pt',WIDE/'shared.gguf',WIDE/'complete.json',WIDE/'manifest.json',
                  HERE/'expert_live.py',HERE/'fit_joint.py',ROOT/'src/train/joint_router.py',
                  ROOT/'src/measure/expert_interaction.py',
                  root/'allocation/router.json',root/'balanced/routes.json',SHARED.with_name('routes.json')])
    extra = metadata(rc)
    extra.update(models=models,counts=ALL_COUNTS,seed=SEED,ffn_width={'Q8_0':1536,'Q4_K_M':3072},depth=6,
                 supervised_tokens=1000000,min_train=30,min_validation=5,
                 adaptation=['independent','joint'],joint_counts=ALL_COUNTS[1:])
    stage_manifest(out,files,extra)
    validation = read(root/'validation.jsonl')
    for data in (validation,read(root/'test.jsonl')):
        if Counter(r['domain'] for r in data)!=dict.fromkeys(TASKS,30):
            raise ValueError('unexpected workload mix')
    train = read(DATA)
    if sum(len(r['tokens']) for r in train)!=1000000:
        raise ValueError('wrong training budget')
    banks = train_banks(root,out,models,train,validation)
    banks.update(joint_banks(root,out,models,train,validation))
    screen_counts(root,out,rc,banks,validation)
    compare(root,out,rc,banks)
    print('complete',out/'final/summary.json',flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]).resolve())
