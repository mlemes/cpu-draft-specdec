"""Run the append-only controller with tiny journals and no accelerator or counters."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

pytest.importorskip('gguf')
CONFIGS = Path(__file__).resolve().parents[1]/'experiments/stage-b-distillation/b5-cache-behavior/configs'
sys.path.insert(0,str(CONFIGS))
import extend_experts as ext
import sweep_recovery


def test_parent_must_finish_first(tmp_path):
    (tmp_path/'final').mkdir()
    ext.write(tmp_path/'final/summary.json', {a:{'requests':1799} for a in ext.PRIOR})
    with pytest.raises(ValueError,match='incomplete'):
        ext.check_parent(tmp_path)


def test_extension_pairing_cache_and_resume(tmp_path,monkeypatch):
    root = tmp_path
    out = root/'expert-counts'
    for folder in (out, root/'reference', root/'final', root/'cache'):
        folder.mkdir()
    (root/'schemata').write_text('fixture')
    rc = SimpleNamespace(root=root)
    monkeypatch.setattr(ext,'check_host',lambda rc:None)
    monkeypatch.setattr(ext,'metadata',lambda rc:{})
    monkeypatch.setattr(ext,'stage_manifest',lambda path,*args:path.mkdir(exist_ok=True))
    monkeypatch.setattr(sweep_recovery,'sync_file',lambda f:f.flush())
    monkeypatch.setenv('DRAFT_BANK','')
    monkeypatch.setenv('DRAFT_LAYERS','')
    prompts = [dict(id=str(i),prompt=str(i),domain='qa',material='a') for i in range(3)]
    def save(path,items):
        path.write_text(''.join(json.dumps(row)+'\n' for row in items))
    def calls(items):
        for i,r in enumerate([items[0],*items]):
            yield dict(id=r['id'],domain='qa',state='warm' if i else 'first',
                       prompt_n=3,tokens=[4,5],ended=True,text='answer',route=0,
                       client_ms=2,prefill_ms=1,decode_ms=1,proposed=0,accepted=0,
                       before=dict(swap={},mbm_llc=None),after=dict(swap={},mbm_llc=None))
    save(root/'test.jsonl',prompts)
    save(root/'reference/target.jsonl',calls(prompts))
    for repeat in range(5):
        for arm in ext.PRIOR:
            rows = list(calls(prompts[::-1] if repeat%2 else prompts))
            if arm=='balanced':
                for row in rows:
                    row['route'] = 5
            save(root/'final'/f'{repeat}-{arm}.jsonl',rows)
        for arm in ['shared','balanced']:
            save(root/'cache'/f'{arm}-14-{repeat}.jsonl',
                 [dict(item,top1_matches=2,positions=2) for item in calls(prompts)])
    banks = {}
    for k in ext.ALL_COUNTS:
        arms = ([f'k{k}'] if k>6 else [])+[f'q4-k{k}']
        if k>1:
            arms.extend([f'joint-q4-k{k}',f'joint-q8-k{k}'])
        for arm in arms:
            path = out/arm
            path.mkdir()
            (path/'bank.bin').touch()
            ext.write(path/'counts.json',dict(validation=[0]*k,diagnostic_only=True))
            router = SimpleNamespace(predict=lambda texts,k=k:[k-1]*len(texts))
            model = dict(estimated_five_token_union_max_bytes=1,wide='q4-' in arm)
            banks[arm] = ext.Bank(path/'bank.bin',model,router if k>1 else None,k)
    invocations = []
    def live(rc,binary,bank,cap,items,emit,log):
        assert cap==256
        invocations.append(bank.path.parent.name)
        for row in calls(items):
            row['route'] = bank.route({'prompt':row['id']})
            assert row['route']==bank.k-1
            emit(row)
    def acquire(rc,binary,log,model,items,ways,repeat,emit):
        assert model['wide']==('q4-' in log.name)
        for row in calls(items):
            emit(dict(row,predicted=[4,5],top1_matches=2,positions=2,
                      decode_mbm_B_per_token=1/ways,decode_us_per_token=3,
                      decode_end_llc_bytes=4,swap_start={},swap_end={}))
    monkeypatch.setattr(ext,'live',live)
    monkeypatch.setattr(ext,'acquire',acquire)
    ext.screen_counts(root,out,rc,banks,prompts)
    assert all(x['eligible'] for x in ext.load(out/'cache/summary.json').values())
    contrasts = ext.load(out/'cache/agreement_contrasts.json')
    assert set(contrasts)=={'6','12','18','24'}
    assert all(x['interaction_pp'][0]==0 for x in contrasts.values())
    for _ in range(2):
        ext.compare(root,out,rc,banks)
    assert sorted(invocations)==sorted(list(banks)*5)
    assert len(invocations)==80
    joint = ext.load(out/'cache/joint_contrasts.json')
    assert len(joint)==8
    assert all(v['top1_gain_pp'][0]==0 for v in joint.values())
    results = ext.load(out/'final/summary.json')
    counts = ext.load(out/'final/expert_counts.json')
    for arm,bank in banks.items():
        assert results[arm]['exact_all_five']==3
        assert counts[arm]['test']==[0]*(bank.k-1)+[3]
        assert counts[arm]['diagnostic_only']
        if arm.startswith('joint-'):
            expected = arm.removeprefix('joint-').removeprefix('q8-')
            assert counts[arm]['independent']==('balanced' if expected=='k6' else expected)
            assert counts[arm]['independent_over_joint_ci'][0]==1
        if arm.startswith('q4-'):
            assert counts[arm]['same_k_q8_over_q4_ci'][0]==1
    assert not (root/'final/summary.json').exists()


def test_training_grid_reuses_matched_assignments(tmp_path,monkeypatch):
    out = tmp_path/'extension'
    for folder in (out,tmp_path/'balanced',tmp_path/'allocation'):
        folder.mkdir()
    rows = [dict(id=str(i),prompt=str(i),tokens=[0]) for i in range(720)]
    validation = rows[:120]
    labels = lambda k: {r['id']:int(r['id'])%k for r in rows}
    monkeypatch.setattr(ext,'SHARED',tmp_path/'shared.bin')
    ext.write(tmp_path/'routes.json',labels(1))
    ext.write(tmp_path/'balanced/routes.json',labels(6))
    for k in ext.ALL_COUNTS[1:]:
        path = tmp_path/'allocation/router.json' if k==6 else out/f'router-{k}.json'
        ext.write(path,dict(idf={},centers=[{}]*k))
    monkeypatch.setattr(ext.PromptRouter,'predict',
                        lambda self,items:[int(i)%len(self.centers) for i in items])
    monkeypatch.setattr(ext,'balance',lambda data,router:(
        labels(len(router.centers)),[len(data)//len(router.centers)]*len(router.centers)))
    monkeypatch.setattr(ext,'suffix_bytes',lambda m:m['stride'])
    models = {'Q8_0':{'stride':1}, 'Q4_K_M':{'stride':2}}
    seen = {}
    def fit(folder,config,data,base,routes):
        quant,width,budget,k,depth,policy = config
        assert (budget,depth,data)==(1000000,6,ext.DATA)
        assert (base,width)==((ext.WIDE,3072) if quant=='Q4_K_M' else (ext.BASE,1536))
        assert policy==('shared' if k==1 else 'cluster')
        seen[quant,k] = routes
        bank = folder/'bank.bin'
        bank.write_bytes(bytes(k*models[quant]['stride']))
        ext.write(folder/'complete.json',dict(sha256=ext.sha(bank)))
    monkeypatch.setattr(ext,'fit',fit)
    banks = ext.train_banks(tmp_path,out,models,rows,validation)
    assert set(banks)=={'k12','k18','k24','q4-k1','q4-k6','q4-k12','q4-k18','q4-k24'}
    for k in ext.ALL_COUNTS:
        assert seen['Q4_K_M',k]==labels(k)
        if k in ext.COUNTS:
            assert seen['Q8_0',k]==seen['Q4_K_M',k]
            assert banks[f'k{k}'].router is banks[f'q4-k{k}'].router
