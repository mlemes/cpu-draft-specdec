"""Exercise the actual training, export and restart path on a two-expert CPU fixture."""
import json
from pathlib import Path
import sys

import pytest

pytest.importorskip('gguf')
torch = pytest.importorskip('torch')
CONFIGS = Path(__file__).resolve().parents[1]/'experiments/stage-b-distillation/b5-cache-behavior/configs'
sys.path.insert(0,str(CONFIGS))
import fit_joint as joint
from train.student import Student, StudentConfig
from train.prompt_router import PromptRouter
from train.joint_router import JointRouter


def test_cost_gradient_reduces_probability_of_costly_expert():
    logits = torch.zeros((2,2),requires_grad=True)
    loss = joint.policy_loss(joint.probabilities(logits),torch.tensor([0,1]),
                             torch.tensor([2.,0.]),1.)
    loss.backward()
    assert (logits.grad[:,0]>0).all()
    assert (logits.grad[:,1]<0).all()


def test_joint_updates_and_durable_restart(tmp_path,monkeypatch):
    monkeypatch.setattr(joint,'WINDOW',4)
    torch.set_num_threads(1)
    router = PromptRouter({'a':1.,'b':1.},[{'a':1.},{'b':1.}])
    rows = [dict(prompt=x,id=str(i),tokens=[1,2]) for i,x in enumerate(['a','b']*6)]
    samples = [(torch.tensor([[i%2,3]]),torch.tensor([2,i%2])) for i in range(len(rows))]
    def fixture():
        torch.manual_seed(1234)
        model = Student(StudentConfig(hidden=8,ffn=16,n_heads=2,n_kv_heads=1,head_dim=4,
                                       n_layers=7,n_vocab_in=8,n_vprime=8))
        original = {k:v.clone() for k,v in model.state_dict().items()}
        return model,original
    def run(name,interrupt=False):
        folder = tmp_path/name
        folder.mkdir(exist_ok=True)
        (folder/'manifest.json').write_text('{}')
        model,old = fixture()
        n = 0
        def telemetry():
            nonlocal n
            n += 1
            if n==3 and interrupt:
                raise InterruptedError
            return {}
        slots,head,history = joint.tune(folder,rows,router,model,samples,telemetry,interval=0)
        for key,value in model.state_dict().items():
            if '.mlp.' not in key or key.startswith('layers.0.'):
                assert torch.equal(value,old[key])
        assert len(slots)==2 and len(history)==2 and all(len(h)==len(rows) for h in history)
        assert all(not torch.equal(s['weights'][0],old['layers.1.mlp.gate_proj.weight']) for s in slots)
        assert not torch.equal(slots[0]['weights'][0],slots[1]['weights'][0])
        assert not torch.equal(head.weight,torch.eye(2)*joint.SCALE)
        exported = JointRouter(router,head.weight.tolist(),head.bias.tolist())
        inputs = torch.tensor([exported.scores(r['prompt']) for r in rows])
        assert head(inputs).argmax(1).tolist()==exported.predict([r['prompt'] for r in rows])
        metrics = [json.loads(x) for x in (folder/'metrics.jsonl').read_text().splitlines()]
        assert len(metrics)==6
        return slots,head,history
    complete = run('complete')
    with pytest.raises(InterruptedError):
        run('resumed',True)
    resumed = run('resumed')
    assert complete[2]==resumed[2]
    assert torch.equal(complete[1].weight,resumed[1].weight)
    for a,b in zip(complete[0],resumed[0],strict=True):
        assert all(torch.equal(x,y) for x,y in zip(a['weights'],b['weights'],strict=True))
