"""Hard request-level routing. Train the policy from the active expert's token loss."""
import json
from pathlib import Path
import random
import subprocess
import sys
import time

import gguf
from fit_sweep import LIB, pack, restore_progress, save_progress
from fresh_teacher import host, metadata, read
from measure.durable import atomic_binary, sync_dir, sync_file
from prepare_depth import sha
from run_depth import GROUP_NAME, ROOT, Resctrl, check_host
from sweep_recovery import stage_manifest, write
from train.joint_router import JointRouter
from train.prompt_router import PromptRouter
from train_specialists import SEED

WINDOW = 256
SCALE = 10.
EXPLORE = .2
ROUTER_LR = .03
EXPERT_LR = .00015
EPOCHS = 2
OPS = ('gate','up','down')


def probabilities(logits):
    return (1-EXPLORE)*logits.softmax(dim=-1) + EXPLORE/logits.shape[-1]


def policy_loss(probs, selected, costs, baseline):
    # Minimize expected cost. Positive excess cost pushes down the chosen log probability.
    logp = probs.gather(1,selected[:,None]).squeeze(1).log()
    return ((costs.detach()-baseline)*logp).mean()


def update_expert(model, params, initial, slot, samples, ids):
    import torch
    cuda = params[0].is_cuda
    with torch.no_grad():
        for p,w in zip(params,initial if slot is None else slot['weights'],strict=True):
            p.copy_(w)
    opt = torch.optim.AdamW(params,lr=EXPERT_LR,fused=cuda)
    if slot is not None:
        opt.load_state_dict(slot['optimizer'])
    losses = []
    for idx in ids:
        x,y = samples[idx]
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=cuda):
            logits = model(x)[0]
            mask = y!=-100
            loss = torch.nn.functional.cross_entropy(logits[mask],y[mask])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        losses.append(loss.item())
    opt.zero_grad(set_to_none=True)
    state = opt.state_dict()
    for buffers in state['state'].values():
        for key,value in buffers.items():
            if torch.is_tensor(value):
                buffers[key] = value.cpu()
    return dict(weights=[p.detach().to('cpu',copy=True) for p in params],optimizer=state),losses


def tune(folder,rows,router,model,samples,telemetry,interval=60):
    import torch
    k = len(router.centers)
    model.requires_grad_(False)
    params = [getattr(layer.mlp,op+'_proj').weight.requires_grad_(True)
              for layer in model.layers[-6:] for op in OPS]
    initial = [p.detach().to('cpu',copy=True) for p in params]
    gate = torch.nn.Linear(k,k)
    with torch.no_grad():
        gate.weight.copy_(SCALE*torch.eye(k))
        gate.bias.zero_()
    opt = torch.optim.AdamW(gate.parameters(),lr=ROUTER_LR,weight_decay=0.)
    features = JointRouter(router,gate.weight.tolist(),gate.bias.tolist())
    inputs = torch.tensor([features.scores(r['prompt']) for r in rows])
    rng = random.Random(SEED)
    order = list(range(len(rows)))
    windows = []
    for epoch in range(EPOCHS):
        rng.shuffle(order)
        windows.extend((epoch,order[i:i+WINDOW]) for i in range(0,len(rows),WINDOW))
    with (folder/'metrics.jsonl').open('a',buffering=1) as log:
        saved = restore_progress(folder,log)
        slots = saved.get('slots',[None]*k)
        history = saved.get('history',[[-1]*len(rows) for _ in range(EPOCHS)])
        baseline = saved.get('baseline',0.)
        if saved:
            gate.load_state_dict(saved['gate'])
            opt.load_state_dict(saved['optimizer'])
        start = saved.get('block',0)
        del saved
        checkpoint = time.monotonic()
        for step in range(start,len(windows)):
            epoch,ids = windows[step]
            probs = probabilities(gate(inputs[ids]))
            selected = torch.multinomial(probs.detach(),1).squeeze(1)
            costs = torch.empty(len(ids))
            # Group sampled requests to keep one optimizer and suffix on device.
            for j in selected.unique().tolist():
                positions = (selected==j).nonzero().flatten().tolist()
                group = [ids[i] for i in positions]
                slots[j],loss = update_expert(model,params,initial,slots[j],samples,group)
                costs[positions] = torch.tensor(loss)
                for idx in group:
                    history[epoch][idx] = j
            opt.zero_grad(set_to_none=True)
            objective = policy_loss(probs,selected,costs,baseline)
            objective.backward()
            norm = torch.nn.utils.clip_grad_norm_(gate.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            baseline = costs.mean().item()
            print(json.dumps(dict(window=step,epoch=epoch,requests=len(ids),loss=baseline,
                  routes=selected.bincount(minlength=k).tolist(),gate_grad=norm.item(),
                  host=telemetry()),allow_nan=False),file=log)
            if time.monotonic()-checkpoint>=interval or step+1==len(windows):
                device = dict(cuda_rng=torch.cuda.get_rng_state()) if params[0].is_cuda else {}
                save_progress(folder,log,step+1,slots=slots,gate=gate.state_dict(),
                              optimizer=opt.state_dict(),history=history,baseline=baseline,**device)
                checkpoint = time.monotonic()
        sync_file(log)
    if any(s is None for s in slots) or any(-1 in h for h in history):
        raise ValueError('incomplete joint fit')
    return slots,gate,history


def train(folder):
    import torch
    from train.student import Student, StudentConfig
    from train.vprime import vprime_map
    info = json.loads((folder/'manifest.json').read_text())['extra']
    torch.manual_seed(SEED)
    base = Path(info['base'])
    saved = torch.load(base/'shared.pt',map_location='cpu',weights_only=True)
    model = Student(StudentConfig(ffn=info['width']))
    model.load_state_dict(saved['state_dict'])
    lookup = vprime_map(saved['vprime'],model.cfg.n_vocab_in)
    del saved
    model.cuda()
    rows = read(Path(info['data']))
    samples = []
    for r in rows:
        x = r['prefix']+r['tokens'][:-1]
        y = [-100]*(len(r['prefix'])-1)+lookup[r['tokens']].tolist()
        if len(x)>model.cfg.max_seq or -1 in y or not r['tokens']:
            raise ValueError('invalid sample '+r['id'])
        samples.append((torch.tensor([x],device='cuda'),torch.tensor(y,device='cuda')))
    rc = Resctrl()
    router = PromptRouter(**json.loads(Path(info['centroids']).read_text()))
    slots,gate,history = tune(folder,rows,router,model,samples,lambda:host(rc))
    tensors = {t.name:t for t in gguf.GGUFReader(str(base/'shared.gguf')).tensors}
    suffix = [tensors[f'blk.{i}.ffn_{op}.weight'] for i in range(6,12) for op in OPS]
    with atomic_binary(folder/'bank.bin') as bank:
        for slot in slots:
            for weight,tensor in zip(slot['weights'],suffix,strict=True):
                bank.write(pack(weight,tensor))
    write(folder/'router.json',dict(base=dict(idf=router.idf,centers=router.centers),
                                    weight=gate.weight.tolist(),bias=gate.bias.tolist()))
    write(folder/'routes.json',dict(ids=[r['id'] for r in rows],epochs=history))
    write(folder/'complete.json',{name:sha(folder/name) for name in ('router.json','bank.bin','routes.json')})
    (folder/'resume.pt').unlink(missing_ok=True)
    sync_dir(folder)


def fit_joint(folder,data,base,centroids,k,width,quant):
    rc = Resctrl()
    check_host(rc)
    files = [data,centroids,base/'shared.pt',base/'shared.gguf',Path(__file__),LIB,
             Path(__file__).with_name('fit_sweep.py'),ROOT/'src/train/joint_router.py',
             ROOT/'src/train/prompt_router.py',ROOT/'src/train/student.py']
    extra = metadata(rc)
    extra.update(data=str(data),base=str(base),centroids=str(centroids),seed=SEED,k=k,width=width,
                 quant=quant,depth=6,epochs=EPOCHS,window=WINDOW,scale=SCALE,explore=EXPLORE,
                 optimizer='AdamW',expert_lr=EXPERT_LR,router_lr=ROUTER_LR,
                 sampler='categorical training, greedy inference',frozen_backbone=True)
    info = stage_manifest(folder,files,extra)
    expected = json.loads((base/'complete.json').read_text())
    if info['files'][2]['sha256']!=expected['checkpoint'] or info['files'][3]['sha256']!=expected['sha256']:
        raise ValueError('changed joint base')
    done = folder/'complete.json'
    if not done.exists():
        subprocess.run([sys.executable,'-m','measure.exec_in_group',rc.root/GROUP_NAME/'tasks','--',
                        'taskset','-c','0-5',sys.executable,'-u',__file__,folder],check=True)
    check_host(rc)
    hashes = json.loads(done.read_text())
    for name in ('router.json','bank.bin','routes.json'):
        if sha(folder/name)!=hashes[name]:
            raise ValueError('changed joint artifact '+name)
    exported = json.loads((folder/'router.json').read_text())
    return JointRouter(PromptRouter(**exported.pop('base')),**exported)


if __name__=='__main__':
    train(Path(sys.argv[1]))
