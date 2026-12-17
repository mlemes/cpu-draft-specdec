"""Fit the shared student once per profile/budget and replace only the FFN suffix."""
from collections import Counter
import ctypes
from dataclasses import asdict
import json
from pathlib import Path
import random
import os
import time
import subprocess as sp
import sys

import gguf
from fresh_teacher import host, metadata, read, TARGET
from measure.durable import atomic_binary, sync_dir, sync_file
from sweep_recovery import stage_manifest, write
from prepare_depth import QUANT, inventory, sha
from run_depth import GROUP_NAME, LLAMA, Resctrl, check_host
from train_specialists import BASE, SEED

LIB = LLAMA/'build/bin/libggml-base.so'


def pack(weights,tensor):
    """Use the pinned native quantizer with the actual per-matrix GGUF format."""
    if tensor.tensor_type.name not in ('Q4_K','Q6_K','Q8_0') or tuple(tensor.shape)!=weights.shape[::-1]:
        raise ValueError('unexpected matrix layout')
    array=weights.detach().cpu().half().float().contiguous().numpy()
    quant=ctypes.CDLL(str(LIB)).ggml_quantize_chunk
    quant.argtypes=[ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int64,
                    ctypes.c_int64,ctypes.c_int64,ctypes.c_void_p]
    quant.restype=ctypes.c_size_t
    dest=ctypes.create_string_buffer(tensor.n_bytes)
    if quant(int(tensor.tensor_type),array.ctypes.data,dest,0,*array.shape,None)!=tensor.n_bytes:
        raise ValueError('invalid result size')
    return dest.raw


def save_progress(out,log,block,**state):
    import torch
    sync_file(log)
    with atomic_binary(out/'resume.pt') as f:
        torch.save(dict(manifest=sha(out/'manifest.json'),metrics=log.tell(),block=block,
                        rng=torch.get_rng_state(),**state),f)


def restore_progress(out,log):
    import torch
    for pattern in ('.resume.pt.*.tmp','.shared.pt.*.tmp'):
        for orphan in out.glob(pattern):
            orphan.unlink()
    path=out/'resume.pt'
    state={}
    if path.exists():
        state=torch.load(path,map_location='cpu',weights_only=True)
        if state['manifest']!=sha(out/'manifest.json'):
            raise ValueError('checkpoint belongs to a different run')
        torch.set_rng_state(state['rng'])
        if 'cuda_rng' in state:
            torch.cuda.set_rng_state(state['cuda_rng'])
    truncate_tail(log,state.get('metrics',0))
    return state


def truncate_tail(stream,offset):
    stream.seek(0,os.SEEK_END)
    if stream.tell()<offset:
        raise ValueError('missing committed data in '+stream.name)
    stream.truncate(offset)
    stream.seek(offset)


def optimize(out,log,state,label,indices,params,opt,epochs,batch,step,telemetry,interval=60):
    import torch
    if state.get('block',label)!=label:
        raise ValueError('unexpected training block')
    if 'weights' in state:
        with torch.no_grad():
            for param,value in zip(params,state.pop('weights'),strict=True):
                param.copy_(value)
        opt.load_state_dict(state.pop('optimizer'))
    rng=random.Random(SEED)
    saved=time.monotonic()
    for epoch in range(epochs):
        rng.shuffle(indices)
        if epoch<state.get('epoch',0):
            continue
        continuing=epoch==state.get('epoch')
        losses=state['losses'] if continuing else []
        for start in range(len(losses)*batch,len(indices),batch):
            losses.append(step(indices[start:start+batch]))
            if start%(batch*100)==0 or start+batch>=len(indices):
                print(json.dumps(dict(block=label,epoch=epoch,steps=len(losses),
                    loss=sum(losses)/len(losses),host=telemetry())),file=log)
            if time.monotonic()-saved>=interval:
                device=dict(cuda_rng=torch.cuda.get_rng_state()) if params[0].is_cuda else {}
                save_progress(out,log,label,weights=[p.detach() for p in params],
                              optimizer=opt.state_dict(),epoch=epoch,losses=losses,**device)
                saved=time.monotonic()
    opt.zero_grad(set_to_none=True)


def train(out):
    import torch
    from safetensors.torch import load_file
    from train.prune_init import build_pruned_state_dict
    from train.student import Student, StudentConfig
    from train.vprime import vprime_map
    from models.export_student_gguf import export_student_gguf
    spec=json.loads((out/'manifest.json').read_text())['extra']
    quant,width,budget,k,depth,policy=spec['config']
    rows=read(Path(spec['data']))
    torch.manual_seed(SEED)
    cfg=StudentConfig(ffn=width)
    if policy=='base':
        # Preserve all answer IDs before filling unobserved slots from the base vocabulary.
        counts=Counter(t for r in rows for t in r['tokens'])
        ids=[t for t,n in sorted(counts.items(),key=lambda x:(-x[1],x[0]))]
        vocab=list(dict.fromkeys([151643,151645,*ids,*range(cfg.n_vprime)]))[:cfg.n_vprime]
        weights=build_pruned_state_dict(load_file(BASE),vocab,cfg)
    else:
        base=Path(spec['base'])
        saved=torch.load(base/'shared.pt',map_location='cpu',weights_only=True)
        vocab,weights=saved['vprime'],saved['state_dict']
    lookup=vprime_map(vocab,cfg.n_vocab_in)
    model=Student(cfg)
    model.load_state_dict(weights)
    model.cuda()
    samples=[]
    for r in rows:
        x=r['prefix']+r['tokens'][:-1]
        y=[-100]*(len(r['prefix'])-1)+lookup[r['tokens']].tolist()
        if len(x)>cfg.max_seq or -1 in y:
            raise ValueError('unsupported label or context '+r['id'])
        samples.append((torch.tensor(x,device='cuda'),torch.tensor(y,device='cuda')))
    rc=Resctrl()
    log=(out/'metrics.jsonl').open('a',buffering=1)

    def run_block(indices,params,epochs,batch,lr,label):
        opt=torch.optim.AdamW(params,lr=lr,fused=True)
        def step(ids):
            pairs=[samples[i] for i in ids]
            x,y=[torch.nn.utils.rnn.pad_sequence(a,batch_first=True,padding_value=b)
                 for a,b in zip(zip(*pairs),(0,-100))]
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                mask=y!=-100
                loss=torch.nn.functional.cross_entropy(model(x)[mask],y[mask])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True)
            opt.step()
            return loss.item()
        optimize(out,log,state,label,indices,params,opt,epochs,batch,step,lambda:host(rc))
        state.clear()

    if policy=='base':
        if not (out/'shared.pt').exists():
            state=restore_progress(out,log)
            run_block(list(range(len(rows))),list(model.parameters()),4,4,0.0003,'shared')
            sync_file(log)
            with atomic_binary(out/'shared.pt') as f:
                torch.save(dict(config=asdict(cfg),state_dict=model.state_dict(),vprime=vocab),f)
        export_student_gguf(out/'shared.pt',TARGET,out/'shared-f16.gguf')
        tmp=out/'quantizing.gguf'
        with (out/'quant.log').open('a') as qlog:
            sp.run([QUANT,out/'shared-f16.gguf',tmp,quant,'4'],stdout=qlog,stderr=qlog,check=True)
        with tmp.open('rb') as f:
            os.fsync(f.fileno())
        os.replace(tmp,out/'shared.gguf')
        result=inventory(out/'shared.gguf')
        result['checkpoint']=sha(out/'shared.pt')
    else:
        model.requires_grad_(False)
        blocks=[(i,model.layers[i].mlp.requires_grad_(True)) for i in range(12-depth,12)]
        params=[p for _,block in blocks for p in block.parameters()]
        tensors={t.name:t for t in gguf.GGUFReader(str(base/'shared.gguf')).tensors}
        routes=json.loads((out/'routes.json').read_text())
        state=restore_progress(out,log)
        first=state.get('block',0)
        stride=sum(tensors[f'blk.{i}.ffn_{op}.weight'].n_bytes for i,_ in blocks
                   for op in ('gate','up','down'))
        with (out/'bank.bin').open('ab') as bank:
            truncate_tail(bank,first*stride)
            for j in range(first,k):
                for i,block in blocks:
                    block.load_state_dict({name:weights[f'layers.{i}.mlp.{name}'] for name in block.state_dict()})
                group=[i for i,r in enumerate(rows) if routes[r['id']]==j]
                if not group:
                    raise ValueError('unused training route')
                run_block(group,params,2,1,0.00015,j)
                for i,block in blocks:
                    for op in ('gate','up','down'):
                        bank.write(pack(getattr(block,op+'_proj').weight,tensors[f'blk.{i}.ffn_{op}.weight']))
                sync_file(bank)
                save_progress(out,log,j+1,cuda_rng=torch.cuda.get_rng_state())
        result=dict(bytes=(out/'bank.bin').stat().st_size,sha256=sha(out/'bank.bin'),k=k,layers=depth)
    log.close()
    write(out/'complete.json',result)
    (out/'resume.pt').unlink(missing_ok=True)
    sync_dir(out)


def fit(out,config,data,base=None,routes=None):
    rc=Resctrl()
    check_host(rc)
    files=[data,Path(__file__),LIB,QUANT,BASE if base is None else base/'shared.pt']
    if (out/'complete.json').exists():
        old=json.loads((out/'manifest.json').read_text())
        if old['files'][0]['sha256']!=sha(data) or old['extra']['config']!=list(config):
            raise ValueError('changed training inputs')
        if routes and json.loads((out/'routes.json').read_text())!=routes:
            raise ValueError('changed routes')
        return
    out.mkdir(exist_ok=True)
    sync_dir(out.parent)
    if routes:
        path=out/'routes.json'
        if path.exists():
            if json.loads(path.read_text())!=routes:
                raise ValueError('changed routes')
        else:
            write(path,routes)
        files.extend([path,base/'shared.gguf'])
    info=stage_manifest(out,files=files,extra=dict(**metadata(rc),seed=SEED,
        config=config,data=str(data),base=str(base),sampler='greedy hard labels',optimizer='AdamW'))
    expected=('f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b' if base is None else
              json.loads((base/'complete.json').read_text())['checkpoint'])
    if info['files'][4]['sha256']!=expected:
        raise ValueError('base changed')
    sp.run([sys.executable,'-m','measure.exec_in_group',rc.root/GROUP_NAME/'tasks','--','taskset',
            '-c','0-5',sys.executable,'-u',__file__,out],check=True)
    check_host(rc)


if __name__=='__main__':
    train(Path(sys.argv[1]))
