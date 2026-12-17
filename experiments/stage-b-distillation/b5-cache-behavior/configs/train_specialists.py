"""Fresh-only pilot. Hard-label distillation followed by last-FFN specialization."""
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import random
import subprocess as sp
import sys

from data.fresh12 import WINDOW, validate_splits
from fresh_teacher import host, metadata, read
from measure.manifest import write_manifest
from prepare_depth import H, QUANT, inventory, sha
from run_depth import GROUP_NAME, Resctrl, check_host
from train.prompt_router import PromptRouter

COUNTS = (1, 3, 6, 12, 24)
BASE = H/'hf/Qwen3-0.6B/model.safetensors'
SEED = 1234
EPOCHS = 12
ADAPT = 2


def train(out):
    import gguf
    import torch
    from safetensors.torch import load_file
    from train.prune_init import build_pruned_state_dict
    from train.student import Student, StudentConfig
    from train.vprime import vprime_map
    from models.export_student_gguf import export_student_gguf
    from measure.emc2_run import TARGET

    rows = read(out.parent/'labels/train.jsonl')
    if len(rows) != 120 or any(not r['id'].startswith('2025-') for r in rows):
        raise ValueError("incomplete training inputs")
    prompts = [r['prompt'] for r in rows]
    torch.manual_seed(SEED)
    cfg = StudentConfig()
    # Keep all observed train IDs, then fill remaining slots by increasing ID.
    ids = Counter(t for r in rows for t in r['prefix']+r['tokens'])
    vocab = list(dict.fromkeys([151643,151645,*sorted(ids),*range(cfg.n_vprime)]))[:cfg.n_vprime]
    lookup = vprime_map(vocab, cfg.n_vocab_in)
    model = Student(cfg)
    model.load_state_dict(build_pruned_state_dict(load_file(BASE),vocab,cfg))
    model.cuda()
    samples = []
    for r in rows:
        x = r['prefix']+r['tokens'][:-1]
        y = [-100]*(len(r['prefix'])-1)+lookup[r['tokens']].tolist()
        samples.append((torch.tensor(x,device='cuda'),torch.tensor(y,device='cuda')))
    log = (out/'metrics.jsonl').open('x',buffering=1)
    rc = Resctrl()

    def fit(indices, params, epochs, batch, lr, label):
        opt = torch.optim.AdamW(params,lr=lr,fused=True)
        rng = random.Random(SEED)
        for epoch in range(epochs):
            rng.shuffle(indices)
            losses = []
            for start in range(0,len(indices),batch):
                pairs = [samples[i] for i in indices[start:start+batch]]
                x,y = [torch.nn.utils.rnn.pad_sequence(a,batch_first=True,padding_value=b)
                       for a,b in zip(zip(*pairs),(0,-100))]
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    logits = model(x)
                    loss = torch.nn.functional.cross_entropy(logits.flatten(0,1),y.flatten())
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True)
                opt.step()
                losses.append(loss.item())
            print(json.dumps(dict(arm=label,epoch=epoch,examples=len(indices),
                                  loss=sum(losses)/len(losses),host=host(rc))), file=log)
        opt.zero_grad(set_to_none=True)

    fit(list(range(len(rows))),list(model.parameters()),EPOCHS,4,0.0003,'shared')
    torch.save(dict(config=asdict(cfg),state_dict=model.state_dict(),vprime=vocab),out/'shared.pt')
    model.requires_grad_(False)
    expert = model.layers[-1].mlp.requires_grad_(True)
    start = {k:v.detach().clone() for k,v in expert.state_dict().items()}
    for k in COUNTS:
        router = PromptRouter.fit(prompts,k,seed=SEED)
        routes = router.predict(prompts)
        (out/f'routes-{k}.json').write_text(json.dumps(dict(zip([r['id'] for r in rows],routes))))
        with (out/f'bank-{k}.bin').open('xb') as bank:
            for j in range(k):
                expert.load_state_dict(start)
                indices = [i for i,r in enumerate(routes) if r==j]
                fit(indices,list(expert.parameters()),ADAPT,1,0.00015,f'{k}/{j}')
                for layer in (expert.gate_proj,expert.up_proj,expert.down_proj):
                    array = layer.weight.detach().cpu().float().numpy()
                    bank.write(gguf.quants.quantize(array,gguf.GGMLQuantizationType.Q8_0).tobytes())
        print('trained',k,Counter(routes),flush=True)
    log.close()
    export_student_gguf(out/'shared.pt',TARGET,out/'shared-f16.gguf')
    with (out/'quant.log').open('x') as qlog:
        sp.run([QUANT,out/'shared-f16.gguf',out/'shared.gguf','Q8_0','4'],stdout=qlog,stderr=qlog,check=True)
    (out/'inventory.json').write_text(json.dumps(inventory(out/'shared.gguf'),indent=2))


def launch(folder):
    rc = Resctrl()
    check_host(rc)
    train_rows = read(folder/'labels/train.jsonl')
    held_out = read(folder/'labels/evaluation.jsonl')
    if len(held_out) != 60:
        raise ValueError('incomplete evaluation screening')
    validate_splits(train_rows,held_out,**WINDOW)
    for prompt, row in zip(read(folder/'train.jsonl'), train_rows, strict=True):
        if any(row[key] != v for key,v in prompt.items()) or row['text'] != prompt['prompt']+row['content']:
            raise ValueError('training record changed')
    out = folder/'fit'
    out.mkdir()
    ref = write_manifest(out,run_id=folder.name+'-fit',
        files=[BASE,folder/'labels/train.jsonl',Path(__file__),Path('src/train/prompt_router.py'),QUANT],
        extra=dict(**metadata(rc),seed=SEED,counts=COUNTS,epochs=EPOCHS,adapt_epochs=ADAPT,
                   optimizer='AdamW',sampler='frozen target greedy hard labels',format='fp32/bf16 to Q8_0'))
    if ref['files'][0]['sha256'] != 'f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b':
        raise ValueError('wrong base weights')
    check_host(rc)
    sp.run([sys.executable,'-m','measure.exec_in_group',rc.root/GROUP_NAME/'tasks','--',
            'taskset','-c','0-5',sys.executable,'-u',__file__,out,'worker'],check=True)


if __name__ == '__main__':
    if sys.argv[2:] == ['worker']:
        train(Path(sys.argv[1]))
    else:
        launch(Path(sys.argv[1]))
