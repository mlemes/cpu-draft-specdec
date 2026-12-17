"""Fit request routers using training prompts only. Domain labels define an oracle control."""
from collections import Counter
from train.prompt_router import PromptRouter, _words

PAIRS=(('chat','instruction'),('summary','qa'),('translation','math'),
       ('json','python'),('finance_en','finance_pt'),('law_en','law_pt'))
DOMAINS=sum(PAIRS,())


def oracle(rows,k):
    # K=24 needs two subclusters per workload, even when its label is supplied.
    sub={}
    if k==24:
        for d in DOMAINS:
            prompts=[r['prompt'] for r in rows if r['domain']==d]
            sub[d]=PromptRouter.fit(prompts,2)
    def select(row):
        d=row['domain']
        i=DOMAINS.index(d)
        if k==6:
            return i//2
        if k==12:
            return i
        return 2*i+sub[d].predict([row['prompt']])[0]
    return select


def neural(rows,labels,k):
    import torch
    from torch import nn
    torch.manual_seed(1234)
    torch.set_num_threads(1)
    counts=Counter(w for r in rows for w in set(_words(r['prompt'])))
    vocab={w:i for i,w in enumerate(sorted(counts,key=lambda w:(-counts[w],w))[:4096])}

    def encode(prompt):
        x=torch.zeros(len(vocab))
        indices=[vocab[w] for w in _words(prompt) if w in vocab]
        if indices:
            x[indices]=1
        return x
    inputs=torch.stack([encode(r['prompt']) for r in rows])
    y=torch.tensor([labels[r['id']] for r in rows])
    net=nn.Sequential(nn.Linear(len(vocab),64),nn.ReLU(),nn.Linear(64,k))
    opt=torch.optim.AdamW(net.parameters(),lr=.005)
    for _ in range(15):
        for idx in torch.randperm(len(rows)).split(64):
            opt.zero_grad(set_to_none=True)
            nn.functional.cross_entropy(net(inputs[idx]),y[idx]).backward()
            opt.step()
    net.eval()
    @torch.no_grad()
    def predict(row):
        return int(net(encode(row['prompt'])).argmax())
    return predict


def fit_router(rows,k,policy):
    if k==1:
        select=lambda row:0
    elif policy=='cluster':
        router=PromptRouter.fit([r['prompt'] for r in rows],k)
        select=lambda row:router.predict([row['prompt']])[0]
    elif policy in ('domain','neural'):
        select=oracle(rows,k)
    else:
        raise ValueError(policy)
    labels={r['id']:select(r) for r in rows}
    if set(labels.values())!=set(range(k)):
        raise ValueError('unused training route')
    if policy=='neural':
        select=neural(rows,labels,k)
    return labels,select
