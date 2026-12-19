"""Batched PW v4 loss with frozen-prefix replay for independent documents."""
import hier_cards as h
import ast,json,torch,re,os,time
from torch.nn import functional as F
from safetensors.torch import save_file,load_file
from pathlib import Path
v4=Path('investllm/reference')
hp=json.loads((v4/'frozen_hparams_v4.json').read_text())['lora']['qwen35_4b']
anchors=ast.literal_eval(next(n.value for n in ast.parse((v4/'train_eval_pw_lora_v4.py').read_text()).body if isinstance(n,ast.Assign) and n.targets[0].id=='ANCHOR_PROMPTS'))
active=None
def prompt(q):
    return h.tok.apply_chat_template([dict(role='system',content='Answer the factual question with only the answer. Do not explain.'),dict(role='user',content=q)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
def ids(s):return h.tok.encode(s,add_special_tokens=False)
def hook(key):
    def apply(mod,args,out):
        if active is None:return
        a,b=active[key+'a'],active[key+'b']
        x=args[0].float()
        return out+((x@a.transpose(1,2)@b.transpose(1,2))*(hp['alpha']/hp['rank'])).to(out.dtype)
    return apply
@torch.no_grad()
def cache(pairs):
    seq=[]; labels=[]; index=[]; weights=[]
    for i,(p,a) in enumerate(pairs):
        p=ids(p)
        seq.append(p+a)
        labels+=a
        index.extend((i,j) for j in range(len(p)-1,len(p)+len(a)-1))
        weights+=([1.]*(len(a)-1)+[hp['eos_weight']])
    x=torch.nn.utils.rnn.pad_sequence([torch.tensor(s) for s in seq],batch_first=True,padding_value=h.tok.pad_token_id).cuda()
    mask=torch.arange(x.shape[1],device='cuda')[None,:]<torch.tensor(list(map(len,seq)),device='cuda')[:,None]
    saved=[]
    handle=layer.register_forward_pre_hook(lambda m,args,kw:saved.append((args,kw)),with_kwargs=True)
    y=lm(input_ids=x,attention_mask=mask.long(),use_cache=False).last_hidden_state
    handle.remove()
    row,pos=torch.tensor(index,device='cuda').T
    args,kw=saved[0]
    z=lm.norm(layer(*args,**kw))[row,pos]
    assert torch.allclose(y[row,pos],z,atol=.001)
    w=torch.tensor(weights,device='cuda')
    w=w/torch.zeros(len(seq),device='cuda').scatter_add_(0,row,w)[row]
    return args,kw,row,pos,torch.tensor(labels,device='cuda'),w
def logits(c):
    args,kw,row,pos,_,_=c
    return h.model.lm_head(lm.norm(layer(*args,**kw))[row,pos]).float()
def init():
    global lm,layer,teacher
    torch.backends.cuda.matmul.allow_tf32=True
    lm=h.model.model.language_model
    layer=lm.layers[-1]
    for k in 'qv':getattr(layer.self_attn,k+'_proj').register_forward_hook(hook(k))
    teacher=[]
    ps=list(map(prompt,anchors))
    for p,a in zip(ps,h.generate(ps,20)):
        ans=(ids(a)+[h.tok.eos_token_id])[:20]
        c=cache([(p,ans)])
        teacher.append((p,ans,logits(c).softmax(-1)))
    print('ready',h.tok.eos_token_id)
def fit(rows,steps):
    global active
    n=len(rows)
    active=None
    tc=cache([(prompt(q),ids(a)+[h.tok.eos_token_id]) for q,a in rows])
    # All adapters see the same frozen generic anchor outputs.
    ac=[]
    for p,a,ref in teacher:
        ac.append((cache([(p,a)]*n),ref))
    params={}
    for k in 'qv':
        mod=getattr(layer.self_attn,k+'_proj')
        params[k+'a']=(torch.randn(n,hp['rank'],mod.in_features,device='cuda')*.01).requires_grad_()
        params[k+'b']=torch.zeros(n,mod.out_features,hp['rank'],device='cuda',requires_grad=True)
    opt=torch.optim.AdamW(params.values(),lr=hp['lr'],weight_decay=0.,fused=True)
    active=params
    history=[]
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        loss=F.cross_entropy(logits(tc),tc[4],reduction='none')*tc[5]
        ce=torch.zeros(n,device='cuda').scatter_add_(0,tc[2],loss)
        ce.sum().backward()
        kl=torch.zeros(n,device='cuda')
        for off in range(3):
            c,r=ac[(3*step+off)%len(ac)]
            v=logits(c).view(n,*r.shape)
            l=F.kl_div(v.log_softmax(-1),r.expand_as(v),reduction='none').sum(-1).mean(-1)/3
            (hp['kl_coef']*l.sum()).backward()
            kl+=l.detach()
        l2=sum(p.square().mean((1,2)) for p in params.values())/len(params)
        (hp['l2_coef']*l2.sum()).backward()
        norm=sum(p.grad.square().sum((1,2)) for p in params.values()).sqrt()
        for p in params.values():p.grad.div_(norm.clamp_min(1)[:,None,None])
        opt.step()
        if step==0 or (step+1)%8==0:history.append(torch.stack([ce.detach(),kl,l2.detach()],1))
    active=None
    history=torch.stack(history,1)
    assert torch.isfinite(history).all() and all(torch.isfinite(p).all() for p in params.values())
    return {k:p.detach() for k,p in params.items()},history.tolist()
def makeblocks(card):
    blocks=[]
    for j,line in enumerate(card['paragraphs']):
        words=ids(line)
        for i in range(0,len(words),160):
            blocks.append((f'L{j}.{i//160}',j,'Reconstruct this passage verbatim.',h.tok.decode(words[i:i+160])))
    blocks.append(('G',-1,'What are the topic, main entities and central claim of this document?',card['summary']))
    for j,s in enumerate(card['bridges']):
        if s and not s.upper().startswith('NONE'):blocks.append((f'R{j}',j,'What is the relationship between these consecutive passages?',s))
    return blocks
def train(i):
    folder=h.root/'runs'/str(i)
    folder.mkdir(exist_ok=True)
    if (folder/'fit.json').exists():return
    card=json.loads((h.root/'cards'/f'{i}.json').read_text())
    blocks=makeblocks(card)
    edits=[(e['event_id'],-1,targets[e['event_id']],e['edit']['new_answer']) for e in events if e['doc_id']==card['doc']]
    assert all(a.casefold() not in prompt(q).casefold() for _,_,q,a in edits)
    weights={}; out={}
    for rows,steps,size in [(blocks,32,20),(edits,hp['steps'],12)]:
        for j in range(0,len(rows),size):
            batch=rows[j:j+size]
            params,hist=fit([(q,a) for k,t,q,a in batch],steps)
            for b,(k,t,q,a) in enumerate(batch):
                out[k]=dict(paragraph=t,prompt=q,text=a,history=hist[b])
                for key,p in params.items():weights[k+'/'+key]=p[b].cpu().contiguous()
            print(i,j,len(rows),steps,round(hist[0][0][0],3),round(hist[0][-1][0],3),round(torch.cuda.max_memory_allocated()/2**30,2),time.time())
    save_file(weights,str(folder/'lora.safetensors'))
    (folder/'fit.json').write_text(json.dumps(out,ensure_ascii=False))
events=h.read('events') if h.ds.is_dir() else []
probes=h.read('probes') if h.ds.is_dir() else []
targets={x['event_id']:x['question'] for x in probes if x['kind']=='target'}
order=list(range(110,130))+list(range(100,110))
if __name__=='__main__':
    rank=h.setup()
    init()
    for i in order[rank::4]:
        torch.manual_seed(20260901+i)
        while not (h.root/"cards"/f"{i}.json").exists():time.sleep(2)
        train(i)
