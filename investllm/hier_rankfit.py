"""One document, one trainable rank-128 adapter. Gates slice the rank axis."""
import json,torch,re,math,itertools,collections,time
import hier_cards as h, hier_fit as f
from hier_rankdata import norm,root
from torch.nn import functional as F
from safetensors.torch import save_file
events={e['event_id']:e['edit'] for e in h.read('events')} if h.ds.is_dir() else {}
def read(p):return json.loads(p.read_text())
def prepare(i):
    rows=read(root/'data'/f'{i}.json')
    card=read(h.root/'cards'/f'{i}.json')
    doc=norm(h.docs[i]['text'])
    # One independent unseen question per document. No annotation from it in boundaries.
    held=rows.pop((i*37+11)%len(rows))
    starts=[];pos=0
    for p in card['paragraphs']:
        starts.append(pos);pos+=len(norm(p))+1
    for x in rows:
        assert norm(x['s']) in doc
        x['pos']=doc.index(norm(x['s']))
        x['paragraph']=sum(z<=x['pos'] for z in starts)-1
    rows.sort(key=lambda x:x['pos'])
    candidates=[j for j in range(1,len(rows)) if rows[j-1]['pos']!=rows[j]['pos']]
    m=min(3,len(candidates)+1)
    def cost(c):
        return sum((b-a-len(rows)/m)**2 for a,b in zip((0,)+c,c+(len(rows),)))+.6*sum(rows[j-1]['paragraph']==rows[j]['paragraph'] for j in c)
    cut=min(itertools.combinations(candidates,m-1),key=cost)
    bounds=[0]+[starts[rows[j]['paragraph']] if rows[j]['paragraph']!=rows[j-1]['paragraph'] else rows[j]['pos'] for j in cut]+[len(doc)]
    for j,x in enumerate(rows):
        x['slot']=1+sum(j>=z for z in cut)
        assert bounds[x['slot']-1]<=x['pos']<bounds[x['slot']]
    # Link adjacent slots with intra-paragraph continuity or a recorded relationship.
    links=[]
    for a,j in enumerate(cut,1):
        left,right=rows[j-1]['paragraph'],rows[j]['paragraph']
        if left==right or (right==left+1 and not card['bridges'][left].upper().startswith('NONE')):
            links.append([a,a+1])
    selected=next(x for x in rows if x['events'])
    eid=selected['events'][0]
    assert events[eid]['old_answer']==selected['a']
    new=events[eid]['new_answer']
    assert new.lower() not in f.prompt(selected['q']).lower()
    return dict(doc=card['doc'],rows=rows,held=held,bounds=bounds,links=links,edit=eid,new=new,
        globalrow=dict(q='What are the topic, main entities and central claim of this document?',a=card['summary'],slot=0))
def gates(slots):
    return F.one_hot(torch.tensor(slots,device='cuda'),4).float()
def activate(p,g):
    # Single A/B pair per projection; M is batch x 128, evaluated before B.
    mask=g.repeat_interleave(32,dim=1)
    f.active={k:(v.unsqueeze(0)*mask[:,:,None] if k.endswith('a') else v.unsqueeze(0)) for k,v in p.items()}
def new_params(i):
    torch.manual_seed(20261218+i)
    p={}
    for k in 'qv':
        mod=getattr(f.layer.self_attn,k+'_proj')
        p[k+'a']=torch.randn(128,mod.in_features,device='cuda')*.01
        p[k+'b']=torch.zeros(mod.out_features,128,device='cuda')
    return p
def fit(p,rows,steps,mode,edit=None):
    f.active=None
    hp=f.hp
    p={k:v.detach().clone().requires_grad_() for k,v in p.items()}
    opt=torch.optim.AdamW(p.values(),lr=hp['lr'],weight_decay=0.,fused=True)
    tc=f.cache([(f.prompt(x['q']),f.ids(x['a'])+[h.tok.eos_token_id]) for x in rows])
    slots=[x['slot'] for x in rows]
    g=gates(slots)
    ag=gates(sorted(set(slots)))
    if mode=='dense':g.fill_(1);ag=torch.ones_like(ag[:1])
    n=len(ag)
    if n not in teachers:
        teachers[n]=[(f.cache([(q,a)]*n),r) for q,a,r in f.teacher]
    hist=[]
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        activate(p,g)
        ce=(F.cross_entropy(f.logits(tc),tc[4],reduction='none')*tc[5]).sum()/len(rows)
        ce.backward()
        vkl=0
        for off in range(3):
            c,ref=teachers[n][(3*step+off)%5]
            activate(p,ag)
            z=f.logits(c).view(n,*ref.shape)
            kl=F.kl_div(z.log_softmax(-1),ref.expand_as(z),reduction='batchmean')/len(ref)/3
            (hp['kl_coef']*kl).backward()
            vkl=vkl+kl.detach()
        l2=sum(v.square().mean() for v in p.values())/4
        (hp['l2_coef']*l2).backward()
        if edit is not None:
            for k,v in p.items():
                axis=v.grad if k.endswith('a') else v.grad.T
                axis[:edit*32].zero_();axis[(edit+1)*32:].zero_()
        torch.nn.utils.clip_grad_norm_(list(p.values()),1.)
        opt.step()
        if step==0 or (step+1)%16==0:hist.append([step+1,ce.item(),vkl.item()])
    f.active=None
    assert all(torch.isfinite(v).all() for v in p.values())
    return {k:v.detach() for k,v in p.items()},hist
def train(i):
    path=root/str(i);path.mkdir(exist_ok=True)
    if (path/'manifest.json').exists():return
    d=prepare(i); rows=d['rows']+[d['globalrow']]
    p=new_params(i); hist={}
    for mode in ['dense','sparse']:
        w,hist[mode]=fit(p,rows,96,mode)
        save_file(w,str(path/(mode+'.safetensors')))
        print(i,mode,hist[mode][-1],time.time())
    target=next(x for x in rows if d['edit'] in x.get('events',[]))
    slot=target['slot']
    for mode in ['overwrite','replay']:
        batch=[dict(target,a=d['new'])]
        if mode=='replay':batch+=[x for x in rows if x['slot']==slot and x!=target]
        post,hist[mode]=fit(w,batch,64,mode,slot)
        for k in w:
            diff=post[k]!=w[k]
            if k.endswith('b'):diff=diff.T
            assert diff[32*slot:32*(slot+1)].any()
            assert not diff[:32*slot].any() and not diff[32*(slot+1):].any()
        save_file(post,str(path/(mode+'.safetensors')))
    d.update(history=hist,edit_slot=slot)
    (path/'manifest.json').write_text(json.dumps(d,ensure_ascii=False,indent=2))
    print(i,'done',torch.cuda.max_memory_allocated()/2**30)
teachers={}
if __name__=='__main__':
    rank=h.setup();f.init()
    for i in range(100+rank,130,4):train(i)
