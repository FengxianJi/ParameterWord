"""Read by rank gates. No answers or document text used by router."""
from hier_rankfit import *
from hier_questions import pairs
from safetensors.torch import load_file
def clean(q):return ' '.join(re.findall('[a-z0-9]+',q.lower()))
def terms(q):
    return set(clean(q).split())-set('what which a the is how an of for are were to in according as and at was did by from does sentence this'.split())
def single(j):
    return [float(k==j) for k in range(4)]
def combine(a,b,t):
    return [x+t*y for x,y in zip(single(a),single(b))]
@torch.no_grad()
def embed(questions):
    f.active=None
    out=[]
    def capture(m,a,y):out.append(y)
    handle=f.lm.layers[15].register_forward_hook(capture)
    x=h.tok(questions,padding=True,add_special_tokens=False,return_tensors='pt').to('cuda')
    f.lm(input_ids=x.input_ids,attention_mask=x.attention_mask,use_cache=False)
    handle.remove()
    z=(out[0].float()*x.attention_mask[:,:,None]).sum(1)/x.attention_mask.sum(1)[:,None]
    return F.normalize(z,dim=1).cpu()
def routes(d,queries):
    rows=d['rows']; n=len(rows)
    keys=[r['q'] for r in rows]
    z=embed(keys+queries)
    sim=z[n:]@z[:n].T
    result=[]
    for u,q in enumerate(queries):
        def lex(t):
            a,b=terms(q),terms(t)
            return len(a&b)/math.sqrt(max(len(a)*len(b),1))
        l=[lex(k) for k in keys]
        v=[(1. if clean(k)==clean(q) else 0.)+.35*l[j]+float(sim[u,j]) for j,k in enumerate(keys)]
        top=max(range(n),key=v.__getitem__)
        a=rows[top]['slot']
        alt=max([j for j,x in enumerate(rows) if x['slot']!=a],key=v.__getitem__)
        b=rows[alt]['slot']
        gap=v[top]-v[alt]
        linked=sorted([a,b]) in d['links']
        mix=combine(a,b,.25) if linked and gap<.12 else single(a)
        result.append(dict(first=a,second=b,lex=rows[max(range(n),key=l.__getitem__)]['slot'],gap=gap,keygap=v[top]-max(v[j] for j in range(n) if j!=top),score=v[top],key=keys[top],mix=mix,linked=linked))
    return result
@torch.no_grad()
def run(i):
    path=root/str(i)
    if (path/'eval.json').exists():return
    d=read(path/'manifest.json')
    weights={k:load_file(str(path/(k+'.safetensors')),device='cuda:'+str(torch.cuda.current_device())) for k in ['dense','sparse','replay','overwrite']}
    rows=d['rows']; req=[]
    for r in rows:
        for t in ['q','rewrite']:req.append((t,r,r[t]))
    req.append(('held',d['held'],d['held']['q']))
    if 110<=i<120:
        for q,a,b in pairs[i-110]:req.append(('cross',dict(a=a,b=b),q))
    batch=[];allg=[1.]*4
    for (task,r,q),rt in zip(req,routes(d,[x[2] for x in req])):
        a,b=rt['first'],rt['second']
        cfg={'base':('sparse',[0.]*4),'dense':('dense',allg),'all':('sparse',allg),
             'lex':('sparse',single(rt['lex'])),'top1':('sparse',single(a)),
             'top2':('sparse',combine(a,b,1)),'mix':('sparse',rt['mix']),
             'global+1':('sparse',combine(a,0,1))}
        target=d['edit'] in r.get('events',[])
        if task in ['q','rewrite']:
            cfg['oracle']=('sparse',single(r['slot']))
            cfg['wrong']=('sparse',single(r['slot']%max(x['slot'] for x in rows)+1))
            for mode in ['overwrite','replay']:cfg[mode]=(mode,single(a))
            cfg['replayKey']=('replay',single(a))
        if task!='cross':
            cfg['key']=('sparse',single(a))
            cfg['denseKey']=('dense',allg)
        for method,(w,g) in cfg.items():
            key=method in ['key','denseKey','replayKey']
            gold=d['new'] if target and w in ['overwrite','replay'] else r['a']
            query=rt['key'] if key else q
            for flip in ([0,1] if task=='cross' else [0]):
                inp=query
                if task=='cross':
                    opts=[gold,r['b']]
                    inp+=f'\nA. {opts[flip]}\nB. {opts[1-flip]}\nAnswer only A or B.'
                batch.append(dict(task=task,method=method,w=w,g=g,q=q,key=rt['key'],slot=r.get('slot'),first=a,gap=rt['gap'],keygap=rt['keygap'],score=rt['score'],orig=r.get('q'),target=target,gold=gold,flip=flip,inp=inp))
    for method,g in [('G',single(0)),('all',allg),('dense',allg),('local',single(1))]:
        batch.append(dict(task='summary',method=method,g=g,w='dense' if method=='dense' else 'sparse',inp=d['globalrow']['q'],gold=d['globalrow']['a']))
    # Identical inputs, checkpoints and masks share an exact generation.
    jobs=collections.defaultdict(list)
    for r in batch:jobs[(r['task']=='cross',r['task']=='summary',r['inp'],r['w'],tuple(r['g']))].append(r)
    for binary,summary in [(True,False),(False,False),(False,True)]:
        keys=sorted([k for k in jobs if k[:2]==(binary,summary)],key=lambda k:len(k[2]))
        for j in range(0,len(keys),80):
            sub=keys[j:j+80]
            ps=[f.prompt(k[2]) for k in sub]
            # Pack only selected contiguous rank slices. Pad to largest active rank in this batch.
            slots=[[j for j,x in enumerate(k[4]) if x] for k in sub]
            width=max(1,max(map(len,slots)))
            f.active={}
            for t in weights['dense']:
                dim=0 if t.endswith('a') else 1
                picked=[]
                for k,ss in zip(sub,slots):
                    parts=weights[k[3]][t].split(32,dim=dim)
                    slices=[parts[z]*k[4][z] if dim==0 else parts[z] for z in ss]
                    if len(ss)<width:slices+=[torch.zeros_like(parts[0])]*(width-len(ss))
                    picked.append(torch.cat(slices,dim=dim))
                f.active[t]=torch.stack(picked)
            if binary:
                x=h.tok(ps,padding=True,add_special_tokens=False,return_tensors='pt').to('cuda')
                z=h.model(input_ids=x.input_ids,attention_mask=x.attention_mask,logits_to_keep=1,use_cache=False).logits[:,-1].float()
                for k,v in zip(sub,(z[:,f.ids('A')[0]]-z[:,f.ids('B')[0]]).tolist()):
                    for r in jobs[k]:r['margin']=v*(-1 if r['flip'] else 1)
            else:
                for k,v in zip(sub,h.generate(ps,120 if summary else 24)):
                    for r in jobs[k]:r['pred']=v
            f.active=None
    (path/'eval.json').write_text(json.dumps(batch,ensure_ascii=False))
    print('eval',i,len(jobs),torch.cuda.max_memory_allocated()/2**30)
if __name__=='__main__':
    rank=h.setup();f.init()
    for i in range(100+rank,130,4):run(i)
