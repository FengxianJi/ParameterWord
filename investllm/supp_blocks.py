from gate_confidence import Probe,load,paths,soft,read,load_file,torch,sys,re,digest,json,Path
from pwd2l_data import normalize_answer as norm,exact
out=Path('link/investllm/supplement')
def sample():
    r={eid:x for i in range(115,130) for x in read(Path(f'link/investllm/rank128/data/{i}.json')) for eid in x['events']}
    for doc in load():
        if doc[0]['group']!='g1_orig':continue
        jobs=[]
        for j,e in enumerate(doc):
            x=r[e['event_id']];q=x['rewrite']
            assert x['q']==e['target']['question']
            if norm(q) in {norm(t['target']['question']) for t in doc} or norm(e['new_answer']) in norm(q):continue
            assert e['new_answer'].lower() not in e['cut'].lower()
            wrong=next((j+n)%len(doc) for n in range(1,len(doc)) if norm(doc[(j+n)%len(doc)]['new_answer'])!=norm(e['new_answer']))
            jobs.append((q,j,wrong))
        yield doc,jobs
@torch.inference_mode()
def run(r,m,doc,jobs):
    name=paths(doc,m).name;f=out/m/name
    if f.exists() or not jobs:return
    ps=[r.prompt(q,doc[j]['cut']) for q,j,_ in jobs]
    start=[]
    for e in doc:
        q=re.sub(re.escape(e['new_answer']),'[PARAM_SLOT]',e['target']['question'],flags=re.I)
        start.append(len(r.tok.encode(r.prompt(q,e['cut']),add_special_tokens=False)))
    off=r.generate(ps)
    result=[]
    for kind in ['lora','d2l','kv']:
        d=read(soft/m/kind/name)
        assert d['events']==[e['event_id'] for e in doc]
        bank=load_file(d['mix']['checkpoint'],device='cuda:0')
        idx=[job[t] for t in (1,2) for job in jobs]
        par={k:v[idx] for k,v in bank.items()}
        if kind=='kv' and r.llama:
            k=par['k'];diff=r.encode(ps+ps)['attention_mask'].sum(-1)-torch.tensor([start[i] for i in idx],device='cuda')
            c,s=r.lm.rotary_emb(k,diff[:,None]);a,b=k.chunk(2,-1)
            par['k']=k*c[:,None]+torch.cat([-b,a],-1)*s[:,None]
        factors=None
        if kind=='d2l':factors=par['A'],par['B']
        else:r.activate(par)
        try:ans=r.generate(ps+ps,factors=factors)
        finally:r.activate(None)
        for i,(q,j,w) in enumerate(jobs):
            e=doc[j];gold=[e['new_answer']]
            preds=[v.split('\n')[0].strip() for v in (off[i],ans[i],ans[i+len(ps)])]
            result.append(dict(event=e['event_id'],wrong=doc[w]['event_id'],question=q,gold=gold,pred=preds,correct=[int(exact(t,gold)) for t in preds],prompt=digest(ps[i]),kind=kind,checkpoint=d['mix']['checkpoint']))
    tmp=f.with_suffix('.tmp');tmp.write_text(json.dumps(result));tmp.replace(f)
    print(m,name,len(jobs),flush=True)
if __name__=='__main__':
    m=sys.argv[1];r=Probe(m);r.setup()
    (out/m).mkdir(exist_ok=True)
    for doc,jobs in sample():run(r,m,doc,jobs)
