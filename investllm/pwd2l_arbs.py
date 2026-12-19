"""ARBS source-assisted reads on immutable PW versions. No gold information in route()."""
from pwd2l_run import Runner,load_file,SCALE
from pwd2l_data import *
from hier_arbs_final import h,f,verify,scores,whole,speculate,plan,text_context,routes
from hier_arbs_question_only import speculate as complexity
import torch,os,sys
dest=out/'arbs'
def bind(run):
    h.tok=run.tok
    h.model=run.model
    f.lm=run.lm
    h.tok.padding_side='left'
    if run.llama and not run.tok.chat_template:
        h.chat=lambda s:run.tok.bos_token+s+'\nAnswer:'
def route(keys,inputs):
    # All registered questions persist across versions. An inactive key reads the unedited base.
    manifest=dict(rows=[dict(q=k,slot=i+1) for i,k in enumerate(keys)],links=[])
    qs=list(dict.fromkeys(q for q,state,ctx in inputs if state))
    top=dict(zip(qs,routes(manifest,qs)))
    checks={}
    for q,r in top.items():
        k=r['key']
        if q!=k:checks[q]=[verify(q,k),verify(k,q)]
    odds=iter(scores(sum(checks.values(),[]),['Yes','No']))
    margins={q:[next(odds),next(odds)] for q in checks}
    logs=[];miss=[]
    for q,state,ctx in inputs:
        d=dict(route='base',selected=None)
        logs.append(d)
        if not state:continue
        r=top[q];i=r['first']-1
        d.update(candidate=i,score=r['score'],gap=r['gap'],verify=margins.get(q))
        if whole(q):d['route']='global'
        elif q==r['key'] or min(margins[q])>0:
            d.update(route='direct',selected=i if i in state else None)
        else:miss.append((d,q,text_context(ctx,q)))
    c=scores([complexity(q) for _,q,w in miss],['Yes','No'])
    u=scores([speculate(q,w) for _,q,w in miss],['Yes','No'])
    for (d,q,w),a,b in zip(miss,c,u,strict=True):
        d.update(complexity=a,need=b,route='compose' if a+.5*b>=-2 else 'fallback')
    return logs
def expand(ctx,w):
    if len(f.ids(ctx))<=1024:return ctx
    p=ctx.find(w)
    if p<0:return w
    return h.tok.decode(f.ids(ctx[:p])[-400:]+f.ids(ctx[p:])[:624])
def evaluate(run,mode,es,params,meta):
    req=requests(es)
    keys=[e['target']['question'] for e in es]
    inputs=[(r['question'],tuple(r['state']),r.pop('context')) for r in req]
    logs=route(keys,inputs)
    # Assemble one adapter, stored [layer,document rank,dimension] per factor.
    bank=tuple(t.transpose(0,1).flatten(1,2).contiguous() for t in params)
    def block(t,i):
        return t[:,8*i:8*i+8] if i is not None else torch.zeros_like(t[:,:8])
    contexts=[];questions=[];plans={}
    for j,((q,state,ctx),d) in enumerate(zip(inputs,logs,strict=True)):
        kind=d['route']
        d['version']=digest([state,ctx])
        if kind=='direct':q=keys[d['candidate']]
        if kind in ('fallback','compose'):
            w=text_context(ctx,q)
            ctx=w if kind=='fallback' else expand(ctx,w)
            if kind=='compose':plans.setdefault(plan(q,ctx),[]).append(j)
        if kind=='global':q='Summarize the document.'
        for i in state:
            v=es[i]['new_answer']
            assert v.casefold() not in ctx.casefold()
            if v.casefold() in q.casefold():
                q=re.sub(re.escape(v),'[PARAM_SLOT]',q,flags=re.I)
                d['masked_query']=True
        contexts.append(ctx);questions.append(q)
    ps=list(plans)
    for j in range(0,len(ps),24):
        for p,y in zip(ps[j:j+24],run.generate(ps[j:j+24],n=96),strict=True):
            for i in plans[p]:
                contexts[i]+='\nProposed deduction: '+y
                logs[i]['deduction']=y
    jobs=collections.defaultdict(list)
    for j,(q,ctx,d) in enumerate(zip(questions,contexts,logs,strict=True)):
        p=run.prompt(q,ctx)
        jobs[p,d['selected']].append(j)
        d['prompt_sha']=digest(p)
    seq=sorted(jobs,key=lambda x:len(x[0]))
    i=0
    while i<len(seq):
        b=seq[i:i+64]
        while len(b)>1 and len(b[-1][0])*len(b)>105000:b=b[:len(b)//2]
        while True:
            try:
                factors=tuple(torch.stack([block(t,k) for _,k in b]) for t in bank)
                ys=run.generate([p for p,k in b],factors)
                break
            except torch.cuda.OutOfMemoryError:
                if len(b)==1:raise
                b=b[:len(b)//2];torch.cuda.empty_cache()
        for k,y in zip(b,ys,strict=True):
            for j in jobs[k]:logs[j]['pred']=y
        i+=len(b)
    for r,d in zip(req,logs,strict=True):
        r['reference_only']=r.pop('adapter')
        r.update(**d,correct=int(exact(d['pred'],r['gold'])))
        assert d['selected'] is None or d['selected'] in r['state']
    name=es[0]['doc_id']
    res=dict(model=mode,group=es[0]['group'],doc=name,events=[e['event_id'] for e in es],keys=keys,meta=meta,rows=req)
    path=dest/mode/(name+'.json')
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(res,ensure_ascii=False));tmp.replace(path)
    print('ARBS',mode,name,collections.Counter(d['route'] for d in logs),len(jobs))
def main(mode):
    docs=load()
    rank=int(os.environ['LOCAL_RANK'])
    run=Runner(mode)
    bind(run)
    (dest/mode).mkdir(exist_ok=True,parents=True)
    for es in docs[rank::4]:
        name=es[0]['doc_id']
        if mode=='train' and es[0]['group']!='g1_orig':continue
        if (dest/mode/(name+'.json')).exists():continue
        if mode=='train':
            path=out/(name+'.safetensors')
            if path.exists():
                ck=load_file(str(path),device=f'cuda:{rank}')
                params=ck['A'],ck['B']
            else:
                from pwd2l_tune import tune
                from safetensors.torch import save_file
                params,history=tune(run,es,run.factors(es))
                save_file({'A':params[0],'B':params[1]},str(path))
                path.with_suffix('.fit.json').write_text(json.dumps(history))
        else:params=run.factors(es)
        assert params[0].shape[:3]==(len(es),32,8)
        evaluate(run,mode,es,params,dict(scale=SCALE,rank=8*len(es),router='ARBS-source'))
if __name__=='__main__':main(sys.argv[1])
