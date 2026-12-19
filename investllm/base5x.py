from pwd2l_data import *
import pwd2l_data as pw
from pwd2l_run import Runner,torch,os,sys
pw.Counter=collections.Counter
import_functions(next(Path('03_demo_system').glob('*/validation_plane/span_context.py')),{'fit_tokens'})
import_functions(v4/'eval_lifecycle_continuous_v4.py',{'bm25_retrieve'})
dest=out.parent/'base5x'
def evaluate(run,es,mode):
    name=es[0]['doc_id']; path=dest/mode/(name+'.json')
    if path.exists():return
    req=requests(es); allset=tuple(range(len(es)))
    docs={};jobs=collections.defaultdict(list); rows=[]; params={}
    def snapshot(st):
        if st not in docs:
            full=build_chain_docs(es,set(st))[0]
            cut=full
            for i in st:cut=cut.replace(es[i]['block'],'')
            residual=False
            for i in st:
                val=es[i]['new_answer']
                if val.lower() in cut.lower():
                    residual=True
                    cut=re.sub(re.escape(val),'[PARAM_SLOT]',cut,flags=re.I)
            docs[st]=full,cut,residual
        return docs[st]
    for method in ['RAG + CoW','Doc-to-LoRA','Doc-to-LoRA + CoW']:
        for r in req:
            m=r['metric']; q=r['question']; st=tuple(r['state'])
            if method=='Doc-to-LoRA' and m in (7,8,9):st=allset
            full,ctx,residual=snapshot(st)
            if method.startswith('RAG'):
                ctx=pw.bm25_retrieve(run.tok,full,q); k=None;residual=False
            else:
                k=st
                if m==1:ctx=full.replace(es[r['j']]['source_sentence'],'')
                for i in st:
                    q=re.sub(re.escape(es[i]['new_answer']),'[PARAM_SLOT]',q,flags=re.I)
                    assert es[i]['new_answer'].lower() not in ctx.lower()
            prompt=run.prompt(q,ctx)
            row={key:r[key] for key in ['metric','j','session','question','gold','state']}
            row.update(method=method,served=st,version=digest([name,st,full]),prompt_sha=digest(prompt),residual_mask=residual)
            rows.append(row);jobs[prompt,k].append(row)
    for st,(full,_,_) in docs.items():
        assert len(run.tok.encode(full,add_special_tokens=False))<=8192
        params[st]=tuple(x[0] for x in run.factors([{'block':full}]))
    seq=sorted(jobs,key=lambda x:(x[1] is None,len(x[0])))
    i=0
    while i<len(seq):
        b=seq[i:i+96]
        b=[z for z in b if (z[1] is None)==(b[0][1] is None)]
        while len(b)>1 and len(b)*len(b[-1][0])>150000:b=b[:len(b)//2]
        while True:
            try:
                w=None if b[0][1] is None else tuple(torch.stack([params[k][j] for p,k in b]) for j in range(2))
                ys=run.generate([p for p,k in b],w)
                break
            except torch.cuda.OutOfMemoryError:
                if len(b)==1:raise
                b=b[:len(b)//2];torch.cuda.empty_cache()
        for key,y in zip(b,ys,strict=True):
            pred=y.split('\n')[0].strip() if run.llama else y
            for r in jobs[key]:r.update(raw=y,pred=pred,correct=int(exact(pred,r['gold'])))
        i+=len(b)
    rec=dict(doc=name,model=mode,group=es[0]['group'],events=[e['event_id'] for e in es],rows=rows)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(rec,ensure_ascii=False));tmp.replace(path)
    print('done',mode,name,len(jobs),round(torch.cuda.max_memory_allocated()/2**30,2))
if __name__=='__main__':
    mode=sys.argv[1];rank=int(os.environ['LOCAL_RANK'])
    (dest/mode).mkdir(exist_ok=True,parents=True)
    run=Runner(mode)
    for es in load()[rank::4]:evaluate(run,es,mode)
