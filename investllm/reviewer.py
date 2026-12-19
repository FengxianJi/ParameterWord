"""Matched full-source target probes and unregistered question routing."""
import pwd2l_data as pw
from pwd2l_data import *
from gate_confidence import Probe,paths,soft,load_file,torch,sys
from hier_rankeval import routes
import hier_fit as fit
pw.Counter=collections.Counter
import_functions(next(Path('03_demo_system').glob('*/validation_plane/span_context.py')),{'fit_tokens'})
import_functions(v4/'eval_lifecycle_continuous_v4.py',{'bm25_retrieve'})
out=Path('link/investllm/reviewer')
m=sys.argv[1]; r=Probe(m);r.setup()
fit.h.tok,fit.h.model,fit.lm,fit.layer=r.tok,r.model,r.lm,r.lm.layers[-1]
folder=out/m;folder.mkdir(exist_ok=True)
instruction='Use only this current document version. Its facts override previous versions and prior knowledge, even when surprising. Copy the shortest exact answer span from the document.\n\n'
@torch.inference_mode()
def evaluate(es):
 name=paths(es,m).name
 path=folder/name
 if path.exists():return
 doc=es[0]['doc_id']
 old={x['j']:x for x in read(out.parent/'base5x'/m/(doc+'.json'))['rows'] if x['method']=='RAG + CoW' and x['metric']==2}
 answers=[];prompts=[];lens=[]
 def add(j,q,idx,mode):
    e=es[j];gold=e['new_answer']
    full=build_chain_docs(es,{j})[0]
    ctx=pw.bm25_retrieve(r.tok,full,q)
    row=dict(mode=mode,event=e['event_id'],question=q,owner=j,selected=idx,gold=gold,lookup=es[idx]['new_answer'],group=e['group'],doc=doc)
    if mode=='target':
        x=old[j];assert x['prompt_sha']==digest(r.prompt(q,ctx)) and x['gold']==[gold]
        row.update(original=x['pred'],old=e['old_answer'],old_visible=e['old_answer'].casefold() in ctx.casefold(),new_visible=gold.casefold() in ctx.casefold())
    prompts.append(r.prompt(q,e['cut']) if mode=='masked' else r.prompt(instruction+q,ctx))
    answers.append(row)
 for j,e in enumerate(es):
    q=e['target']['question'];add(j,q,j,'target')
    q=re.sub(re.escape(e['new_answer']),'[PARAM_SLOT]',q,flags=re.I)
    lens.append(len(r.tok.encode(r.prompt(q,e['cut']),add_special_tokens=False)))
 if es[0]['group']=='g1_orig':
    saved=read(out.parent/'supplement'/m/name)
    qa=[x for x in saved if x['kind']=='lora']
    keys=[e['target']['question'] for e in es]
    if qa:
        selected=routes(dict(rows=[dict(q=q,slot=i+1) for i,q in enumerate(keys)],links=[]),[x['question'] for x in qa])
        for x,y in zip(qa,selected,strict=True):
            j=next(i for i,e in enumerate(es) if e['event_id']==x['event'])
            for mode in ['rewrite','masked']:add(j,x['question'],y['first']-1,mode)
 for kind in ['off','lora','d2l','kv']:
    if kind!='off':
        rec=read(soft/m/kind/name)
        assert rec['events']==[e['event_id'] for e in es]
        bank=load_file(rec['mix']['checkpoint'],device='cuda:0')
    for start in range(0,len(prompts),8):
        ps=prompts[start:start+8];batch=answers[start:start+8];idx=[x['selected'] for x in batch]
        factors=None
        if kind!='off':
            par={k:v[idx] for k,v in bank.items()}
            if kind=='kv' and r.llama:
                k=par['k'];diff=r.encode(ps)['attention_mask'].sum(-1)-torch.tensor([lens[i] for i in idx],device='cuda')
                c,s=r.lm.rotary_emb(k,diff[:,None]);a,b=k.chunk(2,-1)
                par['k']=k*c[:,None]+torch.cat([-b,a],-1)*s[:,None]
            if kind=='d2l':factors=par['A'],par['B']
            else:r.activate(par)
        try:pred=r.generate(ps,factors)
        finally:r.activate(None)
        for row,v in zip(batch,pred,strict=True):row[kind]=v.split('\n')[0].strip() if r.llama else v
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(answers));tmp.replace(path)
 print(m,doc,len(answers),flush=True)
for es in load():evaluate(es)
