"""ARBS read ablation. Select one frozen source prompt per backbone on dev only."""
import os,sys,torch,re
import torch.distributed as dist
from base5x import pw
from pwd2l_5x_score import *
from pwd2l_run import Runner
save=root/'reader_devselect'
FIXED="""Passage: Lina started the North Pier station in 1972. It opened on June 3, 1975. She hired 24 technicians.
Question: Who started the North Pier station?
Answer: Lina
Question: When did the station open?
Answer: June 3, 1975
Question: How many technicians were hired?
Answer: 24

Passage: In 2018 the coastal museum moved from Union Street to Mill Square because of flooding.
Question: Where was the coastal museum before the move?
Answer: Union Street
Question: What caused the move?
Answer: flooding
Question: What year did the museum move?
Answer: 2018

Passage: Rich soil holds more water. The soil in plot C was richer than the soil in plot D.
Question: Which plot retained more water?
Answer: plot C
Question: Was plot D more or less fertile than plot C?
Answer: less

"""
RULE='Answer using the shortest exact span from the passage that fully answers the question. Copy its wording and number format. For how many, give only the number unless a unit is requested. For a choice, give only the chosen option. Output the answer alone.'
def prompt(run,k,q,ctx):
    if k=='original':return run.prompt(q,ctx)
    text=('' if k=='short' else FIXED)+'Passage: '+ctx+'\nQuestion: '+q+'\nAnswer:'
    if k=='completion' or run.llama:
        return (run.tok.bos_token or '')+('' if k=='completion' else RULE+'\n\n')+text
    return run.tok.apply_chat_template([dict(role='system',content=RULE),dict(role='user',content=text)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
def predict(run,ps):
    data=sorted(dict.fromkeys(ps),key=len);pred={};i=0
    while i<len(data):
        batch=data[i:i+48]
        while len(batch)>1 and len(batch[-1])*len(batch)>115000:batch=batch[:len(batch)//2]
        while True:
            try:
                yy=run.generate(batch,n=32)
                break
            except torch.cuda.OutOfMemoryError:
                if len(batch)==1:raise
                batch=batch[:len(batch)//2];torch.cuda.empty_cache()
        pred.update(zip(batch,[y.split('\n',1)[0].strip() for y in yy],strict=True))
        i+=len(batch)
    return pred
def devset(run):
    path=base.parent/'full130_train_dev_test/dataset'
    items=lambda k:map(json.loads,open(path/(k+'.jsonl')))
    docs={d['doc_id']:d['text'] for d in items('documents')}
    ids={e['event_id']:e['doc_id'] for e in items('events') if e['split']=='dev'}
    assert not {digest(docs[k]) for k in ids.values()} & {digest(d['text']) for d in rows('documents')}
    result={}
    for q in items('probes'):
        if q['event_id'] not in ids:continue
        name=ids[q['event_id']];ask=q['question']
        if (name,ask) in result:continue
        ctx=docs[name]
        if len(ctx)>7200:ctx=pw.bm25_retrieve(run.tok,ctx,ask)
        result[name,ask]=dict(name=name,q=ask,gold=q['expected_answers'],ctx=ctx)
    return list(result.values())
def vote(ys):
    # Order breaks ties, no gold or test-set statistics.
    count=collections.Counter(normalize_answer(y) for y in ys if normalize_answer(y))
    return max(ys,key=lambda y:count[normalize_answer(y)])
def dev_select(run,m,rank):
    dev=devset(run)
    results={}
    for k in ['original','short','fewshot','completion']:
        part=dev[rank::4]
        ps=[prompt(run,k,x['q'],x['ctx']) for x in part]
        ans=predict(run,ps)
        results[k]=[dict(doc=x['name'],q=x['q'],pred=ans[p],hit=int(exact(ans[p],x['gold']))) for x,p in zip(part,ps)]
    results['vote']=[]
    for i,x in enumerate(part):
        y=vote([results[k][i]['pred'] for k in ['fewshot','short','original']])
        results['vote'].append(dict(doc=x['name'],q=x['q'],pred=y,hit=int(exact(y,x['gold']))))
    scores=torch.tensor([sum(r['hit'] for r in rr) for rr in results.values()],device='cuda')
    dist.all_reduce(scores)
    chosen=list(results)[int(scores.argmax())]
    record=dict(chosen=chosen,n=len(dev),hits=dict(zip(results,scores.tolist())),rows=results)
    (save/m/f'dev{rank}.json').write_text(json.dumps(record,ensure_ascii=False))
    print('DEV',m,rank,record['hits'],chosen,len(dev))
    return chosen
def words(q):
    return [w for w in re.findall(r'\w+',q.casefold()) if w not in ('a','an','the','please')]
def retain(r,keys):
    # Monotone verifier guard: keep word order, including negation and comparisons.
    return r['selected'] is not None and words(r['question'])==words(keys[r['selected']])
def evaluate_doc(run,m,k,es):
    p=paths(es,m);path=save/m/p.name
    if path.exists():return
    d=read(p)
    assert d['events']==[e['event_id'] for e in es] and d['meta']['router']=='ARBS-source'
    assert d['keys']==[e['target']['question'] for e in es]
    jobs=collections.defaultdict(list)
    for r,o in zip(d['rows'],requests(es),strict=True):
        ctx=o['context'];q=r['question']
        assert r['version']==digest([r['state'],ctx]) and o['question']==q
        if retain(r,d['keys']):
            assert r['selected'] in r['state']
            r['reader']='trained_interval'
            if run.llama:r['pred']=r['pred'].split('\n',1)[0].strip()
        else:
            for j in r['state']:
                v=es[j]['new_answer']
                assert v.casefold() not in ctx.casefold()
                q=re.sub(re.escape(v),'[PARAM_SLOT]',q,flags=re.I)
            r['previous_selected']=r['selected']
            r['selected']=None
            r['reader']='source_'+k
            pp=tuple(prompt(run,v,q,ctx) for v in (['fewshot','short','original'] if k=='vote' else [k]))
            r['prompt_sha']=digest(pp)
            jobs[pp].append(r)
    pred=predict(run,[p for ps in jobs for p in ps])
    for pp,rr in jobs.items():
        answer=vote([pred[p] for p in pp])
        for r in rr:r.update(pred=answer,alternatives=[pred[p] for p in pp])
    for r in d['rows']:r['correct']=int(exact(r['pred'],r['gold']))
    d['meta']['source_reader']=k
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(d,ensure_ascii=False));tmp.replace(path)
    print('READ',m,d['doc'],len(jobs),round(torch.cuda.max_memory_allocated()/2**30,1))
def run_all(m):
    rank=int(os.environ['LOCAL_RANK'])
    run=Runner(m)
    dist.init_process_group(backend='nccl')
    (save/m).mkdir(exist_ok=True,parents=True)
    k=dev_select(run,m,rank)
    for es in load()[rank::4]:evaluate_doc(run,m,k,es)
    dist.destroy_process_group()
if __name__=='__main__':run_all(sys.argv[1])
