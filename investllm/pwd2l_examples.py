"""Alternative source reader using only demonstrations from the train partition."""
import pwd2l_reader as r
from pwd2l_reader import *
from functools import lru_cache
prior=r.save
r.save=root/'reader_examples'
@lru_cache(maxsize=1)
def pool():
    path=base.parent/'full130_train_dev_test/dataset'
    items=lambda k:map(json.loads,open(path/(k+'.jsonl')))
    train={e['event_id']:e['doc_id'] for e in items('events') if e['split']=='train'}
    docs={d['doc_id']:d['text'] for d in items('documents')}
    assert not {digest(docs[k]) for k in train.values()} & {digest(d['text']) for d in rows('documents')}
    data={}
    for q,k in zip(items('probes'),items('kv_normalized_probes'),strict=True):
        if q['event_id'] not in train:continue
        assert train[q['event_id']]==k['doc_id'] and k['probe_id']==q['source_probe_id']
        ask=q['question'];s=' '.join(k['metadata']['source_sentence'].split());y=q['expected_answers'][0]
        if not (30<len(s)<260 and 0<len(y)<60 and ask.isascii() and y.lower() in s.lower()):continue
        data.setdefault(ask,(s,y))
    return [(q,s,y,set(words(q)),words(q)[:2]) for q,(s,y) in data.items()]
@lru_cache(maxsize=2000)
def examples(q):
    ts=words(q); bag=set(ts)
    def rank(x):
        return len(bag & x[3])/math.sqrt(max(1,len(bag)*len(x[3])))+.35*(x[4]==ts[:2])
    unique=set();pairs=[]
    for a,s,y,_,_ in sorted(pool(),key=rank,reverse=True):
        if a==q or s in unique:continue
        unique.add(s);pairs.append(f'Passage: {s}\nQuestion: {a}\nAnswer: {y}\n\n')
        if len(pairs)==4:break
    return ''.join(reversed(pairs))
def demo_prompt(run,k,q,ctx):
    prefix=examples(q)
    text=prefix+'Passage: '+ctx+'\nQuestion: '+q+'\nAnswer:'
    rule='Read the passage carefully. Respond with the exact words from the passage that answer the question, matching the examples. Include the complete answer phrase but no explanation.'
    if k=='demo_raw' or run.llama:
        return (run.tok.bos_token or '')+('' if k=='demo_raw' else rule+'\n\n')+text
    return run.tok.apply_chat_template([dict(role='system',content=rule),dict(role='user',content=text)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
def run_it(m):
    rank=int(os.environ['LOCAL_RANK'])
    run=Runner(m)
    (r.save/m).mkdir(exist_ok=True,parents=True)
    d=read(prior/m/f'dev{rank}.json')
    part=devset(run)[rank::4]
    dist.init_process_group(backend='gloo')
    for k in ['demo','demo_raw']:
        ps=[demo_prompt(run,k,x['q'],x['ctx']) for x in part]
        ans=predict(run,ps)
        rr=[dict(doc=x['name'],q=x['q'],pred=ans[p],hit=int(exact(ans[p],x['gold']))) for x,p in zip(part,ps)]
        d['rows'][k]=rr
        z=torch.tensor([sum(x['hit'] for x in rr)])
        dist.all_reduce(z)
        d['hits'][k]=int(z.item())
    d['chosen']=choice=max(d['hits'],key=d['hits'].get)
    (r.save/m/f'dev{rank}.json').write_text(json.dumps(d))
    print('DEV',m,rank,d['hits'],choice,'train examples',len(pool()))
    dist.destroy_process_group()
    r.prompt=demo_prompt
    for es in load()[rank::4]:
        p=paths(es,m)
        if choice in ['demo','demo_raw']:evaluate_doc(run,m,choice,es)
        else:
            tgt=r.save/m/p.name
            if not tgt.exists():tgt.symlink_to((prior/m/p.name).resolve(strict=True))
if __name__=='__main__':run_it(sys.argv[1])
