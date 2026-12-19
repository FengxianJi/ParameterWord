import sys
from pwd2l_5x_score import *
from pathlib import Path
save=root/'reader_examples'
refs=read(out.parent/'base5x'/'summary.json')
rag=read(base/'summary'/'test5x_summary.json')['backbones']
def baselines(label):
    r={'RAG':[rag[label]['RAG']['stats']['F'+str(j)]['mean'] for j in range(1,11)]}
    r.update({k:s['mean'] for k,s in refs[label].items()})
    return r
def structure(ctx):
    return 'background' if ctx.lstrip().startswith('Background:') else 'plain'
def stratify(dev):
    path=base.parent/'full130_train_dev_test/dataset/documents.jsonl'
    bydoc={x['doc_id']:structure(x['text']) for x in map(json.loads,path.read_text().splitlines())}
    hits={kind:{k:sum(x['hit'] for d in dev for x in d['rows'][k] if bydoc[x['doc']]==kind) for k in dev[0]['hits']} for kind in ('background','plain')}
    return {kind:max(h,key=h.get) for kind,h in hits.items()},hits
def audit(m,split=False):
    docs=[];diff=collections.Counter()
    dev=[read(save/m/f'dev{i}.json') for i in range(4)]
    k=dev[0]['chosen']
    for key,hits in dev[0]['hits'].items():
        assert sum(x['hit'] for d in dev for x in d['rows'][key])==hits
    assert all(d['chosen']==k and d['hits'][k]==max(d['hits'].values()) for d in dev)
    choices,hits=stratify(dev)
    for es in load():
        p=paths(es,m)
        if split:k=choices[structure(read(Path(es[0]['source']['path']))['text'])]
        d=read((root/'reader_structure' if split else save)/m/p.name)
        a=read(p)
        assert d['meta']['source_reader']==k and d['events']==a['events']==[e['event_id'] for e in es]
        for r,t in zip(d['rows'],a['rows'],strict=True):
            assert all(r[key]==t[key] for key in ('question','gold','metric','session','j','state','version'))
            if r['selected'] is not None:
                assert t['selected']==r['selected'] and r['reader']=='trained_interval'
                assert r['pred']==(t['pred'].split('\n',1)[0].strip() if m=='llama' else t['pred'])
            else:
                assert r['pred'] in r['alternatives']
            before=t['pred'].split('\n',1)[0].strip() if m=='llama' else t['pred']
            diff[str((int(exact(before,t['gold'])),r['correct']))]+=1
        docs.append(d)
    check(docs,m)
    z=stats(docs)
    z.update(dev={key:dev[0][key] for key in ('chosen','n','hits')},changes=dict(diff))
    if split:z.update(choices=choices,hits_by_type=hits)
    return z
if __name__=='__main__':
    new={}
    if '--before' not in sys.argv:
        new={m:audit(m) for m in models}
        (save/'summary.json').write_text(json.dumps(new,indent=2))
    structured={}
    if '--structure' in sys.argv:
        structured={m:audit(m,True) for m in models}
        (root/'reader_structure/summary.json').write_text(json.dumps(structured,indent=2))
