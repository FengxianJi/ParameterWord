from pwd2l_score import score
from pwd2l_data import *
from statistics import mean,variance,stdev
dest=out.parent/'base5x'
methods=['RAG + CoW','Static LoRA','Doc-to-LoRA','Doc-to-LoRA + CoW']
names={'qwen':'Qwen3.5-4B','llama':'Llama-3.1-8B'}
def collect():
    docs=load()
    res={}; lines=['# Five-group baseline evaluation','']
    for mode,label in names.items():
        res[label]={}
        store={m:collections.defaultdict(list) for m in methods}
        for es in docs:
            name=es[0]['doc_id'];g=es[0]['group']
            oracle=requests(es)
            for static in (False,True):
                p=dest/(('static_' if static else '')+mode)/(name+'.json')
                if not p.exists():continue
                obj=read(p)
                assert obj['group']==g and obj['model']==mode and obj['events']==[e['event_id'] for e in es]
                if static:
                    assert len(obj['loss'])==120 and all(map(math.isfinite,obj['loss']))
                    assert p.with_suffix('.safetensors').exists()
                for m in methods:
                    if static!=(m=='Static LoRA'):continue
                    rr=[r for r in obj['rows'] if r['method']==m]
                    for r,o in zip(rr,[x for x in oracle if not static or x['metric']==1],strict=True):
                        assert all(r[k]==o[k] for k in ['metric','session','j','gold','question'])
                        assert r['correct']==int(exact(r['pred'],r['gold']))
                        if not static:
                            override=m=='Doc-to-LoRA' and r['metric'] in (7,8,9)
                            assert r['state']==o['state']
                            assert r['served']==(list(range(len(es))) if override else o['state'])
                    store[m][g].append(dict(rows=rr,events=obj['events']))
        for m,groups in store.items():
            print(label,m,sum(map(len,groups.values())))
            if len(groups)!=5 or any(len(v)!=15 for v in groups.values()):continue
            s={}; static=m=='Static LoRA'
            lines.extend(['## '+label+' · '+m,'','|Group|'+'|'.join('F'+str(j) for j in range(1,11))+'|','|---|'+'---:|'*10])
            def add(k,v):
                lines.append('|'+k+'|'+'|'.join(f'{x:.2f}' for x in v)+'|'+('N/A|'*4+'U|'*5 if static else ''))
            for g,ds in sorted(groups.items()):
                if static:
                    c=[r['correct'] for d in ds for r in d['rows']]
                    assert len(c)==456
                    z=dict(num=[sum(c)],den=[len(c)],pct=[100*mean(c)])
                else:
                    z=score(ds)
                    assert z['den']==[456,76,228,228,76,106,76,76,76,291 if g=='g1_orig' else 304]
                s[g]=z;add(g,z['pct'])
            cols=list(zip(*(v['pct'] for v in s.values())))
            for fn,n in [(mean,'Mean'),(stdev,'Standard deviation'),(variance,'Variance')]:
                s[fn.__name__]=list(map(fn,cols));add(n,s[fn.__name__])
            print(lines[-3])
            s['masked_reads']=sum(r.get('residual_mask',False) for v in groups.values() for d in v for r in d['rows'])
            lines.append("")
            res[label][m]=s
        if 'Doc-to-LoRA' in res[label]:
            for g in store[methods[2]]:
                for a,b in zip(store[methods[2]][g],store[methods[3]][g],strict=True):
                    for x,y in zip(a['rows'],b['rows'],strict=True):
                        if x['metric'] not in (7,8,9):assert x['pred']==y['pred'] and x['version']==y['version']
    if not all(len(z)==4 for z in res.values()):return
    (dest/'summary.json').write_text(json.dumps(res,indent=2))
    (dest/'report.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':collect()
