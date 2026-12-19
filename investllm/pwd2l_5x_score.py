from pwd2l_data import *
from pwd2l_score import score
from statistics import mean,variance
root=out/'arbs'
models={'qwen':'Qwen3.5-4B','llama':'Llama-3.1-8B'}
def paths(es,m):
    folder=m+('_train_1x' if es[0]['group']=='g1_orig' else '_train_ext')
    return root/folder/(es[0]['doc_id']+'.json')
def stats(ds):
    groups={}
    for g in sorted(set(d['group'] for d in ds)):
        docs=[d for d in ds if d['group']==g]
        assert len(docs)==15
        z=score(docs)
        assert z['den']==[456,76,228,228,76,106,76,76,76,291 if g=='g1_orig' else 304]
        groups[g]=z
    assert len(groups)==5
    cols=list(zip(*(t['pct'] for t in groups.values())))
    rr=[r for d in ds for r in d['rows']]
    controls=[r for r in rr if r['metric'] in (3,4)]
    reg=collections.Counter()
    for d in ds:
        before={(r['j'],r['session']):r['correct'] for r in d['rows'] if r['metric']==1}
        for r in d['rows']:
            if r['metric'] in (3,4) and before[r['j'],r['session']] and not r['correct']:
                reg['active' if r['selected']!=None else 'inactive']+=1
    return dict(groups=groups,mean=list(map(mean,cols)),var=list(map(variance,cols)),pooled=score(ds),control_active=sum(r['selected']!=None for r in controls),target_selected=sum(r['selected']==r['j'] for r in rr if r['metric']==2),regressions=dict(reg))
def check(ds,m):
    assert len(set(i for d in ds for i in d['events']))==380
    for d in ds:
        for r in d['rows']:
            assert r['selected'] is None or r['selected'] in r['state']
            if m=='llama':r['pred']=r['pred'].split('\n')[0].strip()
            r['correct']=int(exact(r['pred'],r['gold']))
def main():
    result={}
    for m in models:
        ds=[];diff=0
        for es in load():
            p=paths(es,m)
            if not p.exists():continue
            d=read(p);x=read(root/m/p.name)
            assert x['events']==d['events']==[e['event_id'] for e in es]
            assert d['group']==es[0]['group'] and d['meta']['rank']==8*len(es)
            fit=d['meta']['fit']
            assert fit['steps']==120 and all(math.isfinite(v) for v in fit['120']['ce'])
            for r,t,o in zip(d['rows'],x['rows'],requests(es),strict=True):
                assert all(r[k]==o[k]==t[k] for k in ('metric','session','j','question','gold','state'))
                assert r['version']==digest([r['state'],o['context']])
                diff+=int(any(r.get(k)!=t.get(k) for k in ['route','candidate','selected','version','prompt_sha']))
            ds.append(d)
        print(m,len(ds),diff)
        if len(ds)<75:continue
        check(ds,m)
        result[m]=stats(ds)
        result[m]['route_prompt_diff']=diff
        assert result[m]['groups']['g1_orig']==read(root/'trained_1x_summary.json')[m]['trained']
        print([round(x,2) for x in result[m]['mean']],result[m]['pooled']['num'])
    if len(result)==2:(root/'trained_5x_summary.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
