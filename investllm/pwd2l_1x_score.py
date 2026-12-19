from pwd2l_score import score
from pwd2l_data import *
from statistics import mean
root=out/'arbs'
def main():
    data=[es for es in load() if es[0]['group']=='g1_orig']
    summary={}
    for m,label in [('qwen','Qwen3.5-4B'),('llama','Llama-3.1-8B')]:
        base=[];fresh=[];wrong=[];delta=0;ces=[[],[]]
        for es in data:
            name=es[0]['doc_id']
            p=root/(m+'_train_1x')/(name+'.json')
            if not p.exists():continue
            x=read(root/m/p.name);y=read(p)
            assert y['group']=='g1_orig' and x['events']==y['events']==[e['event_id'] for e in es]
            assert y['meta']['rank']==8*len(es) and y['meta']['router']=='ARBS-source'
            h=y['meta']['fit']
            assert h['steps']==120
            for a,k in zip(ces,('1','120')):a.extend(h[k]['ce'])
            for r,t,o in zip(x['rows'],y['rows'],requests(es),strict=True):
                assert all(r[k]==t[k]==o[k] for k in ['metric','j','question','gold','session','state'])
                assert t['version']==digest([o['state'],o['context']])
                assert t['selected'] is None or t['selected'] in o['state']
                delta+=int(any(r.get(k)!=t.get(k) for k in ['route','candidate','selected','version','prompt_sha']))
                for a in (r,t):
                    if m=='llama':a['pred']=a['pred'].split('\n')[0].strip()
                    a['correct']=int(exact(a['pred'],a['gold']))
                if t['metric']==2 and not t['correct']:wrong.append(dict(doc=name,q=t['question'],pred=t['pred'],gold=t['gold']))
            base.append(x);fresh.append(y)
        print(m,len(fresh))
        if not fresh:continue
        print(score(fresh)['num'],score(fresh)['den'])
        if len(fresh)!=15:continue
        a=score(base);b=score(fresh)
        assert b['den']==[456,76,228,228,76,106,76,76,76,291]
        assert b['den']==a['den'] and all(len(v)==76 and all(map(math.isfinite,v)) for v in ces)
        rr=[r for d in fresh for r in d['rows']]
        targets=[r for r in rr if r['metric']==2]
        tc=sum(r['selected']==r['j'] for r in targets)
        controls=[r for r in rr if r['metric'] in (3,4)]
        active=sum(r['selected'] is not None for r in controls)
        losses=collections.Counter();unsafe=set();miss=set()
        for d in fresh:
            pre={(r['j'],r['session']):r['correct'] for r in d['rows'] if r['metric']==1}
            for r in d['rows']:
                if r['metric']==2 and not r['correct']:miss.add((d['doc'],r['j']))
                if r['metric'] in (3,4) and pre[r['j'],r['session']] and not r['correct']:
                    losses['active' if r['selected'] is not None else 'inactive']+=1
                    unsafe.add((d['doc'],r['j']))
        assert len(unsafe|miss)==b['num'][4]
        print('route differences',delta,'active controls',active,'losses',losses,'wrong count',len(wrong))
        summary[m]=dict(direct=a,trained=b,ce=list(map(mean,ces)),route_or_prompt_differences=delta,target_selected=tc,control_active=active,regressions=dict(losses),control_failure_events=len(unsafe),target_errors=wrong)
    if len(summary)!=2:
        raise ValueError("Incomplete first-group predictions")
    (root/'trained_1x_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
