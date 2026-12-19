from pwd2l_reader_score import *
dst=out.parent/'pw_guard'
soft=dst/'soft'
keys=['lora','d2l','kv']
def main():
    docs=load()
    summary={}
    agree='--agree' in sys.argv
    for m,label in models.items():
        bs=baselines(label)
        best=[(min if i==4 else max)(v[i] for v in bs.values() if i<len(v)) for i in range(10)]
        summary[m]={}
        for kind,folder in zip(keys,[dst/m/'lora',root/'reader_structure'/m,dst/m/('anchored' if m=='qwen' else 'aligned')]):
            ds=[]
            changes=collections.Counter()
            for es in docs:
                p=paths(es,m).name
                f=soft/m/kind/p
                if not f.exists():continue
                d=read(f);old=read(folder/p)
                assert d['events']==old['events']==[e['event_id'] for e in es]
                assert d['mix']['alpha']==.1
                for x,y in zip(d['rows'],old['rows'],strict=True):
                    assert all(x[k]==y[k] for k in ('version','j','session','metric','question','gold','state','prompt_sha'))
                    if y['state'] and y['selected'] is None:
                        assert x['reader']=='mixed' and x['selected'] in y['state']
                        if agree and x['candidate']!=x['selected']:
                            x.clear();x.update(y)
                            continue
                        changes['reads']+=1
                        changes['changed']+=x['pred']!=y['pred']
                    else:assert x==y
                    assert exact(x['pred'],x['gold'])==x['correct']
                ds.append(d)
            if len(ds)<75:
                print(m,kind,len(ds),dict(changes));continue
            check(ds,m)
            z=stats(ds)
            assert (agree or z['control_active']==2280) and z['target_selected']==380
            z['changes']=dict(changes)
            z['gain']=[(v-b)*(-1 if j==4 else 1) for j,(v,b) in enumerate(zip(z['mean'],best))]
            print(m,kind,[round(x,2) for x in z['mean']],dict(changes),[j+1 for j,g in enumerate(z['gain']) if g<=0])
            summary[m][kind]=z
    if all(len(v)==3 for v in summary.values()):(soft/('agreement.json' if agree else 'summary.json')).write_text(json.dumps(summary,indent=2))
if __name__=='__main__':main()
