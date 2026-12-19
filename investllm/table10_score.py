from pathlib import Path
import csv,json,sys,collections
sys.path.insert(0,'03_demo_system/parameterword_arch/shared')
cases=json.loads(Path('data/studio/cases.json').read_text())
from text_utils import exact
out=Path('link/investllm/studio_table10')
kinds=['pw-lora','pw-lora-d2l-train','pw-kv']
def score():
    stats=[];errors=[];sids=set()
    recorded='--recorded' in sys.argv
    if recorded:
        if '--audit' in sys.argv: raise ValueError('Disk audit needs the local session files')
        records=json.loads(Path('data/studio/outcomes.json').read_text())
        lookup={(r['model'],r['kind'],r['group'],r['case']):r for r in records}
        assert len(lookup)==len(records)==288
    for model in ['qwen','llama']:
        for kind in kinds:
            rows=[]
            for g,i,c in cases:
                f=out/model/f'{g}-{i}-{kind}.json'
                if recorded:
                    key=(model,kind,g,i)
                    d=dict(lookup[key],sid=key)
                else:
                    if not f.exists():continue
                    d=json.loads(f.read_text())
                if not d.get('ok'):
                    errors.append((f.name,d['error'].splitlines()[-1][:100]));continue
                q,fmt,a,b,pairs,*other=c
                assert (d['model'],d['kind'],d['case'],d['group'],d['answer'],d['text'],d['question'])==(model,kind,i,g,b,fmt.format(b),q)
                assert d['sid'] not in sids
                sids.add(d['sid'])
                assert d['stale'] and d['conflict'] and (d['rollback'] if d['decision']=='accepted' else d['unchanged'])
                if d['decision']!='target_failed':
                    assert [(p['question'],p['answer']) for p in d['probes']]==list(map(tuple,pairs))
                    for p in d['probes']:
                        p['eligible']=exact(p['off'],[p['answer']])
                        p['regressed']=p['eligible'] and not exact(p['on'],[p['answer']])
                    assert (d['decision']=='regression')==any(p['regressed'] for p in d['probes'])
                if '--audit' in sys.argv:
                    folder=f.parent/'sessions'/d['sid']
                    catalog=json.loads((folder/'catalog/head.json').read_text())['payload']
                    v=catalog['versions']
                    assert catalog['model_namespace']==model+'/'+kind
                    if d['decision']=='accepted':
                        assert catalog['head']=='v3' and v['v1']['mapping']==v['v3']['mapping']!=v['v2']['mapping']
                        assert v['v2']['parent']=='v1' and v['v3']['parent']=='v2'
                    else:assert catalog['head']=='v1' and 'v2' not in v
                    import hashlib
                    files={p.stem:p for p in folder.glob('*.safetensors')}
                    assert files.keys()==catalog['blocks'].keys()
                    for bid,path in files.items():
                        assert hashlib.sha256(path.read_bytes()).hexdigest()==catalog['blocks'][bid]['sha256']
                rows.append(d)
            def count(g,decision):return sum(d['group']==g and d['decision']==decision for d in rows)
            num=[d for d in rows if d['group']=='numeric' and d['decision']!='target_failed']
            probes=[p for d in num for p in d['probes']]
            stats.append(dict(model=model,kind=kind,n=len(rows),demo=count('demo','accepted'),demo_fail=count('demo','target_failed'),measured=len(num),**{x+'_'+y:sum(exact(d[x][y],[d['answer']]) for d in num) for x in ['registered','rewrite'] for y in ['base','active']},eligible=sum(p['eligible'] for p in probes),lost=sum(p['regressed'] for p in probes),published=count('numeric','accepted'),target_fail=count('numeric','target_failed')))
    if errors: print('errors',len(errors),collections.Counter(x[1] for x in errors).most_common(4))
    print(len(sids),'of 288 complete')
    if len(sids)!=288:raise ValueError('Incomplete run')
    if not recorded:
        with (out/'scores.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=stats[0]);w.writeheader();w.writerows(stats)
    return stats
if __name__=='__main__':
    rows=score()
    print(*rows[0])
    for r in rows:print(*r.values())
