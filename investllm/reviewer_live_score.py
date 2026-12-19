from pwd2l_data import *
import csv
o=Path('link/investllm/reviewer')
records=[]
for m in ['qwen','llama']:
    for k in ['pw-lora','pw-lora-d2l-train','pw-kv']:
        live=[read(o/'live'/m/f'{k}_{i}.json') for i in range(2)]
        assert all(r['ok'] and r['stale'] and r['conflict'] and (r.get('rollback') if r['decision']=='accepted' else r['unchanged']) for r in live)
        ps=[read(o/'policies'/m/f'{i}-{k}.json') for i in range(6)]
        assert all(r['ok'] for r in ps)
        def lost(p):return exact(p['off'],[p['answer']]) and not exact(p['on'],[p['answer']])
        for r in ps:
            assert any(map(lost,r['probes']))==(r['decision']=='rejected')
        scores={f+'_'+s:sum(exact(r[f][s],[r['answer']]) for r in ps) for f in ['registered','rewrite'] for s in ['base','active']}
        records.append(dict(model=m,writer=k,stale=2,scope=2,live_pass=sum(r['decision']=='accepted' for r in live),**scores,
           eligible=sum(exact(p['off'],[p['answer']]) for r in ps for p in r['probes']),policy_pass=sum(r['decision']=='accepted' for r in ps)))
with (o/'studio.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
print((o/'studio.csv').read_text())
