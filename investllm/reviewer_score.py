from pwd2l_data import *
import csv
out=Path('link/investllm/reviewer')
results=[];errors=[];groups=[]
def save(name,rows):
    with (out/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def hit(x,k):
    return exact(x[k],[x['gold']])
def category(x,k):
    pred=normalize_answer(x[k]);gold=normalize_answer(x['gold'])
    if hit(x,k):return 'correct'
    if not x['new_visible']:return 'absent'
    if exact(x[k],[x['old']]):return 'old'
    if ' '+gold+' ' in ' '+pred+' ':return 'extra'
    return 'other'
for model in ['qwen','llama']:
    data=[x for p in sorted((out/model).glob('*.json')) for x in read(p)]
    for mode,n in [('target',380),('rewrite',72),('masked',72)]:
        rr=[x for x in data if x['mode']==mode]
        assert len(rr)==len(set(x['event'] for x in rr))==n,(model,mode,len(rr))
        if mode=='target':
            for k in ['original','off']:
                counts=collections.Counter(category(x,k) for x in rr)
                errors.append(dict(model=model,method=k,**{key:counts[key] for key in ['correct','absent','old','extra','other']},both=sum(x['old_visible'] and x['new_visible'] for x in rr)))
            for g in sorted({x['group'] for x in rr}):
                z=[x for x in rr if x['group']==g];assert len(z)==76
                groups.append(dict(model=model,group=g,**{k:sum(hit(x,k) for x in z) for k in ['original','off','lora','d2l','kv']}))
        results.append(dict(model=model,mode=mode,n=n,route=sum(x['owner']==x['selected'] for x in rr),**{k:sum(hit(x,k) for x in rr) for k in ['off','lookup','lora','d2l','kv']}))
    assert {x['event']:x['selected'] for x in data if x['mode']=='masked'}=={x['event']:x['selected'] for x in data if x['mode']=='rewrite'}
for name,rows in [('summary.csv',results),('errors.csv',errors),('groups.csv',groups)]:
    save(name,rows);print((out/name).read_text())
