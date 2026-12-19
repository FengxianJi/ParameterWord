"""Compile the document write set. The rephraser sees questions only."""
import hier_cards as h
from pathlib import Path
import json,re,collections
root=Path('link/investllm/rank128')
def norm(t):return ' '.join(t.lower().split())
def prepare():
    index={d['doc_id']:i for i,d in enumerate(h.docs) if i>=100}
    data={i:{} for i in index.values()}
    for x,k in zip(h.read('probes'),h.read('kv_normalized_probes')):
        assert x['source_probe_id']==k['probe_id']
        i=index.get(k['doc_id'])
        if i is None:continue
        q=x['question']
        if i==110 and q=='How many Gigabytes did he store to the database?':continue
        r=data[i].setdefault(q,dict(q=q,a=x['expected_answers'][0],s=k['metadata']['source_sentence'],events=[]))
        assert r['a']==x['expected_answers'][0] and r['s']
        if x['kind']=='target':r['events'].append(x['event_id'])
    return {i:list(v.values()) for i,v in data.items()}
if __name__=='__main__':
    data=prepare()
    rank=h.setup()
    group=list(data)[rank::4]
    group=[i for i in group if not (root/"data"/f"{i}.json").exists()]
    rows=[x for i in group for x in data[i]]
    prompts=[h.chat('Rewrite the following question in different English words. Preserve exactly its meaning, names, constraints and specificity. Do not answer. Output only a single question.\n'+x['q']) for x in rows]
    for j in range(0,len(rows),48):
        for x,s in zip(rows[j:j+48],h.generate(prompts[j:j+48],64)):
            x['rewrite']=s.strip('" ')
    for i in group:
        (root/'data'/f'{i}.json').write_text(json.dumps(data[i],ensure_ascii=False,indent=2))
        print(i,len(data[i]))
