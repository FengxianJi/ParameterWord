"""Article-disjoint, gate-only evaluation. No gate scores enter sampling."""
from pwd2l_data import *
import random
outdir=Path('link/investllm/gate_new')
def gram(s):
 w=normalize_answer(s).split()
 return {hash(tuple(w[i:i+13])) for i in range(len(w)-12)}
def main():
 rng=random.Random(20261219)
 seen=set();prior=set()
 for ds in [base/'dataset',base.parent/'full130_train_dev_test/dataset']:
    for x in map(json.loads,open(ds/'documents.jsonl')):seen.update(gram(x['text']))
    for x in map(json.loads,open(ds/'probes.jsonl')):prior.add(normalize_answer(x['question']))
 raw=read(outdir/'raw/train-v1.1.json')['data'];rng.shuffle(raw)
 pool=sorted({x['answers'][0]['text'].strip() for a in raw for p in a['paragraphs'] for x in p['qas'] if re.fullmatch(r'[A-Za-z][A-Za-z ]{5,22}',x['answers'][0]['text'])})
 docs=[]
 for a in raw:
    text='';qs=[];used=set()
    for p in a['paragraphs']:
        t=p['context'];off=len(text);text+=t+'\n\n'
        for x in p['qas']:
            y=x['answers'][0];v=y['text'];pos=y['answer_start'];q=x['question'].strip();key=normalize_answer(q)
            if key in used or key in prior or not q.endswith('?') or not normalize_answer(v) or len(v)>40:continue
            assert t[pos:pos+len(v)]==v
            left=max(t.rfind(z,0,pos) for z in ('. ','? ','! '));left=left+2 if left>=0 else 0
            right=min([k+1 for z in ('. ','? ','! ') if (k:=t.find(z,pos+len(v)))>=0]+[len(t)])
            qs.append(dict(q=q,a=v,lo=pos+off,hi=pos+off+len(v),s=t[left:right],p=off));used.add(key)
        if len(text)>3500:break
    text=text.rstrip('\n')
    if len(text)>5100 or gram(text)&seen:continue
    qs=[x for x in qs if text.lower().count(x['a'].lower())==1]
    if len(qs)<18:continue
    edits=[]
    for j,x in enumerate(qs[:8]):
        other=[i for i,y in enumerate(qs) if i>=8 and (y['hi']<=x['lo'] or x['hi']<=y['lo'])]
        if len(other)<8:break
        # Balance distance strata, hold out two near and two far. Monitors never use held questions.
        other.sort(key=lambda i:abs(qs[i]['lo']-x['lo']))
        near=other[:len(other)//2];far=other[len(other)//2:]
        rng.shuffle(near);rng.shuffle(far)
        h=near[:2]+far[:2];avail=near[2:]+far[2:]
        fixed=[near[2],far[2]]
        critical=sorted(avail,key=lambda i:(qs[i]['s']!=x['s'],qs[i]['p']!=x['p'],abs(qs[i]['lo']-x['lo'])))[:2]
        new=rng.choice(pool)
        while new.lower() in (text+' '+str(qs)).lower() or not new.strip():new=rng.choice(pool)
        edits.append(dict(j=j,new=new,held=h,fixed=fixed,near=critical,scope=any(max(x['lo'],y['lo'])<min(x['hi'],y['hi']) and (x['lo'],x['hi'])!=(y['lo'],y['hi']) for y in qs[:8])))
    if len(edits)!=8:continue
    docs.append(dict(title=a['title'],text=text,qs=qs,edits=edits))
    prior.update(used);seen.update(gram(text))
    if len(docs)==48:break
 assert len(docs)==48
 fn=outdir/'articles.json'
 payload=json.dumps(docs,ensure_ascii=False)
 assert not fn.exists() or fn.read_text()==payload
 fn.write_text(payload)
 manifest=outdir/'frozen.sha256'
 files=[fn,Path(__file__),Path(__file__).with_name('gate_fresh.py'),Path(__file__).with_name('gate_fresh_pair.py')]
 from os.path import relpath
 lock=''.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+relpath(f)+'\n' for f in files)
 if manifest.exists() and manifest.read_text()!=lock:
    raise ValueError("Use a new workspace for a changed protocol")
 manifest.write_text(lock)
 print(len(docs),digest(docs),sum(e['scope'] for d in docs for e in d['edits']))
if __name__=='__main__':main()
