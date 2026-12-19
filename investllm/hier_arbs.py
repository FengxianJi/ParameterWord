"""Frozen read-time experiments. Only predicted text is used for evidence."""
import collections, json, re, torch, random, hashlib
from pathlib import Path
import hier_cards as h, hier_fit as f
from hier_questions import pairs
root=Path('link/investllm/rank128')
dest=Path('link/investllm/arbs_read')
dest.mkdir(exist_ok=True)
def read(p):return json.loads(p.read_text())
def verify(a,b):
    return h.chat("Would a precise answer to the first question also answer the second, without any further facts? Check entity, time, condition and requested attribute. Paraphrases count as Yes. Reply Yes or No only.\nFirst: "+a+"\nSecond: "+b)
def choice(q,a,b,ctx):
    return f.prompt(('Knowledge records:\n'+ctx+'\n\n' if ctx else '')+q+'\nA. '+a+'\nB. '+b+'\nAnswer only A or B.')
@torch.no_grad()
def scores(ps,labels):
    ids=[f.ids(x)[0] for x in labels]
    assert all(len(f.ids(x))==1 for x in labels)
    result=[]
    for j in range(0,len(ps),24):
        x=h.tok(ps[j:j+24],padding=True,add_special_tokens=False,return_tensors='pt').to('cuda')
        y=h.model(input_ids=x.input_ids,attention_mask=x.attention_mask,logits_to_keep=1,use_cache=False).logits[:,-1].float()
        result.extend((y[:,ids[0]]-y[:,ids[1]]).tolist())
    return result
def stress():
    cases=[]
    # Crossed interventions: swapping either paragraph alone must flip the answer.
    rng=random.Random(4910)
    for j in range(20):
        u,v=rng.sample(['amber','silver','blue','purple','red','green'],2)
        a,b=rng.sample(['Juno','Alto','Riva','Kiro','Nova','Daro'],2)
        c,d=rng.sample(['T17','P20','B74','N31','K66','G45'],2)
        for flip in [0,1]:
            for swap in [0,1]:
                m,n=(d,c) if flip else (c,d)
                p,r=(v,u) if swap else (u,v)
                left=f'Under the local dispatch rule, {u} tickets must go to dock {m}, and {v} tickets must go to dock {n}.'
                right=f'The clerk printed a {p} ticket for {a} and a {r} ticket for {b}.'
                cases.append((f's{j}.{flip}{swap}',f'Which dock should {a} go to?',c,d,left,right,int(flip!=swap)))
    return cases
@torch.no_grad()
def run(rank):
    fact=[];cases=[]
    for i in range(100+rank,130,4):
        directory=root/str(i)
        logs=read(directory/'eval.json')
        # Cached greedy reads from the sparse LoRA only. No gold tokens passed.
        mem=collections.defaultdict(list)
        for x in logs:
            if x['task']=='q' and x['method']=='top1':
                mem[x['first']].append(x['q']+' '+x['pred'])
        summary=next(x['pred'] for x in logs if x['task']=='summary' and x['method']=='G')
        def recall(slot):
            return '\n'.join(mem[slot])
        def gather(slot):
            order=sorted(mem,key=lambda j:(abs(slot-j),j))
            return '\n'.join(recall(k) for k in order)
        for x in read(directory/'fallback.json'):
            fact.append(dict(i=i,q=x['q'],key=x['key'],context=summary+'\n'+gather(x['first'])))
        if 110<=i<120:
            l,r=read(h.root/'cards'/f'{i}.json')['paragraphs']
            for j,(q,a,b) in enumerate(pairs[i-110]):
                s=next(x['first'] for x in logs if x['task']=='cross' and x['q']==q)
                ctx=dict(none='',one=recall(s),facts=gather(s),globalOnly=summary,combined=summary+'\n'+gather(s),left=l,right=r,both=l+'\n'+r)
                cases.append((f'{i}.{j}',q,a,b,ctx,0))
    for k,q,a,b,l,r,idx in stress()[rank*20:(rank+1)*20]:
        cases.append((k,q,a,b,dict(left=l,right=r,both=l+'\n'+r),idx))
    v=scores([verify(a,b) for x in fact for a,b in [(x['q'],x['key']),(x['key'],x['q'])]],['Yes','No'])
    for j,x in enumerate(fact):x['forward'],x['reverse']=v[2*j:2*j+2]
    for j in range(0,len(fact),24):
        group=fact[j:j+24]
        prompts=[f.prompt('Knowledge records:\n'+x.pop('context')+'\n\n'+x['q']) for x in group]
        for x,y in zip(group,h.generate(prompts,24)):x['memory']=y
    print('verify',rank,len(fact))
    ps=[];tags=[]
    for k,q,a,b,contexts,idx in cases:
        for name,ctx in contexts.items():
            ps.extend([choice(q,a,b,ctx),choice(q,b,a,ctx)])
            tags.append(dict(case=k,method=name,idx=idx))
    vs=scores(ps,['A','B'])
    for j,x in enumerate(tags):x['margin']=(vs[2*j]-vs[2*j+1])/2
    # Extract the required premises before presenting answer candidates.
    notes=[]
    for k,q,a,b,contexts,idx in cases:
        if k.startswith('s'):continue
        for name in ['combined','both']:
            notes.append(dict(case=k,method=name+'Plan',idx=idx,q=q,a=a,b=b,ctx=contexts[name]))
    prompts=[h.chat('Use only the records below. Identify the applicable rule, then the relevant facts in the situation. Apply the rule, calculating if needed. Give a short deduction in under 55 words.\n'+x['ctx']+'\nQuestion: '+x['q']) for x in notes]
    answers=h.generate(prompts,96)
    ps=[]
    for x,n in zip(notes,answers):
        x['note']=n;ctx=x.pop('ctx')+'\nProposed deduction: '+n
        ps.extend([choice(x['q'],x['a'],x['b'],ctx),choice(x['q'],x['b'],x['a'],ctx)])
    vs=scores(ps,['A','B'])
    for j,x in enumerate(notes):x['margin']=(vs[2*j]-vs[2*j+1])/2
    (dest/f'{rank}.json').write_text(json.dumps(dict(facts=fact,choices=tags+notes),ensure_ascii=False))
    print('done',rank,len(tags),len(notes))
if __name__=='__main__':run(h.setup())
