from hier_arbs import *
def memory(i):
    data=read(root/str(i)/'eval.json')
    slots=collections.defaultdict(list)
    for x in data:
        if x['task']=='q' and x['method']=='top1':slots[x['first']].append(x['q']+' '+x['pred'])
    return {j:'\n'.join(t) for j,t in slots.items()},next(x['pred'] for x in data if x['task']=='summary' and x['method']=='G')
def plan(q,ctx):
    return h.chat('Use only the records below. Identify the applicable rule, then the relevant facts in the situation. Apply the rule, calculating if needed. Give a short deduction in under 55 words.\n'+ctx+'\nQuestion: '+q)
@torch.no_grad()
def run_controls(rank):
    jobs=[]
    for i in range(110+rank,120,4):
        data=read(root/str(i)/'eval.json')
        mem,g=memory(i)
        w,wg=memory(110+(i-110+3)%10)
        for j,(q,a,b) in enumerate(pairs[i-110]):
            slot=next(x['first'] for x in data if x['task']=='cross' and x['q']==q)
            second=next(k for x in data if x['task']=='cross' and x['q']==q and x['method']=='top2' for k,v in enumerate(x['g']) if v and k!=slot)
            ctx={'noPlanEvidence':'','wrongPlan':wg+'\n'+'\n'.join(w.values()),'onePlan':mem[slot],'globalPlan':g,
                 'twoPlan':mem[slot]+'\n'+mem[second],'globalTwoPlan':g+'\n'+mem[slot]+'\n'+mem[second],
                 'factsPlan':'\n'.join(mem[k] for k in sorted(mem,key=lambda j:(abs(slot-j),j)))}
            for m,t in ctx.items():jobs.append(dict(case=f'{i}.{j}',method=m,q=q,a=a,b=b,ctx=t,idx=0))
    for j in range(0,len(jobs),24):
        batch=jobs[j:j+24]
        for x,n in zip(batch,h.generate([plan(x['q'],x['ctx']) for x in batch],96)):x['note']=n
    ps=[]
    for x in jobs:
        ctx=x.pop('ctx')+'\nProposed deduction: '+x['note']
        ps.extend([choice(x['q'],x['a'],x['b'],ctx),choice(x['q'],x['b'],x['a'],ctx)])
    vs=scores(ps,['A','B'])
    for j,x in enumerate(jobs):x['margin']=(vs[2*j]-vs[2*j+1])/2
    (dest/f'ctrl{rank}.json').write_text(json.dumps(jobs,ensure_ascii=False))
    print(rank,len(jobs))
if __name__=='__main__':run_controls(h.setup())
