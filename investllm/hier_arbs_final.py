"""ARBS: verified single-slot read, evidence expansion and optional source fallback."""
import os,argparse,hashlib,re
os.environ.setdefault('LOCAL_RANK','0')
from hier_arbs_control import plan
from hier_arbs import h,f,root,read,scores,verify,choice,torch,json,pairs
from hier_rankeval import routes,load_file
from hier_rankread import text_context
out=root.parent/'arbs_release'
out.mkdir(exist_ok=True)
def speculate(q,record):
    return h.chat('Is any further reasoning or evidence needed to answer the question? Reply No if the passage explicitly states the requested answer, even if you need to locate it. Reply Yes if the passage lacks the answer, or you must infer, compare, compute, or apply a rule to a new situation. Output only Yes or No.\nPassage: '+record+'\nQuestion: '+q)
def whole(q):
    return bool(re.search(r'\b(summari[sz]e|give an overview of|main topic of the (document|article)|overall theme of the (document|article))\b',q,re.I))
def identity(i):
    p=root/str(i)
    return hashlib.sha256((p/'sparse.safetensors').read_bytes()+(p/'manifest.json').read_bytes()+h.docs[i]['text'].encode()).hexdigest()
def generate(ps,n=24):
    return [a for j in range(0,len(ps),24) for a in h.generate(ps[j:j+24],n)]
@torch.no_grad()
def build(indices):
    # Cold cache writes use only keys and their owning slice, never reference answers.
    todo=[];cache={}
    for i in indices:
        p=out/f'{i}.cache.json';sig=identity(i)
        if p.exists() and read(p)['hash']==sig:continue
        d=read(root/str(i)/'manifest.json')
        cache[i]=dict(hash=sig,entries=[])
        todo.extend((i,r['slot'],r['q']) for r in d['rows']+[d['globalrow']])
    if not todo:return
    ws={i:load_file(str(root/str(i)/'sparse.safetensors'),device='cuda:'+str(torch.cuda.current_device())) for i in cache}
    for global_ in [False,True]:
        rows=[r for r in todo if (r[1]==0)==global_]
        for j in range(0,len(rows),48):
            b=rows[j:j+48]
            f.active={k:torch.stack([ws[i][k].split(32,0 if k.endswith('a') else 1)[s] for i,s,q in b]) for k in ws[b[0][0]]}
            try:answers=h.generate([f.prompt(q) for i,s,q in b],120 if global_ else 24)
            finally:f.active=None
            for (i,s,q),a in zip(b,answers):cache[i]['entries'].append(dict(slot=s,q=q,pred=a))
    for i,c in cache.items():
        p=out/f'{i}.cache.json';t=p.with_suffix(f'.{os.getpid()}.tmp')
        t.write_text(json.dumps(c,ensure_ascii=False));t.replace(p)
def schedule(i,qs):
    cache=read(out/f'{i}.cache.json')
    if cache['hash']!=identity(i):raise ValueError('stale cache')
    rows=cache['entries']
    keys=[x for x in rows if x['slot']]
    d=dict(rows=keys,links=read(root/str(i)/'manifest.json')['links'])
    rt=routes(d,qs)
    ps=[];decisions=[]
    for q,r in zip(qs,rt):
        key=r['key']
        item=dict(i=i,q=q,key=key,slot=r['first'])
        if whole(q):item['route']='global'
        elif q==key:item['route']='direct'
        else:ps.extend([verify(q,key),verify(key,q)])
        decisions.append(item)
    v=iter(scores(ps,['Yes','No']))
    pending=[]
    for x in decisions:
        if 'route' in x:continue
        x['verify']=[next(v),next(v)]
        if min(x['verify'])>0:x['route']='direct'
        else:pending.append(x)
    # The source-free path can expand on any miss without querying raw text.
    for x in pending:x['route']='compose'
    return decisions
def source_schedule(decisions):
    decisions=[x.copy() for x in decisions]
    pending=[x for x in decisions if x['route']=='compose']
    ps=[speculate(x['q'],text_context(h.docs[x['i']]['text'],x['q'])) for x in pending]
    from hier_arbs_question_only import speculate as complexity
    margins=scores([complexity(x['q']) for x in pending],['Yes','No'])
    for x,val,c in zip(pending,scores(ps,['Yes','No']),margins):
        x['need']=val;x['complexity']=c;x['route']='compose' if c+0.5*val>=-2 else 'fallback'
    return decisions
def context(x,source):
    i=x['i'];q=x['q'];mode=x['route']
    rows=read(out/f'{i}.cache.json')['entries']
    summary=next(r['pred'] for r in rows if not r['slot'])
    if mode=='global':return summary
    if mode=='direct':return next(r['pred'] for r in rows if r['q']==x['key'])
    if source:
        doc=h.docs[i]['text']
        if mode=='fallback':return text_context(doc,q)
        if len(f.ids(doc))<=1024:return doc
        local=text_context(doc,q)
        pos=doc.find(local)
        if pos<0:return local
        return h.tok.decode(f.ids(doc[:pos])[-400:]+f.ids(doc[pos:])[:624])
    local=[r for r in rows if r['slot']]
    local.sort(key=lambda r:(abs(r['slot']-x['slot']),r['slot']))
    return summary+'\n'+'\n'.join(r['q']+' '+r['pred'] for r in local)
@torch.no_grad()
def respond(decisions,options,source):
    # Options are supplied only after routing. A match is a direct prediction for free QA.
    ctx=[context(x,source) for x in decisions]
    comp=[j for j,x in enumerate(decisions) if x['route']=='compose']
    for j,n in zip(comp,generate([plan(decisions[j]['q'],ctx[j]) for j in comp],96)):
        ctx[j]+='\nProposed deduction: '+n
    result=ctx.copy()
    free=[j for j,x in enumerate(decisions) if not options[j] and x['route'] in ('fallback','compose')]
    for j,a in zip(free,generate([f.prompt('Knowledge records:\n'+ctx[j]+'\n\n'+decisions[j]['q']) for j in free])):result[j]=a
    mc=[j for j,v in enumerate(options) if v]
    ps=[]
    for j in mc:
        a,b=options[j]
        ps.extend([choice(decisions[j]['q'],u,v,ctx[j]) for u,v in [(a,b),(b,a)]])
    diffs=scores(ps,['A','B'])
    for z,j in enumerate(mc):result[j]=(diffs[2*z]-diffs[2*z+1])/2
    return result
def evaluate(ids,rank):
    bad={(i,q) for i,q,*_ in read(root/'excluded.json')}
    decisions=[];labels=[]
    for i in ids:
        d=read(root/str(i)/'manifest.json')
        rows=[('rewrite',x['rewrite'],x['a'],None) for x in d['rows'] if (i,x['q']) not in bad]
        rows+=[('held',d['held']['q'],d['held']['a'],None),('summary','Summarize the document.',d['globalrow']['a'],None)]
        if 110<=i<120:rows+=[('cross',q,a,[a,b]) for q,a,b in pairs[i-110]]
        decisions.extend(schedule(i,[q for t,q,a,b in rows]));labels+=rows
    print('routed',rank,len(decisions))
    for x,r in zip(decisions,respond(decisions,[l[3] for l in labels],False)):
        x['closed']=r;x['closed_route']=x['route']
    decisions=source_schedule(decisions)
    for x,r in zip(decisions,respond(decisions,[l[3] for l in labels],True)):x['hybrid']=r
    for x,(t,q,a,o) in zip(decisions,labels):x.update(task=t,gold=a)
    (out/f'run{rank}.json').write_text(json.dumps(decisions,ensure_ascii=False,indent=2))
    print('complete',rank)
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--doc',type=int,choices=range(100,130))
    cli.add_argument('--question')
    cli.add_argument('--choices',nargs=2)
    cli.add_argument('--source',action='store_true')
    args=cli.parse_args()
    rank=h.setup();f.init()
    if args.doc is None:
        ids=list(range(100+rank,130,4));build(ids);evaluate(ids,rank)
    else:
        if not args.question:cli.error('provide --question')
        build([args.doc]);xs=schedule(args.doc,[args.question])
        if args.source:xs=source_schedule(xs)
        v=respond(xs,[args.choices],args.source)[0]
        if args.choices:v=args.choices[int(v<0)] if v else None
        print(json.dumps(dict(route=xs[0]['route'],answer=v),ensure_ascii=False))
