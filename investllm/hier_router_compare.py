"""Matched top-one routing comparison. Each unique prompt and gate is decoded once."""
from hier_arbs_final import identity,read,root,h,f,torch,json,load_file,pairs
from hier_rankeval import embed,terms,clean
from collections import Counter,defaultdict
from math import log,sqrt
dest=root.parent/'paper_arbs'
def tf(s):
    keep=terms(s)
    return Counter(t for t in clean(s).split() if t in keep)
def cos(a,b):
    denom=sqrt(sum(t*t for t in a.values())*sum(t*t for t in b.values()))
    return sum(t*b.get(w,0) for w,t in a.items())/denom if denom else 0.
def rank(xs):
    order=sorted(range(len(xs)),key=xs.__getitem__,reverse=True)
    return [order.index(i)+1 for i in range(len(xs))]
def rankings(keys,qs):
    n=len(keys); docs=list(map(tf,keys)); df=Counter(w for x in docs for w in x)
    avg=sum(sum(x.values()) for x in docs)/n
    def weighted(x):return {w:t*(1+log((n+1)/(1+df[w]))) for w,t in x.items() if df[w]}
    def grams(x):
        s=clean(x)
        return Counter(s[j:j+3] for j in range(len(s)-2))
    z=embed(keys+qs); sims=(z[n:]@z[:n].T).tolist()
    for q,dense in zip(qs,sims):
        c=tf(q); scores=defaultdict(list)
        for j,d in enumerate(docs):
            bm=sum(log(1+(n-df[w]+.5)/(df[w]+.5))*d[w]*2.2/(d[w]+1.2*(.25+.75*sum(d.values())/avg)) for w in c if d[w])
            lex=len(set(c)&set(d))/sqrt(max(1,len(c)*len(d)))
            scores['binary'].append(lex)
            scores['trigram'].append(cos(grams(q),grams(keys[j])))
            scores['tfidf'].append(cos(weighted(c),weighted(d)))
            scores['bm25'].append(bm)
            scores['dense'].append(dense[j])
            scores['arbs'].append(dense[j]+.35*lex+int(clean(q)==clean(keys[j])))
        scores['rrf']=[1/(60+a)+1/(60+b) for a,b in zip(rank(scores['bm25']),rank(dense))]
        yield {m:max(range(n),key=v.__getitem__) for m,v in scores.items()}
@torch.no_grad()
def run(rankid):
    ids=list(range(100+rankid,130,4))
    bad={(i,q) for i,q,*_ in read(root/'excluded.json')}
    ws={}; jobs=defaultdict(list);info={};output=[]
    for i in ids:
        d=read(root/str(i)/'manifest.json')
        info[i]=identity(i)
        ws[i]=load_file(str(root/str(i)/'sparse.safetensors'),device='cuda:'+str(torch.cuda.current_device()))
        keys=[x['q'] for x in d['rows']]
        tests=[('rewrite',x['rewrite'],x['a'],x['q'],x['slot'],None) for x in d['rows'] if (i,x['q']) not in bad]
        tests.append(('held',d['held']['q'],d['held']['a'],None,None,None))
        if 110<=i<120:tests.extend(('cross',q,a,None,None,b) for q,a,b in pairs[i-110])
        for (task,q,a,orig,owner,b),choices in zip(tests,rankings(keys,[r[1] for r in tests])):
            for method,k in {**choices,'all':None,'base':None}.items():
                slot=d['rows'][k]['slot'] if k is not None else (None if method=='all' else -1)
                r=dict(i=i,task=task,q=q,orig=orig,method=method,key=keys[k] if k is not None else None,slot=slot,owner=owner,gold=a)
                output.append(r)
                if b:
                    for flip in (0,1):
                        opts=[a,b]
                        s=q+f'\nA. {opts[flip]}\nB. {opts[1-flip]}\nAnswer only A or B.'
                        jobs[i,slot,s,'choice'].append((r,flip))
                else:
                    jobs[i,slot,q,'free'].append((r,'pred'))
                    if k is not None and task=='rewrite':jobs[i,slot,keys[k],'free'].append((r,'canonical'))
    for kind in ('choice','free'):
        todo=[k for k in jobs if k[3]==kind]
        for j in range(0,len(todo),64):
            batch=todo[j:j+64]
            g=torch.tensor([[float(s in (None,t)) for t in range(4)] for i,s,q,_ in batch],device='cuda').repeat_interleave(32,1)
            f.active={k:torch.stack([ws[i][k] for i,s,q,_ in batch]) for k in ws[ids[0]]}
            for k in ('qa','va'):f.active[k].mul_(g[:,:,None])
            ps=[f.prompt(q) for i,s,q,_ in batch]
            if kind=='choice':
                x=h.tok(ps,padding=True,add_special_tokens=False,return_tensors='pt').to('cuda')
                z=h.model(input_ids=x.input_ids,attention_mask=x.attention_mask,logits_to_keep=1,use_cache=False).logits[:,-1].float()
                ans=(z[:,f.ids('A')[0]]-z[:,f.ids('B')[0]]).tolist()
            else:ans=h.generate(ps,24)
            f.active=None
            for k,y in zip(batch,ans):
                for row,label in jobs[k]:
                    if kind=='choice':row['margin']=row.get('margin',0)+y*(.5-label)
                    else:row[label]=y
    assert all(identity(i)==info[i] for i in ids)
    (dest/f'routers{rankid}.json').write_text(json.dumps(dict(rows=output,versions=info),ensure_ascii=False))
    print('done',rankid,len(jobs),len(output))
if __name__=='__main__':
    r=h.setup();f.init();run(r)
