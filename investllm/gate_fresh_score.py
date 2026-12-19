from gate_fresh_data import outdir as root,read,exact,normalize_answer,hashlib,Path,json,random
import itertools,csv,sys
models=['qwen','llama']
kinds=['lora','d2l','kv']
modes=['no_gate','scope','fixed','fixed_full','near','near_full','near_shadow']
def verify():
    for line in (root/'frozen.sha256').read_text().splitlines():
        sha,name=line.split()
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==sha
def compare(r,qs,k):
    gold=[qs[r['u']]['a']]
    pre=bool(exact(r['pre'],gold))
    mode='reused' if r['cache'] else 'source' if r['candidate']!=r['j'] else 'active'
    post=r['pre'] if mode=='reused' else r['base'] if mode=='source' else r[k]
    return pre,pre and not exact(post,gold),mode
def accept(target,scope,loss_fixed,loss_near,shadow):
    return dict(no_gate=True,scope=not scope,fixed=target and not loss_fixed,
            fixed_full=target and not(scope or loss_fixed),near=target and not loss_near,
            near_full=target and not(scope or loss_near),near_shadow=target and not(scope or loss_near or shadow))
def collect(m,k,docs,partial):
    for i,d in enumerate(docs):
        p=root/m/str(i)/'results.json'
        if partial and not p.exists():continue
        data=read(p)
        assert data['title']==d['title']
        qs=d['qs'];rows={(r['j'],r['u']):r for r in data['reads']}
        assert len(rows)==len(data['reads'])
        for j,e in enumerate(d['edits']):
            v=data['events'][j]
            assert all(v[t]==e[t] for t in ('fixed','near','scope','held'))
            assert len(set(v['held']))==4 and len(set(v['near']))==len(set(v['fixed']))==2
            assert not (set(v['near']+v['fixed'])&set(v['held']))
            assert min(v['near']+v['fixed']+v['held'])>=8
            target=bool(exact(data['targets'][k][j],[e['new']]))
            ctr={u:compare(rows[j,u],qs,k) for u in set(v['near']+v['fixed'])}
            shadow=any(ctr[u][0] and not exact(rows[j,u]['shadow_'+k],[qs[u]['a']]) for u in v['near'])
            assert all('shadow_'+k in rows[j,u] for u in v['near'])
            pred=accept(target,v['scope'],any(ctr[u][1] for u in v['fixed']),any(ctr[u][1] for u in v['near']),shadow)
            # Look at outcome probes only after all mode decisions are fixed.
            h=[compare(rows[j,u],qs,k) for u in v['held']]
            reg=any(t[1] for t in h)
            yield dict(model=m,writer=k,article=i,edit=j,title=d['title'],target=target,regression=reg,
                       risk=reg or not target,held_ok=sum(t[0] for t in h),held_active=sum(t[2]=='active' for t in h),
                       near_old_ok=sum(ctr[u][0] for u in v['near']),near_active=sum(ctr[u][2]=='active' for u in v['near']),
                       direct_failure=shadow,**pred)
def pct(x,y):
    return round(100*x/y,2) if y else 'NA'
def summarize(r,mode):
    bad=[x for x in r if x['risk']]
    miss=sum(x[mode] for x in bad)
    valid=sum(x[mode] and not x['risk'] for x in r)
    return dict(mode=mode,n=len(r),target_fail=sum(not x['target'] for x in r),bad=len(bad),bad_docs=len({x['article'] for x in bad}),
                miss=miss,UA=pct(miss,len(bad)),valid=valid,EU=pct(valid,len(r)),other_stops=sum(not x[mode] and not x['risk'] for x in r),
                UA_incl_target=pct(sum(x[mode] and x['risk'] for x in r),sum(x['risk'] for x in r)))
def interval(r,mode):
    v=[(sum(t['risk'] for t in r[i:i+8]),sum(t[mode] and t['risk'] for t in r[i:i+8])) for i in range(0,len(r),8)]
    rnd=random.Random(20261219);est=[]
    for _ in range(3000):
        b,m=zip(*rnd.choices(v,k=len(v)))
        if sum(b):est.append(pct(sum(m),sum(b)))
    est.sort()
    return dict(lower=est[int(.025*len(est))] if est else 'NA',upper=est[int(.975*len(est))] if est else 'NA',draws=len(est))
def save(key,data):
    with (root/key).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
if __name__=='__main__':
    verify();partial='--partial' in sys.argv;docs=read(root/'articles.json')
    events=[];results=[];diffs=[]
    for m in models:
        rs={}
        for k in kinds:
            rr=list(collect(m,k,docs,partial));rs[k]=rr
            print(m,k,len(rr),sum(not x['target'] for x in rr),sum(x['regression'] for x in rr),sum(x['near_active'] for x in rr))
            if partial:continue
            assert len(rr)==384
            events.extend(rr)
            for mode in modes:
                results.append(dict(model=m,writer=k,**summarize(rr,mode),**interval(rr,mode)))
        if partial:continue
        for a,b in itertools.combinations(kinds,2):
            diffs.append(dict(model=m,first=a,second=b,**{mode:sum(x[mode]!=y[mode] for x,y in zip(rs[a],rs[b],strict=True)) for mode in ['regression','direct_failure',*modes]}))
    if not partial:
        save('events.csv',events);save('summary.csv',results);save('diffs.csv',diffs)
