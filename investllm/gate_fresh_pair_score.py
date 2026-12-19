from gate_fresh_score import *
def collect_pairs(m,k,docs,partial=False):
    for i,d in enumerate(docs):
        loc=root/m/str(i)
        if partial and not (loc/'pairs.json').exists():continue
        pairs={(r['j'],r['u']):r for r in read(loc/'pairs.json')}
        result=read(loc/'results.json')
        assert len(pairs)==48
        for j,e in enumerate(d['edits']):
            def reg(u):
                r=pairs[j,u];gold=[d['qs'][u]['a']]
                return exact(r['off'],gold) and not exact(r[k],gold)
            target=exact(result['targets'][k][j],[e['new']])
            assert set(e['held']).isdisjoint(e['near'])
            check=target and not any(reg(u) for u in e['near'])
            full=check and not e['scope']
            drift=any(normalize_answer(pairs[j,u]["off"]) != normalize_answer(pairs[j,u][k]) for u in e["near"])
            conditional=check and (not e["scope"] or not drift)
            bad=any(reg(u) for u in e['held'])
            yield dict(model=m,writer=k,article=i,edit=j,target=target,regression=bad,risk=bad or not target,
                       no_gate=True,scope=not e['scope'],near=check,near_full=full,conditional=conditional)
if __name__=='__main__':
    verify()
    docs=read(root/'articles.json')
    partial='--partial' in sys.argv
    rs=[];z=[]
    for m in models:
        for k in kinds:
            rr=list(collect_pairs(m,k,docs,partial))
            print(m,k,len(rr),sum(x['regression'] for x in rr))
            if partial:continue
            assert len(rr)==384
            rs.extend(rr)
            for mode in ['no_gate','scope','near','near_full','conditional']:
                z.append(dict(model=m,writer=k,**summarize(rr,mode),**interval(rr,mode)))
    if not partial:
        save('pairs.csv',rs);save('pairs_summary.csv',z)
