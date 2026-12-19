from pwd2l_data import *
from statistics import mean,stdev
import sys
out=out/'arbs'
def score(docs):
    counts=[[] for _ in range(10)]
    for doc in docs:
        before={};after={};targets={}
        for r in doc['rows']:
            m,j,c=r['metric'],r['j'],r['correct']
            assert c==int(exact(r['pred'],r['gold']))
            counts[m-1].append(c)
            if m==1:before[j,r['session']]=c
            if m==2:targets[j]=c
            if m in [3,4]:after[j,r['session']]=c
        assert len(before)==len(after)==6*len(targets)==6*len(doc['events'])
        for j,c in targets.items():
            counts[4].append(int(not c or any(before[j,s]>after[j,s] for s in range(6))))
    return dict(num=list(map(sum,counts)),den=list(map(len,counts)),pct=[100*mean(v) for v in counts])
