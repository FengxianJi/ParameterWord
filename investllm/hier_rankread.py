"""Run from the repository root on one allocated GPU: python investllm/hier_rankread.py 119 'What kind of gases ...?'"""
import argparse,os
os.environ.setdefault('LOCAL_RANK','0')
from hier_rankeval import *
def text_context(doc,q):
    windows=[]
    for line in doc.splitlines():
        ids=f.ids(line)
        for j in range(0,len(ids),112):
            text=h.tok.decode(ids[j:j+160])
            if text.strip():windows.append((text,terms(text)))
            if j+160>=len(ids):break
    freq=collections.Counter(w for _,t in windows for w in t)
    def score(pair):
        t=pair[1]
        return sum(math.log((len(windows)+1)/(freq[w]+.5)) for w in terms(q)&t)/(1+len(t)/120)
    return max(windows,key=score)[0]
@torch.no_grad()
def answer(i,q,mode='top1',version='sparse'):
    path=root/str(i)
    d=read(path/'manifest.json')
    f.active=None
    ctx=None;slot=None
    if mode=='summary':
        query=d['globalrow']['q'];slot=0
    else:
        rt=routes(d,[q])[0]
        slot=rt['first'];query=q
        if mode=='hybrid' and rt['keygap']<read(root/'metrics.json')['reject']:
            if version!='sparse':
                return dict(status='needs refreshed source for edited document')
            slot=None
            ctx=text_context(h.docs[i]['text'],q)
            query='Knowledge records:\n'+ctx+'\n\n'+q
        elif mode in ('key','hybrid'):query=rt['key']
    if slot is not None:
        from safetensors import safe_open
        with safe_open(str(path/(version+'.safetensors')),framework='pt',device='cpu') as ck:
            sl=slice(32*slot,32*(slot+1))
            f.active={}
            for k in ck.keys():
                part=ck.get_slice(k)
                f.active[k]=(part[sl,:] if k.endswith('a') else part[:,sl]).contiguous().cuda()[None]
    try:
        result=h.generate([f.prompt(query)],120 if mode=='summary' else 24)[0]
        return dict(doc=i,version=version,slot=slot,source='text' if ctx else 'rank',query=query,answer=result)
    finally:f.active=None
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('doc',type=int,choices=range(100,130))
    p.add_argument('question')
    p.add_argument('--mode',choices=['top1','key','hybrid','summary'],default='top1')
    p.add_argument('--version',choices=['sparse','replay','overwrite'],default='sparse')
    a=p.parse_args()
    h.setup();f.init()
    print(json.dumps(answer(a.doc,a.question,a.mode,a.version),ensure_ascii=False))
