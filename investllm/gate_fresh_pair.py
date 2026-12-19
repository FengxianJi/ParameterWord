"""Supplemental same-context challenge, separate from normal validation."""
from gate_fresh import *
import time
@torch.inference_mode()
def paired(r,m,i,d,loc):
    f=loc/'pairs.json'
    if f.exists():return
    a=read(loc/'results.json');qs=d['qs']
    length=[];items=[]
    for j,e in enumerate(d['edits']):
        x=qs[j];cut=d['text'][:x['lo']]+'[PARAM_SLOT]'+d['text'][x['hi']:]
        length.append(len(r.tok.encode(r.prompt(x['q'],cut),add_special_tokens=False)))
        for u in e['held']+e['near']:
            q=qs[u]['q']
            p=demo_prompt(r,'demo',q,cut) if r.llama else r.prompt(q,cut)
            items.append((j,u,p,u in e['held']))
    res={(x['j'],x['u']):dict(j=x['j'],u=x['u'],**{k:x['shadow_'+k] for k in ('lora','kv','d2l')}) for x in a['reads'] if 'shadow_lora' in x}
    for kind in ('off','lora','kv','d2l'):
        jobs=[it for it in items if kind=='off' or it[3]]
        if kind!='off':bank=load_file(str(loc/(kind+'.safetensors')),device='cuda:0')
        for idx in range(0,len(jobs),16):
            part=jobs[idx:idx+16]
            ps=[x[2] for x in part];ids=[x[0] for x in part];fac=None
            if kind!='off':
                pp={k:t[ids] for k,t in bank.items()}
                if kind=='kv' and r.llama:
                    v=pp['k'];delta=r.encode(ps)['attention_mask'].sum(-1)-torch.tensor([length[j] for j in ids],device='cuda')
                    c,s=r.lm.rotary_emb(v,delta[:,None]);u,w=v.chunk(2,-1)
                    pp['k']=v*c[:,None]+torch.cat([-w,u],-1)*s[:,None]
                if kind=='d2l':fac=pp['A'],pp['B']
                else:r.activate(pp)
            try:pred=r.gen(ps,fac)
            finally:r.activate(None)
            for (j,u,_,_),y in zip(part,pred,strict=True):res.setdefault((j,u),dict(j=j,u=u))[kind]=y
    assert len(res)==48 and all(len(x)==6 for x in res.values())
    write(f,list(res.values()));print(m,i,'paired',flush=True)
if __name__=='__main__':
    m=sys.argv[1];r=Live(m);r.init()
    docs=read(outdir/'articles.json')
    for i,d in enumerate(docs):
        loc=outdir/m/str(i)
        for _ in range(180):
            if (loc/'results.json').exists():break
            time.sleep(5)
        paired(r,m,i,d,loc)
