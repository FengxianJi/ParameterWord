"""New SQuAD article validation, no modification to existing weights or scores."""
from gate_fresh_data import outdir
from pw_soft import Soft,Anchored,PW,demo_prompt,torch,os,sys,json,read,save_file,load_file,exact,hf
from pwd2l_tune import tune
from hier_rankeval import routes
from gate_support import anchored
class Live(Soft):
    mixed=False
    def prefix(self,mod,args,kw):
        if self.mixed:return Soft.prefix(self,mod,args,kw)
        return (PW if self.llama else Anchored).prefix(self,mod,args,kw)
    def gen(self,p,fac=None):
        return [x.split('\n')[0].strip() for x in self.generate(p,fac)]
def write(p,obj):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(obj));t.replace(p)
def run(r,m,i,d):
    loc=outdir/m/str(i);loc.mkdir(parents=True,exist_ok=True)
    if (loc/'results.json').exists():return
    qs=d['qs'];text=d['text'];es=[];length=[];prompts=[]
    for e in d['edits']:
        x=qs[e['j']];assert text[x['lo']:x['hi']]==x['a']
        cut=text[:x['lo']]+'[PARAM_SLOT]'+text[x['hi']:]
        es.append(dict(target={'question':x['q']},new_answer=e['new'],cut=cut,source_sentence=x['s'],block=x['s'].replace(x['a'],e['new'],1)))
        assert e['new'] in es[-1]['block']
        prompts.append(r.prompt(x['q'],cut));length.append(len(hf.ids(prompts[-1])))
    banks={}
    for k in ('lora','kv','d2l'):
        path=loc/(k+'.safetensors')
        if not path.exists():
            torch.manual_seed(20261219+i)
            if k=='d2l':
                (a,b),_=tune(r,es,r.factors(es));par=dict(A=a,B=b)
            else:par,_=r.fitpw(es,k)
            tmp=path.with_suffix('.tmp')
            save_file({u:v.detach().contiguous() for u,v in par.items()},str(tmp));tmp.replace(path)
        banks[k]=load_file(str(path),device='cuda:0')
    print(m,i,'compiled',flush=True)
    def source(j,t):
        q=qs[j]['q']
        return demo_prompt(r,'demo',q,t) if r.llama else r.prompt(q,t)
    used=sorted(set(u for e in d['edits'] for f in ['fixed','held','near'] for u in e[f]))
    before={}
    for a in range(0,len(used),12):
        ids=used[a:a+12]
        before.update(zip(ids,r.gen([source(u,text) for u in ids]),strict=True))
    route=routes(dict(rows=[dict(q=x['q'],slot=j+1) for j,x in enumerate(qs[:8])],links=[]),[qs[u]['q'] for u in used])
    candidates={u:t['first']-1 for u,t in zip(used,route)}
    reads=[];active=[];basejobs=[];shadow=[];events=[]
    for j,e in enumerate(d['edits']):
        near=e['near']
        assert not set(e['held'])&(set(e['fixed'])|set(near))
        events.append(dict(fixed=e['fixed'],near=near,held=e['held'],scope=e['scope']))
        for u in sorted(set(e['fixed']+near+e['held'])):
            prev=before[u];pin=anchored(prev,text,es[j])
            row=dict(j=j,u=u,pre=prev,cache=pin,candidate=candidates[u])
            p=source(u,es[j]['cut']);idx=len(reads);reads.append(row)
            if not pin:
                (active if candidates[u]==j else basejobs).append((p,j,idx))
            if u in near:shadow.append((p,j,idx))
    for a in range(0,len(basejobs),12):
        part=basejobs[a:a+12]
        for (_,_,idx),ans in zip(part,r.gen([x[0] for x in part]),strict=True):reads[idx]['base']=ans
    targets={}
    for k,par in banks.items():
        def direct(ps,ids):
            pp={name:t[ids] for name,t in par.items()}
            if k=='kv' and r.llama:
                v=pp['k'];diff=r.encode(ps)['attention_mask'].sum(-1)-torch.tensor([length[j] for j in ids],device='cuda')
                c,s=r.lm.rotary_emb(v,diff[:,None]);a,b=v.chunk(2,-1)
                pp['k']=v*c[:,None]+torch.cat([-b,a],-1)*s[:,None]
            if k!='d2l':r.activate(pp)
            try:return r.gen(ps,(pp['A'],pp['B']) if k=='d2l' else None)
            finally:r.activate(None)
        targets[k]=direct(prompts,list(range(8)))
        for a in range(0,len(shadow),8):
            part=shadow[a:a+8]
            for (_,_,idx),ans in zip(part,direct([x[0] for x in part],[x[1] for x in part]),strict=True):reads[idx]['shadow_'+k]=ans
        r.mixed=True
        for a in range(0,len(active),6):
            part=active[a:a+6]
            for (_,_,idx),ans in zip(part,r.generate_mix([(p,j) for p,j,_ in part],par,k,length),strict=True):reads[idx][k]=ans
        r.mixed=False
    write(loc/'results.json',dict(title=d['title'],targets=targets,events=events,reads=reads))
    print(m,i,'complete',len(active),torch.cuda.max_memory_allocated()/1e9,flush=True)
if __name__=='__main__':
    m=sys.argv[1];r=Live(m);r.init()
    for i,d in enumerate(read(outdir/'articles.json')):
        if i%2==int(sys.argv[2]):run(r,m,i,d)
