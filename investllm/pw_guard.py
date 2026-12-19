"""Train independent PW q/v intervals and KV prefixes. Replay the frozen guarded reader."""
from pwd2l_run import *
import hier_fit as hf
from answer_spans import answer_pattern
from pwd2l_5x_score import paths,root
from pwd2l_reader import retain
dest=out.parent/'pw_guard'
class PW(Runner):
    def hook(self,j):
        return lambda *args:None
    def init(self):
        hf.h.tok,hf.h.model=self.tok,self.model
        hf.lm=self.lm
        hf.layer=self.lm.layers[-1]
        a=hf.layer.self_attn
        self.a=a
        self.params=None
        self.ps=[self.prompt(q,'') for q in hf.anchors]
        ans=self.generate(self.ps,n=12,raw=True)
        self.anchors=[(p,t) for p,t in zip(self.ps,ans)]
        for k in 'qv':getattr(a,k+'_proj').register_forward_hook(hf.hook(k))
        a.register_forward_pre_hook(self.prefix,with_kwargs=True)
    def prefix(self,mod,args,kw):
        if self.params is None:return
        past=kw.get('past_key_values')
        params=self.params
        class Prefix:
            def update(self,k,v,i):
                if past is not None:k,v=past.update(k,v,i)
                return tuple(torch.cat([params[name].to(x.dtype),x],2) for name,x in zip('kv',(k,v)))
        kw['past_key_values']=Prefix()
        mask=kw.get('attention_mask')
        n,l=kw['hidden_states'].shape[:2]
        if mask is None:
            if l==1:return
            mask=torch.ones(l,l,device='cuda',dtype=torch.bool).tril()[None,None]
        kw['attention_mask']=F.pad(mask,(params['k'].size(2),0),value=1 if mask.dtype==torch.bool else 0)
    def activate(self,p):
        self.params=p if p and 'k' in p else None
        hf.active=p if p and 'qa' in p else None
    def fitpw(self,es,kind):
        n=len(es)
        self.activate(None)
        pairs=[]
        for e in es:
            q=re.sub(re.escape(e['new_answer']),'[PARAM_SLOT]',e['target']['question'],flags=re.I)
            p=self.prompt(q,e['cut'])
            assert not answer_pattern(e['new_answer']).search(p)
            pairs.append((p,hf.ids(e['new_answer'])+[self.tok.eos_token_id]))
        tc=hf.cache(pairs)
        ac=[]
        for pa in self.anchors:
            c=hf.cache([pa]*n)
            ac.append((c,hf.logits(c).softmax(-1)))
        a=self.a
        p={}
        if kind=='lora':
            for k in 'qv':
                mod=getattr(a,k+'_proj')
                p[k+'a']=torch.randn(n,32,mod.in_features,device='cuda')*.01
                p[k+'b']=torch.zeros(n,mod.out_features,32,device='cuda')
            lr,steps,kl,l2=0.0002,120,8,.05
        else:
            for k in 'kv':
                p[k]=torch.randn(n,a.k_proj.out_features//a.head_dim,32,a.head_dim,device='cuda')*.05
            lr,steps,kl,l2=.05,144,10,1.
        self.activate(p)
        for t in p.values():t.requires_grad_()
        opt=torch.optim.AdamW(p.values(),lr=lr,weight_decay=0.,fused=True)
        hist=[]
        for step in range(steps):
            opt.zero_grad(set_to_none=True)
            loss=F.cross_entropy(hf.logits(tc),tc[4],reduction='none')*tc[5]
            ce=torch.zeros(n,device='cuda').scatter_add_(0,tc[2],loss)
            ce.sum().backward()
            c,ref=ac[step%len(ac)]
            div=F.kl_div(hf.logits(c).log_softmax(-1),ref,reduction='none').sum(-1).view(n,-1).mean(1)
            reg=sum(t.flatten(1).square().mean(1) for t in p.values())/len(p)
            (kl*div+l2*reg).sum().backward()
            norm=sum(t.grad.flatten(1).square().sum(1) for t in p.values()).sqrt()
            for t in p.values():t.grad.flatten(1).div_(norm.clamp_min(1)[:,None])
            opt.step()
            if step in (0,steps-1):hist.append(ce.detach())
        self.activate(None)
        assert all(torch.isfinite(t).all() for t in p.values())
        return {k:v.detach() for k,v in p.items()},dict(lr=lr,steps=steps,kl=kl,l2=l2,ce=torch.stack(hist).tolist())
    def run_doc(self,m,es,kind,path):
        d=read(root/'reader_structure'/m/path.name)
        assert d['events']==[e['event_id'] for e in es]
        jobs=collections.defaultdict(list)
        for r,o in zip(d['rows'],requests(es),strict=True):
            assert all(r[k]==o[k] for k in ('question','state','metric','gold','j','session'))
            assert r['version']==digest([o['state'],o['context']])
            i=r['selected']
            if i is None:
                assert r['reader'].startswith('source_') and r['pred'] in r['alternatives']
                continue
            assert i in o['state'] and retain(r,d['keys']) and i==r['candidate']
            q=d['keys'][i]
            for j in o['state']:
                q=re.sub(re.escape(es[j]['new_answer']),'[PARAM_SLOT]',q,flags=re.I)
            p=self.prompt(q,o['context'])
            assert digest(p)==r['prompt_sha']
            del r['pred'],r['correct']
            jobs[p,i].append(r)
        torch.manual_seed(int(digest([d['doc'],kind])[:8],16))
        params,fit=self.fitpw(es,kind)
        d.update(model=m+'_'+kind,meta=dict(fit=fit,reader='ARBS guarded',writer=kind))
        save_file(params,str(path.with_suffix('.safetensors')))
        seq=sorted(jobs,key=lambda x:len(x[0]))
        for j in range(0,len(seq),8):
            part=seq[j:j+8]
            self.activate({k:t[[i for p,i in part]] for k,t in params.items()})
            ans=self.generate([p for p,i in part])
            self.activate(None)
            for key,y in zip(part,ans,strict=True):
                for r in jobs[key]:
                    r['reader']=kind
                    r['pred']=y.split('\n')[0].strip() if self.llama else y
                    r['correct']=int(exact(r['pred'],r['gold']))
        print(m,kind,d['doc'],len(es),sum(r['correct'] for r in d['rows'] if r['metric']==2),fit['ce'][1],torch.cuda.max_memory_allocated()/1e9,flush=True)
        tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(d));tmp.replace(path)
if __name__=='__main__':
    m=sys.argv[1]
    rank=int(os.environ['LOCAL_RANK'])
    run=PW(m);run.init()
    for es in load()[rank::4]:
        for kind in ['lora','kv']:
            path=dest/m/kind/paths(es,m).name
            path.parent.mkdir(parents=True,exist_ok=True)
            if not path.exists():run.run_doc(m,es,kind,path)
