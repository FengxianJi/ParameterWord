"""Re-evaluate guarded fallback reads with 10% logits from a live block."""
from pw_guard_kv import *
from pwd2l_examples import demo_prompt,words
from pwd2l_run import Runner
soft=dest/'soft'
class Mix:
    def __call__(self,input_ids,scores):
        a,b=scores.chunk(2)
        z=a.lerp(b,.10)
        return torch.cat([z,z])
class Soft(Anchored):
    hook=Runner.hook
    def setup(self):
        self.params=None
        a=self.lm.layers[-1].self_attn
        for k in 'qv':getattr(a,k+'_proj').register_forward_hook(hf.hook(k))
        a.register_forward_pre_hook(self.prefix,with_kwargs=True)
    def prefix(self,mod,args,kw):
        if self.params is None:return
        n,l=kw['hidden_states'].shape[:2]
        past=kw.get('past_key_values')
        length=l+(past.get_seq_length(mod.layer_idx) if past is not None else 0)
        (PW if self.llama else Anchored).prefix(self,mod,args,kw)
        mask=kw.get('attention_mask')
        if mask is None:
            assert l==1
            mask=torch.ones((1,1,1,length+32),dtype=torch.bool,device='cuda')
        assert mask.dtype==torch.bool and mask.shape[-1]==length+32
        mask=mask.expand(n,-1,-1,-1).clone()
        mask[:n//2,:,:,:32]=False
        kw['attention_mask']=mask
    @torch.no_grad()
    def generate_mix(self,part,bank,kind,L):
        ps=[p for p,i in part]
        x=self.encode(ps+ps)
        p={k:t[[i for _,i in part]] for k,t in bank.items()}
        if kind=='kv' and self.llama:
            k=p['k']
            diff=x['attention_mask'][:len(ps)].sum(-1)-torch.tensor([L[i] for _,i in part],device='cuda')
            c,s=self.lm.rotary_emb(k,diff[:,None])
            a,b=k.chunk(2,dim=-1)
            p['k']=k*c[:,None]+torch.cat([-b,a],-1)*s[:,None]
        double={k:torch.cat([torch.zeros_like(v),v]) for k,v in p.items()}
        if kind=='d2l':self.active=double['A'],double['B']
        else:self.activate(double)
        try:
            ids=self.model.generate(**x,do_sample=False,max_new_tokens=32,pad_token_id=self.tok.pad_token_id,eos_token_id=self.stops,use_cache=True,logits_processor=[Mix()])[:,x['input_ids'].size(1):]
            assert torch.equal(*ids.chunk(2))
            return [t.strip().split('\n')[0].strip() for t in self.tok.batch_decode(ids[:len(ps)],skip_special_tokens=True)]
        finally:
            self.active=None;self.activate(None)
    def doc(self,m,es):
        src=paths(es,m)
        name=src.name
        ds=read(root/'reader_structure'/m/name)
        mode=ds['meta']['source_reader']
        jobs=collections.defaultdict(list)
        keys=[set(words(q)) for q in ds['keys']]
        L=[]
        for e in es:
            q=re.sub(re.escape(e['new_answer']),'[PARAM_SLOT]',e['target']['question'],flags=re.I)
            L.append(len(self.tok.encode(self.prompt(q,e['cut']),add_special_tokens=False)))
        for idx,(r,o) in enumerate(zip(ds['rows'],requests(es),strict=True)):
            if not r['state'] or r['selected'] is not None:continue
            ctx=o['context'];q=r['question']
            assert r['version']==digest([r['state'],ctx])
            for i in r['state']:q=re.sub(re.escape(es[i]['new_answer']),'[PARAM_SLOT]',q,flags=re.I)
            w=set(words(q))
            i=max(r['state'],key=lambda j:len(w&keys[j])/max(1,len(w|keys[j])))
            p=self.prompt(q,ctx) if mode=='original' else demo_prompt(self,mode,q,ctx)
            assert digest((p,))==r['prompt_sha']
            jobs[p,i].append(idx)
        seq=sorted(jobs,key=lambda t:len(t[0]))
        for kind,folder in [('lora',dest/m/'lora'),('d2l',root/'reader_structure'/m),('kv',dest/m/('aligned' if self.llama else 'anchored'))]:
            target=soft/m/kind/name
            if target.exists():continue
            target.parent.mkdir(exist_ok=True,parents=True)
            d=read(folder/name)
            if kind=='d2l':
                folder=out if m=='qwen' and es[0]['group']=='g1_orig' else src.parent
            ck=(folder/name).with_suffix('.safetensors')
            bank=load_file(str(ck),device='cuda:'+os.environ['LOCAL_RANK'])
            d['mix']=dict(alpha=.10,checkpoint=str(ck),jobs=len(seq))
            j=0
            while j<len(seq):
                batch=seq[j:j+12]
                while len(batch)>1 and len(batch[-1][0])*len(batch)>58000:batch=batch[:len(batch)//2]
                while True:
                    try:
                        ys=self.generate_mix(batch,bank,kind,L);break
                    except torch.cuda.OutOfMemoryError:
                        if len(batch)==1:raise
                        batch=batch[:len(batch)//2]
                        torch.cuda.empty_cache()
                for key,y in zip(batch,ys,strict=True):
                    for idx in jobs[key]:
                        r=d['rows'][idx]
                        assert r['selected'] is None and r['prompt_sha']==digest((key[0],))
                        r.update(selected=key[1],reader='mixed',pred=y,correct=int(exact(y,r['gold'])))
                        r.pop('alternatives',None)
                j+=len(batch)
            tmp=target.with_suffix('.tmp');tmp.write_text(json.dumps(d));tmp.replace(target)
            print(m,kind,name,len(seq),round(torch.cuda.max_memory_allocated()/1e9,1),flush=True)
if __name__=='__main__':
    m=sys.argv[1];rank=int(os.environ['LOCAL_RANK'])
    run=Soft(m);run.setup()
    for es in load()[rank::4]:run.doc(m,es)
