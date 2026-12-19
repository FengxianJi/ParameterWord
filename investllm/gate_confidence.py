"""Frozen next-token distributions for two precommitted probes per edit."""
from pw_soft import Soft,load,paths,soft,read,load_file,torch,os,sys,demo_prompt,re,digest
import json,time
from pathlib import Path
out=Path('link/investllm/gate5x/behavior/logits')
def divergence(lp,lq):
    mid=torch.logaddexp(lp,lq)-0.6931471805599453
    return ((lp.exp()*(lp-mid)+lq.exp()*(lq-mid)).sum(-1)*.5).tolist()
@torch.inference_mode()
def score(r,m,doc):
    name=paths(doc,m).name
    ds={k:read(soft/m/k/name) for k in ['lora','d2l','kv']}
    jobs=[];length=[]
    for j,e in enumerate(doc):
        q=re.sub(re.escape(e['new_answer']),'[PARAM_SLOT]',e['target']['question'],flags=re.I)
        length.append(len(r.tok.encode(r.prompt(q,e['cut']),add_special_tokens=False)))
        for i in [0,3]:
            pair=[x for x in ds['lora']['rows'] if x['j']==j and x['session']==i and x['metric'] in [1,3,4]]
            assert len(pair)==2
            ps=[]
            for x in sorted(pair,key=lambda x:x['metric']):
                ctx=e['cut'] if x['state'] else read(Path(e['source']['path']))['text']
                q=x['question']
                if x['state']:q=re.sub(re.escape(e['new_answer']),'[PARAM_SLOT]',q,flags=re.I)
                mode=next(y for y in pair if y['metric']==1)['reader'].removeprefix('source_')
                p=r.prompt(q,ctx) if mode=='original' else demo_prompt(r,mode,q,ctx)
                assert digest((p,))==x['prompt_sha']
                ps.append(p)
            jobs.append((j,i,*ps))
    result=[]
    banks={k:load_file(d['mix']['checkpoint'],device='cuda:0') for k,d in ds.items()}
    def infer(prompts,kind=None,idx=None):
        x=r.encode(prompts)
        if kind is not None:
            par={key:t[idx] for key,t in banks[kind].items()}
            if kind=='kv' and r.llama:
                k=par['k'];diff=x['attention_mask'].sum(-1)-torch.tensor([length[i] for i in idx],device='cuda')
                c,s=r.lm.rotary_emb(k,diff[:,None]);a,b=k.chunk(2,-1)
                par['k']=k*c[:,None]+torch.cat([-b,a],-1)*s[:,None]
            if kind=='d2l':r.active=par['A'],par['B']
            else:r.activate(par)
        try:
            h=r.lm(**x,use_cache=False).last_hidden_state[:,-1]
            return r.model.get_output_embeddings()(h).float()
        finally:
            r.active=None;r.activate(None)
    for offset in range(0,len(jobs),6):
        part=jobs[offset:offset+6]
        ids=[x[0] for x in part];ps=[x[3] for x in part]
        pre=infer([x[2] for x in part]).log_softmax(-1)
        src=infer(ps);prior=pre.argmax(-1,keepdim=True)
        for kind in banks:
            new=infer(ps,kind,ids)
            mix=src.lerp(new,.10).log_softmax(-1)
            source=src.log_softmax(-1)
            values=dict(js=divergence(pre,mix),base_js=divergence(pre,source),block_js=divergence(source,mix),
                        raw_js=divergence(pre,new.log_softmax(-1)),drop=(pre-mix).gather(1,prior).flatten().tolist(),
                        flip=(prior.flatten()!=mix.argmax(-1)).tolist())
            for z,(j,i,_,_) in enumerate(part):
                result.append(dict(event=doc[j]['event_id'],group=doc[j]['group'],kind=kind,probe=i,**{k:v[z] for k,v in values.items()}))
    return result
class Probe(Soft):
    def prefix(self,mod,args,kw):
        from pw_guard_kv import PW,Anchored
        (PW if self.llama else Anchored).prefix(self,mod,args,kw)
if __name__=='__main__':
    m=sys.argv[1];r=Probe(m);r.setup()
    (out/m).mkdir(parents=True,exist_ok=True)
    for n,doc in enumerate(load()):
        p=out/m/paths(doc,m).name
        if p.exists():continue
        rows=score(r,m,doc)
        assert len(rows)==6*len(doc)
        tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(rows,allow_nan=False));tmp.replace(p)
        print(n+1,m,len(rows),round(torch.cuda.max_memory_allocated()/1e9,1),flush=True)
