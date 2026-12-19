"""Replay the original Llama KV prefixes with a RoPE shift from write to read."""
from pw_guard import *
class Aligned(PW):
    @torch.no_grad()
    def replay(self,es,src,path):
        d=read(src)
        assert d['events']==[e['event_id'] for e in es]
        jobs=collections.defaultdict(list)
        lengths=[]
        for e in es:
            q=re.sub(re.escape(e['new_answer']),'[PARAM_SLOT]',e['target']['question'],flags=re.I)
            lengths.append(len(hf.ids(self.prompt(q,e['cut']))))
        for r,o in zip(d['rows'],requests(es),strict=True):
            i=r['selected']
            if i is None:continue
            assert retain(r,d['keys']) and i in o['state']
            q=d['keys'][i]
            for j in o['state']:
                q=re.sub(re.escape(es[j]['new_answer']),'[PARAM_SLOT]',q,flags=re.I)
            p=self.prompt(q,o['context'])
            assert digest(p)==r['prompt_sha']
            shift=len(hf.ids(p))-lengths[i]
            r['position_shift']=shift
            if shift:jobs[p,i,shift].append(r)
        params=load_file(str(src.with_suffix('.safetensors')),device='cuda:'+os.environ['LOCAL_RANK'])
        d['meta']['position_alignment']=True
        path.with_suffix('.safetensors').symlink_to(src.with_suffix('.safetensors').resolve()) if not path.with_suffix('.safetensors').exists() else None
        seq=sorted(jobs,key=lambda x:len(x[0]))
        for j in range(0,len(seq),8):
            part=seq[j:j+8]
            x={k:t[[i for p,i,s in part]] for k,t in params.items()}
            k=x['k']
            shift=torch.tensor([s for p,i,s in part],device='cuda')[:,None]
            c,s=self.lm.rotary_emb(k,shift)
            a,b=k.chunk(2,dim=-1)
            x['k']=k*c[:,None]+torch.cat([-b,a],-1)*s[:,None]
            self.activate(x)
            ans=self.generate([p for p,i,s in part])
            self.activate(None)
            for key,y in zip(part,ans,strict=True):
                for r in jobs[key]:
                    r['pred']=y.split('\n')[0].strip()
                    r['correct']=int(exact(r['pred'],r['gold']))
        tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(d));tmp.replace(path)
        print(d['doc'],len(jobs),sum(r['correct'] for r in d['rows'] if r['metric']==8),len(es),flush=True)
if __name__=='__main__':
    rank=int(os.environ['LOCAL_RANK'])
    run=Aligned('llama')
    hf.h.tok=run.tok
    run.params=None
    run.lm.layers[-1].self_attn.register_forward_pre_hook(run.prefix,with_kwargs=True)
    docs=load()[rank::int(os.environ['LOCAL_WORLD_SIZE'])]
    pending=docs
    while pending:
        missing=[]
        for es in pending:
            src=dest/'llama'/'kv'/paths(es,'llama').name
            path=dest/'llama'/'aligned'/src.name
            path.parent.mkdir(parents=True,exist_ok=True)
            if path.exists():continue
            if not src.exists():missing.append(es);continue
            run.replay(es,src,path)
        pending=missing
        if pending:time.sleep(5)
