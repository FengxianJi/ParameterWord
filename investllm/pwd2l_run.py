from pwd2l_data import *
import torch,os,sys,time
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
from transformers import AutoModelForCausalLM,AutoModelForImageTextToText,AutoTokenizer
from d2l_chunks import hypernetwork,SCALE
class Runner:
    def __init__(self,mode):
        rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank)
        self.llama=mode=='llama'
        path=Path('link/models')/('Llama-3.1-8B' if self.llama else 'Qwen3.5-4B')
        ck=next(Path('link/models/ParameterWord').glob('*/'+('llama*' if self.llama else 'qwen*')+'/best_dev.safetensors'))
        self.tok=tok=AutoTokenizer.from_pretrained(path)
        if tok.pad_token_id is None:tok.pad_token=tok.eos_token
        self.model=(AutoModelForCausalLM if self.llama else AutoModelForImageTextToText).from_pretrained(path,dtype=torch.bfloat16,device_map={'':rank}).eval().requires_grad_(False)
        self.lm=self.model.model if self.llama else self.model.model.language_model
        self.w=load_file(str(ck),device=f'cuda:{rank}')
        self.active=None
        self.stops=[tok.eos_token_id] if self.llama else [tok.eos_token_id,tok.pad_token_id]
        if self.llama:self.stops+=tok.encode('\n',add_special_tokens=False)
        assert not self.w['bias_B.down_proj'].count_nonzero()
        for j,layer in enumerate(self.lm.layers):layer.mlp.down_proj.register_forward_hook(self.hook(j))
        print('ready',mode,rank,ck,self.stops)
    def hook(self,j):
        def apply(m,args,y):
            if self.active is None:return
            a,b=self.active
            return (y.float()+SCALE*((args[0].float()@a[:,j].transpose(1,2))@b[:,j])).to(y.dtype)
        return apply
    def prompt(self,q,ctx):
        sys='Answer the factual question with only the answer. Do not explain. Use the supplied knowledge records.'
        msg='Knowledge records:\n'+ctx+'\n\n'+q
        if self.llama and not self.tok.chat_template:
            return self.tok.bos_token+sys+'\n\nKnowledge records:\n'+ctx+'\n\nQuestion: '+q+'\nAnswer:'
        return self.tok.apply_chat_template([dict(role='system',content=sys),dict(role='user',content=msg)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
    def encode(self,texts,side='left'):
        self.tok.padding_side=side
        x=self.tok(texts,padding=True,return_tensors='pt',add_special_tokens=False)
        return dict(input_ids=x.input_ids.cuda(),attention_mask=x.attention_mask.cuda())
    @torch.no_grad()
    def factors(self,es):
        self.active=None
        aa=[];bb=[]
        for e in es:
            x=self.encode([e['block']])
            hs=self.lm(**x,output_hidden_states=True,use_cache=False).hidden_states
            assert len(hs)==33
            states=torch.cat(hs[:32],0)
            states[-1:]=self.lm.norm(states[-1:])
            a,b=hypernetwork(states,self.w)
            aa.append(a);bb.append(b)
        assert all(b.norm().item()>0 for b in bb)
        return torch.stack(aa),torch.stack(bb)
    @torch.no_grad()
    def generate(self,ps,factors=None,n=32,raw=False):
        x=self.encode(ps)
        self.active=factors
        try:
            seq=self.model.generate(**x,do_sample=False,max_new_tokens=n,pad_token_id=self.tok.pad_token_id,eos_token_id=self.stops,use_cache=True)[:,x['input_ids'].size(1):].tolist()
        finally:self.active=None
        seq=[s[:next((j+1 for j,k in enumerate(s) if k in self.stops),len(s))] for s in seq]
        if raw:return seq
        return [s.strip() for s in self.tok.batch_decode(seq,skip_special_tokens=True)]
    def evaluate(self,es,params,mode,meta):
        name=es[0]['doc_id'];path=out/mode;path.mkdir(exist_ok=True)
        req=requests(es);jobs=collections.defaultdict(list)
        for r in req:
            q=r['question']
            if r['adapter'] is not None:
                new=es[r['adapter']]['new_answer']
                assert new.casefold() not in r['context'].casefold()
                if new.casefold() in q.casefold():
                    r['masked_query']=True
                    q=re.sub(re.escape(new),'[PARAM_SLOT]',q,flags=re.I)
            prompt=self.prompt(q,r.pop('context'))
            r['prompt_sha']=digest(prompt)
            jobs[prompt,r['adapter']].append(r)
        seq=sorted(jobs,key=lambda k:len(k[0]))
        i=0
        while i<len(seq):
            batch=seq[i:i+64]
            while len(batch)>1 and len(batch[-1][0])*len(batch)>95000:batch=batch[:len(batch)//2]
            while True:
                try:
                    p=tuple(torch.stack([v[k] if k is not None else torch.zeros_like(v[0]) for _,k in batch]) for v in params)
                    answers=self.generate([q for q,_ in batch],p)
                    break
                except torch.cuda.OutOfMemoryError:
                    if len(batch)<2:raise
                    batch=batch[:len(batch)//2];torch.cuda.empty_cache()
            for k,y in zip(batch,answers):
                for r in jobs[k]:r.update(pred=y,correct=int(exact(y,r['gold'])))
            i+=len(batch)
        result=dict(model=mode,doc=name,group=es[0]['group'],events=[e['event_id'] for e in es],meta=meta,rows=req)
        tmp=path/(name+'.tmp');tmp.write_text(json.dumps(result,ensure_ascii=False));tmp.replace(path/(name+'.json'))
        print('finished',mode,es[0]['group'],name,len(req),len(jobs),round(torch.cuda.max_memory_allocated()/2**30,1),time.time())
def main(mode):
    docs=load();rank=int(os.environ['LOCAL_RANK'])
    run=Runner(mode)
    for es in docs[rank::4]:
        name=es[0]['doc_id']
        if mode=='train' and es[0]['group']!='g1_orig':continue
        if (out/mode/(name+'.json')).exists():continue
        params=run.factors(es)
        meta=dict(scale=SCALE,norms=[round(x.norm().item(),7) for x in params[1]])
        if mode=='train':
            from pwd2l_tune import tune
            params,meta['fit']=tune(run,es,params)
            save_file({'A':params[0],'B':params[1]},str(out/(name+'.safetensors')))
        run.evaluate(es,params,mode,meta)
if __name__=='__main__':main(sys.argv[1])
