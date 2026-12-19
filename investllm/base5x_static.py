"""Static document LM writer with frozen-prefix replay, following comparison_hf.train_text."""
from base5x import *
import torch.nn.functional as F
from safetensors.torch import save_file
def evaluate_static(run,es,mode):
    name=es[0]['doc_id']; path=dest/('static_'+mode)/(name+'.json')
    if path.exists():return
    hp=read(v4/'frozen_hparams_v4.json')['lora']['llama31_8b' if run.llama else 'qwen35_4b']
    layer=run.lm.layers[-1]
    source=read(Path(es[0]['source']['path']))['text']
    seq=run.tok.encode(source,add_special_tokens=False)+[run.tok.eos_token_id]
    ids=torch.tensor([seq],device='cuda')
    captured=[]
    handle=layer.register_forward_pre_hook(lambda m,args,kw:captured.append((args,kw)),with_kwargs=True)
    with torch.no_grad():
        ref=run.lm(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False).last_hidden_state
        handle.remove()
        args,kw=captured[0]
        torch.testing.assert_close(run.lm.norm(layer(*args,**kw)),ref)
    weights={};hooks=[]
    def hook(key):
        def add(m,args,y):
            x=F.linear(args[0].float(),weights[key+'.A'])
            return y+(F.linear(x,weights[key+'.B'])*(hp['alpha']/hp['rank'])).to(y.dtype)
        return add
    for key in ('q_proj','v_proj'):
        mod=getattr(layer.self_attn,key)
        g=torch.Generator(device='cuda').manual_seed(20260901+int(digest(key)[:8],16))
        weights[key+'.A']=(torch.randn(hp['rank'],mod.in_features,generator=g,device='cuda')*.01).requires_grad_()
        weights[key+'.B']=torch.zeros(mod.out_features,hp['rank'],device='cuda',requires_grad=True)
        hooks.append(mod.register_forward_hook(hook(key)))
    optimizer=torch.optim.AdamW(weights.values(),lr=hp['lr'],weight_decay=0)
    trace=[]
    for step in range(hp['steps']):
        optimizer.zero_grad(set_to_none=True)
        h=run.lm.norm(layer(*args,**kw))[0,:-1]
        loss=F.cross_entropy(run.model.lm_head(h).float(),ids[0,1:])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(weights.values()),1.,error_if_nonfinite=True)
        optimizer.step()
        trace.append(loss.detach())
    save_file(weights,str(path.with_suffix('.safetensors')))
    def prompt(q):
        system='Answer the factual question with only the answer. Do not explain.'
        if run.llama:return run.tok.bos_token+system+'\n\nQuestion: '+q+'\nAnswer:'
        return run.tok.apply_chat_template([dict(role='system',content=system),dict(role='user',content=q)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
    rows=[];jobs=collections.defaultdict(list)
    for r in requests(es):
        if r['metric']!=1:continue
        p=prompt(r['question'])
        row={key:r[key] for key in ['metric','j','session','question','gold']}
        row.update(method='Static LoRA',prompt_sha=digest(p))
        rows.append(row);jobs[p].append(row)
    for p,y in zip(jobs,run.generate(list(jobs)),strict=True):
        pred=y.split('\n')[0].strip() if run.llama else y
        for r in jobs[p]:r.update(raw=y,pred=pred,correct=int(exact(pred,r['gold'])))
    for h in hooks:h.remove()
    trace=torch.stack(trace).tolist()
    rec=dict(doc=name,model=mode,group=es[0]['group'],events=[e['event_id'] for e in es],rows=rows,loss=trace,source_sha=digest(source))
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(rec,ensure_ascii=False));tmp.replace(path)
    print('static',mode,name,len(seq),trace[0],trace[-1],round(torch.cuda.max_memory_allocated()/2**30,2))
if __name__=='__main__':
    mode=sys.argv[1];rank=int(os.environ['LOCAL_RANK'])
    (dest/('static_'+mode)).mkdir(exist_ok=True,parents=True)
    run=Runner(mode)
    for es in load()[rank::4]:evaluate_static(run,es,mode)
