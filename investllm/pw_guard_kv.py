"""KV retry. Learn prefix offsets relative to a real first-token key."""
import pw_guard as g
from pw_guard import *
class Anchored(PW):
    def prefix(self,mod,args,kw):
        if self.params is None:return
        past=kw.get('past_key_values')
        params=self.params
        mask=kw.get('attention_mask')
        n,l=kw['hidden_states'].shape[:2]
        if l>1:
            self.start=mask[:,0,-1].int().argmax(-1) if mask is not None and mask.dtype==torch.bool else torch.zeros(n,dtype=torch.long,device='cuda')
            self.start=self.start.expand(n)
        start=self.start
        class Prefix:
            def update(self,k,v,i):
                if past is not None:k,v=past.update(k,v,i)
                u=k[torch.arange(n,device='cuda'),:,start,:].unsqueeze(2)
                kp=(u.float()+params['k']*4).to(k.dtype)
                vp=(params['v']*12).to(v.dtype)
                return torch.cat([kp,k],2),torch.cat([vp,v],2)
        kw['past_key_values']=Prefix()
        if mask is None:
            if l==1:return
            mask=torch.ones(l,l,device='cuda',dtype=torch.bool).tril()[None,None]
        kw['attention_mask']=F.pad(mask,(32,0),value=1 if mask.dtype==torch.bool else 0)
if __name__=='__main__':
    rank=int(os.environ['LOCAL_RANK'])
    m=sys.argv[1] if len(sys.argv)>1 else 'qwen'
    run=Anchored(m);run.init()
    for es in load()[rank::4]:
        path=dest/m/'anchored'/paths(es,m).name
        path.parent.mkdir(parents=True,exist_ok=True)
        if not path.exists():run.run_doc(m,es,'kv',path)
