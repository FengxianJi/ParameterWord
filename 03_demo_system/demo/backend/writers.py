"""Studio runtime for the block writers. Serialized by the workbench."""
import os
from .edit_gate import answer_pattern
from functools import lru_cache
import torch
from safetensors.torch import save_file, load_file
from pw_guard_kv import Anchored
from pw_guard import PW
from pwd2l_run import Runner
from pwd2l_tune import tune
import hier_fit as fit

class StudioWriter(Anchored):
    hook = Runner.hook

    def prefix(self, mod, args, kw):
        if self.llama:
            return PW.prefix(self, mod, args, kw)
        return super().prefix(mod, args, kw)

    def bind(self):
        torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
        fit.h.tok, fit.h.model = self.tok, self.model
        fit.lm, fit.layer = self.lm, self.lm.layers[-1]
        self.activate(None)
        self.active = None

    def compile_unit(self, kind, text, question, answer, path):
        self.bind()
        pattern = answer_pattern(answer)
        cut = pattern.sub('[PARAM_SLOT]', text)
        if cut == text or pattern.search(self.prompt(question,cut)):
            raise ValueError('The answer must occur in the document and be absent from the masked prompt and question.')
        if len(fit.ids(answer))>30 or len(fit.ids(self.prompt(question,cut)))>2048:
            raise ValueError('The input limit is 2048 tokens and the answer limit is 30 tokens.')
        es=[dict(block=text,cut=cut,target=dict(question=question),new_answer=answer)]
        try:
            torch.manual_seed(20260901)
            if kind=='d2l':
                (a,b),meta=tune(self,es,self.factors(es))
                params={'A':a,'B':b}
            else:
                params,meta=self.fitpw(es,kind)
            if not all(torch.isfinite(x).all() for x in params.values()):
                raise ValueError('Nonfinite parameters. Update rejected.')
            save_file({k:v.contiguous() for k,v in params.items()},str(path))
            return dict(cut=cut,steps=meta['steps'],prompt_length=len(fit.ids(self.prompt(question,cut))))
        finally:
            self.bind()

    @torch.no_grad()
    def without_block(self, info, query):
        self.bind()
        prompt = self.prompt(query, info['cut'])
        if len(fit.ids(prompt)) > 2048:
            raise ValueError('The protected question and context exceed 2048 tokens.')
        result = self.generate([prompt])[0]
        return result.split('\n')[0].strip() if self.llama else result

    @torch.no_grad()
    def answer(self, kind, path, info, query):
        self.bind()
        params=load_file(str(path),device=f'cuda:{torch.cuda.current_device()}')
        prompt=self.prompt(query,info['cut'])
        factors=None
        try:
            if kind=='d2l':
                factors=(params['A'],params['B'])
            else:
                if kind=='kv' and self.llama:
                    k=params['k']
                    offset=len(fit.ids(prompt))-info['prompt_length']
                    cs,sn=self.lm.rotary_emb(k,torch.tensor([[offset]],device=k.device))
                    a,b=k.chunk(2,dim=-1)
                    params['k']=k*cs[:,None]+torch.cat([-b,a],-1)*sn[:,None]
                self.activate(params)
            result=self.generate([prompt],factors)[0]
            return result.split('\n')[0].strip() if self.llama else result
        finally:
            self.bind()

@lru_cache(maxsize=2)
def get_writer(model):
    if not torch.cuda.is_available():
        raise RuntimeError('GPU unavailable. Start the Studio Slurm job.')
    os.environ.setdefault('LOCAL_RANK','0')
    run=StudioWriter(model)
    run.init()
    return run
