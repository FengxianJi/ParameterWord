"""Write and read a single versioned block. Serialize calls per instance."""

import torch
from safetensors.torch import save_file, load_file
from .local import LocalCompiler
from .refinement import tune
from .spans import answer_pattern


class BlockWriter(LocalCompiler):
    def __init__(self, model, model_root="link/models"):
        super().__init__(model, model_root)
        self.init()

    def bind(self):
        torch.cuda.set_device(self.rank)
        self.activate(None)
        self.active = None

    def compile_unit(self, kind, text, question, answer, path):
        if kind not in ("lora", "kv", "d2l"):
            raise ValueError("Expected lora, kv or d2l")
        if not answer.strip():
            raise ValueError("Missing answer")
        self.bind()
        pattern = answer_pattern(answer)
        cut = pattern.sub("[PARAM_SLOT]", text)
        if cut == text or pattern.search(self.prompt(question, cut)):
            raise ValueError(
                "The answer must occur in the document and be absent from the masked prompt and question."
            )
        if (
            len(self.ids(answer)) > 30
            or len(self.ids(self.prompt(question, cut))) > 2048
        ):
            raise ValueError(
                "The input limit is 2048 tokens and the answer limit is 30 tokens."
            )
        es = [
            dict(block=text, cut=cut, target=dict(question=question), new_answer=answer)
        ]
        try:
            torch.manual_seed(20260901)
            if kind == "d2l":
                (a, b), meta = tune(self, es, self.factors(es))
                params = {"A": a, "B": b}
            else:
                params, meta = self.fitpw(es, kind)
            if not all(torch.isfinite(x).all() for x in params.values()):
                raise ValueError("Nonfinite parameters. Update rejected.")
            save_file({k: v.contiguous() for k, v in params.items()}, str(path))
            return dict(
                cut=cut,
                steps=meta["steps"],
                prompt_length=len(self.ids(self.prompt(question, cut))),
            )
        finally:
            self.bind()

    @torch.no_grad()
    def without_block(self, info, query):
        self.bind()
        prompt = self.prompt(query, info["cut"])
        if len(self.ids(prompt)) > 2048:
            raise ValueError("The protected question and context exceed 2048 tokens.")
        result = self.generate([prompt])[0]
        return result.split("\n")[0].strip() if self.llama else result

    @torch.no_grad()
    def answer(self, kind, path, info, query):
        self.bind()
        params = load_file(str(path), device=f"cuda:{torch.cuda.current_device()}")
        prompt = self.prompt(query, info["cut"])
        factors = None
        try:
            if kind == "d2l":
                factors = (params["A"], params["B"])
            else:
                if kind == "kv" and self.llama:
                    k = params["k"]
                    offset = len(self.ids(prompt)) - info["prompt_length"]
                    cs, sn = self.lm.rotary_emb(
                        k, torch.tensor([[offset]], device=k.device)
                    )
                    a, b = k.chunk(2, dim=-1)
                    params["k"] = k * cs[:, None] + torch.cat([-b, a], -1) * sn[:, None]
                self.activate(params)
            result = self.generate([prompt], factors)[0]
            return result.split("\n")[0].strip() if self.llama else result
        finally:
            self.bind()
