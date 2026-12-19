"""Frozen Hugging Face LLM Backbone with LoRA adapter wrapping and zero-drift checksums."""

from __future__ import annotations

import hashlib
from contextlib import ExitStack, contextmanager
from typing import Any

import torch

from .lora_runtime import BlockedLoRALinear


class HFBackbone:
    """Frozen causal/multimodal LLM backbone owning q_proj/v_proj BlockedLoRALinear runtimes."""

    def __init__(self, spec: dict[str, Any], settings: dict[str, Any], *, adapters: bool = True) -> None:
        from transformers import (
            AutoConfig,
            AutoModelForCausalLM,
            AutoModelForImageTextToText,
            AutoTokenizer,
        )

        self.spec, self.settings = spec, settings
        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA GPU is required for real-model execution")
        torch.cuda.set_device(0)
        path = spec["path"]
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        if self.tokenizer.eos_token_id is None:
            raise ValueError("tokenizer has no EOS token")
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        config = AutoConfig.from_pretrained(path, local_files_only=True)
        loader = (
            AutoModelForImageTextToText
            if spec.get("loader") == "image_text"
            else AutoModelForCausalLM
        )
        self.model = loader.from_pretrained(
            path,
            config=config,
            local_files_only=True,
            dtype=torch.bfloat16,
            device_map={"": 0},
        )
        self.model.requires_grad_(False)
        self.model.eval()
        self.runtimes: dict[str, BlockedLoRALinear] = {}
        if adapters:
            groups: dict[str, dict[str, tuple[str, torch.nn.Linear]]] = {}
            for name, module in self.model.named_modules():
                if isinstance(module, torch.nn.Linear) and name.endswith((".q_proj", ".v_proj")):
                    prefix, suffix = name.rsplit(".", 1)
                    groups.setdefault(prefix, {})[suffix] = (name, module)
            candidates = [pair for pair in groups.values() if set(pair) == {"q_proj", "v_proj"}]
            if not candidates:
                raise ValueError(f"no aligned q_proj/v_proj pair found in {spec['id']}")
            for name, module in candidates[-1].values():
                prefix, attribute = name.rsplit(".", 1)
                wrapped = BlockedLoRALinear(module)
                setattr(self.model.get_submodule(prefix), attribute, wrapped)
                self.runtimes[name] = wrapped
        self.initial_base_checksums = self.base_checksums()

    def base_checksums(self) -> dict[str, str]:
        return {
            name: hashlib.sha256(
                runtime.base.weight.detach().cpu().view(torch.uint8).numpy().tobytes()
            ).hexdigest()
            for name, runtime in self.runtimes.items()
        }

    def reset(self) -> None:
        for runtime in self.runtimes.values():
            for block_id in list(runtime.installed_blocks):
                runtime.uninstall(block_id)
            runtime.set_active(())

    @contextmanager
    def use(self, tensors: dict[str, torch.Tensor], *, alpha: float | None = None, block_id: str = "__active__"):
        effective_alpha = float(alpha if alpha is not None else self.settings.get("alpha", 128.0))
        installed: list[str] = []
        try:
            for name, runtime in self.runtimes.items():
                if block_id in runtime.installed_blocks:
                    runtime.uninstall(block_id)
                runtime.install(
                    block_id,
                    tensors[f"{name}.lora_A"],
                    tensors[f"{name}.lora_B"],
                    alpha=effective_alpha,
                )
                installed.append(name)
            with ExitStack() as stack:
                for runtime in self.runtimes.values():
                    stack.enter_context(runtime.using_blocks((block_id,)))
                yield
        finally:
            for name in installed:
                if block_id in self.runtimes[name].installed_blocks:
                    self.runtimes[name].uninstall(block_id)

    def prompt(self, question: str, context: str = "", *, system_instruction: str | None = None) -> str:
        messages = [
            {
                "role": "system",
                "content": system_instruction
                or (
                    "Answer the factual question with only the answer. Do not explain."
                    + (" Use the supplied knowledge records." if context else "")
                ),
            },
            {
                "role": "user",
                "content": (f"Knowledge records:\n{context}\n\n" if context else "") + question,
            },
        ]
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    def generate(
        self,
        question: str,
        context: str = "",
        *,
        max_tokens: int | None = None,
        system_instruction: str | None = None,
    ) -> str:
        encoded = self.tokenizer(
            self.prompt(question, context, system_instruction=system_instruction),
            return_tensors="pt",
            add_special_tokens=False,
        ).to("cuda")
        if encoded.input_ids.shape[1] > self.settings["max_input_tokens"]:
            raise ValueError("input exceeds fixed budget; no silent truncation")
        with torch.inference_mode():
            output = self.model.generate(
                **encoded,
                max_new_tokens=max_tokens or self.settings["max_new_tokens"],
                do_sample=False,
                use_cache=True,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        return self.tokenizer.decode(
            output[0, encoded.input_ids.shape[1] :], skip_special_tokens=True
        ).strip()
