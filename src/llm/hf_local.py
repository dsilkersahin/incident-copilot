"""Local HuggingFace transformers backend (the original Flan-T5 path).

Kept for fully offline use and as a weak-model baseline in evals. Flan-T5 has a
512-token context and no tool-calling, so it is not suitable for the agent in Phase 2.
"""

from __future__ import annotations

from src.llm.base import LLM, Message


class HFLocalLLM(LLM):
    provider = "hf"

    def __init__(self, **kw):
        super().__init__(**kw)
        self._model = None
        self._tok = None
        self._is_seq2seq = False

    def _load(self):
        if self._model is not None:
            return
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

        cfg = AutoConfig.from_pretrained(self.model)
        self._is_seq2seq = bool(getattr(cfg, "is_encoder_decoder", False))
        cls = AutoModelForSeq2SeqLM if self._is_seq2seq else AutoModelForCausalLM
        self._tok = AutoTokenizer.from_pretrained(self.model)
        self._model = cls.from_pretrained(self.model)
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._model.to(self._device)

    def chat(self, messages: list[Message]) -> str:
        self._load()
        prompt = "\n\n".join(m.content for m in messages) + "\n\nAnswer:"
        inputs = self._tok(prompt, return_tensors="pt", truncation=True, max_length=self._tok.model_max_length)
        inputs = {k: v.to(self._device) for k, v in inputs.items()}
        out = self._model.generate(**inputs, max_new_tokens=min(self.max_tokens, 256), do_sample=False)
        if not self._is_seq2seq:  # strip the prompt for decoder-only models
            out = out[:, inputs["input_ids"].shape[1]:]
        return self._tok.decode(out[0], skip_special_tokens=True).strip()
