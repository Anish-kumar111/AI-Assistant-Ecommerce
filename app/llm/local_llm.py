"""Local LLM wrapper for Qwen3-8B loaded with 4-bit (NF4) quantization.

The model is loaded **once** at application startup (see ``app.main``) and shared
across all skills. 4-bit quantization via bitsandbytes lets an 8B model fit on a
single consumer GPU (~6-7 GB VRAM) with minimal quality loss.

A thin chat interface (`generate` / `chat`) is exposed so skills never touch the
tokenizer/model directly — this keeps prompt formatting, sampling defaults and
metrics in one place.
"""

from __future__ import annotations

import asyncio
import time
from threading import Lock

from app.config import Settings, get_settings
from app.observability.logging import get_logger
from app.observability.metrics import record_llm_call

logger = get_logger(__name__)

# Message = {"role": "system"|"user"|"assistant", "content": str}
Message = dict[str, str]


class LocalLLM:
    """Singleton-style wrapper around a quantized causal LM."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._model = None
        self._tokenizer = None
        self._gen_lock = Lock()  # transformers generate() is not thread-safe

    # ── Lifecycle ──────────────────────────────────────────────
    def load(self) -> None:
        """Load tokenizer + model with 4-bit quantization. Idempotent."""
        if self._model is not None:
            return

        # Imported lazily so the rest of the app (and tests) don't require torch.
        import torch
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
        )

        s = self.settings
        logger.info("llm.loading", model=s.llm_model_name, four_bit=s.llm_load_in_4bit)

        quant_config = None
        if s.llm_load_in_4bit:
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",            # NF4 > fp4 for LLMs
                bnb_4bit_use_double_quant=True,       # extra ~0.4 bit savings
                bnb_4bit_compute_dtype=torch.bfloat16,
            )

        # bitsandbytes 4-bit weights cannot be offloaded to CPU/disk (moving a
        # uint8-packed layer back to GPU re-triggers quantization and fails), so
        # when quantizing we must place the *entire* model on a single GPU.
        device_map = s.llm_device_map
        if s.llm_load_in_4bit and torch.cuda.is_available():
            device_map = {"": 0}

        self._tokenizer = AutoTokenizer.from_pretrained(
            s.llm_model_name,
            cache_dir=s.llm_cache_dir,
        )

        self._model = AutoModelForCausalLM.from_pretrained(
            s.llm_model_name,
            cache_dir=s.llm_cache_dir,
            quantization_config=quant_config,
            torch_dtype="auto",
            device_map=device_map,
        )
        self._model.eval()
        logger.info("llm.loaded", model=s.llm_model_name)

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    # ── Inference ──────────────────────────────────────────────
    def _generate_sync(
        self,
        messages: list[Message],
        *,
        max_new_tokens: int | None = None,
        temperature: float | None = None,
    ) -> str:
        if self._model is None:
            raise RuntimeError("LLM not loaded — call load() at startup.")

        import torch

        s = self.settings
        max_new_tokens = max_new_tokens or s.llm_max_new_tokens
        temperature = s.llm_temperature if temperature is None else temperature

        # Qwen3 uses a chat template; `enable_thinking=False` returns direct answers.
        text = self._tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = self._tokenizer([text], return_tensors="pt").to(self._model.device)

        start = time.perf_counter()
        with self._gen_lock, torch.inference_mode():
            output_ids = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0,
                temperature=max(temperature, 1e-4),
                top_p=0.9,
                pad_token_id=self._tokenizer.eos_token_id,
            )
        latency = time.perf_counter() - start

        # Strip the prompt tokens; decode only the completion.
        generated = output_ids[0][inputs["input_ids"].shape[1] :]
        completion = self._tokenizer.decode(generated, skip_special_tokens=True).strip()

        record_llm_call(s.llm_model_name, generated_tokens=len(generated), latency_s=latency)
        logger.info(
            "llm.generated",
            tokens=len(generated),
            latency_s=round(latency, 3),
        )
        return completion

    async def chat(
        self,
        messages: list[Message],
        *,
        max_new_tokens: int | None = None,
        temperature: float | None = None,
    ) -> str:
        """Async chat completion. Runs blocking generate() in a thread."""
        return await asyncio.to_thread(
            self._generate_sync,
            messages,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )

    async def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        **kwargs: object,
    ) -> str:
        """Convenience single-turn helper."""
        messages: list[Message] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return await self.chat(messages, **kwargs)  # type: ignore[arg-type]


_llm: LocalLLM | None = None


def get_llm() -> LocalLLM:
    """Return the process-wide LocalLLM instance (model loaded lazily/at startup)."""
    global _llm
    if _llm is None:
        _llm = LocalLLM()
    return _llm
