"""Answer generators. Both providers expose the same streaming interface so the
pipeline, the web app and the evaluation can switch between them freely.

  OllamaLLM - local open-weight model running on the laptop GPU (offline)
  GeminiLLM - Google Gemini through the free-tier API (cloud)
"""
import time
from typing import Iterator

from .config import settings


class LLM:
    name = "base"

    def stream(self, system: str, user: str) -> Iterator[str]:
        raise NotImplementedError

    def available(self) -> tuple[bool, str]:
        return True, ""


class OllamaLLM(LLM):
    def __init__(self, model: str | None = None):
        import ollama
        self.model = model or settings.ollama_model
        self.client = ollama.Client(host=settings.ollama_host)
        self.name = f"ollama:{self.model}"

    def available(self):
        try:
            names = {m.model for m in self.client.list().models}
        except Exception as e:  # noqa: BLE001
            return False, f"Ollama is not running ({e.__class__.__name__})"
        if self.model not in names and f"{self.model}:latest" not in names:
            return False, f"model {self.model} not pulled (run: ollama pull {self.model})"
        return True, ""

    def stream(self, system, user):
        kwargs = dict(model=self.model, stream=True,
                      messages=[{"role": "system", "content": system},
                                {"role": "user", "content": user}],
                      options={"temperature": settings.temperature,
                               "num_predict": settings.max_answer_tokens,
                               "num_ctx": 8192},
                      keep_alive="30m")
        try:
            # reasoning models (Qwen3 etc.): skip the hidden "thinking" phase
            parts = self.client.chat(think=False, **kwargs)
        except Exception:  # noqa: BLE001 - model without a thinking switch
            parts = self.client.chat(**kwargs)
        for part in parts:
            text = part.message.content
            if text:
                yield text


class GeminiLLM(LLM):
    def __init__(self, model: str | None = None):
        self.model = model or settings.gemini_model
        self.name = f"gemini:{self.model}"
        self._client = None

    def available(self):
        if not settings.gemini_api_key:
            return False, "GEMINI_API_KEY is not set in .env"
        return True, ""

    @property
    def client(self):
        if self._client is None:
            from google import genai
            self._client = genai.Client(api_key=settings.gemini_api_key)
        return self._client

    def stream(self, system, user):
        from google.genai import types
        cfg = dict(system_instruction=system, temperature=settings.temperature,
                   max_output_tokens=settings.max_answer_tokens)
        for attempt in range(5):
            try:
                try:
                    config = types.GenerateContentConfig(
                        **cfg, thinking_config=types.ThinkingConfig(thinking_budget=0))
                    resp = self.client.models.generate_content_stream(
                        model=self.model, contents=user, config=config)
                    first = next(iter_ := iter(resp), None)
                except Exception as e:  # noqa: BLE001 - model that cannot disable thinking
                    if "thinking" not in str(e).lower() and "budget" not in str(e).lower():
                        raise
                    resp = self.client.models.generate_content_stream(
                        model=self.model, contents=user, config=types.GenerateContentConfig(**cfg))
                    first = next(iter_ := iter(resp), None)
                if first is not None and first.text:
                    yield first.text
                for chunk in iter_:
                    if chunk.text:
                        yield chunk.text
                return
            except Exception as e:  # noqa: BLE001
                # free tier: 429 / 503 -> exponential back-off, then give up
                if any(code in str(e) for code in ("429", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE")) and attempt < 4:
                    time.sleep(2 ** attempt * 5)
                    continue
                raise


def get_llm(provider: str | None = None) -> LLM:
    provider = (provider or settings.llm_provider).lower()
    if provider.startswith("gemini"):
        return GeminiLLM(provider.split(":", 1)[1] if ":" in provider else None)
    if provider.startswith("ollama"):
        return OllamaLLM(provider.split(":", 1)[1] if ":" in provider else None)
    raise ValueError(f"unknown provider {provider}")
