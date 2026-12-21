"""LLM providers for the agent analyst and committee.

Choose the primary with LLM_PROVIDER (env or the git-ignored .env); default `gemini`:
  gemini      GOOGLE_API_KEY, GEMINI_MODEL                       google-genai, native JSON schema
  anthropic   ANTHROPIC_API_KEY, ANTHROPIC_MODEL (claude-opus-5-5)   official SDK, structured outputs
  openai      OPENAI_API_KEY, OPENAI_MODEL, OPENAI_BASE_URL      any OpenAI-compatible endpoint:
              OpenAI, OpenRouter, DeepSeek, Groq, or a local Ollama / LM Studio (key optional there)
Fallback, tried after the primary: MiniMax (MINIMAX_API_KEY, MINIMAX_API_BASE, MINIMAX_MODEL) when
configured, plus LLM_FALLBACK=<provider> for any of the above.

Every reply, from any provider, is validated against the same pydantic schema, so a fallback can't
silently return a different shape.
"""
from __future__ import annotations

import json
import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import TypeVar

import httpx
from pydantic import BaseModel

from . import env

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


from .quota import QuotaError, looks_like_quota, used_up

THROTTLE_WAITS = (20, 60)        # seconds to wait out an LLM rate limit before calling it out of quota

class LLMError(RuntimeError):
    pass


# ---------------------------------------------------------------------------- Gemini
class GeminiProvider:
    name = "gemini"

    def __init__(self, model_id: str | None = None, temperature: float = 0.2):
        key = env.get("GOOGLE_API_KEY")
        self.model_id = model_id or env.get("GEMINI_MODEL")
        if not key or not self.model_id:
            raise LLMError("GOOGLE_API_KEY and GEMINI_MODEL must be set")
        from google import genai
        from google.genai import types as gtypes
        self.temperature = temperature
        # a request timeout: without one a stalled connection hangs the daily run indefinitely
        self._client = genai.Client(api_key=key, http_options=gtypes.HttpOptions(timeout=180_000))

    def generate_json(self, prompt: str, schema: type[T], system: str | None, max_output_tokens: int) -> tuple[T, dict]:
        from google.genai import types as gtypes
        cfg = gtypes.GenerateContentConfig(
            system_instruction=system,
            temperature=self.temperature,
            max_output_tokens=max_output_tokens,
            response_mime_type="application/json",
            response_schema=gtypes.Schema.from_json_schema(
                json_schema=gtypes.JSONSchema(**schema.model_json_schema())),
        )
        resp = self._client.models.generate_content(model=self.model_id, contents=prompt, config=cfg)
        cand = resp.candidates[0] if resp.candidates else None
        finish = cand.finish_reason.name if cand and cand.finish_reason else "UNKNOWN"
        if finish not in ("STOP", "UNKNOWN"):
            raise LLMError(f"gemini finish_reason={finish}")
        um = getattr(resp, "usage_metadata", None)
        usage = {"input_tokens": getattr(um, "prompt_token_count", 0) or 0,
                 "output_tokens": getattr(um, "candidates_token_count", 0) or 0}
        return schema.model_validate_json(resp.text), usage


# ---------------------------------------------------------------------------- MiniMax
_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)


def extract_json(text: str) -> str:
    """Recover JSON from a reply that may be fenced or wrapped in prose."""
    s = (text or "").strip()
    fence = _FENCE.search(s)
    if fence:
        s = fence.group(1).strip()
    starts = [i for i in (s.find("["), s.find("{")) if i != -1]
    if starts:
        start = min(starts)
        end = s.rfind("]" if s[start] == "[" else "}")
        if end > start:
            s = s[start:end + 1]
    return s


class MinimaxProvider:
    name = "minimax"

    def __init__(self, timeout: float = 180.0):
        self.key, base, self.model_id = (env.get(k) for k in ("MINIMAX_API_KEY", "MINIMAX_API_BASE", "MINIMAX_MODEL"))
        if not (self.key and base and self.model_id):
            raise LLMError("MINIMAX_API_KEY, MINIMAX_API_BASE and MINIMAX_MODEL must be set")
        self.url = base.rstrip("/") + "/v1/messages"
        self.timeout = timeout

    def generate_json(self, prompt: str, schema: type[T], system: str | None, max_output_tokens: int) -> tuple[T, dict]:
        instr = ("\n\nReturn ONLY a JSON object matching this schema. No prose, no code fence:\n"
                 + json.dumps(schema.model_json_schema(), separators=(",", ":")))
        body = {"model": self.model_id, "max_tokens": max_output_tokens, "temperature": 0.2,
                "messages": [{"role": "user", "content": prompt + instr}]}
        if system:
            body["system"] = system
        r = httpx.post(self.url, json=body, timeout=self.timeout, headers={
            "x-api-key": self.key, "anthropic-version": "2023-06-01", "content-type": "application/json"})
        r.raise_for_status()
        payload = r.json()
        text = "".join(b.get("text", "") for b in (payload.get("content") or [])
                       if isinstance(b, dict) and b.get("type") == "text").strip()
        if not text:   # MiniMax sometimes returns 200 with no text (all thinking / content=None)
            raise LLMError(f"minimax returned no text (stop_reason={payload.get('stop_reason')})")
        u = payload.get("usage") or {}
        return schema.model_validate_json(extract_json(text)), {
            "input_tokens": u.get("input_tokens", 0), "output_tokens": u.get("output_tokens", 0)}


# ---------------------------------------------------------------------------- Anthropic (Claude)
class AnthropicProvider:
    name = "anthropic"

    def __init__(self):
        key, self.model_id = env.get("ANTHROPIC_API_KEY"), env.get("ANTHROPIC_MODEL", "claude-opus-5-5")
        import anthropic
        try:      # without a key the SDK uses the machine's `ant auth login` profile, if any
            self._client = anthropic.Anthropic(api_key=key) if key else anthropic.Anthropic()
        except anthropic.AnthropicError as e:
            raise LLMError(f"ANTHROPIC_API_KEY must be set ({e})") from e

    def generate_json(self, prompt: str, schema: type[T], system: str | None, max_output_tokens: int) -> tuple[T, dict]:
        kw = {"system": system} if system else {}
        resp = self._client.messages.parse(model=self.model_id, max_tokens=max_output_tokens, output_format=schema,
                                           messages=[{"role": "user", "content": prompt}], **kw)
        if resp.stop_reason == "refusal":
            raise LLMError(f"anthropic refused ({getattr(resp.stop_details, 'category', None)})")
        if resp.parsed_output is None:
            raise LLMError(f"anthropic returned no parsed output (stop_reason={resp.stop_reason})")
        return resp.parsed_output, {"input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens}


# ---------------------------------------------------------------------------- OpenAI-compatible
class OpenAICompatProvider:
    """Chat Completions in JSON mode; the schema goes in the prompt, so it works on servers without
    json_schema support (Ollama, DeepSeek, most OpenRouter models) and the reply is validated here."""
    name = "openai"

    def __init__(self, timeout: float = 300.0):
        self.key, self.model_id = env.get("OPENAI_API_KEY"), env.get("OPENAI_MODEL")
        self.url = env.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/") + "/chat/completions"
        if not self.model_id:
            raise LLMError("OPENAI_MODEL must be set")
        self.timeout = timeout

    def generate_json(self, prompt: str, schema: type[T], system: str | None, max_output_tokens: int) -> tuple[T, dict]:
        instr = ("\n\nReturn ONLY a JSON object matching this JSON schema. No prose, no code fence:\n"
                 + json.dumps(schema.model_json_schema(), separators=(",", ":")))
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt + instr}]
        r = httpx.post(self.url, timeout=self.timeout, json={
            "model": self.model_id, "messages": msgs, "max_tokens": max_output_tokens,
            "response_format": {"type": "json_object"}},
            headers={"content-type": "application/json", **({"authorization": f"Bearer {self.key}"} if self.key else {})})
        r.raise_for_status()
        payload = r.json()
        text = ((payload.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        if not text.strip():
            raise LLMError("openai-compatible endpoint returned no text")
        u = payload.get("usage") or {}
        return schema.model_validate_json(extract_json(text)), {
            "input_tokens": u.get("prompt_tokens", 0), "output_tokens": u.get("completion_tokens", 0)}


PROVIDERS = {"gemini": GeminiProvider, "anthropic": AnthropicProvider, "openai": OpenAICompatProvider,
             "minimax": MinimaxProvider}


# ---------------------------------------------------------------------------- manager
class LLM:
    """Primary + fallback with per-provider retries, concurrency helper and usage accounting."""

    def __init__(self, primary_model: str | None = None, attempts_per_provider: int = 2):
        primary = (env.get("LLM_PROVIDER") or "gemini").lower()
        if primary == "none":
            raise LLMError("no LLM configured (LLM_PROVIDER=none)")
        if primary not in PROVIDERS:
            raise LLMError(f"LLM_PROVIDER={primary!r}; choose one of {', '.join(PROVIDERS)}")
        self.providers = [GeminiProvider(model_id=primary_model) if primary == "gemini" else PROVIDERS[primary]()]
        for name in dict.fromkeys(n for n in ((env.get("LLM_FALLBACK") or "").lower(), "minimax") if n and n != primary):
            try:
                self.providers.append(PROVIDERS[name]())
            except (LLMError, KeyError) as e:
                log.info("fallback %s not configured: %s", name, e)
        self.attempts = attempts_per_provider
        self._lock = threading.Lock()
        self.usage: dict[str, dict] = {}
        self.out_of_quota: QuotaError | None = None   # once set, every call stops at once (no more waiting)

    @property
    def label(self) -> str:
        return " -> ".join(f"{p.name}:{p.model_id}" for p in self.providers)

    def generate_json(self, prompt: str, schema: type[T], system: str | None = None,
                      max_output_tokens: int = 16384) -> tuple[T, str]:
        """Returns (validated object, provider label that produced it)."""
        if self.out_of_quota:
            raise self.out_of_quota
        errors, quota = [], []
        for p in self.providers:
            attempt, throttled = 0, 0
            while attempt < self.attempts:
                try:
                    obj, usage = p.generate_json(prompt, schema, system, max_output_tokens)
                    self._record(p, usage)
                    return obj, f"{p.name}:{p.model_id}"
                except Exception as e:
                    msg = f"{type(e).__name__}: {str(e)[:300]}"
                    if looks_like_quota(msg):         # throttled: wait it out twice, then this provider is out
                        if self.out_of_quota:
                            raise self.out_of_quota
                        if throttled < len(THROTTLE_WAITS):
                            log.warning("llm %s throttled, waiting %ss: %s", p.name, THROTTLE_WAITS[throttled], e)
                            time.sleep(THROTTLE_WAITS[throttled])
                            throttled += 1
                            continue
                        quota.append((p, msg))
                        break
                    errors.append(f"{p.name}#{attempt + 1}: {msg[:200]}")
                    log.warning("llm %s attempt %d failed: %s", p.name, attempt + 1, e)
                    time.sleep(1.5 * (attempt + 1))
                    attempt += 1
        if quota and len(quota) == len(self.providers):  # every provider is out: stop the run, don't skip the name
            p, msg = quota[0]
            self.out_of_quota = self.out_of_quota or QuotaError(f"{p.name.capitalize()} ({p.model_id})", msg, used_up(msg))
            raise self.out_of_quota
        raise LLMError("; ".join(errors + [f"{p.name}: {m[:200]}" for p, m in quota]))

    def map_json(self, prompts: list[str], schema: type[T], system: str | None = None,
                 workers: int = 8, progress: str | None = None) -> list[tuple[T, str] | LLMError]:
        from .progress import Counter
        bar = Counter(progress, len(prompts)) if progress and prompts else None

        def one(p):
            try:
                return self.generate_json(p, schema, system)
            except LLMError as e:
                return e
            finally:
                if bar:
                    bar.tick()
        with ThreadPoolExecutor(max_workers=workers) as ex:
            return list(ex.map(one, prompts))

    def _record(self, p, usage):
        with self._lock:
            u = self.usage.setdefault(f"{p.name}:{p.model_id}", {"calls": 0, "input_tokens": 0, "output_tokens": 0})
            u["calls"] += 1
            u["input_tokens"] += usage.get("input_tokens", 0)
            u["output_tokens"] += usage.get("output_tokens", 0)
