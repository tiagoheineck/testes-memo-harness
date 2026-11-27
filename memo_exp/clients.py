"""Clientes de chat com registro de custo e controle do orçamento de contexto."""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Protocol


class ContextOverflow(Exception):
    """O prompt não cabe no orçamento de contexto do executivo."""


class ParseError(Exception):
    """O executivo não devolveu JSON utilizável."""


@dataclass
class CallRecord:
    role: str            # "lm" ou "sm"
    phase: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    ok: bool
    error: str | None = None


@dataclass
class CallLog:
    records: list[CallRecord] = field(default_factory=list)

    def add(self, rec: CallRecord) -> None:
        self.records.append(rec)

    def summary(self) -> dict[str, Any]:
        def agg(role: str) -> dict[str, float]:
            rs = [r for r in self.records if r.role == role]
            return {
                f"{role}_calls": len(rs),
                f"{role}_prompt_tokens": sum(r.prompt_tokens for r in rs),
                f"{role}_completion_tokens": sum(r.completion_tokens for r in rs),
                f"{role}_latency_s": round(sum(r.latency_s for r in rs), 3),
            }
        return {**agg("lm"), **agg("sm")}

    def to_list(self) -> list[dict]:
        return [r.__dict__ for r in self.records]


class Chat(Protocol):
    async def __call__(self, prompt: str, *, phase: str, temperature: float, log: CallLog,
                       seed: int | None = None, json_mode: bool = False, max_tokens: int | None = None) -> str: ...


def extract_json(content: str) -> dict:
    """Mesmo critério do código oficial (remove cercas ```), com recuperação do primeiro objeto {...}."""
    if not content:
        raise ParseError("resposta vazia")
    s = content.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    try:
        out = json.loads(s.strip())
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", s, flags=re.S)
        if not m:
            raise ParseError(f"sem JSON: {content[:200]!r}")
        try:
            out = json.loads(m.group(0))
        except json.JSONDecodeError as e:
            raise ParseError(f"JSON inválido: {e}") from e
    if not isinstance(out, dict):
        raise ParseError("JSON não é um objeto")
    return out


_TOKENIZERS: dict[str, Any] = {}


def _tokenizer(path: str):
    if path not in _TOKENIZERS:
        from transformers import AutoTokenizer
        _TOKENIZERS[path] = AutoTokenizer.from_pretrained(path)
    return _TOKENIZERS[path]


class OpenAIChat:
    """Cliente para servidores compatíveis com a API da OpenAI (vLLM, llama.cpp)."""

    def __init__(self, base_url: str, role: str, *, max_model_len: int, max_new_tokens: int,
                 min_generation_tokens: int = 256, top_p: float = 0.95, tokenizer_path: str | None = None,
                 timeout: float = 600.0, model: str | None = None):
        from openai import AsyncOpenAI  # importação tardia: testes não precisam do pacote
        import httpx

        self.client = AsyncOpenAI(base_url=base_url, api_key="local", timeout=timeout,
                                  http_client=httpx.AsyncClient(limits=httpx.Limits(max_connections=256)))
        self.role = role
        self.model = model
        self.max_model_len = max_model_len
        self.max_new_tokens = max_new_tokens
        self.min_gen = min_generation_tokens
        self.top_p = top_p
        self.tokenizer = _tokenizer(tokenizer_path) if tokenizer_path else None

    async def resolve_model(self) -> str:
        if self.model is None:
            self.model = (await self.client.models.list()).data[0].id
        return self.model

    def count_prompt_tokens(self, prompt: str) -> int:
        if self.tokenizer is None:
            return int(len(prompt) / 3.5)
        ids = self.tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                                 add_generation_prompt=True, tokenize=True)
        return len(ids)

    async def __call__(self, prompt: str, *, phase: str, temperature: float, log: CallLog,
                       seed: int | None = None, json_mode: bool = False, max_tokens: int | None = None) -> str:
        model = await self.resolve_model()
        n_prompt = self.count_prompt_tokens(prompt)
        room = self.max_model_len - n_prompt - 8
        if room < self.min_gen:
            log.add(CallRecord(self.role, phase, n_prompt, 0, 0.0, False, "context_overflow"))
            raise ContextOverflow(f"{phase}: prompt de {n_prompt} tokens não cabe em {self.max_model_len}")
        kwargs: dict[str, Any] = dict(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=min(max_tokens or self.max_new_tokens, room),
            temperature=temperature,
            top_p=self.top_p,
        )
        if seed is not None:
            kwargs["seed"] = seed
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        t0 = time.perf_counter()
        try:
            resp = await self.client.chat.completions.create(**kwargs)
        except Exception as e:  # noqa: BLE001
            msg = str(e)
            dt = time.perf_counter() - t0
            if "maximum context length" in msg or "context length" in msg.lower():
                log.add(CallRecord(self.role, phase, n_prompt, 0, dt, False, "context_overflow"))
                raise ContextOverflow(msg) from e
            log.add(CallRecord(self.role, phase, n_prompt, 0, dt, False, msg[:300]))
            raise
        dt = time.perf_counter() - t0
        usage = getattr(resp, "usage", None)
        log.add(CallRecord(
            self.role, phase,
            getattr(usage, "prompt_tokens", n_prompt) if usage else n_prompt,
            getattr(usage, "completion_tokens", 0) if usage else 0,
            dt, True,
        ))
        return resp.choices[0].message.content or ""
