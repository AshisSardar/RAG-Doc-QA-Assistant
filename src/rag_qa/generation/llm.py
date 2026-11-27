"""LLM client factory. This module is the ONLY place that calls an LLM provider.

Providers: `groq` (e.g. openai/gpt-oss-120b), `anthropic` (Claude), `fake` (tests).
Every provider implements `structured(system, user, schema)`: one chat call returning
a validated Pydantic object. Provider errors are mapped to LLMRateLimit / LLMProviderError.
"""

import json
from typing import Protocol, TypeVar

from pydantic import BaseModel, Field, ValidationError

from rag_qa.config import Settings
from rag_qa.generation.prompts import ANSWER_SYSTEM_PROMPT, IDK, build_user_message
from rag_qa.retrieval.retriever import RetrievedChunk

T = TypeVar("T", bound=BaseModel)


class AnswerOut(BaseModel):
    answer: str = Field(description="The grounded answer, or exactly \"I don't know\".")
    cited_chunk_ids: list[str] = Field(description="chunk_ids of the context blocks the answer relies on.")


class LLMError(RuntimeError):
    """Base class for provider-independent LLM errors."""


class LLMRefusal(LLMError):
    pass


class LLMRateLimit(LLMError):
    pass


class LLMProviderError(LLMError):
    pass


class LLMClient(Protocol):
    def structured(self, system: str, user: str, schema: type[T]) -> T: ...

    def generate_answer(self, question: str, chunks: list[RetrievedChunk]) -> AnswerOut: ...


class _AnswerMixin:
    def generate_answer(self, question: str, chunks: list[RetrievedChunk]) -> AnswerOut:
        return self.structured(ANSWER_SYSTEM_PROMPT, build_user_message(question, chunks), AnswerOut)  # type: ignore[attr-defined]


def _strict_schema(schema: type[BaseModel]) -> dict:
    """JSON schema with additionalProperties=false and all fields required (strict mode)."""
    js = schema.model_json_schema()

    def fix(node: dict) -> None:
        if node.get("type") == "object" and "properties" in node:
            node["additionalProperties"] = False
            node["required"] = list(node["properties"])
        for v in node.values():
            if isinstance(v, dict):
                fix(v)
        for d in node.get("$defs", {}).values():
            fix(d)

    fix(js)
    return js


class GroqLLM(_AnswerMixin):
    """Groq-hosted open models (gpt-oss) via the official `groq` SDK, JSON-schema output."""

    _EFFORT = {"low": "low", "medium": "medium", "high": "high", "xhigh": "high", "max": "high"}

    def __init__(self, model: str, effort: str, max_tokens: int, api_key: str | None = None) -> None:
        import groq

        self._groq = groq
        self._client = groq.Groq(api_key=api_key) if api_key else groq.Groq()
        self.model = model
        self.effort = self._EFFORT.get(effort, "low")
        self.max_tokens = max_tokens

    def structured(self, system: str, user: str, schema: type[T]) -> T:
        groq = self._groq
        try:
            resp = self._client.chat.completions.create(
                model=self.model,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": schema.__name__, "schema": _strict_schema(schema), "strict": True},
                },
                reasoning_effort=self.effort,
                max_completion_tokens=self.max_tokens,
                temperature=0,
            )
        except groq.RateLimitError as exc:
            raise LLMRateLimit(str(exc)) from exc
        except groq.APIError as exc:
            raise LLMProviderError(str(exc)) from exc

        choice = resp.choices[0]
        content = choice.message.content or ""
        try:
            return schema.model_validate(json.loads(content))
        except (json.JSONDecodeError, ValidationError) as exc:
            raise LLMProviderError(
                f"Invalid structured output (finish_reason={choice.finish_reason}): {content[:200]}"
            ) from exc


class AnthropicLLM(_AnswerMixin):
    """Claude via the official Anthropic SDK, with structured output."""

    FALLBACK_BETA = "server-side-fallback-2026-07-01"

    def __init__(self, model: str, effort: str, max_tokens: int, api_key: str | None = None) -> None:
        import anthropic

        self._anthropic = anthropic
        self._client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens

    def structured(self, system: str, user: str, schema: type[T]) -> T:
        anthropic = self._anthropic
        try:
            response = self._client.beta.messages.parse(
                model=self.model,
                max_tokens=self.max_tokens,
                system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                messages=[{"role": "user", "content": user}],
                output_format=schema,
                output_config={"effort": self.effort},
                # Server-side refusal fallback: re-runs on a fallback model if the request is declined.
                betas=[self.FALLBACK_BETA],
                fallbacks="default",
            )
        except anthropic.RateLimitError as exc:
            raise LLMRateLimit(str(exc)) from exc
        except anthropic.APIError as exc:
            raise LLMProviderError(str(exc)) from exc
        if response.stop_reason == "refusal":
            raise LLMRefusal(getattr(response.stop_details, "explanation", None) or "Request declined by the model")
        if response.parsed_output is None:
            raise LLMProviderError(f"No structured output (stop_reason={response.stop_reason})")
        return response.parsed_output


class FakeLLM:
    """Test double: answers with the first chunk's text and cites it. Never calls an API."""

    def __init__(self, answer: str | None = None, cited: list[str] | None = None) -> None:
        self._answer = answer
        self._cited = cited
        self.calls = 0

    def structured(self, system: str, user: str, schema: type[T]) -> T:
        raise NotImplementedError("FakeLLM only supports generate_answer")

    def generate_answer(self, question: str, chunks: list[RetrievedChunk]) -> AnswerOut:
        self.calls += 1
        if not chunks:
            return AnswerOut(answer=IDK, cited_chunk_ids=[])
        return AnswerOut(
            answer=self._answer if self._answer is not None else chunks[0].text[:200],
            cited_chunk_ids=self._cited if self._cited is not None else [chunks[0].chunk_id],
        )


def _build(settings: Settings, model: str, effort: str) -> LLMClient:
    if settings.llm_provider == "fake":
        return FakeLLM()
    if settings.llm_provider == "groq":
        return GroqLLM(model, effort, settings.llm_max_tokens, settings.groq_api_key)
    if settings.llm_provider == "anthropic":
        return AnthropicLLM(model, effort, settings.llm_max_tokens, settings.anthropic_api_key)
    raise ValueError(f"Unknown LLM provider: {settings.llm_provider}")


def get_llm(settings: Settings) -> LLMClient:
    """LLM that answers questions (LLM_MODEL)."""
    return _build(settings, settings.llm_model, settings.llm_effort)


def get_judge(settings: Settings) -> LLMClient:
    """LLM used as the eval judge (JUDGE_MODEL, same provider)."""
    return _build(settings, settings.judge_model, "medium")
