"""Resilient LLM client wrapper with automatic HTTP 429 multi-model and OpenAI-compatible fallback."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Optional

import requests
from google import genai
from google.genai import types

from code import config
from code.utils_retry import UsageTracker, call_with_retry


@dataclass
class LLMResponse:
    """Normalized JSON response and provenance metadata from an LLM/VLM call."""

    parsed_json: dict[str, Any]
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    fallback_events: list[dict[str, str]] = field(default_factory=list)
    raw_text: str = ""
    parse_error: Optional[str] = None


class MalformedLLMOutputError(ValueError):
    """Raised when an LLM response cannot be parsed as a valid JSON object."""

    def __init__(
        self,
        message: str,
        raw_text: str = "",
        provider: str = "",
        model: str = "",
        input_tokens: int = 0,
        output_tokens: int = 0,
        fallback_events: Optional[list[dict[str, str]]] = None,
    ) -> None:
        super().__init__(message)
        self.raw_text = raw_text
        self.provider = provider
        self.model = model
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.fallback_events = fallback_events or []


def is_quota_or_rate_limit_error(exc: Exception) -> bool:
    """Return True when an exception indicates HTTP 429, quota exhaustion, or retired model 404."""
    for attr in ("code", "status_code", "http_status"):
        val = getattr(exc, attr, None)
        if isinstance(val, int) and val in (404, 429):
            return True
    msg = str(exc).upper()
    return any(
        tok in msg
        for tok in (
            "429",
            "RESOURCE_EXHAUSTED",
            "RATE_LIMIT",
            "TOO MANY REQUESTS",
            "PERDAY",
            "PER DAY LIMIT EXCEEDED",
            "QUOTA",
            "404 NOT_FOUND",
        )
    )


def parse_json_response(raw_text: str) -> dict[str, Any]:
    """Parse an LLM JSON string into a dict, stripping optional markdown code fences."""
    cleaned = (raw_text or "").strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    parsed = json.loads(cleaned)
    if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
        return parsed[0]
    if isinstance(parsed, dict):
        return parsed
    raise ValueError(f"Expected JSON object from LLM, got {type(parsed).__name__}")


def _call_openai_compatible_fallback(
    base_url: str,
    api_key: str,
    model: str,
    system_instruction: Optional[str],
    contents: Any,
) -> tuple[str, int, int]:
    """Invoke an OpenAI-compatible /chat/completions endpoint as a secondary fallback."""
    if not isinstance(contents, str):
        # Collapse multimodal list prompts to text parts when falling back to text-only endpoint
        text_parts = [c for c in contents if isinstance(c, str)]
        user_content = "\n".join(text_parts)
    else:
        user_content = contents

    messages: list[dict[str, str]] = []
    if system_instruction:
        messages.append({"role": "system", "content": system_instruction})
    messages.append({"role": "user", "content": user_content})

    url = f"{base_url.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.1,
        "response_format": {"type": "json_object"},
    }
    resp = requests.post(url, headers=headers, json=payload, timeout=60)
    resp.raise_for_status()
    body = resp.json()
    text = body["choices"][0]["message"]["content"]
    usage = body.get("usage") or {}
    in_tok = int(usage.get("prompt_tokens") or 0)
    out_tok = int(usage.get("completion_tokens") or 0)
    return text or "", in_tok, out_tok


def _extract_raw_text_and_parse(
    response: Any,
) -> tuple[str, dict[str, Any]]:
    """Extract raw response text (or parsed Pydantic model) and parse as JSON object."""
    raw_text = getattr(response, "text", None)
    if raw_text is None or not str(raw_text).strip():
        parsed_attr = getattr(response, "parsed", None)
        if parsed_attr is not None:
            if hasattr(parsed_attr, "model_dump"):
                dumped = parsed_attr.model_dump()
                return json.dumps(dumped, ensure_ascii=False), dumped
            if isinstance(parsed_attr, dict):
                return json.dumps(parsed_attr, ensure_ascii=False), parsed_attr
        raw_text = "{}"
    raw_str = str(raw_text)
    return raw_str, parse_json_response(raw_str)


def generate_json_with_fallback(
    primary_model: str,
    contents: Any,
    system_instruction: Optional[str] = None,
    fallback_models: Optional[list[str]] = None,
    temperature: float = 0.1,
    usage_tracker: Optional[UsageTracker] = None,
    gemini_client: Optional[Any] = None,
    openai_fallback: Optional[dict[str, str]] = None,
    max_retries: int = config.MAX_RETRIES,
    response_schema: Optional[Any] = None,
    allow_invalid_json: bool = False,
) -> LLMResponse:
    """Call Gemini with structured JSON schema, exponential backoff, and 429 model fallback."""
    candidates: list[str] = [primary_model]
    for fb in (fallback_models if fallback_models is not None else config.GEMINI_FALLBACK_MODELS):
        if fb and fb not in candidates:
            candidates.append(fb)

    active_client = gemini_client
    if active_client is None and config.GEMINI_API_KEY.strip():
        active_client = genai.Client(
            api_key=config.GEMINI_API_KEY,
            http_options=types.HttpOptions(timeout=60000),
        )

    fallback_events: list[dict[str, str]] = []
    last_exc: Optional[Exception] = None

    gen_config_kwargs: dict[str, Any] = {"response_mime_type": "application/json"}
    if response_schema is not None:
        gen_config_kwargs["response_schema"] = response_schema
    if system_instruction is not None:
        gen_config_kwargs["system_instruction"] = system_instruction
    if temperature is not None:
        gen_config_kwargs["temperature"] = temperature
    gen_config = types.GenerateContentConfig(**gen_config_kwargs)

    for idx, model_name in enumerate(candidates if active_client is not None else []):
        try:
            response = call_with_retry(
                active_client.models.generate_content,
                model=model_name,
                contents=contents,
                config=gen_config,
                max_retries=max_retries,
            )
            usage = getattr(response, "usage_metadata", None)
            in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
            out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
            if usage_tracker is not None:
                usage_tracker.record(
                    model=model_name,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    provider="google-genai",
                )
            raw_text = str(getattr(response, "text", None) or "")
            try:
                raw_text, parsed = _extract_raw_text_and_parse(response)
            except Exception as parse_exc:
                err_msg = f"{type(parse_exc).__name__}: {parse_exc}"
                if allow_invalid_json:
                    return LLMResponse(
                        parsed_json={},
                        provider="google-genai",
                        model=model_name,
                        input_tokens=in_tok,
                        output_tokens=out_tok,
                        fallback_events=fallback_events,
                        raw_text=raw_text,
                        parse_error=err_msg,
                    )
                raise MalformedLLMOutputError(
                    err_msg,
                    raw_text=raw_text,
                    provider="google-genai",
                    model=model_name,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    fallback_events=fallback_events,
                ) from parse_exc

            return LLMResponse(
                parsed_json=parsed,
                provider="google-genai",
                model=model_name,
                input_tokens=in_tok,
                output_tokens=out_tok,
                fallback_events=fallback_events,
                raw_text=raw_text,
            )
        except MalformedLLMOutputError:
            raise
        except Exception as exc:
            last_exc = exc
            if is_quota_or_rate_limit_error(exc):
                next_target = (
                    candidates[idx + 1]
                    if idx + 1 < len(candidates)
                    else "openai-compatible-fallback"
                )
                fallback_events.append(
                    {
                        "from_model": model_name,
                        "to_model": next_target,
                        "reason": str(exc)[:240],
                    }
                )
                continue
            raise

    # Optional OpenAI-compatible secondary fallback if all Gemini models hit 429/quota
    oai_cfg = openai_fallback or {
        "base_url": config.OPENAI_FALLBACK_BASE_URL,
        "api_key": config.OPENAI_FALLBACK_API_KEY,
        "model": config.OPENAI_FALLBACK_MODEL,
    }
    if oai_cfg.get("base_url") and oai_cfg.get("api_key") and oai_cfg.get("model"):
        raw_text, in_tok, out_tok = _call_openai_compatible_fallback(
            base_url=oai_cfg["base_url"],
            api_key=oai_cfg["api_key"],
            model=oai_cfg["model"],
            system_instruction=system_instruction,
            contents=contents,
        )
        if usage_tracker is not None:
            usage_tracker.record(
                model=oai_cfg["model"],
                input_tokens=in_tok,
                output_tokens=out_tok,
                provider="openai-compatible",
            )
        try:
            parsed = parse_json_response(raw_text)
        except Exception as parse_exc:
            err_msg = f"{type(parse_exc).__name__}: {parse_exc}"
            if allow_invalid_json:
                return LLMResponse(
                    parsed_json={},
                    provider="openai-compatible",
                    model=oai_cfg["model"],
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    fallback_events=fallback_events,
                    raw_text=raw_text,
                    parse_error=err_msg,
                )
            raise MalformedLLMOutputError(
                err_msg,
                raw_text=raw_text,
                provider="openai-compatible",
                model=oai_cfg["model"],
                input_tokens=in_tok,
                output_tokens=out_tok,
                fallback_events=fallback_events,
            ) from parse_exc

        return LLMResponse(
            parsed_json=parsed,
            provider="openai-compatible",
            model=oai_cfg["model"],
            input_tokens=in_tok,
            output_tokens=out_tok,
            fallback_events=fallback_events,
            raw_text=raw_text,
        )

    if last_exc is not None:
        raise last_exc
    raise RuntimeError("No Gemini API key or fallback endpoint configured.")
