"""High-throughput async LLM router with connection pooling, single-flight, and SSE streaming."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from typing import Any

import httpx

from sentinel_gateway.config import ProviderName, Settings
from sentinel_gateway.schemas import ChatMessage

logger = logging.getLogger(__name__)

# Reference pricing (USD per 1,000 tokens: prompt_rate, completion_rate)
MODEL_PRICING_PER_1K: dict[str, tuple[float, float]] = {
    "gpt-4.1": (0.0020, 0.0080),
    "gpt-4.1-mini": (0.00040, 0.00160),
    "gpt-4o": (0.0025, 0.0100),
    "gpt-4o-mini": (0.00015, 0.00060),
    "gemini-3.5-flash-lite": (0.000075, 0.00030),
    "gemini-2.5-flash": (0.00015, 0.00060),
    "gemini-2.5-pro": (0.00125, 0.01000),
    "gemini-2.0-flash": (0.00010, 0.00040),
    "gemini-1.5-pro": (0.00125, 0.00500),
    "sentinel-demo-v1": (0.00015, 0.00060),
    "qwen3:8b": (0.00005, 0.00015),
    "qwen2.5:7b": (0.00005, 0.00015),
    "llama3.1:8b": (0.00005, 0.00015),
}

_PLACEHOLDER_RE = re.compile(r"<(?:NIK|PHONE|EMAIL|CARD|NPWP|BANK_ACCOUNT|MENTION)_\d+>")
_GEMINI_MODEL_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")

_INDONESIAN_HINTS = re.compile(
    r"(?i)\b(?:apa|bagaimana|jelaskan|tolong|saya|anda|yang|untuk|dengan|tidak|keamanan|"
    r"pembayaran|rekening|pelanggan|data\s+pribadi|nik|npwp|ktp|terima\s+kasih|halo|selamat)\b"
)


def estimate_tokens(text: str) -> int:
    """Estimate token count (~4 chars per token, minimum 1 for non-empty text)."""
    stripped = text.strip()
    if not stripped:
        return 0
    return max(1, math.ceil(len(stripped) / 4))


def estimate_messages_tokens(messages: list[ChatMessage]) -> int:
    """Estimate prompt tokens across chat messages including framing overhead."""
    return sum(estimate_tokens(m.text_content()) + 4 for m in messages)


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Compute estimated USD inference cost for a model and token usage."""
    p_rate, c_rate = MODEL_PRICING_PER_1K.get(model, (0.00015, 0.00060))
    cost = (prompt_tokens / 1000.0) * p_rate + (completion_tokens / 1000.0) * c_rate
    return round(cost, 6)


@asynccontextmanager
async def _borrow_http_client(
    shared_client: httpx.AsyncClient | None,
    timeout: float,
) -> AsyncIterator[httpx.AsyncClient]:
    """Yield shared persistent ``httpx.AsyncClient`` if available, else an ephemeral one."""
    if shared_client is not None:
        yield shared_client
        return
    async with httpx.AsyncClient(timeout=timeout) as temp_client:
        yield temp_client


@dataclass(frozen=True)
class ProviderResult:
    """Normalized response returned by any upstream LLM adapter."""

    content: str
    provider: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    fallback_used: bool = False
    coalesced: bool = False
    warning: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    finish_reason: str = "stop"


class LocalDemoProvider:
    """Deterministic offline LLM responder for zero-key demos, tests, and fallback."""

    def __init__(self, simulated_latency_ms: float = 12.0) -> None:
        self.simulated_latency_ms = simulated_latency_ms

    def _synthesize_reply(
        self,
        messages: list[ChatMessage],
        max_tokens: int | None = 512,
    ) -> str:
        user_messages = [m.text_content() for m in messages if m.role == "user"]
        latest = user_messages[-1] if user_messages else messages[-1].text_content()
        lower = latest.lower()
        is_id = bool(_INDONESIAN_HINTS.search(latest))
        placeholders = _PLACEHOLDER_RE.findall(latest)

        if placeholders:
            unique_tokens = ", ".join(dict.fromkeys(placeholders))
            if is_id:
                reply = (
                    f"Permintaan Anda telah diterima secara aman melalui Sentinel LLM Gateway. "
                    f"Referensi data sensitif yang terlindungi ({unique_tokens}) telah dicatat "
                    f"tanpa pernah terekspos dalam bentuk teks asli ke model upstream. "
                    f"Silakan konfirmasi jika Anda ingin melanjutkan verifikasi akun atau layanan."
                )
            else:
                reply = (
                    f"Your request was safely processed through Sentinel LLM Gateway. "
                    f"The protected sensitive references ({unique_tokens}) were handled as "
                    f"redacted placeholders without exposing raw PII to the upstream LLM. "
                    f"Let me know how you would like to proceed with this account inquiry."
                )
        elif any(k in lower for k in ("semantic cach", "tembolok semantik", "cache")):
            if is_id:
                reply = (
                    "Semantic caching menyimpan embedding vektor dari prompt yang dinormalisasi "
                    "dan membandingkan kueri baru menggunakan cosine similarity. Jika kemiripan "
                    "melampaui ambang batas (default 0.86), respons disajikan langsung dari SQLite "
                    "sehingga memangkas latensi dan biaya token LLM secara signifikan."
                )
            else:
                reply = (
                    "Semantic caching vectorizes normalized prompts and compares incoming queries "
                    "using cosine similarity against cached embeddings. When similarity exceeds "
                    "the configured threshold (default 0.86), Sentinel returns the cached answer "
                    "in sub-millisecond time—cutting both inference latency and LLM token spend."
                )
        elif any(k in lower for k in ("prompt injection", "jailbreak", "guardrail", "injeksi")):
            if is_id:
                reply = (
                    "Pertahanan prompt injection memerlukan strategi berlapis (defense-in-depth): "
                    "normalisasi Unicode/homoglyph, de-obfuskasi leetspeak & Base64, deteksi "
                    "instruction override/role hijacking/delimiter spoofing, dan isolasi tool."
                )
            else:
                reply = (
                    "Defending against prompt injection requires defense-in-depth: Unicode and "
                    "homoglyph normalization, leetspeak & Base64 decoding, weighted detection of "
                    "instruction overrides, role hijacking, delimiter spoofing, and tool isolation."
                )
        elif any(k in lower for k in ("pii", "uu pdp", "nik", "npwp", "data pribadi", "luhn")):
            if is_id:
                reply = (
                    "Sesuai prinsip perlindungan data pribadi (UU PDP No. 27 Tahun 2022), data "
                    "sensitif seperti NIK 16-digit, NPWP, nomor HP (+62/08), email, dan kartu "
                    "kredit wajib dideteksi dan disamarkan sebelum dikirim ke LLM eksternal "
                    "menggunakan token vault reversibel."
                )
            else:
                reply = (
                    "To comply with data privacy frameworks (including Indonesia's UU PDP Law "
                    "No. 27/2022 and GDPR), PII such as 16-digit Indonesian NIK, NPWP, mobile "
                    "numbers, emails, and Luhn-validated card numbers should be redacted into "
                    "reversible placeholders before leaving your trust boundary."
                )
        else:
            snippet = latest.strip().replace("\n", " ")[:140]
            if is_id:
                reply = (
                    f'[Sentinel Local Demo] Ringkasan respons untuk permintaan Anda: "{snippet}". '
                    "Gateway telah memverifikasi keamanan prompt, mencegah kebocoran PII, "
                    "dan mencatat metrik observabilitas secara real-time."
                )
            else:
                reply = (
                    f'[Sentinel Local Demo] Processed your request safely: "{snippet}". '
                    "Sentinel validated prompt guardrails, enforced PII privacy controls, and "
                    "recorded real-time latency and token telemetry."
                )

        if max_tokens is not None and len(reply) > max_tokens * 5:
            reply = reply[: max_tokens * 5].rstrip() + "..."
        return reply

    async def complete(
        self,
        messages: list[ChatMessage],
        model: str,
        temperature: float = 0.2,
        max_tokens: int | None = 512,
    ) -> ProviderResult:
        del temperature
        if self.simulated_latency_ms > 0:
            await asyncio.sleep(self.simulated_latency_ms / 1000.0)

        reply = self._synthesize_reply(messages, max_tokens=max_tokens)
        prompt_tokens = estimate_messages_tokens(messages)
        completion_tokens = estimate_tokens(reply)
        return ProviderResult(
            content=reply,
            provider="local-demo",
            model=model or "sentinel-demo-v1",
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    async def stream_complete(
        self,
        messages: list[ChatMessage],
        model: str,
        temperature: float = 0.2,
        max_tokens: int | None = 512,
    ) -> AsyncIterator[str]:
        del model, temperature
        reply = self._synthesize_reply(messages, max_tokens=max_tokens)
        words = reply.split(" ")
        step = 3
        delay = (self.simulated_latency_ms / 1000.0) / max(1, math.ceil(len(words) / step))
        for idx in range(0, len(words), step):
            if delay > 0:
                await asyncio.sleep(delay)
            piece = " ".join(words[idx : idx + step])
            if idx + step < len(words):
                piece += " "
            yield piece


class OllamaProvider:
    """Async adapter for local Ollama ``/api/chat`` REST API."""

    def __init__(
        self,
        base_url: str,
        timeout: float = 30.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._client = client

    async def complete(
        self,
        messages: list[ChatMessage],
        model: str,
        temperature: float = 0.2,
        max_tokens: int | None = 512,
        *,
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> ProviderResult:
        ollama_messages: list[dict[str, Any]] = []
        for m in messages:
            item: dict[str, Any] = {"role": m.role, "content": m.text_content()}
            if isinstance(m.content, list):
                images: list[str] = []
                for part in m.content:
                    if part.get("type") == "image_url":
                        image = part.get("image_url") or {}
                        url = image.get("url", "") if isinstance(image, dict) else ""
                        if url.startswith("data:") and "," in url:
                            images.append(url.split(",", 1)[1])
                if images:
                    item["images"] = images
            ollama_messages.append(item)
        payload: dict[str, Any] = {
            "model": model,
            "messages": ollama_messages,
            "stream": False,
            "options": {"temperature": temperature},
        }
        if max_tokens is not None:
            payload["options"]["num_predict"] = max_tokens
        if tools:
            payload["tools"] = tools
        if response_format and response_format.get("type") == "json_object":
            payload["format"] = "json"

        async with _borrow_http_client(self._client, self.timeout) as client:
            resp = await client.post(f"{self.base_url}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()

        message = data.get("message") or {}
        content = message.get("content") or ""
        prompt_tokens = int(data.get("prompt_eval_count") or estimate_messages_tokens(messages))
        completion_tokens = int(data.get("eval_count") or estimate_tokens(content))
        return ProviderResult(
            content=content,
            provider="ollama",
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            tool_calls=message.get("tool_calls"),
            finish_reason=str(data.get("done_reason") or "stop"),
        )

    async def stream_complete(
        self,
        messages: list[ChatMessage],
        model: str,
        temperature: float = 0.2,
        max_tokens: int | None = 512,
        *,
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> AsyncIterator[str]:
        ollama_messages: list[dict[str, Any]] = []
        for m in messages:
            item: dict[str, Any] = {"role": m.role, "content": m.text_content()}
            if isinstance(m.content, list):
                images = []
                for part in m.content:
                    if part.get("type") == "image_url":
                        image = part.get("image_url") or {}
                        url = image.get("url", "") if isinstance(image, dict) else ""
                        if url.startswith("data:") and "," in url:
                            images.append(url.split(",", 1)[1])
                if images:
                    item["images"] = images
            ollama_messages.append(item)
        payload: dict[str, Any] = {
            "model": model,
            "messages": ollama_messages,
            "stream": True,
            "options": {"temperature": temperature},
        }
        if max_tokens is not None:
            payload["options"]["num_predict"] = max_tokens
        if tools:
            payload["tools"] = tools
        if response_format and response_format.get("type") == "json_object":
            payload["format"] = "json"

        async with (
            _borrow_http_client(self._client, self.timeout) as client,
            client.stream("POST", f"{self.base_url}/api/chat", json=payload) as resp,
        ):
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.strip():
                    continue
                chunk = json.loads(line)
                delta = (chunk.get("message") or {}).get("content") or ""
                if delta:
                    yield delta

    async def stream_events(self, *args: Any, **kwargs: Any) -> AsyncIterator[dict[str, Any]]:
        """Stream normalized content/tool-call/finish events from Ollama."""
        messages, model = args[0], args[1]
        temperature = kwargs.pop("temperature", args[2] if len(args) > 2 else 0.2)
        max_tokens = kwargs.pop("max_tokens", args[3] if len(args) > 3 else 512)
        tools = kwargs.get("tools")
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": m.role, "content": m.text_content()} for m in messages],
            "stream": True,
            "options": {"temperature": temperature},
        }
        if max_tokens is not None:
            payload["options"]["num_predict"] = max_tokens
        if tools:
            payload["tools"] = tools
        async with (
            _borrow_http_client(self._client, self.timeout) as client,
            client.stream("POST", f"{self.base_url}/api/chat", json=payload) as resp,
        ):
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.strip():
                    continue
                chunk = json.loads(line)
                message = chunk.get("message") or {}
                if message.get("content"):
                    yield {"type": "content", "content": message["content"]}
                for call in message.get("tool_calls") or []:
                    yield {"type": "tool_call_delta", **call}
                if chunk.get("done"):
                    yield {"type": "finish", "reason": chunk.get("done_reason") or "stop"}


class GeminiProvider:
    """Async adapter for Google Gemini ``generateContent`` & ``streamGenerateContent`` APIs."""

    def __init__(
        self,
        api_key: str,
        timeout: float = 30.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.api_key = api_key
        self.timeout = timeout
        self._client = client

    @staticmethod
    def _build_payload(
        messages: list[ChatMessage],
        model: str,
        temperature: float,
        max_tokens: int | None,
        response_format: dict[str, Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        if not _GEMINI_MODEL_RE.fullmatch(model):
            raise ValueError("Invalid Gemini model identifier")

        system_parts = [m.text_content() for m in messages if m.role == "system"]
        contents = []
        for msg in messages:
            if msg.role == "system":
                continue
            role = "model" if msg.role == "assistant" else "user"
            parts: list[dict[str, Any]] = []
            if isinstance(msg.content, str):
                parts = [{"text": msg.content}]
            else:
                for item in msg.content:
                    if item.get("type") == "text":
                        parts.append({"text": item.get("text", "")})
                    elif item.get("type") == "image_url":
                        image = item.get("image_url") or {}
                        url = image.get("url", "") if isinstance(image, dict) else ""
                        if url.startswith("data:") and "," in url:
                            header, data = url.split(",", 1)
                            mime = header[5:].split(";", 1)[0] or "image/png"
                            parts.append({"inlineData": {"mimeType": mime, "data": data}})
                        elif url:
                            parts.append({"fileData": {"fileUri": url}})
            contents.append({"role": role, "parts": parts or [{"text": ""}]})

        if not contents:
            fallback_text = "\n".join(system_parts) if system_parts else ""
            contents.append({"role": "user", "parts": [{"text": fallback_text}]})
            system_parts = []

        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {"temperature": temperature},
        }
        if max_tokens is not None:
            payload["generationConfig"]["maxOutputTokens"] = max_tokens
        if response_format and response_format.get("type") == "json_object":
            payload["generationConfig"]["responseMimeType"] = "application/json"
        if system_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n".join(system_parts)}]}
        if tools:
            declarations = []
            for tool in tools:
                fn = tool.get("function", tool)
                declarations.append(
                    {
                        "name": fn.get("name"),
                        "description": fn.get("description", ""),
                        "parameters": fn.get("parameters", {"type": "object"}),
                    }
                )
            payload["tools"] = [{"functionDeclarations": declarations}]
        return payload

    async def complete(
        self,
        messages: list[ChatMessage],
        model: str,
        temperature: float = 0.2,
        max_tokens: int | None = 512,
        *,
        tools: list[dict[str, Any]] | None = None,
    ) -> ProviderResult:
        payload = self._build_payload(messages, model, temperature, max_tokens, tools=tools)
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent"
        )
        headers = {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }
        async with _borrow_http_client(self._client, self.timeout) as client:
            resp = await client.post(url, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()

        candidates = data.get("candidates") or []
        parts = ((candidates[0].get("content") or {}).get("parts") or []) if candidates else []
        content = "".join(p.get("text") or "" for p in parts if isinstance(p, dict))
        usage = data.get("usageMetadata") or {}
        prompt_tokens = int(usage.get("promptTokenCount") or estimate_messages_tokens(messages))
        completion_tokens = int(usage.get("candidatesTokenCount") or estimate_tokens(content))
        return ProviderResult(
            content=content,
            provider="gemini",
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    async def stream_complete(
        self,
        messages: list[ChatMessage],
        model: str,
        temperature: float = 0.2,
        max_tokens: int | None = 512,
        *,
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[str]:
        payload = self._build_payload(messages, model, temperature, max_tokens, tools=tools)
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:streamGenerateContent?alt=sse"
        )
        headers = {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }
        async with (
            _borrow_http_client(self._client, self.timeout) as client,
            client.stream("POST", url, json=payload, headers=headers) as resp,
        ):
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if not raw or raw == "[DONE]":
                    continue
                data = json.loads(raw)
                candidates = data.get("candidates") or []
                parts = (
                    ((candidates[0].get("content") or {}).get("parts") or [])
                    if candidates
                    else []
                )
                delta = "".join(p.get("text") or "" for p in parts if isinstance(p, dict))
                if delta:
                    yield delta


class OpenAIProvider:
    """Async adapter for OpenAI and OpenAI-compatible ``/v1/chat/completions`` endpoints."""

    def __init__(
        self,
        api_key: str,
        base_url: str,
        timeout: float = 30.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._client = client

    async def complete(
        self,
        messages: list[ChatMessage],
        model: str,
        temperature: float = 0.2,
        max_tokens: int | None = 512,
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> ProviderResult:
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": temperature,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if tools:
            payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
        if response_format is not None:
            payload["response_format"] = response_format

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        async with _borrow_http_client(self._client, self.timeout) as client:
            resp = await client.post(
                f"{self.base_url}/chat/completions", json=payload, headers=headers
            )
            resp.raise_for_status()
            data = resp.json()

        choices = data.get("choices") or []
        message = (choices[0].get("message") or {}) if choices else {}
        content = message.get("content") or ""
        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or estimate_messages_tokens(messages))
        completion_tokens = int(usage.get("completion_tokens") or estimate_tokens(content))
        return ProviderResult(
            content=content,
            provider="openai",
            model=data.get("model") or model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            tool_calls=message.get("tool_calls"),
            finish_reason=str((choices[0].get("finish_reason") if choices else None) or "stop"),
        )

    async def stream_complete(
        self,
        messages: list[ChatMessage],
        model: str,
        temperature: float = 0.2,
        max_tokens: int | None = 512,
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> AsyncIterator[str]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": temperature,
            "stream": True,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if tools:
            payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
        if response_format is not None:
            payload["response_format"] = response_format

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        async with (
            _borrow_http_client(self._client, self.timeout) as client,
            client.stream(
                "POST", f"{self.base_url}/chat/completions", json=payload, headers=headers
            ) as resp,
        ):
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if not raw or raw == "[DONE]":
                    break
                data = json.loads(raw)
                choices = data.get("choices") or []
                delta = ((choices[0].get("delta") or {}).get("content") or "") if choices else ""
                if delta:
                    yield delta

    async def stream_events(self, *args: Any, **kwargs: Any) -> AsyncIterator[dict[str, Any]]:
        """Stream normalized OpenAI-compatible content/tool-call/finish events."""
        messages, model = args[0], args[1]
        temperature = kwargs.pop("temperature", args[2] if len(args) > 2 else 0.2)
        max_tokens = kwargs.pop("max_tokens", args[3] if len(args) > 3 else 512)
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": temperature,
            "stream": True,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        for key in ("tools", "tool_choice", "response_format"):
            if kwargs.get(key) is not None:
                payload[key] = kwargs[key]
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        async with (
            _borrow_http_client(self._client, self.timeout) as client,
            client.stream(
                "POST", f"{self.base_url}/chat/completions", json=payload, headers=headers
            ) as resp,
        ):
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if not raw:
                    continue
                if raw == "[DONE]":
                    yield {"type": "finish", "reason": "stop"}
                    break
                data = json.loads(raw)
                choice = (data.get("choices") or [{}])[0]
                delta = choice.get("delta") or {}
                if delta.get("content"):
                    yield {"type": "content", "content": delta["content"]}
                for call in delta.get("tool_calls") or []:
                    yield {"type": "tool_call_delta", **call}
                if choice.get("finish_reason"):
                    yield {
                        "type": "finish",
                        "reason": choice["finish_reason"],
                        "usage": data.get("usage"),
                    }


class AnthropicProvider:
    """Native Anthropic Messages API adapter."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.anthropic.com/v1",
        timeout: float = 30.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._client = client

    async def complete(
        self,
        messages: list[ChatMessage],
        model: str,
        temperature: float = 0.2,
        max_tokens: int | None = 512,
        **kwargs: Any,
    ) -> ProviderResult:
        system = "\n".join(
            m.text_content() for m in messages if m.role in {"system", "developer"}
        )
        anth_msgs = [
            {
                "role": "assistant" if m.role == "assistant" else "user",
                "content": m.content,
            }
            for m in messages
            if m.role not in {"system", "developer"}
        ]
        payload: dict[str, Any] = {
            "model": model,
            "messages": anth_msgs,
            "temperature": temperature,
            "max_tokens": max_tokens or 512,
        }
        if system:
            payload["system"] = system
        if kwargs.get("tools"):
            payload["tools"] = kwargs["tools"]
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        async with _borrow_http_client(self._client, self.timeout) as client:
            resp = await client.post(
                f"{self.base_url}/messages", json=payload, headers=headers
            )
            resp.raise_for_status()
            data = resp.json()
        blocks = data.get("content") or []
        text = "".join(
            b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text"
        )
        calls = [b for b in blocks if isinstance(b, dict) and b.get("type") == "tool_use"] or None
        usage = data.get("usage") or {}
        in_tok = int(usage.get("input_tokens") or estimate_messages_tokens(messages))
        out_tok = int(usage.get("output_tokens") or estimate_tokens(text))
        return ProviderResult(
            content=text,
            provider="anthropic",
            model=data.get("model") or model,
            prompt_tokens=in_tok,
            completion_tokens=out_tok,
            tool_calls=calls,
            finish_reason=str(data.get("stop_reason") or "stop"),
        )

    def _build_stream_payload(
        self,
        messages: list[ChatMessage],
        model: str,
        temperature: float,
        max_tokens: int | None,
        tools: list[dict[str, Any]] | None,
    ) -> dict[str, Any]:
        system = "\n".join(
            m.text_content() for m in messages if m.role in {"system", "developer"}
        )
        payload: dict[str, Any] = {
            "model": model,
            "messages": [
                {
                    "role": "assistant" if m.role == "assistant" else "user",
                    "content": m.content,
                }
                for m in messages
                if m.role not in {"system", "developer"}
            ],
            "temperature": temperature,
            "max_tokens": max_tokens or 512,
            "stream": True,
        }
        if system:
            payload["system"] = system
        if tools:
            payload["tools"] = tools
        return payload

    async def stream_events(
        self,
        messages: list[ChatMessage],
        model: str,
        temperature: float = 0.2,
        max_tokens: int | None = 512,
        *,
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Stream normalized content / tool-call / finish events from the Messages API."""
        payload = self._build_stream_payload(
            messages, model, temperature, max_tokens, tools
        )
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        async with (
            _borrow_http_client(self._client, self.timeout) as client,
            client.stream(
                "POST", f"{self.base_url}/messages", json=payload, headers=headers
            ) as resp,
        ):
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if not raw:
                    continue
                data = json.loads(raw)
                event_type = data.get("type")
                if event_type == "content_block_start":
                    block = data.get("content_block") or {}
                    if block.get("type") == "tool_use":
                        yield {
                            "type": "tool_call_delta",
                            "index": data.get("index", 0),
                            "id": block.get("id"),
                            "name": block.get("name"),
                            "arguments": "",
                        }
                    elif block.get("text"):
                        yield {"type": "content", "content": block["text"]}
                elif event_type == "content_block_delta":
                    delta = data.get("delta") or {}
                    if delta.get("type") == "text_delta" and delta.get("text"):
                        yield {"type": "content", "content": delta["text"]}
                    elif delta.get("type") == "input_json_delta":
                        yield {
                            "type": "tool_call_delta",
                            "index": data.get("index", 0),
                            "arguments": delta.get("partial_json") or "",
                        }
                elif event_type == "message_delta":
                    delta = data.get("delta") or {}
                    if delta.get("stop_reason"):
                        yield {
                            "type": "finish",
                            "reason": delta["stop_reason"],
                            "usage": data.get("usage"),
                        }
                elif event_type == "message_stop":
                    yield {"type": "finish", "reason": "stop"}

    async def stream_complete(
        self,
        messages: list[ChatMessage],
        model: str,
        temperature: float = 0.2,
        max_tokens: int | None = 512,
        *,
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[str]:
        """Yield only assistant text deltas for the OpenAI-compatible SSE path."""
        async for event in self.stream_events(
            messages, model, temperature, max_tokens, tools=tools
        ):
            if event["type"] == "content" and event.get("content"):
                yield event["content"]


def _format_safe_provider_error(exc: Exception) -> str:
    """Return a sanitized error summary that never leaks API keys, URLs, or stack traces."""
    if isinstance(exc, httpx.HTTPStatusError):
        return f"upstream HTTP {exc.response.status_code}"
    if isinstance(exc, httpx.TimeoutException):
        return "upstream request timed out"
    if isinstance(exc, httpx.RequestError):
        return "upstream connection failed"
    if isinstance(exc, RuntimeError | ValueError):
        return str(exc)
    return type(exc).__name__


class ProviderRouter:
    """Routes calls over a pooled AsyncClient with single-flight coalescing & SSE streaming."""

    def __init__(self, settings: Settings, simulated_demo_latency_ms: float = 12.0) -> None:
        self.settings = settings
        self.local_demo = LocalDemoProvider(simulated_latency_ms=simulated_demo_latency_ms)
        self._http_client: httpx.AsyncClient | None = None
        self._inflight: dict[str, asyncio.Task[ProviderResult]] = {}

    def _get_http_client(self) -> httpx.AsyncClient:
        if self._http_client is None or self._http_client.is_closed:
            limits = httpx.Limits(
                max_connections=100,
                max_keepalive_connections=32,
                keepalive_expiry=30.0,
            )
            self._http_client = httpx.AsyncClient(
                timeout=self.settings.provider_timeout_seconds,
                limits=limits,
            )
        return self._http_client

    async def aclose(self) -> None:
        """Close persistent HTTP connection pool cleanly on application shutdown."""
        if self._http_client is not None and not self._http_client.is_closed:
            await self._http_client.aclose()
            self._http_client = None

    def resolve_provider_and_model(
        self,
        requested_provider: ProviderName | None = None,
        requested_model: str | None = None,
    ) -> tuple[ProviderName, str]:
        """Resolve effective provider and model name with explicit model-prefix routing."""
        if requested_provider is not None:
            provider: ProviderName = requested_provider
        elif requested_model:
            lower = requested_model.strip().lower()
            if lower.startswith("sentinel-demo"):
                provider = "local-demo"
            elif lower.startswith("gemini-") and self.settings.gemini_api_key:
                provider = "gemini"
            elif lower.startswith("claude-") and self.settings.anthropic_api_key:
                provider = "anthropic"
            elif lower.startswith("deepseek-") and self.settings.deepseek_api_key:
                provider = "deepseek"
            elif (
                lower.startswith(("gpt-", "o1", "o3", "o4", "chatgpt-"))
                and self.settings.openai_api_key
            ):
                provider = "openai"
            else:
                provider = self.settings.provider
        else:
            provider = self.settings.provider

        if requested_model:
            return provider, requested_model
        if provider == "anthropic":
            return provider, self.settings.anthropic_model
        if provider == "deepseek":
            return provider, self.settings.deepseek_model
        if provider == "ollama":
            return provider, self.settings.ollama_model
        if provider == "gemini":
            return provider, self.settings.gemini_model
        if provider == "openai":
            return provider, self.settings.openai_model
        return provider, self.settings.model

    def list_available_models(self) -> list[dict[str, Any]]:
        """Return OpenAI-compatible model descriptors ONLY for configured/callable backends."""
        candidates: list[tuple[str, str]] = []
        if self.settings.provider == "local-demo" or self.settings.fallback_to_local_demo:
            candidates.append((self.settings.model, "sentinel-local-demo"))
        if self.settings.provider == "ollama":
            candidates.append((self.settings.ollama_model, "ollama"))
        if self.settings.gemini_api_key:
            candidates.append((self.settings.gemini_model, "google-gemini"))
        if self.settings.anthropic_api_key:
            candidates.append((self.settings.anthropic_model, "anthropic"))
        if self.settings.deepseek_api_key:
            candidates.append((self.settings.deepseek_model, "deepseek"))
        if self.settings.openai_api_key:
            candidates.append((self.settings.openai_model, "openai"))

        seen: set[str] = set()
        models: list[dict[str, Any]] = []
        for model_id, owner in candidates:
            if model_id and model_id not in seen:
                seen.add(model_id)
                models.append(
                    {
                        "id": model_id,
                        "object": "model",
                        "created": 1735689600,
                        "owned_by": owner,
                    }
                )
        return models

    async def _dispatch_once(
        self,
        messages: list[ChatMessage],
        provider: ProviderName,
        model: str,
        temperature: float,
        max_tokens: int | None,
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> ProviderResult:
        attempts: list[tuple[ProviderName, str]] = [(provider, model)]
        attempts.extend(self.fallback_candidates(provider))

        last_exc: Exception | None = None
        for index, (attempt_provider, attempt_model) in enumerate(attempts):
            try:
                result = await self._invoke_provider(
                    messages,
                    attempt_provider,
                    attempt_model,
                    temperature,
                    max_tokens,
                    tools=tools,
                    tool_choice=tool_choice,
                    response_format=response_format,
                )
            except (httpx.HTTPError, TimeoutError, RuntimeError, ValueError) as exc:
                last_exc = exc
                if index + 1 < len(attempts):
                    logger.warning(
                        "Provider '%s' failed (%s); failing over to '%s'.",
                        attempt_provider,
                        _format_safe_provider_error(exc),
                        attempts[index + 1][0],
                    )
                continue
            if index > 0:
                return replace(
                    result,
                    fallback_used=True,
                    warning=(
                        f"Upstream provider '{provider}' unavailable "
                        f"({_format_safe_provider_error(last_exc)}); "
                        f"served by fallback provider '{attempt_provider}'."
                    ),
                )
            return result

        allow_fallback = (
            self.settings.fallback_to_local_demo
            and self.settings.environment.lower() != "production"
        )
        if not allow_fallback:
            if last_exc is not None:
                raise last_exc
            raise RuntimeError(f"Provider '{provider}' is unavailable")
        fallback = await self.local_demo.complete(
            messages, "sentinel-demo-v1", temperature, max_tokens
        )
        return ProviderResult(
            content=fallback.content,
            provider=fallback.provider,
            model=fallback.model,
            prompt_tokens=fallback.prompt_tokens,
            completion_tokens=fallback.completion_tokens,
            fallback_used=True,
            warning=(
                f"Upstream provider '{provider}' unavailable "
                f"({_format_safe_provider_error(last_exc) if last_exc else 'no adapter'}); "
                "fell back to local-demo."
            ),
        )

    async def _invoke_provider(
        self,
        messages: list[ChatMessage],
        provider: ProviderName,
        model: str,
        temperature: float,
        max_tokens: int | None,
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> ProviderResult:
        """Call exactly one provider adapter, letting its error propagate to the chain."""
        if provider == "local-demo":
            return await self.local_demo.complete(messages, model, temperature, max_tokens)

        client = self._get_http_client()
        if provider == "ollama":
            return await OllamaProvider(
                self.settings.ollama_base_url,
                self.settings.provider_timeout_seconds,
                client=client,
            ).complete(
                messages,
                model,
                temperature,
                max_tokens,
                tools=tools,
                response_format=response_format,
            )
        if provider == "gemini":
            if not self.settings.gemini_api_key:
                raise RuntimeError("SENTINEL_GEMINI_API_KEY is not configured")
            return await GeminiProvider(
                self.settings.gemini_api_key,
                self.settings.provider_timeout_seconds,
                client=client,
            ).complete(
                messages, model, temperature, max_tokens, tools=tools
            )
        if provider == "openai":
            if not self.settings.openai_api_key:
                raise RuntimeError("SENTINEL_OPENAI_API_KEY is not configured")
            return await OpenAIProvider(
                self.settings.openai_api_key,
                self.settings.openai_base_url,
                self.settings.provider_timeout_seconds,
                client=client,
            ).complete(
                messages,
                model,
                temperature,
                max_tokens,
                tools=tools,
                tool_choice=tool_choice,
                response_format=response_format,
            )
        if provider == "deepseek":
            if not self.settings.deepseek_api_key:
                raise RuntimeError("SENTINEL_DEEPSEEK_API_KEY is not configured")
            result = await OpenAIProvider(
                self.settings.deepseek_api_key,
                self.settings.deepseek_base_url,
                self.settings.provider_timeout_seconds,
                client=client,
            ).complete(
                messages,
                model,
                temperature,
                max_tokens,
                tools=tools,
                tool_choice=tool_choice,
                response_format=response_format,
            )
            return replace(result, provider="deepseek")
        if provider == "anthropic":
            if not self.settings.anthropic_api_key:
                raise RuntimeError("SENTINEL_ANTHROPIC_API_KEY is not configured")
            return await AnthropicProvider(
                self.settings.anthropic_api_key,
                self.settings.anthropic_base_url,
                self.settings.provider_timeout_seconds,
                client=client,
            ).complete(messages, model, temperature, max_tokens, tools=tools)

        return await self.local_demo.complete(messages, model, temperature, max_tokens)

    def fallback_candidates(self, primary: ProviderName) -> list[tuple[ProviderName, str]]:
        """Resolve the configured cross-provider failover chain for ``primary``."""
        raw = (self.settings.provider_fallback_chain or "").strip()
        limit = self.settings.provider_fallback_max
        if not raw or limit <= 0:
            return []
        chain: list[tuple[ProviderName, str]] = []
        for entry in raw.split(","):
            name = entry.strip().lower()
            if not name or name == primary or not self._provider_ready(name):
                continue
            if any(name == existing for existing, _ in chain):
                continue
            chain.append((name, self.resolve_provider_and_model(name, None)[1]))  # type: ignore[arg-type]
            if len(chain) >= limit:
                break
        return chain

    def _provider_ready(self, name: str) -> bool:
        """Return True when ``name`` has the credentials/endpoint it needs to be called."""
        if name == "local-demo":
            return True
        if name == "ollama":
            return bool(self.settings.ollama_base_url)
        if name == "gemini":
            return bool(self.settings.gemini_api_key)
        if name == "openai":
            return bool(self.settings.openai_api_key)
        if name == "anthropic":
            return bool(self.settings.anthropic_api_key)
        if name == "deepseek":
            return bool(self.settings.deepseek_api_key)
        return False

    async def generate(
        self,
        messages: list[ChatMessage],
        requested_provider: ProviderName | None = None,
        requested_model: str | None = None,
        temperature: float = 0.2,
        max_tokens: int | None = 512,
        coalesce_key: str | None = None,
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> ProviderResult:
        """Dispatch request with cancellation-safe single-flight stampede protection."""
        provider, model = self.resolve_provider_and_model(requested_provider, requested_model)
        if not coalesce_key:
            return await self._dispatch_once(
                messages,
                provider,
                model,
                temperature,
                max_tokens,
                tools=tools,
                tool_choice=tool_choice,
                response_format=response_format,
            )

        existing = self._inflight.get(coalesce_key)
        if existing is not None:
            shared = await asyncio.shield(existing)
            return replace(shared, coalesced=True)

        task: asyncio.Task[ProviderResult] = asyncio.create_task(
            self._dispatch_once(
                messages,
                provider,
                model,
                temperature,
                max_tokens,
                tools=tools,
                tool_choice=tool_choice,
                response_format=response_format,
            )
        )
        self._inflight[coalesce_key] = task

        def _cleanup(done_task: asyncio.Task[ProviderResult]) -> None:
            if self._inflight.get(coalesce_key) is done_task:
                self._inflight.pop(coalesce_key, None)
            if not done_task.cancelled():
                done_task.exception()

        task.add_done_callback(_cleanup)
        return await asyncio.shield(task)

    async def stream(
        self,
        messages: list[ChatMessage],
        requested_provider: ProviderName | None = None,
        requested_model: str | None = None,
        temperature: float = 0.2,
        max_tokens: int | None = 512,
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> tuple[str, str, str | None, bool, AsyncIterator[str]]:
        """Prepare an async chunk stream: (provider, model, warning, fallback_used, iter)."""
        provider, model = self.resolve_provider_and_model(requested_provider, requested_model)
        if provider == "local-demo":
            return (
                "local-demo",
                model,
                None,
                False,
                self.local_demo.stream_complete(messages, model, temperature, max_tokens),
            )

        attempts: list[tuple[ProviderName, str]] = [(provider, model)]
        attempts.extend(self.fallback_candidates(provider))

        last_exc: Exception | None = None
        for index, (attempt_provider, attempt_model) in enumerate(attempts):
            try:
                raw_iter = self._build_stream(
                    attempt_provider,
                    attempt_model,
                    messages,
                    temperature,
                    max_tokens,
                    tools=tools,
                    tool_choice=tool_choice,
                    response_format=response_format,
                )
                # Prime first chunk so connection/auth errors trigger clean fallback
                # before the gateway commits an HTTP 200 SSE response.
                aiter = raw_iter.__aiter__()
                first_chunk = await aiter.__anext__()
            except StopAsyncIteration:

                async def _empty() -> AsyncIterator[str]:
                    if False:
                        yield ""

                return attempt_provider, attempt_model, None, index > 0, _empty()
            except (httpx.HTTPError, TimeoutError, RuntimeError, ValueError) as exc:
                last_exc = exc
                if index + 1 < len(attempts):
                    logger.warning(
                        "Streaming provider '%s' failed (%s); failing over to '%s'.",
                        attempt_provider,
                        _format_safe_provider_error(exc),
                        attempts[index + 1][0],
                    )
                continue

            async def _chained(
                _first: str = first_chunk, _iter: Any = aiter
            ) -> AsyncIterator[str]:
                yield _first
                async for piece in _iter:
                    yield piece

            warn = None
            if index > 0:
                warn = (
                    f"Upstream provider '{provider}' unavailable "
                    f"({_format_safe_provider_error(last_exc)}); "
                    f"streamed by fallback provider '{attempt_provider}'."
                )
            return attempt_provider, attempt_model, warn, index > 0, _chained()

        allow_fallback = (
            self.settings.fallback_to_local_demo
            and self.settings.environment.lower() != "production"
        )
        if not allow_fallback:
            if last_exc is not None:
                raise last_exc
            raise RuntimeError(f"Provider '{provider}' is unavailable")
        warn = (
            f"Upstream provider '{provider}' unavailable "
            f"({_format_safe_provider_error(last_exc) if last_exc else 'no adapter'}); "
            "fell back to local-demo."
        )
        return (
            "local-demo",
            "sentinel-demo-v1",
            warn,
            True,
            self.local_demo.stream_complete(
                messages, "sentinel-demo-v1", temperature, max_tokens
            ),
        )

    def _build_stream(
        self,
        provider: ProviderName,
        model: str,
        messages: list[ChatMessage],
        temperature: float,
        max_tokens: int | None,
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> AsyncIterator[str]:
        """Build the text-chunk iterator for exactly one provider adapter."""
        client = self._get_http_client()
        if provider == "ollama":
            return OllamaProvider(
                self.settings.ollama_base_url,
                self.settings.provider_timeout_seconds,
                client=client,
            ).stream_complete(
                messages,
                model,
                temperature,
                max_tokens,
                tools=tools,
                response_format=response_format,
            )
        if provider == "gemini":
            if not self.settings.gemini_api_key:
                raise RuntimeError("SENTINEL_GEMINI_API_KEY is not configured")
            return GeminiProvider(
                self.settings.gemini_api_key,
                self.settings.provider_timeout_seconds,
                client=client,
            ).stream_complete(messages, model, temperature, max_tokens, tools=tools)
        if provider == "anthropic":
            if not self.settings.anthropic_api_key:
                raise RuntimeError("SENTINEL_ANTHROPIC_API_KEY is not configured")
            return AnthropicProvider(
                self.settings.anthropic_api_key,
                self.settings.anthropic_base_url,
                self.settings.provider_timeout_seconds,
                client=client,
            ).stream_complete(messages, model, temperature, max_tokens, tools=tools)
        if provider == "openai":
            if not self.settings.openai_api_key:
                raise RuntimeError("SENTINEL_OPENAI_API_KEY is not configured")
            return OpenAIProvider(
                self.settings.openai_api_key,
                self.settings.openai_base_url,
                self.settings.provider_timeout_seconds,
                client=client,
            ).stream_complete(
                messages,
                model,
                temperature,
                max_tokens,
                tools=tools,
                tool_choice=tool_choice,
                response_format=response_format,
            )
        if provider == "deepseek":
            if not self.settings.deepseek_api_key:
                raise RuntimeError("SENTINEL_DEEPSEEK_API_KEY is not configured")
            return OpenAIProvider(
                self.settings.deepseek_api_key,
                self.settings.deepseek_base_url,
                self.settings.provider_timeout_seconds,
                client=client,
            ).stream_complete(
                messages,
                model,
                temperature,
                max_tokens,
                tools=tools,
                tool_choice=tool_choice,
                response_format=response_format,
            )
        return self.local_demo.stream_complete(messages, model, temperature, max_tokens)
