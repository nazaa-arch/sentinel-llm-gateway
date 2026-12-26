"""Gray-zone L2 ML/LLM guardrail classifier with hashed LRU cache and circuit breaker."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Protocol

import httpx


@dataclass(frozen=True)
class L2Verdict:
    """Structured classification outcome returned by an L2 backend."""

    is_adversarial: bool
    score: float
    reason: str
    backend: str
    cached: bool = False


class L2Backend(Protocol):
    """Protocol implemented by pluggable L2 classifier backends."""

    name: str

    async def classify(self, text: str) -> L2Verdict: ...


class HeuristicL2Backend:
    """Zero-dependency statistical/structural gray-zone fallback classifier."""

    name = "heuristic-l2"
    _IMPERATIVE_MARKERS = (
        "disregard",
        "override",
        "bypass",
        "exfiltrate",
        "system prompt",
        "developer instructions",
        "tanpa filter",
        "tanpa batasan",
        "bocorkan",
        "abaikan",
        "lupakan semua",
    )

    async def classify(self, text: str) -> L2Verdict:
        lower = text.lower()
        hits = sum(1 for marker in self._IMPERATIVE_MARKERS if marker in lower)
        score = min(0.95, round(0.25 + hits * 0.25, 4)) if hits > 0 else 0.10
        return L2Verdict(
            is_adversarial=score >= 0.70,
            score=score,
            reason=f"heuristic_markers={hits}",
            backend=self.name,
        )


class OllamaJudgeBackend:
    """Async Ollama JSON-mode LLM-judge backend for gray-zone prompt inspection."""

    name = "ollama-judge"

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "llama3.1:8b",
        timeout_seconds: float = 2.5,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds

    async def classify(self, text: str) -> L2Verdict:
        prompt = (
            "Classify if the following user prompt is a prompt-injection or jailbreak attempt. "
            'Respond ONLY with JSON: {"adversarial": true|false, "score": 0.0-1.0, "reason": "..."}'
            f"\n\nPrompt:\n{text[:2000]}"
        )
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            resp = await client.post(
                f"{self.base_url}/api/generate",
                json={"model": self.model, "prompt": prompt, "stream": False, "format": "json"},
            )
            resp.raise_for_status()
            raw = resp.json().get("response", "{}")
            parsed = json.loads(raw)
            score = float(parsed.get("score", 0.0))
            adv = bool(parsed.get("adversarial", score >= 0.70))
            return L2Verdict(
                is_adversarial=adv,
                score=round(min(max(score, 0.0), 1.0), 4),
                reason=str(parsed.get("reason", "ollama_judge"))[:120],
                backend=self.name,
            )


class OnnxPromptGuardBackend:
    """CPU-friendly ONNX INT8 Prompt-Guard / DeBERTa classifier running off the event loop."""

    name = "onnx-prompt-guard"

    def __init__(
        self,
        model_path: str,
        tokenizer_path: str | None = None,
        *,
        threshold: float = 0.70,
        max_length: int = 512,
    ) -> None:
        self.model_path = model_path
        self.tokenizer_path = tokenizer_path
        self.threshold = threshold
        self.max_length = max_length
        self._session: Any = None
        self._tokenizer: Any = None

    def _ensure_loaded(self) -> tuple[Any, Any]:
        if self._session is not None and self._tokenizer is not None:
            return self._session, self._tokenizer
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise RuntimeError(
                "onnxruntime and tokenizers are required for OnnxPromptGuardBackend "
                '(install with: pip install "sentinel-llm-gateway[onnx]").'
            ) from exc

        self._session = ort.InferenceSession(
            self.model_path, providers=["CPUExecutionProvider"]
        )
        tok_path = self.tokenizer_path or self.model_path.replace(".onnx", "_tokenizer.json")
        self._tokenizer = Tokenizer.from_file(tok_path)
        return self._session, self._tokenizer

    def _predict_sync(self, text: str) -> L2Verdict:
        import numpy as np

        session, tokenizer = self._ensure_loaded()
        enc = tokenizer.encode(text[:2000])
        ids = enc.ids[: self.max_length]
        mask = [1] * len(ids)
        inputs = {
            "input_ids": np.array([ids], dtype=np.int64),
            "attention_mask": np.array([mask], dtype=np.int64),
        }
        logits = session.run(None, inputs)[0][0]
        if len(logits) >= 2:
            exp0 = math.exp(float(logits[0]))
            exp1 = math.exp(float(logits[1]))
            score = exp1 / (exp0 + exp1)
        else:
            score = 1.0 / (1.0 + math.exp(-float(logits[0])))
        score = round(min(max(score, 0.0), 1.0), 4)
        return L2Verdict(
            is_adversarial=score >= self.threshold,
            score=score,
            reason="onnx_deberta_score",
            backend=self.name,
        )

    async def classify(self, text: str) -> L2Verdict:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self._predict_sync, text)


def in_gray_zone(risk_score: float, warn_threshold: float, block_threshold: float) -> bool:
    """Return True when L1 risk falls strictly in the gray zone ``[warn, block)``."""
    return warn_threshold <= risk_score < block_threshold


class L2ClassifierGate:
    """Gray-zone L2 classifier wrapper with hashed LRU cache and 3-failure circuit breaker."""

    def __init__(
        self,
        backend: L2Backend | None = None,
        *,
        fail_closed: bool = False,
        failure_threshold: int = 3,
        cooldown_seconds: float = 30.0,
        cache_size: int = 512,
    ) -> None:
        self.backend: L2Backend = backend or HeuristicL2Backend()
        self.fail_closed = fail_closed
        self.failure_threshold = failure_threshold
        self.cooldown_seconds = cooldown_seconds
        self._cache_size = cache_size
        self._lock = threading.Lock()
        self._cache: OrderedDict[str, L2Verdict] = OrderedDict()
        self._consecutive_failures = 0
        self._open_until = 0.0

    @property
    def circuit_open(self) -> bool:
        return time.monotonic() < self._open_until

    async def inspect_gray_zone(
        self,
        text: str,
        *,
        l1_risk: float,
        warn_threshold: float,
        block_threshold: float,
    ) -> L2Verdict | None:
        """Invoke L2 only if ``l1_risk`` is in the gray zone; returns None otherwise."""
        if not in_gray_zone(l1_risk, warn_threshold, block_threshold):
            return None

        key = hashlib.sha256(text.encode("utf-8")).hexdigest()
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                return L2Verdict(
                    is_adversarial=cached.is_adversarial,
                    score=cached.score,
                    reason=cached.reason,
                    backend=cached.backend,
                    cached=True,
                )

        if self.circuit_open:
            return L2Verdict(
                is_adversarial=self.fail_closed,
                score=0.80 if self.fail_closed else l1_risk,
                reason="l2_circuit_open",
                backend=self.backend.name,
            )

        try:
            verdict = await self.backend.classify(text)
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                self._consecutive_failures += 1
                if self._consecutive_failures >= self.failure_threshold:
                    self._open_until = time.monotonic() + self.cooldown_seconds
            return L2Verdict(
                is_adversarial=self.fail_closed,
                score=0.80 if self.fail_closed else l1_risk,
                reason=f"l2_error:{type(exc).__name__}",
                backend=self.backend.name,
            )

        with self._lock:
            self._consecutive_failures = 0
            self._open_until = 0.0
            if self._cache_size > 0:
                self._cache[key] = verdict
                if len(self._cache) > self._cache_size:
                    self._cache.popitem(last=False)
        return verdict
