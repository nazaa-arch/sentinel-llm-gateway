"""Sliding-window streaming DLP for low-TTFT SSE output redaction without splitting tokens."""

from __future__ import annotations

import re
from collections.abc import Callable

from sentinel_gateway.pii import PIIRedactor, PIIVault

_PLACEHOLDER_RE = re.compile(
    r"<[A-Z_]+_\d+>|\[REDACTED_OUTPUT_[A-Z_]+\]|\[BLOCKED_(?:MARKDOWN|HTML)_IMAGE\]"
)
_DEFAULT_ENTITY_LEN: dict[str, int] = {
    "NIK": 16,
    "PHONE": 12,
    "EMAIL": 28,
    "CARD": 19,
    "NPWP": 20,
    "BANK_ACCOUNT": 12,
    "MENTION": 10,
    "PERSON": 16,
    "ADDRESS": 30,
    "DOB": 10,
}


class SlidingWindowDLP:
    """Low-TTFT sliding-window streaming redactor holding a safe trailing lookbehind buffer.

    Enforces ``window >= 24`` (default ``48``) so multi-character PII tokens (e.g., 28-char
    emails or 19-char cards) are never torn across SSE chunk boundaries, and handles
    ``vault=None`` safely without raising ``AttributeError``.
    """

    def __init__(
        self,
        redactor: PIIRedactor | None = None,
        *,
        vault: PIIVault | None = None,
        window: int = 48,
        transform_fn: Callable[[str], str] | None = None,
    ) -> None:
        if window < 24:
            raise ValueError("SlidingWindowDLP window must be >= 24 characters.")
        self.redactor = redactor or PIIRedactor()
        self.vault = vault
        self.window = window
        self.transform_fn = transform_fn
        self._buf = ""
        self.redacted_count = 0

    def _placeholder_lengths(self) -> dict[str, int]:
        mapping = getattr(self.vault, "_placeholder_to_value", None)
        if not mapping:
            return {}
        return {ph: len(raw) for ph, raw in mapping.items()}

    @staticmethod
    def _fallback_len(placeholder: str) -> int:
        etype = placeholder.strip("<>[]").replace("REDACTED_OUTPUT_", "").rsplit("_", 1)[0]
        return _DEFAULT_ENTITY_LEN.get(etype, len(placeholder))

    def _orig_len(self, masked_prefix: str, ph_lengths: dict[str, int]) -> int:
        """Compute original raw buffer length corresponding to ``masked_prefix``."""
        total = len(masked_prefix)
        for m in _PLACEHOLDER_RE.finditer(masked_prefix):
            ph = m.group(0)
            orig_size = ph_lengths.get(ph, self._fallback_len(ph))
            total += orig_size - len(ph)
        return max(0, total)

    def _mask_buffer(self, text: str) -> tuple[str, int, dict[str, int]]:
        if self.transform_fn is not None:
            masked = self.transform_fn(text)
            return masked, (1 if masked != text else 0), self._placeholder_lengths()
        res = self.redactor.redact(text, vault=self.vault)
        lengths = {e.placeholder: len(e.value) for e in res.entities}
        lengths.update(self._placeholder_lengths())
        return res.redacted_text, len(res.entities), lengths

    def push(self, chunk: str) -> str:
        """Accept an incoming SSE chunk and emit only the safe redacted prefix."""
        if not chunk:
            return ""
        self._buf += chunk
        if len(self._buf) <= self.window:
            return ""

        masked, count, ph_lengths = self._mask_buffer(self._buf)
        cut = len(masked) - self.window
        if cut <= 0:
            return ""

        # Never slice through the middle of a placeholder token
        for m in _PLACEHOLDER_RE.finditer(masked):
            if m.start() < cut < m.end():
                cut = m.end()

        prefix = masked[:cut]
        if self.transform_fn is not None:
            self._buf = masked[cut:]
        else:
            consumed_raw = min(len(self._buf), self._orig_len(prefix, ph_lengths))
            self._buf = self._buf[consumed_raw:]
        self.redacted_count += count
        return prefix

    def flush(self) -> str:
        """Redact and flush any remaining buffered characters at end-of-stream."""
        if not self._buf:
            return ""
        masked, count, _ = self._mask_buffer(self._buf)
        self._buf = ""
        self.redacted_count += count
        return masked
