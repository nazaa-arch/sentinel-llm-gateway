"""Unstructured Indonesian & English PII NER (spelled digits, addresses, DOB, honorific names)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

DIGIT_WORDS: dict[str, str] = {
    # Indonesian
    "kosong": "0",
    "nol": "0",
    "satu": "1",
    "dua": "2",
    "tiga": "3",
    "empat": "4",
    "lima": "5",
    "enam": "6",
    "tujuh": "7",
    "delapan": "8",
    "sembilan": "9",
    # English
    "zero": "0",
    "oh": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
}

_WORD_TOKEN_RE = re.compile(r"[A-Za-z]+")
_ADDRESS_RE = re.compile(
    r"(?i)\b(?:jl\.?|jalan|gg\.?|gang|perum\.?|perumahan|komplek|komp\.?|blok)\s+"
    r"[A-Za-z0-9][A-Za-z0-9 .,\-/]{4,80}?"
    r"(?=\s*(?:,\s*(?:rt|rw|kel|kec|kode\s*pos)|[.;\n]|$)|"
    r"\s+(?:rt\.?\s*\d{1,3}(?:\s*/?\s*rw\.?\s*\d{1,3})?))"
    r"(?:\s*,?\s*rt\.?\s*\d{1,3}(?:\s*/?\s*rw\.?\s*\d{1,3})?)?"
)
_DOB_RE = re.compile(
    r"(?i)\b(?:tanggal\s+lahir|tgl\.?\s*lahir|dob|date\s+of\s+birth|lahir(?:\s+pada)?|ttl)\s*"
    r"[:\-]?\s*([0-3]?\d[\s/\-\.]+(?:[01]?\d|jan(?:uari)?|feb(?:ruari)?|mar(?:et)?|apr(?:il)?|"
    r"mei|may|jun(?:i)?|jul(?:i)?|agu(?:stus)?|aug|sep(?:tember)?|okt(?:ober)?|oct|"
    r"nov(?:ember)?|des(?:ember)?|dec)[\s/\-\.]+(?:19|20)\d{2})\b"
)
_HONORIFIC_PERSON_RE = re.compile(
    r"\b(?:Bapak|Ibu|Bpk\.?|Sdr\.?|Sdri\.?|a\.n\.|Atas\s+Nama|Nama\s*:\s*)\s+"
    r"([A-Z][a-z]{1,20}(?:\s+[A-Z][a-z]{1,20}){1,3})\b"
)
_KODE_POS_RE = re.compile(r"(?i)\bkode\s*pos\s*[:\-]?\s*(\d{5})\b")


@dataclass(frozen=True)
class NEREntity:
    """Single unstructured PII entity span extracted by the NER layer."""

    entity_type: str
    start: int
    end: int
    value: str
    confidence: float
    metadata: dict[str, Any] = field(default_factory=dict)


def extract_spelled_digit_runs(text: str, min_run: int = 8) -> list[NEREntity]:
    """Detect sequences of ``>= min_run`` spelled-out Indonesian/English digits."""
    tokens = list(_WORD_TOKEN_RE.finditer(text))
    entities: list[NEREntity] = []
    run_tokens: list[re.Match[str]] = []
    run_digits: list[str] = []

    def _flush() -> None:
        if len(run_digits) >= min_run:
            start = run_tokens[0].start()
            end = run_tokens[-1].end()
            digits_str = "".join(run_digits)
            etype = "PHONE" if digits_str.startswith(("08", "628")) else "SPELLED_NUMBER"
            entities.append(
                NEREntity(
                    entity_type=etype,
                    start=start,
                    end=end,
                    value=text[start:end],
                    confidence=0.90,
                    metadata={"decoded_digits_len": len(digits_str), "source": "spelled_digits"},
                )
            )
        run_tokens.clear()
        run_digits.clear()

    prev_end = -1
    for m in tokens:
        word = m.group(0).lower()
        digit = DIGIT_WORDS.get(word)
        gap = text[prev_end : m.start()] if prev_end >= 0 else ""
        if digit is not None and (not run_tokens or len(gap) <= 4 and gap.strip(" ,;-") == ""):
            run_tokens.append(m)
            run_digits.append(digit)
            prev_end = m.end()
        else:
            _flush()
            if digit is not None:
                run_tokens.append(m)
                run_digits.append(digit)
                prev_end = m.end()
            else:
                prev_end = -1

    _flush()
    return entities


class RuleNERBackend:
    """Zero-dependency Indonesian/English NER backend for unstructured PII."""

    def __init__(self, spelled_min_run: int = 8) -> None:
        self.spelled_min_run = spelled_min_run

    def extract(self, text: str) -> list[NEREntity]:
        if not text:
            return []
        found: list[NEREntity] = []
        found.extend(extract_spelled_digit_runs(text, min_run=self.spelled_min_run))

        for m in _ADDRESS_RE.finditer(text):
            val = m.group(0).strip(" ,.")
            if len(val) >= 8:
                found.append(
                    NEREntity(
                        entity_type="ADDRESS",
                        start=m.start(),
                        end=m.start() + len(val),
                        value=val,
                        confidence=0.86,
                        metadata={"source": "rule_ner"},
                    )
                )

        for m in _DOB_RE.finditer(text):
            found.append(
                NEREntity(
                    entity_type="DOB",
                    start=m.start(1),
                    end=m.end(1),
                    value=m.group(1),
                    confidence=0.92,
                    metadata={"source": "rule_ner"},
                )
            )

        for m in _HONORIFIC_PERSON_RE.finditer(text):
            found.append(
                NEREntity(
                    entity_type="PERSON",
                    start=m.start(1),
                    end=m.end(1),
                    value=m.group(1),
                    confidence=0.85,
                    metadata={"source": "rule_ner"},
                )
            )

        for m in _KODE_POS_RE.finditer(text):
            found.append(
                NEREntity(
                    entity_type="POSTAL_CODE",
                    start=m.start(1),
                    end=m.end(1),
                    value=m.group(1),
                    confidence=0.88,
                    metadata={"source": "rule_ner"},
                )
            )

        return sorted(found, key=lambda e: (e.start, -(e.end - e.start)))


class StatisticalNERBackend:
    """Optional HuggingFace token-classification backend with safe rule fallback.

    The model is loaded lazily, so the zero-dependency gateway remains usable when
    ``transformers`` is not installed or the model cannot be downloaded.
    """

    def __init__(self, model_name: str, *, fallback: RuleNERBackend | None = None) -> None:
        self.model_name = model_name
        self.fallback = fallback or RuleNERBackend()
        self._pipeline = None

    def _load(self):
        if self._pipeline is None:
            try:
                from transformers import pipeline

                self._pipeline = pipeline(
                    "token-classification", model=self.model_name, aggregation_strategy="simple"
                )
            except Exception:  # noqa: BLE001
                self._pipeline = False
        return self._pipeline

    def extract(self, text: str) -> list[NEREntity]:
        pipe = self._load()
        if not pipe:
            return self.fallback.extract(text)
        try:
            entities: list[NEREntity] = []
            for item in pipe(text):
                label = str(item.get("entity_group") or item.get("entity") or "").upper()
                if label in {"PER", "PERSON", "B-PER", "I-PER"}:
                    entities.append(
                        NEREntity(
                            entity_type="PERSON",
                            start=int(item["start"]),
                            end=int(item["end"]),
                            value=text[int(item["start"]):int(item["end"])],
                            confidence=float(item.get("score", 0.7)),
                            metadata={"source": "statistical_ner", "model": self.model_name},
                        )
                    )
            return sorted(entities, key=lambda e: (e.start, -(e.end - e.start)))
        except Exception:  # noqa: BLE001
            return self.fallback.extract(text)
