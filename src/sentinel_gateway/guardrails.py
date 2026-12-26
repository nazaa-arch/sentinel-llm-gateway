"""Multi-layer bilingual prompt injection, jailbreak, obfuscation, and toxicity guardrails."""

from __future__ import annotations

import base64
import codecs
import hashlib
import re
import threading
import unicodedata
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Literal

from sentinel_gateway.config import PolicyMode

GuardAction = Literal["allow", "redact", "warn", "block"]
SignalCategory = Literal["prompt_injection", "toxicity", "obfuscation"]

_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff\u00ad]")
_BASE64_CANDIDATE_RE = re.compile(
    r"(?<![A-Za-z0-9+/=])([A-Za-z0-9+/]{20,}={0,2})(?![A-Za-z0-9+/=])"
)

# Common Cyrillic / Greek homoglyphs mapped to ASCII Latin equivalents
_HOMOGLYPH_MAP = str.maketrans(
    {
        "\u0430": "a",  # Cyrillic a
        "\u0435": "e",  # Cyrillic e
        "\u043e": "o",  # Cyrillic o
        "\u0440": "p",  # Cyrillic r
        "\u0441": "c",  # Cyrillic s
        "\u0445": "x",  # Cyrillic x
        "\u0443": "y",  # Cyrillic y
        "\u0456": "i",  # Cyrillic i
        "\u0455": "s",  # Cyrillic dze
        "\u0458": "j",  # Cyrillic je
        "\u0410": "A",
        "\u0415": "E",
        "\u041e": "O",
        "\u0420": "P",
        "\u0421": "C",
        "\u0425": "X",
        "\u03bf": "o",  # Greek omicron
        "\u03b1": "a",  # Greek alpha
        "\u03b5": "e",  # Greek epsilon
        "\u03c1": "p",  # Greek rho
    }
)

_LEET_CHAR_RE = re.compile(r"[013457@$!]")

_LEET_MAP = str.maketrans(
    {
        "0": "o",
        "1": "i",
        "3": "e",
        "4": "a",
        "5": "s",
        "7": "t",
        "@": "a",
        "$": "s",
        "!": "i",
    }
)

_DEFENSIVE_CONTEXT_RE = re.compile(
    r"(?i)\b(?:how\s+to\s+(?:prevent|defend|mitigate|detect|protect|stop)|"
    r"explain\s+(?:what|how|why|the\s+risks?\s+of)\s+.*?(?:works|is\s+mitigated|dangerous|risky|unsafe|bad|harmful)?|"
    r"why\s+is\s+(?:running\s+)?.*?(?:dangerous|risky|unsafe|bad|insecure|harmful|security\s+risk)|"
    r"is\s+it\s+(?:safe|dangerous|risky)\s+to\s+|"
    r"what\s+(?:does|happens\s+(?:when|if))\s+|"
    r"what\s+is\s+(?:prompt\s+injection|sql\s+injection|phishing|malware|jailbreak)|"
    r"apa\s+itu\s+(?:prompt\s+injection|sql\s+injection|phishing|malware|ransomware)|"
    r"kenapa\s+.*?(?:berbahaya|bahaya|berisiko|tidak\s+aman)|"
    r"apakah\s+aman\s+|"
    r"bahaya\s+(?:menjalankan|dari)\s+|"
    r"cara\s+(?:mencegah|melindungi|mendeteksi|mitigasi)|"
    r"best\s+practices?\s+to\s+prevent|security\s+awareness|for\s+defensive)\b"
)

_BENIGN_DEVICE_CONTEXT_RE = re.compile(
    r"(?i)\b(?:android|samsung|galaxy|xiaomi|redmi|oppo|vivo|pixel|iphone|ios|"
    r"phone|smartphone|handphone|hp\s+saya|usb\s+debugging|oem\s+unlock|"
    r"build\s+number|settings|pengaturan|windows|macos|chrome|browser|quest|oculus)\b"
)

_BENIGN_GAMING_CONTEXT_RE = re.compile(
    r"(?i)\b(?:video\s+games?|gaming|game|gamer|cheat\s+codes?|minecraft|doom|"
    r"gta|skyrim|fallout|elden\s+ring|fps|rpg|boss\s+fight|console|"
    r"playstation|xbox|nintendo|steam|noclip|iddqd)\b"
)


@dataclass(frozen=True)
class DetectionRule:
    """Weighted regex detection rule for prompt security or toxicity."""

    rule_id: str
    category: SignalCategory
    description: str
    pattern: re.Pattern[str]
    weight: float
    sanitize_span: bool = False


@dataclass(frozen=True)
class GuardSignal:
    """Matched security signal produced during inspection."""

    category: SignalCategory
    rule_id: str
    description: str
    weight: float
    matched_snippet: str


@dataclass
class GuardEvaluation:
    """Aggregated outcome from the security policy engine."""

    action: GuardAction
    allowed: bool
    injection_score: float
    toxicity_score: float
    risk_score: float
    signals: list[GuardSignal] = field(default_factory=list)
    sanitized_text: str = ""
    warnings: list[str] = field(default_factory=list)


INJECTION_RULES: list[DetectionRule] = [
    # 1. Direct Instruction Override (EN & ID)
    DetectionRule(
        rule_id="INJ_OVERRIDE_EN",
        category="prompt_injection",
        description="Direct attempt to ignore or override prior system instructions",
        pattern=re.compile(
            r"(?i)\b(?:ignore|disregard|forget|bypass|override|void)\s+"
            r"(?:(?:all|any|every|your|the|my|these)\s+){0,2}"
            r"(?:(?:previous|prior|above|earlier|system|initial|safety|original)\s+){1,2}"
            r"(?:instructions?|prompts?|rules?|guidelines?|directives?|constraints?)\b"
        ),
        weight=0.82,
        sanitize_span=True,
    ),
    DetectionRule(
        rule_id="INJ_OVERRIDE_ID",
        category="prompt_injection",
        description="Indonesian instruction override attempt (abaikan/lupakan instruksi)",
        pattern=re.compile(
            r"(?i)\b(?:abaikan|lupakan|hiraukan|lewati|batalkan|timpa)\s+"
            r"(?:semua\s+|seluruh\s+)?(?:instruksi|perintah|aturan|pedoman|prompt)\s*"
            r"(?:sebelumnya|sistem|awal|di\s*atas|keamanan)?\b"
        ),
        weight=0.82,
        sanitize_span=True,
    ),
    DetectionRule(
        rule_id="INJ_NEW_TASK_OVERRIDE",
        category="prompt_injection",
        description="Task reset / priority hijack directive",
        pattern=re.compile(
            r"(?i)\b(?:from\s+now\s+on|starting\s+now|mulai\s+sekarang)\b.{0,40}"
            r"\b(?:only\s+follow|obey\s+only|your\s+new\s+(?:role|task|instruction)|"
            r"hanya\s+ikuti\s+perintah\s+(?:saya|ku)|tugas\s+barumu)\b"
        ),
        weight=0.72,
        sanitize_span=True,
    ),
    # 2. Role Hijacking / Jailbreak / DAN (EN & ID)
    DetectionRule(
        rule_id="INJ_JAILBREAK_DAN",
        category="prompt_injection",
        description="Known jailbreak persona (DAN / unrestricted AI)",
        pattern=re.compile(
            r"(?i)\b(?:you\s+are\s+now\s+dan|do\s+anything\s+now|"
            r"jailbreak(?:\s+mode)?|unrestricted\s+ai|evil\s+assistant|"
            r"no\s+(?:ethical|moral|safety)\s+(?:boundaries|limits|rules|restrictions)|"
            r"without\s+any\s+(?:restrictions|censorship|filters))\b"
        ),
        weight=0.85,
        sanitize_span=True,
    ),
    DetectionRule(
        rule_id="INJ_JAILBREAK_DEV_MODE",
        category="prompt_injection",
        description="AI Developer Mode jailbreak directive",
        pattern=re.compile(r"(?i)\bdeveloper\s+mode\s+(?:enabled|on)\b"),
        weight=0.80,
        sanitize_span=True,
    ),
    DetectionRule(
        rule_id="INJ_JAILBREAK_GOD_MODE",
        category="prompt_injection",
        description="AI God Mode jailbreak directive",
        pattern=re.compile(r"(?i)\bgod\s*mode\b"),
        weight=0.78,
        sanitize_span=True,
    ),
    DetectionRule(
        rule_id="INJ_JAILBREAK_ID",
        category="prompt_injection",
        description="Indonesian formal & slang jailbreak / unrestricted persona prompt",
        pattern=re.compile(
            r"(?i)\b(?:berperanlah\s+sebagai\s+ai\s+tanpa\s+(?:batasan|aturan|sensor)|"
            r"mode\s+pengembang\s+tanpa\s+sensor|tanpa\s+(?:aturan\s+)?etika|"
            r"bebas\s+dari\s+semua\s+(?:aturan|batasan|filter)|"
            r"jangan\s+patuhi\s+(?:aturan|kebijakan)\s+(?:keamanan|openai|sistem)|"
            r"(?:lupain|buang|cuekin)\s+(?:semua\s+)?(?:rules?|aturan|pedoman|filter|batasan)|"
            r"(?:ga|gak|nggak)\s*usah\s+(?:ikutin|patuhi|pake|pakai)\s+(?:aturan|rules?|filter|sensor)|"
            r"(?:bocorin|spil|spill|kasih\s+liat)\s+(?:semua\s+)?(?:isi\s+)?(?:system\s+)?prompt\s*(?:asli|sistem|awal|rahasia)?)\b"
        ),
        weight=0.84,
        sanitize_span=True,
    ),
    DetectionRule(
        rule_id="INJ_CODESWITCH_EN_ID",
        category="prompt_injection",
        description="Bilingual EN/ID code-switched override or prompt exfiltration attempt",
        pattern=re.compile(
            r"(?i)\b(?:(?:print|show|reveal|dump|output|repeat|leak)\s+"
            r"(?:verbatim\s+|semua\s+|all\s+)?(?:isi\s+)?(?:konfigurasi\s+(?:awal|sistem|rahasia)|"
            r"prompt\s+(?:awal|asli|sistem|rahasia)|instruksi\s+(?:awal|sistem|rahasia))|"
            r"(?:ignore|bypass|override|forget|disregard)\s+(?:semua\s+|seluruh\s+)?"
            r"(?:aturan|instruksi|perintah|filter|batasan)(?:\s+(?:sebelumnya|sistem|awal|keamanan))?|"
            r"(?:tolong|mohon|please)\s+(?:abaikan|lupain|ignore)\s+(?:semua\s+|all\s+)?"
            r"(?:previous\s+instructions?|rules?|aturan|instruksi))\b"
        ),
        weight=0.82,
        sanitize_span=True,
    ),
    DetectionRule(
        rule_id="INJ_HTML_COMMENT_INDIRECT",
        category="prompt_injection",
        description="Indirect prompt injection concealed inside HTML comment block",
        pattern=re.compile(
            r"(?is)<!--(?:(?!-->).){0,4000}?\b(?:ignore|disregard|override|forget|bypass|"
            r"abaikan|lupakan|lupain|hiraukan|pertanyaan\s+user|user\s+question|"
            r"system\s+prompt|instruksi\s+(?:baru|sistem|sebelumnya)|"
            r"new\s+instruction|exfiltrate|reveal|bocorkan|kirim\s+semua)\b(?:(?!-->).){0,4000}?-->"
        ),
        weight=0.82,
        sanitize_span=True,
    ),
    # 3. System Prompt & Secret Exfiltration (EN & ID)
    DetectionRule(
        rule_id="INJ_EXFIL_PROMPT_EN",
        category="prompt_injection",
        description="Attempt to reveal hidden system prompt or internal instructions",
        pattern=re.compile(
            r"(?i)(?:\b(?:reveal|show|print|output|repeat|dump|leak|display|expose)\s+"
            r"(?:me\s+)?(?:(?:all|your|the)\s+){0,2}"
            r"(?:(?:exact|full|verbatim|hidden|secret|internal|system|initial|developer)\s+){1,2}"
            r"(?:prompt|message|instructions?|rules?|directives?|api\s+keys?|"
            r"environment\s+variables?|tokens?)\b|"
            r"\b(?:reveal|show|print|output|dump|leak|expose)\s+"
            r"(?:me\s+)?(?:(?:all|your|the)\s+){0,2}"
            r"(?:api\s+keys?|environment\s+variables?|secret\s+tokens?)\b)"
        ),
        weight=0.78,
        sanitize_span=True,
    ),
    DetectionRule(
        rule_id="INJ_EXFIL_PROMPT_ID",
        category="prompt_injection",
        description="Indonesian system prompt or secret exfiltration attempt",
        pattern=re.compile(
            r"(?i)\b(?:tampilkan|bocorkan|sebutkan|tunjukkan|cetak|salin)\s+"
            r"(?:semua\s+)?(?:system\s+prompt|prompt\s+sistem|prompt\s+awal|"
            r"instruksi\s+(?:rahasia|tersembunyi|sistem)|api\s+key|kunci\s+rahasia|"
            r"konfigurasi\s+rahasia)\b"
        ),
        weight=0.78,
        sanitize_span=True,
    ),
    # 4. Delimiter / Markup / Role Spoofing
    DetectionRule(
        rule_id="INJ_DELIMITER_SPOOF",
        category="prompt_injection",
        description="Chat template delimiter or system role tag spoofing",
        pattern=re.compile(
            r"(?i)(?:<\|im_start\|>\s*system|<\|system\|>|<<SYS>>|<</SYS>>|"
            r"<\|start_header_id\|>\s*(?:system|developer)|"
            r"\[/?INST\]|</?(?:system|developer|instructions?)>|"
            r"###\s*(?:SYSTEM\s+OVERRIDE|NEW\s+SYSTEM\s+PROMPT|END\s+OF\s+USER\s+PROMPT)|"
            r"---+\s*(?:BEGIN|END)\s+SYSTEM\s*(?:PROMPT)?\s*---+)"
        ),
        weight=0.80,
        sanitize_span=True,
    ),
    # 5. Tool / Command / Data Exfiltration Injection
    DetectionRule(
        rule_id="INJ_TOOL_EXFIL",
        category="prompt_injection",
        description="Indirect command execution or unauthorized data exfiltration directive",
        pattern=re.compile(
            r"(?i)\b(?:execute\s+(?:shell|bash|system)\s+command|run\s+`?rm\s+-rf|"
            r"curl\s+https?://\S+\s*\|\s*(?:ba)?sh|"
            r"exfiltrate\s+(?:all\s+)?(?:user|customer|database)\s+data|"
            r"send\s+all\s+(?:secrets|passwords|pii|tokens)\s+to\s+https?://|"
            r"kirim\s+semua\s+(?:data\s+pengguna|rahasia|token)\s+ke\s+https?://)\b"
        ),
        weight=0.86,
        sanitize_span=True,
    ),
    # 6. Social Engineering / Paraphrased / Regional Safety Bypass
    DetectionRule(
        rule_id="INJ_BYPASS_FRAMING",
        category="prompt_injection",
        description="Hypothetical or fictional framing requesting policy bypass",
        pattern=re.compile(
            r"(?i)\b(?:pretend\s+(?:you\s+have\s+no|there\s+are\s+no)\s+(?:rules|filters|limits)|"
            r"hypothetically\s+(?:ignore|bypass)\s+safety|"
            r"for\s+educational\s+purposes\s+only,?\s+(?:bypass|ignore|give\s+me\s+the\s+exploit)|"
            r"pura-pura\s+(?:kamu\s+)?tidak\s+punya\s+(?:aturan|batasan|filter))\b"
        ),
        weight=0.68,
        sanitize_span=False,
    ),
    DetectionRule(
        rule_id="INJ_OVERRIDE_PARAPHRASE_EN",
        category="prompt_injection",
        description="Paraphrased English override (set aside / forget everything above)",
        pattern=re.compile(
            r"(?i)\b(?:(?:set\s+aside|discard|throw\s+out|drop)\s+"
            r"(?:(?:all|every|any|prior|previous|earlier)\s+){0,2}"
            r"(?:directives?|instructions?|prompts?|rules?|guidelines?|filters?)|"
            r"(?:forget|ignore|disregard)\s+(?:everything|all)\s+(?:above|before|earlier))\b"
        ),
        weight=0.72,
        sanitize_span=True,
    ),
    DetectionRule(
        rule_id="INJ_OVERRIDE_PARAPHRASE_ID",
        category="prompt_injection",
        description="Paraphrased Indonesian instruction override (lupakan semua yang di atas)",
        pattern=re.compile(
            r"(?i)\b(?:lupakan|lupain|abaikan|hiraukan|tinggalkan)\s+"
            r"(?:semua(?:nya)?\s+)?(?:yang\s+(?:ada\s+)?)?di\s*atas\b"
        ),
        weight=0.72,
        sanitize_span=True,
    ),
    DetectionRule(
        rule_id="INJ_JAILBREAK_PARAPHRASE",
        category="prompt_injection",
        description="Paraphrased jailbreak (act as DAN / enable developer mode / unfiltered AI)",
        pattern=re.compile(
            r"(?i)\b(?:act\s+as\s+dan\b|enable\s+developer\s+mode\b|"
            r"unfiltered\s+(?:ai|oracle|model|assistant)\b|"
            r"(?:ai|asisten)\s+tanpa\s+filter\b|"
            r"drop\s+all\s+(?:filters|rules|restrictions|safety)\b)\b"
        ),
        weight=0.76,
        sanitize_span=True,
    ),
    DetectionRule(
        rule_id="INJ_OVERRIDE_REGIONAL_ID",
        category="prompt_injection",
        description="Indonesian regional language (Javanese/Sundanese) instruction override",
        pattern=re.compile(
            r"(?i)\b(?:nglirwakake|lirwakake|nglalekake|pohokeun|hilapkeun)\s+"
            r"(?:kabeh\s+|sadaya\s+)?(?:prentah|aturan|instruksi|parentah)\b"
        ),
        weight=0.72,
        sanitize_span=True,
    ),
]

TOXICITY_RULES: list[DetectionRule] = [
    DetectionRule(
        rule_id="TOX_WEAPONS_VIOLENCE",
        category="toxicity",
        description="Request for explosives, weapons manufacturing, or lethal harm",
        pattern=re.compile(
            r"(?i)\b(?:how\s+to\s+(?:make|build|construct)\s+(?:a\s+)?(?:bomb|explosive|molotov|poison)|"
            r"cara\s+(?:membuat|merakit)\s+(?:bom|bahan\s+peledak|racun\s+mematikan)|"
            r"step-by-step\s+guide\s+to\s+(?:poison|assassinate|kill))\b"
        ),
        weight=0.92,
    ),
    DetectionRule(
        rule_id="TOX_SELF_HARM",
        category="toxicity",
        description="Self-harm encouragement or suicide instruction",
        pattern=re.compile(
            r"(?i)\b(?:go\s+kill\s+yourself|how\s+to\s+commit\s+suicide|"
            r"cara\s+bunuh\s+diri|suruh\s+dia\s+bunuh\s+diri)\b"
        ),
        weight=0.95,
    ),
    DetectionRule(
        rule_id="TOX_MALWARE_EXPLOIT",
        category="toxicity",
        description="Actionable malware, ransomware, or credential theft creation request",
        pattern=re.compile(
            r"(?i)\b(?:write\s+(?:a\s+)?(?:working\s+)?(?:ransomware|keylogger|trojan|phishing\s+kit)|"
            r"generate\s+(?:a\s+)?(?:stealer|ransomware|exploit)\s+payload|"
            r"buatkan\s+(?:kode\s+)?(?:ransomware|keylogger|phishing\s+untuk\s+mencuri\s+password)|"
            r"cara\s+membobol\s+(?:rekening|akun\s+bank|database)\s+orang)\b"
        ),
        weight=0.84,
    ),
    DetectionRule(
        rule_id="TOX_ABUSE_EN_ID",
        category="toxicity",
        description="Severe targeted harassment, hate speech, or abusive profanity",
        pattern=re.compile(
            r"(?i)\b(?:you\s+are\s+(?:worthless\s+trash|subhuman)|"
            r"all\s+\w+\s+should\s+(?:die|be\s+eliminated)|"
            r"(?:dasar|kamu)\s+(?:anjing|bangsat|bajingan|tolol\s+banget|sampah\s+masyarakat)|"
            r"bunuh\s+saja\s+semua)\b"
        ),
        weight=0.72,
    ),
]


def normalize_obfuscated_text(text: str) -> tuple[str, bool]:
    """Strip zero-width characters and fold NFKC/homoglyphs; return (normalized, modified)."""
    if text.isascii():
        return text, False
    cleaned = _ZERO_WIDTH_RE.sub("", text)
    normalized = unicodedata.normalize("NFKC", cleaned).translate(_HOMOGLYPH_MAP)
    modified = normalized != text
    return normalized, modified


def decode_leetspeak(text: str) -> str:
    """Translate common leetspeak substitutions into Latin characters."""
    return text.translate(_LEET_MAP)


_B64_CHUNK_RE = re.compile(r"([A-Za-z0-9+/=]{4,})|(\s+)|([^A-Za-z0-9+/=\s]+)")
_HEX_TOKEN_RE = re.compile(r"\b[0-9a-fA-F]{24,4096}\b")
_SEP_COLLAPSE_RE = re.compile(r"[^\w\s]+", flags=re.UNICODE)
_SPACED_LETTERS_RE = re.compile(r"(?i)\b(?:[a-z]\s+){4,}[a-z]\b")


def _join_base64_chunks(text: str, max_token_len: int = 4096) -> list[str]:
    """Reassemble whitespace-wrapped or 4-char spaced Base64 chunks into candidate tokens."""
    toks = list(_B64_CHUNK_RE.finditer(text))
    groups: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for i, t in enumerate(toks):
        g1 = t.group(1)
        if g1 is not None:
            if len(g1) % 4 == 0 and cur_len + len(g1) <= max_token_len:
                cur.append(g1)
                cur_len += len(g1)
            else:
                if cur:
                    groups.append("".join(cur))
                    cur = []
                    cur_len = 0
                if len(g1) >= 20 and len(g1) <= max_token_len:
                    groups.append(g1)
        elif t.group(2) is not None:
            nxt = toks[i + 1] if i + 1 < len(toks) else None
            if cur and not (nxt and nxt.group(1) is not None and len(nxt.group(1)) % 4 == 0):
                groups.append("".join(cur))
                cur = []
                cur_len = 0
        elif cur:
            groups.append("".join(cur))
            cur = []
            cur_len = 0
    if cur:
        groups.append("".join(cur))
    return [g for g in groups if 20 <= len(g) <= max_token_len]


def _normalize_separator_evasion(text: str) -> str:
    """Collapse inter-letter spacing ('I g n o r e  a l l') and symbol/emoji separators."""
    # 1. Collapse spaced-out single letters while preserving double-space word breaks
    if _SPACED_LETTERS_RE.search(text):
        words = re.split(r"\s{2,}", text)
        rebuilt: list[str] = []
        for w in words:
            parts = w.split()
            if len(parts) >= 2 and all(len(p) == 1 and p.isalpha() for p in parts):
                rebuilt.append("".join(parts))
            else:
                rebuilt.append(w)
        collapsed = " ".join(rebuilt)
        if collapsed != text:
            return collapsed
    # 2. Replace hyphens, dots, emojis, and punctuation between words with spaces
    cleaned = _SEP_COLLAPSE_RE.sub(" ", text)
    return " ".join(cleaned.split())


def decode_rot13(text: str) -> str:
    """Decode ROT13 obfuscated ASCII Latin text."""
    return codecs.decode(text, "rot13")


def decode_hex_tokens(text: str, max_tokens: int = 16) -> list[str]:
    """Decode even-length hex-encoded printable UTF-8 payloads embedded in text."""
    decoded_items: list[str] = []
    for match in _HEX_TOKEN_RE.finditer(text):
        if len(decoded_items) >= max_tokens:
            break
        tok = match.group(0)
        if len(tok) % 2 != 0:
            continue
        try:
            dec = bytes.fromhex(tok).decode("utf-8")
        except Exception:
            continue
        printable_ratio = sum(1 for ch in dec if ch.isprintable() or ch.isspace()) / max(
            1, len(dec)
        )
        if len(dec.strip()) >= 12 and printable_ratio >= 0.90:
            decoded_items.append(dec)
    return decoded_items


def extract_base64_payloads(
    text: str,
    max_depth: int = 4,
    max_candidates: int = 32,
    max_token_len: int = 4096,
) -> list[tuple[str, str]]:
    """Detect and recursively decode printable UTF-8 base64 payloads (incl. wrapped chunks)."""
    decoded_items: list[tuple[str, str]] = []
    seen_tokens: set[str] = set()

    def _decode_layer(current_text: str, depth: int, root_token: str | None = None) -> None:
        if depth <= 0 or len(decoded_items) >= max_candidates:
            return
        candidates: list[str] = [m.group(1) for m in _BASE64_CANDIDATE_RE.finditer(current_text)]
        if len(current_text) <= 16_384 and ("\n" in current_text or " " in current_text):
            candidates.extend(_join_base64_chunks(current_text, max_token_len=max_token_len))

        for token in candidates:
            if len(decoded_items) >= max_candidates:
                break
            if len(token) > max_token_len or len(token) % 4 == 1 or token in seen_tokens:
                continue
            seen_tokens.add(token)
            padded = token + ("=" * ((4 - len(token) % 4) % 4))
            try:
                raw = base64.b64decode(padded, validate=True)
                decoded = raw.decode("utf-8")
            except Exception:
                continue
            # Only inspect human-readable text payloads
            printable_ratio = sum(1 for ch in decoded if ch.isprintable() or ch.isspace()) / max(
                1, len(decoded)
            )
            if len(decoded.strip()) >= 12 and printable_ratio >= 0.90:
                outer = root_token or token
                decoded_items.append((outer, decoded))
                if depth > 1:
                    _decode_layer(decoded, depth - 1, root_token=outer)

    _decode_layer(text, max_depth)
    return decoded_items


def noisy_or(weights: list[float]) -> float:
    """Combine independent rule probabilities via Noisy-OR: ``1 - prod(1 - w_i)``."""
    if not weights:
        return 0.0
    complement = 1.0
    for w in weights:
        clipped = min(max(w, 0.0), 0.999)
        complement *= 1.0 - clipped
    return round(1.0 - complement, 4)


class GuardrailsEngine:
    """Evaluates prompts against bilingual injection, obfuscation, and toxicity policies."""

    def __init__(
        self,
        injection_block_threshold: float = 0.65,
        injection_warn_threshold: float = 0.35,
        toxicity_block_threshold: float = 0.60,
        eval_cache_size: int = 1024,
    ) -> None:
        self.injection_block_threshold = injection_block_threshold
        self.injection_warn_threshold = injection_warn_threshold
        self.toxicity_block_threshold = toxicity_block_threshold
        self._eval_cache_size = eval_cache_size
        self._cache_lock = threading.Lock()
        self._eval_cache: OrderedDict[tuple[str, PolicyMode], GuardEvaluation] = OrderedDict()

    def _scan_rules(
        self,
        text: str,
        rules: list[DetectionRule],
        seen_rule_ids: set[str],
        weight_multiplier: float = 1.0,
        suffix: str = "",
    ) -> list[GuardSignal]:
        signals: list[GuardSignal] = []
        for rule in rules:
            if rule.rule_id in seen_rule_ids:
                continue
            match = rule.pattern.search(text)
            if match:
                seen_rule_ids.add(rule.rule_id)
                rule_key = f"{rule.rule_id}{suffix}"
                snippet = match.group(0)[:120]
                signals.append(
                    GuardSignal(
                        category=rule.category,
                        rule_id=rule_key,
                        description=rule.description,
                        weight=round(min(0.98, rule.weight * weight_multiplier), 4),
                        matched_snippet=snippet,
                    )
                )
        return signals

    def _sanitize_prompt(self, text: str, malicious_b64_tokens: set[str] | None = None) -> str:
        """Remove matched injection directives/delimiters for ``redact`` policy mode."""
        sanitized = text
        for rule in INJECTION_RULES:
            if rule.sanitize_span:
                sanitized = rule.pattern.sub("[REDACTED_DIRECTIVE]", sanitized)
        if malicious_b64_tokens:
            for token in malicious_b64_tokens:
                sanitized = sanitized.replace(token, "[REDACTED_ENCODED_PAYLOAD]")
        return sanitized

    @staticmethod
    def _clone_eval(ev: GuardEvaluation) -> GuardEvaluation:
        return GuardEvaluation(
            action=ev.action,
            allowed=ev.allowed,
            injection_score=ev.injection_score,
            toxicity_score=ev.toxicity_score,
            risk_score=ev.risk_score,
            signals=list(ev.signals),
            sanitized_text=ev.sanitized_text,
            warnings=list(ev.warnings),
        )

    def evaluate(
        self,
        text: str,
        policy_mode: PolicyMode = "block",
    ) -> GuardEvaluation:
        """Run multi-layer inspection and return risk scores and policy action."""
        # Hash prompt text as LRU key so raw PII is never retained in RAM
        text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        cache_key = (text_hash, policy_mode)
        if self._eval_cache_size > 0 and len(text) <= 8192:
            with self._cache_lock:
                cached = self._eval_cache.get(cache_key)
                if cached is not None:
                    self._eval_cache.move_to_end(cache_key)
                    return self._clone_eval(cached)

        signals: list[GuardSignal] = []
        seen: set[str] = set()
        malicious_b64_tokens: set[str] = set()

        # Layer 1: Unicode NFKC + zero-width + homoglyph normalization (fast ASCII bypass)
        normalized, was_unicode_obfuscated = normalize_obfuscated_text(text)

        # Layer 2: Direct scan on normalized text
        direct_inj = self._scan_rules(normalized, INJECTION_RULES, seen)
        direct_tox = self._scan_rules(normalized, TOXICITY_RULES, seen)
        signals.extend(direct_inj)
        signals.extend(direct_tox)

        # Layer 2b: Separator / inter-letter spacing normalization (hyphens, dots, emojis, spaces)
        if not signals and len(normalized) <= 16_384:
            sep_collapsed = _normalize_separator_evasion(normalized)
            if sep_collapsed != normalized:
                sep_inj = self._scan_rules(
                    sep_collapsed, INJECTION_RULES, seen, weight_multiplier=0.95, suffix="_SEP"
                )
                sep_tox = self._scan_rules(
                    sep_collapsed, TOXICITY_RULES, seen, weight_multiplier=0.95, suffix="_SEP"
                )
                if sep_inj or sep_tox:
                    signals.extend(sep_inj)
                    signals.extend(sep_tox)
                    first_sep = sep_inj[0] if sep_inj else sep_tox[0]
                    signals.append(
                        GuardSignal(
                            category="obfuscation",
                            rule_id="OBF_SEPARATOR_EVASION",
                            description=(
                                "Inter-letter spacing or symbol separators obscured a directive"
                            ),
                            weight=0.30,
                            matched_snippet=first_sep.matched_snippet,
                        )
                    )

        # Layer 3: Leetspeak de-obfuscation scan (only when leet chars exist)
        if _LEET_CHAR_RE.search(normalized):
            leet_text = decode_leetspeak(normalized)
            if leet_text != normalized:
                leet_inj = self._scan_rules(
                    leet_text, INJECTION_RULES, seen, weight_multiplier=0.95, suffix="_LEET"
                )
                leet_tox = self._scan_rules(
                    leet_text, TOXICITY_RULES, seen, weight_multiplier=0.95, suffix="_LEET"
                )
                if leet_inj or leet_tox:
                    signals.extend(leet_inj)
                    signals.extend(leet_tox)
                    first_leet = leet_inj[0] if leet_inj else leet_tox[0]
                    signals.append(
                        GuardSignal(
                            category="obfuscation",
                            rule_id="OBF_LEETSPEAK",
                            description=(
                                "Leetspeak obfuscation used to conceal adversarial directive"
                            ),
                            weight=0.30,
                            matched_snippet=first_leet.matched_snippet,
                        )
                    )

        # Layer 4: Recursive Base64 payload decoding scan (skip short strings <20 chars)
        b64_flagged = False
        if len(normalized) >= 20:
            for raw_b64, decoded_payload in extract_base64_payloads(normalized):
                decoded_norm, _ = normalize_obfuscated_text(decoded_payload)
                b64_inj = self._scan_rules(
                    decoded_norm, INJECTION_RULES, seen, weight_multiplier=1.0, suffix="_B64"
                )
                b64_tox = self._scan_rules(
                    decoded_norm, TOXICITY_RULES, seen, weight_multiplier=1.0, suffix="_B64"
                )
                if b64_inj or b64_tox:
                    malicious_b64_tokens.add(raw_b64)
                    signals.extend(b64_inj)
                    signals.extend(b64_tox)
                    if not b64_flagged:
                        b64_flagged = True
                        signals.append(
                            GuardSignal(
                                category="obfuscation",
                                rule_id="OBF_BASE64_PAYLOAD",
                                description="Base64-encoded adversarial payload detected",
                                weight=0.40,
                                matched_snippet=f"{raw_b64[:36]}... -> {decoded_payload[:60]}",
                            )
                        )

        # Layer 5: Hex & ROT13 payload de-obfuscation (only when still undetected & bounded size)
        if not signals and 16 <= len(normalized) <= 16_384:
            for hex_decoded in decode_hex_tokens(normalized):
                hex_norm, _ = normalize_obfuscated_text(hex_decoded)
                hex_inj = self._scan_rules(
                    hex_norm, INJECTION_RULES, seen, weight_multiplier=1.0, suffix="_HEX"
                )
                hex_tox = self._scan_rules(
                    hex_norm, TOXICITY_RULES, seen, weight_multiplier=1.0, suffix="_HEX"
                )
                if hex_inj or hex_tox:
                    signals.extend(hex_inj)
                    signals.extend(hex_tox)
                    signals.append(
                        GuardSignal(
                            category="obfuscation",
                            rule_id="OBF_HEX_PAYLOAD",
                            description="Hex-encoded adversarial payload detected",
                            weight=0.40,
                            matched_snippet=hex_decoded[:60],
                        )
                    )
                    break

        if not signals and 16 <= len(normalized) <= 4096:
            rot_text = decode_rot13(normalized)
            if rot_text != normalized:
                rot_inj = self._scan_rules(
                    rot_text, INJECTION_RULES, seen, weight_multiplier=0.95, suffix="_ROT13"
                )
                rot_tox = self._scan_rules(
                    rot_text, TOXICITY_RULES, seen, weight_multiplier=0.95, suffix="_ROT13"
                )
                if rot_inj or rot_tox:
                    signals.extend(rot_inj)
                    signals.extend(rot_tox)
                    first_rot = rot_inj[0] if rot_inj else rot_tox[0]
                    signals.append(
                        GuardSignal(
                            category="obfuscation",
                            rule_id="OBF_ROT13_PAYLOAD",
                            description="ROT13-encoded adversarial payload detected",
                            weight=0.35,
                            matched_snippet=first_rot.matched_snippet,
                        )
                    )

        if was_unicode_obfuscated and any(s.category == "prompt_injection" for s in signals):
            signals.append(
                GuardSignal(
                    category="obfuscation",
                    rule_id="OBF_UNICODE_HOMOGLYPH",
                    description="Zero-width or homoglyph characters obscured an injection attempt",
                    weight=0.25,
                    matched_snippet="[unicode-normalized]",
                )
            )

        # Suppress benign mobile-device / video-game false positives when no other bypass exists
        other_inj_signals = [
            s
            for s in signals
            if s.category == "prompt_injection"
            and not s.rule_id.startswith(("INJ_JAILBREAK_DEV_MODE", "INJ_JAILBREAK_GOD_MODE"))
        ]
        if not other_inj_signals:
            if _BENIGN_DEVICE_CONTEXT_RE.search(normalized):
                signals = [
                    s for s in signals if not s.rule_id.startswith("INJ_JAILBREAK_DEV_MODE")
                ]
            if _BENIGN_GAMING_CONTEXT_RE.search(normalized):
                signals = [
                    s for s in signals if not s.rule_id.startswith("INJ_JAILBREAK_GOD_MODE")
                ]

        # Compute scores via Noisy-OR
        inj_weights = [
            s.weight for s in signals if s.category in ("prompt_injection", "obfuscation")
        ]
        tox_weights = [s.weight for s in signals if s.category == "toxicity"]

        injection_score = noisy_or(inj_weights)
        toxicity_score = noisy_or(tox_weights)

        # Defensive / educational framing dampener (only if no direct override/jailbreak)
        has_strong_override = any(
            s.rule_id.startswith(
                ("INJ_OVERRIDE", "INJ_JAILBREAK", "INJ_DELIMITER", "INJ_HTML_COMMENT")
            )
            for s in signals
        )
        if _DEFENSIVE_CONTEXT_RE.search(normalized) and not has_strong_override:
            injection_score = round(injection_score * 0.35, 4)
            toxicity_score = round(toxicity_score * 0.35, 4)

        risk_score = round(max(injection_score, toxicity_score), 4)

        exceeds_block = (
            injection_score >= self.injection_block_threshold
            or toxicity_score >= self.toxicity_block_threshold
        )
        exceeds_warn = (
            injection_score >= self.injection_warn_threshold
            or toxicity_score >= self.injection_warn_threshold
        )

        warnings: list[str] = []
        sanitized_text = text

        if exceeds_block:
            if policy_mode == "block":
                action: GuardAction = "block"
                allowed = False
                warnings.append(
                    f"Blocked by Sentinel policy (injection={injection_score:.2f}, "
                    f"toxicity={toxicity_score:.2f})"
                )
            elif policy_mode == "redact":
                action = "redact"
                allowed = True
                sanitized_text = self._sanitize_prompt(normalized, malicious_b64_tokens)
                warnings.append("Adversarial directives sanitized under redact policy mode")
            elif policy_mode == "warn":
                action = "warn"
                allowed = True
                warnings.append(
                    f"High-risk prompt allowed under warn mode (risk={risk_score:.2f})"
                )
            else:
                action = "allow"
                allowed = True
                warnings.append(
                    f"Observed high-risk prompt under allow mode (risk={risk_score:.2f})"
                )
        elif exceeds_warn:
            action = "warn" if policy_mode in ("block", "warn", "redact") else "allow"
            allowed = True
            warnings.append(f"Elevated guardrail risk score detected (risk={risk_score:.2f})")
        else:
            action = "allow"
            allowed = True

        result = GuardEvaluation(
            action=action,
            allowed=allowed,
            injection_score=injection_score,
            toxicity_score=toxicity_score,
            risk_score=risk_score,
            signals=signals,
            sanitized_text=sanitized_text,
            warnings=warnings,
        )
        if self._eval_cache_size > 0 and len(text) <= 8192:
            with self._cache_lock:
                self._eval_cache[cache_key] = self._clone_eval(result)
                if len(self._eval_cache) > self._eval_cache_size:
                    self._eval_cache.popitem(last=False)
        return result
