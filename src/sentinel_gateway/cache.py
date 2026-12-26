"""High-performance SQLite + in-memory BLAS semantic cache with C-speed multi-view hashing."""

from __future__ import annotations

import hashlib
import re
import sqlite3
import threading
import time
import zlib
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from sentinel_gateway.embeddings import (
    EmbeddingBackend,
    HashEmbeddingBackend,
    decode_blob,
    encode_to_blob,
)

if TYPE_CHECKING:
    from sentinel_gateway.storage import EnvelopeCipher

# High-frequency bilingual (EN + ID) boilerplate and stopwords stripped before vectorization
# so shared phrasing ("how do I...", "tolong jelaskan...") does not cause false-positive hits.
_BILINGUAL_STOPWORDS: frozenset[str] = frozenset(
    {
        # English function words & conversational wrappers
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "do",
        "does",
        "did",
        "can",
        "could",
        "would",
        "should",
        "will",
        "may",
        "might",
        "please",
        "kindly",
        "tell",
        "me",
        "us",
        "about",
        "what",
        "whats",
        "which",
        "who",
        "where",
        "when",
        "why",
        "how",
        "explain",
        "describe",
        "define",
        "give",
        "show",
        "help",
        "need",
        "want",
        "know",
        "understand",
        "to",
        "of",
        "in",
        "on",
        "at",
        "for",
        "from",
        "by",
        "with",
        "as",
        "into",
        "between",
        "among",
        "and",
        "or",
        "but",
        "if",
        "then",
        "so",
        "that",
        "this",
        "these",
        "those",
        "it",
        "its",
        "you",
        "your",
        "we",
        "our",
        "they",
        "their",
        "i",
        "my",
        "way",
        "ways",
        "work",
        "works",
        "briefly",
        "shortly",
        "detail",
        "details",
        "overview",
        "summary",
        # Indonesian function words & conversational wrappers
        "apa",
        "apakah",
        "bagaimana",
        "gimana",
        "mengapa",
        "kenapa",
        "siapa",
        "dimana",
        "kapan",
        "tolong",
        "mohon",
        "bisa",
        "dapat",
        "jelaskan",
        "terangkan",
        "uraikan",
        "sebutkan",
        "berikan",
        "kasih",
        "tahu",
        "tentang",
        "mengenai",
        "soal",
        "itu",
        "ini",
        "yang",
        "dan",
        "atau",
        "tetapi",
        "tapi",
        "namun",
        "di",
        "ke",
        "dari",
        "pada",
        "untuk",
        "buat",
        "bagi",
        "dengan",
        "secara",
        "dalam",
        "oleh",
        "sebagai",
        "adalah",
        "ialah",
        "merupakan",
        "cara",
        "kerja",
        "bekerja",
        "saya",
        "aku",
        "kami",
        "kita",
        "kamu",
        "anda",
        "mereka",
        "nya",
        "dong",
        "ya",
        "singkat",
        "singkatnya",
        "pengertian",
        "definisi",
        "maksud",
        "arti",
    }
)

# Light domain-neutral bilingual synonym canonicalization for paraphrase alignment
_SYNONYM_MAP: dict[str, str] = {
    "biaya": "cost",
    "harga": "cost",
    "price": "cost",
    "pricing": "cost",
    "tarif": "cost",
    "hemat": "reduce",
    "menghemat": "reduce",
    "kurangi": "reduce",
    "mengurangi": "reduce",
    "menurunkan": "reduce",
    "lower": "reduce",
    "cut": "reduce",
    "minimize": "reduce",
    "save": "reduce",
    "saving": "reduce",
    "savings": "reduce",
    "cegah": "prevent",
    "mencegah": "prevent",
    "pencegahan": "prevent",
    "mitigate": "prevent",
    "mitigasi": "prevent",
    "block": "prevent",
    "blocking": "prevent",
    "stop": "prevent",
    "defend": "prevent",
    "protect": "prevent",
    "melindungi": "prevent",
    "perlindungan": "prevent",
    "keamanan": "security",
    "aman": "security",
    "secure": "security",
    "latensi": "latency",
    "kecepatan": "latency",
    "cepat": "latency",
    "speed": "latency",
    "faster": "latency",
    "response": "latency",
    "redaksi": "redact",
    "redaction": "redact",
    "masking": "redact",
    "mask": "redact",
    "sensor": "redact",
    "menyensor": "redact",
    "samarkan": "redact",
    "menyamarkan": "redact",
    "anonymize": "redact",
    "data": "data",
    "pribadi": "pii",
    "personal": "pii",
    "sensitif": "pii",
    "sensitive": "pii",
    "caching": "cache",
    "tembolok": "cache",
    "semantik": "semantic",
    "vektor": "vector",
    "penyimpanan": "storage",
    "arsitektur": "architecture",
    "model": "model",
    "bahasa": "language",
    "serangan": "attack",
    "injeksi": "injection",
    "validasi": "validate",
    "validation": "validate",
    "cek": "validate",
    "check": "validate",
    "verify": "validate",
    "verification": "validate",
    "verifikasi": "validate",
    "perbedaan": "difference",
    "beda": "difference",
    "compare": "difference",
    "comparison": "difference",
    "bandingkan": "difference",
    "versus": "difference",
    "vs": "difference",
    "keuntungan": "benefit",
    "manfaat": "benefit",
    "benefits": "benefit",
    "advantage": "benefit",
    "advantages": "benefit",
}

_TOKEN_RE = re.compile(r"[a-z0-9_<>]+")
_PLACEHOLDER_STRIP_RE = re.compile(r"<[A-Za-z_]+_\d+>")
_NUMERIC_LITERAL_RE = re.compile(r"\b\d+(?:[.,]\d+)*\b")
_THOUSAND_SEP_RE = re.compile(r"^\d{1,3}(?:[.,]\d{3})+$")
_POLARITY_WORD_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")

_NEGATION_TOKENS: frozenset[str] = frozenset(
    {
        "not",
        "no",
        "never",
        "dont",
        "don't",
        "doesnt",
        "doesn't",
        "didnt",
        "didn't",
        "wont",
        "won't",
        "cannot",
        "can't",
        "cant",
        "shouldnt",
        "shouldn't",
        "mustnt",
        "mustn't",
        "without",
        "avoid",
        "tidak",
        "tak",
        "bukan",
        "jangan",
        "belum",
        "tanpa",
        "dilarang",
        "larang",
        "hindari",
    }
)

_POLARITY_AXES: dict[str, str] = {
    # Enable / Disable
    "enable": "activate:+",
    "enabled": "activate:+",
    "enabling": "activate:+",
    "aktifkan": "activate:+",
    "mengaktifkan": "activate:+",
    "nyalakan": "activate:+",
    "hidupkan": "activate:+",
    "start": "activate:+",
    "mulai": "activate:+",
    "disable": "activate:-",
    "disabled": "activate:-",
    "disabling": "activate:-",
    "nonaktifkan": "activate:-",
    "menonaktifkan": "activate:-",
    "matikan": "activate:-",
    "stop": "activate:-",
    "hentikan": "activate:-",
    # Permission / Prohibition
    "allow": "permission:+",
    "allowed": "permission:+",
    "permit": "permission:+",
    "izinkan": "permission:+",
    "diizinkan": "permission:+",
    "boleh": "permission:+",
    "diperbolehkan": "permission:+",
    "approve": "permission:+",
    "setujui": "permission:+",
    "grant": "permission:+",
    "accept": "permission:+",
    "terima": "permission:+",
    "deny": "permission:-",
    "denied": "permission:-",
    "forbid": "permission:-",
    "forbidden": "permission:-",
    "prohibit": "permission:-",
    "prohibited": "permission:-",
    "larang": "permission:-",
    "dilarang": "permission:-",
    "reject": "permission:-",
    "tolak": "permission:-",
    "revoke": "permission:-",
    "cabut": "permission:-",
    "disallow": "permission:-",
    # Obligation / Exemption
    "must": "obligation:+",
    "harus": "obligation:+",
    "wajib": "obligation:+",
    "mandatory": "obligation:+",
    "required": "obligation:+",
    "jangan": "obligation:-",
    "optional": "obligation:-",
    "opsional": "obligation:-",
    # Mutation / Direction
    "add": "mutation:+",
    "tambah": "mutation:+",
    "tambahkan": "mutation:+",
    "create": "mutation:+",
    "insert": "mutation:+",
    "increase": "mutation:+",
    "naikkan": "mutation:+",
    "tingkatkan": "mutation:+",
    "open": "mutation:+",
    "buka": "mutation:+",
    "delete": "mutation:-",
    "remove": "mutation:-",
    "hapus": "mutation:-",
    "drop": "mutation:-",
    "decrease": "mutation:-",
    "turunkan": "mutation:-",
    "close": "mutation:-",
    "tutup": "mutation:-",
    # Cryptography direction
    "encrypt": "crypto:+",
    "enkripsi": "crypto:+",
    "encode": "crypto:+",
    "decrypt": "crypto:-",
    "dekripsi": "crypto:-",
    "decode": "crypto:-",
    # Boolean literals
    "true": "bool:+",
    "yes": "bool:+",
    "ya": "bool:+",
    "false": "bool:-",
    "no": "bool:-",
    "tidak": "bool:-",
}


def extract_semantic_guard_fingerprint(
    text: str,
) -> tuple[frozenset[str], tuple[str, ...], tuple[str, ...]]:
    """Extract polarity/negation tags, numeric literals, and PII placeholder types."""
    placeholders = tuple(
        sorted(m.group(1).upper() for m in re.finditer(r"<([A-Z_]+)_\d+>", text))
    )
    cleaned = _PLACEHOLDER_STRIP_RE.sub(" ", text).lower()

    nums: list[str] = []
    for raw_num in _NUMERIC_LITERAL_RE.findall(cleaned):
        if _THOUSAND_SEP_RE.match(raw_num):
            nums.append(raw_num.replace(".", "").replace(",", ""))
        else:
            nums.append(raw_num)
    numeric_fp = tuple(sorted(nums))

    polarity_tags: set[str] = set()
    for word in _POLARITY_WORD_RE.findall(cleaned):
        if word in _NEGATION_TOKENS:
            polarity_tags.add("NEG")
        axis_tag = _POLARITY_AXES.get(word)
        if axis_tag is not None:
            polarity_tags.add(axis_tag)

    return frozenset(polarity_tags), numeric_fp, placeholders


def normalize_for_exact_hash(text: str) -> str:
    """Whitespace- and case-normalized string for O(1) exact cache lookups."""
    return " ".join(text.lower().split())


def _light_stem(token: str) -> str:
    """Apply conservative English/Indonesian morphological normalization."""
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) >= 4 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def canonicalize_for_embedding(text: str) -> str:
    """Normalize text by stripping bilingual boilerplate and mapping common synonyms."""
    tokens = _TOKEN_RE.findall(text.lower())
    filtered: list[str] = []
    for tok in tokens:
        if tok in _BILINGUAL_STOPWORDS:
            continue
        mapped = _SYNONYM_MAP.get(tok)
        if mapped is None:
            stemmed = _light_stem(tok)
            if stemmed in _BILINGUAL_STOPWORDS:
                continue
            mapped = _SYNONYM_MAP.get(stemmed, stemmed)
        filtered.append(mapped)
    if not filtered:
        return normalize_for_exact_hash(text)
    return " ".join(filtered)


@lru_cache(maxsize=2048)
def _encode_cached_readonly(canonical: str, word_dims: int, char_dims: int) -> np.ndarray:
    """Fast C-speed CRC32 multi-view (word + char_wb 3..5) unit-norm float32 encoder."""
    total_dim = word_dims + char_dims
    combined = np.zeros(total_dim, dtype=np.float32)
    words = canonical.split()
    crc32 = zlib.crc32

    if words:
        w_view = combined[:word_dims]
        c_view = combined[word_dims:]
        w_mask = word_dims - 1
        c_mask = char_dims - 1
        w_pow2 = (word_dims & w_mask) == 0
        c_pow2 = (char_dims & c_mask) == 0

        for word in words:
            wb = word.encode("utf-8")
            if len(wb) >= 2:
                idx = (crc32(wb) & w_mask) if w_pow2 else (crc32(wb) % word_dims)
                w_view[idx] += 1.0

            padded = b" " + wb + b" "
            plen = len(padded)
            for n in (3, 4, 5):
                if plen >= n:
                    limit = plen - n + 1
                    for i in range(limit):
                        ng = padded[i : i + n]
                        cidx = (crc32(ng, n) & c_mask) if c_pow2 else (crc32(ng, n) % char_dims)
                        c_view[cidx] += 1.0

        w_norm = float(np.linalg.norm(w_view))
        if w_norm > 0.0:
            w_view *= 0.72 / w_norm
        c_norm = float(np.linalg.norm(c_view))
        if c_norm > 0.0:
            c_view *= 0.28 / c_norm

        full_norm = float(np.linalg.norm(combined))
        if full_norm > 0.0:
            combined /= full_norm

    combined.setflags(write=False)
    return combined


class PromptVectorizer:
    """Stateless multi-view (word + char_wb n-gram) L2-normalized dense prompt encoder."""

    def __init__(self, word_dims: int = 512, char_dims: int = 512) -> None:
        self.word_dims = word_dims
        self.char_dims = char_dims
        self.dim = word_dims + char_dims

    def encode(self, text: str) -> np.ndarray:
        """Encode ``text`` into a unit-norm ``float32`` vector of length ``self.dim``."""
        canonical = canonicalize_for_embedding(text)
        return _encode_cached_readonly(canonical, self.word_dims, self.char_dims)

    @staticmethod
    def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
        """Compute cosine similarity between two L2-normalized vectors."""
        return float(np.clip(np.dot(vec_a, vec_b), -1.0, 1.0))


@dataclass(frozen=True)
class CacheLookupResult:
    """Result returned on a cache hit."""

    response_text: str
    similarity: float
    exact_hit: bool
    provider: str
    model: str
    prompt_tokens_est: int
    completion_tokens_est: int


@dataclass
class _HotCacheEntry:
    """In-memory mirror of an active SQLite cache row for zero-I/O lookups."""

    entry_id: int
    exact_hash: str
    response_text: str
    provider: str
    model: str
    prompt_tokens_est: int
    completion_tokens_est: int
    expires_at: float
    vector: np.ndarray
    polarity_fp: frozenset[str]
    numeric_fp: tuple[str, ...]
    placeholder_fp: tuple[str, ...] = ()


class _ScopeVectorIndex:
    """Contiguous float32 matrix + O(1) exact-hash index for a single model/system scope."""

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.entries: list[_HotCacheEntry] = []
        self.exact_map: dict[str, _HotCacheEntry] = {}
        self.expires: np.ndarray = np.empty(0, dtype=np.float64)
        self.matrix: np.ndarray = np.empty((0, dim), dtype=np.float32)

    def rebuild_arrays(self) -> None:
        self.exact_map = {e.exact_hash: e for e in self.entries}
        if not self.entries:
            self.expires = np.empty(0, dtype=np.float64)
            self.matrix = np.empty((0, self.dim), dtype=np.float32)
            return
        self.expires = np.array([e.expires_at for e in self.entries], dtype=np.float64)
        self.matrix = np.ascontiguousarray(
            np.vstack([e.vector for e in self.entries]), dtype=np.float32
        )

    def prune_expired(self, now: float) -> bool:
        if not self.entries or bool(np.all(self.expires > now)):
            return False
        self.entries = [e for e in self.entries if e.expires_at > now]
        self.rebuild_arrays()
        return True


class SemanticCache:
    """Persistent SQLite semantic cache accelerated by an in-memory contiguous BLAS matrix index."""

    def __init__(
        self,
        db_path: str | Path,
        default_threshold: float = 0.86,
        ttl_seconds: int = 3600,
        max_entries: int = 2000,
        max_scopes: int = 256,
        cipher: EnvelopeCipher | None = None,
        embedding_backend: EmbeddingBackend | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.default_threshold = default_threshold
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self.max_scopes = max_scopes
        self.cipher = cipher
        self.embedder: EmbeddingBackend = embedding_backend or HashEmbeddingBackend()
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None
        self._scopes: OrderedDict[str, _ScopeVectorIndex] = OrderedDict()
        self._pending_hits: dict[int, int] = {}

    @property
    def vectorizer(self) -> EmbeddingBackend:
        """Backwards-compatible alias for the configured embedding backend."""
        return self.embedder

    def _ensure_connected(self) -> sqlite3.Connection:
        """Lazily open the SQLite connection with high-throughput WAL/mmap pragmas."""
        if self._conn is not None:
            return self._conn
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA temp_store=MEMORY;")
        conn.execute("PRAGMA cache_size=-16000;")
        conn.execute("PRAGMA mmap_size=67108864;")
        self._conn = conn
        self._init_schema(conn)
        return conn

    def initialize(self) -> None:
        """Eagerly initialize the underlying SQLite connection and schema."""
        with self._lock:
            self._ensure_connected()

    def _init_schema(self, conn: sqlite3.Connection) -> None:
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS semantic_cache (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    exact_hash TEXT NOT NULL,
                    scope_key TEXT NOT NULL,
                    model TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    prompt_text TEXT NOT NULL,
                    response_text TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    prompt_tokens_est INTEGER NOT NULL DEFAULT 0,
                    completion_tokens_est INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    expires_at REAL NOT NULL,
                    hit_count INTEGER NOT NULL DEFAULT 0,
                    blind_index TEXT,
                    enc_version INTEGER NOT NULL DEFAULT 0,
                    embedding_model TEXT NOT NULL DEFAULT ''
                );
                """
            )
            cols = {r[1] for r in conn.execute("PRAGMA table_info(semantic_cache);")}
            if "blind_index" not in cols:
                conn.execute("ALTER TABLE semantic_cache ADD COLUMN blind_index TEXT;")
            if "enc_version" not in cols:
                conn.execute(
                    "ALTER TABLE semantic_cache ADD COLUMN enc_version INTEGER NOT NULL DEFAULT 0;"
                )
            if "embedding_model" not in cols:
                conn.execute(
                    "ALTER TABLE semantic_cache "
                    "ADD COLUMN embedding_model TEXT NOT NULL DEFAULT '';"
                )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_cache_exact "
                "ON semantic_cache (exact_hash, scope_key);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_cache_blind "
                "ON semantic_cache (blind_index, scope_key);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_cache_scope_exp "
                "ON semantic_cache (scope_key, expires_at);"
            )

    @staticmethod
    def _make_scope_key(
        model: str,
        system_prompt: str,
        tenant_scope: str = "default",
        history_hash: str = "",
        provider: str = "",
        temperature: float | None = None,
        max_tokens: int | None = None,
        pii_signature: str = "",
        embedding_signature: str = "",
    ) -> str:
        temp_part = "" if temperature is None else f"{temperature:.3f}"
        max_tok_part = "" if max_tokens is None else str(max_tokens)
        raw = (
            f"{provider}::{model}::{tenant_scope}::{history_hash}::"
            f"{temp_part}::{max_tok_part}::{pii_signature}::{embedding_signature}::"
            f"{normalize_for_exact_hash(system_prompt)}"
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]

    @staticmethod
    def _make_exact_hash(scope_key: str, prompt: str) -> str:
        raw = f"{scope_key}::{normalize_for_exact_hash(prompt)}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _embedding_signature(self) -> str:
        """Namespace cache scopes by embedding backend identity and dimension."""
        return f"{self.embedder.name}:{self.embedder.version}:{self.embedder.dim}"

    def _get_or_load_scope_locked(
        self, conn: sqlite3.Connection, scope_key: str, now: float
    ) -> _ScopeVectorIndex:
        idx = self._scopes.get(scope_key)
        if idx is not None:
            self._scopes.move_to_end(scope_key)
            idx.prune_expired(now)
            return idx

        rows = conn.execute(
            """
            SELECT id, exact_hash, response_text, provider, model, embedding,
                   prompt_tokens_est, completion_tokens_est, expires_at, prompt_text
            FROM semantic_cache
            WHERE scope_key = ? AND expires_at > ?
            ORDER BY created_at ASC
            """,
            (scope_key, now),
        ).fetchall()

        idx = _ScopeVectorIndex(self.embedder.dim)
        aad = scope_key.encode("utf-8")
        for r in rows:
            vec = decode_blob(bytes(r[5]), self.embedder.dim)
            if vec is not None:
                raw_resp = r[2]
                raw_prompt = r[9]
                if self.cipher is not None:
                    resp_payload = (
                        bytes(raw_resp)
                        if isinstance(raw_resp, bytes | bytearray)
                        else str(raw_resp)
                    )
                    resp_str = self.cipher.decrypt(resp_payload, aad=aad)
                    prompt_str = self.cipher.decrypt(
                        bytes(raw_prompt)
                        if isinstance(raw_prompt, bytes | bytearray)
                        else str(raw_prompt),
                        aad=aad,
                    )
                else:
                    resp_str = (
                        raw_resp.decode("utf-8", errors="replace")
                        if isinstance(raw_resp, bytes | bytearray)
                        else str(raw_resp)
                    )
                    prompt_str = (
                        raw_prompt.decode("utf-8", errors="replace")
                        if isinstance(raw_prompt, bytes | bytearray)
                        else str(raw_prompt)
                    )
                polarity_fp, numeric_fp, placeholder_fp = extract_semantic_guard_fingerprint(
                    prompt_str
                )
                idx.entries.append(
                    _HotCacheEntry(
                        entry_id=int(r[0]),
                        exact_hash=str(r[1]),
                        response_text=resp_str,
                        provider=str(r[3]),
                        model=str(r[4]),
                        prompt_tokens_est=int(r[6]),
                        completion_tokens_est=int(r[7]),
                        expires_at=float(r[8]),
                        vector=vec,
                        polarity_fp=polarity_fp,
                        numeric_fp=numeric_fp,
                        placeholder_fp=placeholder_fp,
                    )
                )
        idx.rebuild_arrays()
        self._scopes[scope_key] = idx
        while len(self._scopes) > self.max_scopes:
            self._scopes.popitem(last=False)
        return idx

    def _flush_pending_hits_locked(self, conn: sqlite3.Connection) -> None:
        if not self._pending_hits:
            return
        updates = [(inc, eid) for eid, inc in self._pending_hits.items()]
        self._pending_hits.clear()
        with conn:
            conn.executemany(
                "UPDATE semantic_cache SET hit_count = hit_count + ? WHERE id = ?",
                updates,
            )

    def _record_hit_locked(self, conn: sqlite3.Connection, entry_id: int) -> None:
        self._pending_hits[entry_id] = self._pending_hits.get(entry_id, 0) + 1
        if len(self._pending_hits) >= 64:
            self._flush_pending_hits_locked(conn)

    def lookup(
        self,
        prompt: str,
        model: str,
        system_prompt: str = "",
        threshold: float | None = None,
        *,
        tenant_scope: str = "default",
        history_hash: str = "",
        provider_scope: str = "",
        temperature: float | None = None,
        max_tokens: int | None = None,
        pii_signature: str = "",
    ) -> CacheLookupResult | None:
        """Check in-memory O(1) exact-hash fast path first, then guarded BLAS cosine lookup."""
        active_threshold = threshold if threshold is not None else self.default_threshold
        scope_key = self._make_scope_key(
            model,
            system_prompt,
            tenant_scope=tenant_scope,
            history_hash=history_hash,
            provider=provider_scope,
            temperature=temperature,
            max_tokens=max_tokens,
            pii_signature=pii_signature,
            embedding_signature=self._embedding_signature(),
        )
        exact_hash = self._make_exact_hash(scope_key, prompt)
        now = time.time()

        with self._lock:
            conn = self._ensure_connected()
            scope_idx = self._get_or_load_scope_locked(conn, scope_key, now)
            if not scope_idx.entries:
                return None

            # 1. Zero-I/O O(1) exact-hash fast path
            exact_entry = scope_idx.exact_map.get(exact_hash)
            if exact_entry is not None and exact_entry.expires_at > now:
                self._record_hit_locked(conn, exact_entry.entry_id)
                return CacheLookupResult(
                    response_text=exact_entry.response_text,
                    similarity=1.0,
                    exact_hit=True,
                    provider=exact_entry.provider,
                    model=exact_entry.model,
                    prompt_tokens_est=exact_entry.prompt_tokens_est,
                    completion_tokens_est=exact_entry.completion_tokens_est,
                )

            # 2. Contiguous float32 BLAS SGEMV cosine similarity with polarity/numeric/PII guard
            query_vec = self.embedder.encode(prompt)
            similarities = scope_idx.matrix @ query_vec
            candidate_indices = np.flatnonzero(similarities >= active_threshold)
            if candidate_indices.size == 0:
                return None

            q_polarity, q_numeric, q_placeholders = extract_semantic_guard_fingerprint(prompt)
            if candidate_indices.size > 1:
                order = np.argsort(similarities[candidate_indices])[::-1]
                candidate_indices = candidate_indices[order]

            for idx_val in candidate_indices:
                cand_idx = int(idx_val)
                cand_entry = scope_idx.entries[cand_idx]
                if (
                    cand_entry.numeric_fp != q_numeric
                    or cand_entry.polarity_fp != q_polarity
                    or cand_entry.placeholder_fp != q_placeholders
                ):
                    continue
                best_sim = float(np.clip(similarities[cand_idx], -1.0, 1.0))
                self._record_hit_locked(conn, cand_entry.entry_id)
                return CacheLookupResult(
                    response_text=cand_entry.response_text,
                    similarity=round(best_sim, 4),
                    exact_hit=False,
                    provider=cand_entry.provider,
                    model=cand_entry.model,
                    prompt_tokens_est=cand_entry.prompt_tokens_est,
                    completion_tokens_est=cand_entry.completion_tokens_est,
                )
            return None

    def store(
        self,
        prompt: str,
        response_text: str,
        model: str,
        provider: str,
        system_prompt: str = "",
        prompt_tokens_est: int = 0,
        completion_tokens_est: int = 0,
        ttl_seconds: int | None = None,
        *,
        tenant_scope: str = "default",
        history_hash: str = "",
        provider_scope: str = "",
        temperature: float | None = None,
        max_tokens: int | None = None,
        pii_signature: str = "",
    ) -> None:
        """Persist a redacted prompt/response pair to SQLite and update the hot RAM index."""
        ttl = ttl_seconds if ttl_seconds is not None else self.ttl_seconds
        now = time.time()
        expires_at = now + ttl
        scope_key = self._make_scope_key(
            model,
            system_prompt,
            tenant_scope=tenant_scope,
            history_hash=history_hash,
            provider=provider_scope,
            temperature=temperature,
            max_tokens=max_tokens,
            pii_signature=pii_signature,
            embedding_signature=self._embedding_signature(),
        )
        exact_hash = self._make_exact_hash(scope_key, prompt)
        vec = self.embedder.encode(prompt)
        embedding = encode_to_blob(self.embedder, prompt)
        polarity_fp, numeric_fp, placeholder_fp = extract_semantic_guard_fingerprint(prompt)

        with self._lock:
            conn = self._ensure_connected()
            self._flush_pending_hits_locked(conn)
            evicted_any = False
            with conn:
                exp_cur = conn.execute("DELETE FROM semantic_cache WHERE expires_at <= ?", (now,))
                if exp_cur.rowcount > 0:
                    evicted_any = True
                conn.execute(
                    "DELETE FROM semantic_cache WHERE exact_hash = ? AND scope_key = ?",
                    (exact_hash, scope_key),
                )
                if self.cipher is not None:
                    aad = scope_key.encode("utf-8")
                    db_prompt: str | sqlite3.Binary = sqlite3.Binary(
                        self.cipher.encrypt(prompt, aad=aad)
                    )
                    db_response: str | sqlite3.Binary = sqlite3.Binary(
                        self.cipher.encrypt(response_text, aad=aad)
                    )
                    blind_idx: str | None = self.cipher.blind_index(prompt)
                    enc_ver = 1
                else:
                    db_prompt = prompt
                    db_response = response_text
                    blind_idx = None
                    enc_ver = 0
                cur = conn.execute(
                    """
                    INSERT INTO semantic_cache (
                        exact_hash, scope_key, model, provider, prompt_text, response_text,
                        embedding, prompt_tokens_est, completion_tokens_est, created_at,
                        expires_at, blind_index, enc_version, embedding_model
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        exact_hash,
                        scope_key,
                        model,
                        provider,
                        db_prompt,
                        db_response,
                        embedding,
                        prompt_tokens_est,
                        completion_tokens_est,
                        now,
                        expires_at,
                        blind_idx,
                        enc_ver,
                        self._embedding_signature(),
                    ),
                )
                new_id = int(cur.lastrowid or 0)
                count = conn.execute("SELECT COUNT(*) FROM semantic_cache").fetchone()[0]
                if count > self.max_entries:
                    overflow = count - self.max_entries
                    conn.execute(
                        """
                        DELETE FROM semantic_cache
                        WHERE id IN (
                            SELECT id FROM semantic_cache ORDER BY created_at ASC LIMIT ?
                        )
                        """,
                        (overflow,),
                    )
                    evicted_any = True

            if evicted_any:
                # Drop cached scopes so any evicted rows across scopes reload cleanly
                self._scopes.clear()
            elif scope_key in self._scopes:
                scope_idx = self._scopes[scope_key]
                scope_idx.entries = [
                    e
                    for e in scope_idx.entries
                    if e.exact_hash != exact_hash and e.expires_at > now
                ]
                scope_idx.entries.append(
                    _HotCacheEntry(
                        entry_id=new_id,
                        exact_hash=exact_hash,
                        response_text=response_text,
                        provider=provider,
                        model=model,
                        prompt_tokens_est=prompt_tokens_est,
                        completion_tokens_est=completion_tokens_est,
                        expires_at=expires_at,
                        vector=vec,
                        polarity_fp=polarity_fp,
                        numeric_fp=numeric_fp,
                        placeholder_fp=placeholder_fp,
                    )
                )
                scope_idx.rebuild_arrays()

    def ping(self) -> bool:
        """Verify SQLite connectivity for readiness checks."""
        try:
            with self._lock:
                conn = self._ensure_connected()
                conn.execute("SELECT 1").fetchone()
            return True
        except sqlite3.Error:
            return False

    def count(self) -> int:
        """Return count of active non-expired cache entries."""
        now = time.time()
        with self._lock:
            conn = self._ensure_connected()
            with conn:
                cur = conn.execute("DELETE FROM semantic_cache WHERE expires_at <= ?", (now,))
                if cur.rowcount > 0:
                    for idx in self._scopes.values():
                        idx.prune_expired(now)
            return int(conn.execute("SELECT COUNT(*) FROM semantic_cache").fetchone()[0])

    def drop_scope(self, scope_key: str | None = None) -> None:
        """Invalidate hot RAM scope cache (used by cross-worker Redis pub/sub)."""
        with self._lock:
            if scope_key is None:
                self._scopes.clear()
            else:
                self._scopes.pop(scope_key, None)

    def clear(self) -> int:
        """Remove all cache entries from SQLite and clear the hot RAM index."""
        with self._lock:
            conn = self._ensure_connected()
            self._pending_hits.clear()
            self._scopes.clear()
            with conn:
                cur = conn.execute("DELETE FROM semantic_cache")
            return int(cur.rowcount)

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._flush_pending_hits_locked(self._conn)
                self._conn.close()
                self._conn = None
            self._scopes.clear()

    def __enter__(self) -> SemanticCache:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
