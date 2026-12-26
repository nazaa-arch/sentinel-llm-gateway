"""Bridge to ``uupdp-mcp-skill`` for UU PDP (UU No. 27/2022) & PP 33/2026 compliance."""

from __future__ import annotations

import ipaddress
from dataclasses import dataclass
from functools import lru_cache
from typing import Any
from urllib.parse import urlparse

from sentinel_gateway.config import Settings

UUPDP_PYPI_PACKAGE = "uupdp-mcp-skill"
UUPDP_PYPI_URL = "https://pypi.org/project/uupdp-mcp-skill/"
UUPDP_REPO_URL = "https://github.com/nazaa-arch/uupdp-mcp-skill"
UUPDP_INSTALL_HINT = (
    'pip install uupdp-mcp-skill  # atau: pip install "sentinel-llm-gateway[uupdp]"'
)

_PII_UUPDP_MAP: dict[str, dict[str, str]] = {
    "NPWP": {
        "uupdp_data_class": "spesifik",
        "uupdp_article": "Pasal 4 ayat (2)",
        "uupdp_category": "Data Keuangan Pribadi",
        "uupdp_control_id": "uupdp-004-data-classification",
    },
    "CARD": {
        "uupdp_data_class": "spesifik",
        "uupdp_article": "Pasal 4 ayat (2)",
        "uupdp_category": "Data Keuangan Pribadi",
        "uupdp_control_id": "uupdp-004-data-classification",
    },
    "BANK_ACCOUNT": {
        "uupdp_data_class": "spesifik",
        "uupdp_article": "Pasal 4 ayat (2)",
        "uupdp_category": "Data Keuangan Pribadi",
        "uupdp_control_id": "uupdp-004-data-classification",
    },
    "NIK": {
        "uupdp_data_class": "umum",
        "uupdp_article": "Pasal 4 ayat (3)",
        "uupdp_category": (
            "Data Pribadi Umum (data yang dikombinasikan untuk mengidentifikasi seseorang; "
            "penafsiran teknis)"
        ),
        "uupdp_control_id": "uupdp-004-data-classification",
    },
    "PHONE": {
        "uupdp_data_class": "umum",
        "uupdp_article": "Pasal 4 ayat (3)",
        "uupdp_category": (
            "Data Pribadi Umum (data yang dikombinasikan untuk mengidentifikasi seseorang; "
            "penafsiran teknis)"
        ),
        "uupdp_control_id": "uupdp-004-data-classification",
    },
    "EMAIL": {
        "uupdp_data_class": "umum",
        "uupdp_article": "Pasal 4 ayat (3)",
        "uupdp_category": (
            "Data Pribadi Umum (data yang dikombinasikan untuk mengidentifikasi seseorang; "
            "penafsiran teknis)"
        ),
        "uupdp_control_id": "uupdp-004-data-classification",
    },
    "MENTION": {
        "uupdp_data_class": "umum",
        "uupdp_article": "Pasal 4 ayat (3)",
        "uupdp_category": (
            "Data Pribadi Umum (data yang dikombinasikan untuk mengidentifikasi seseorang; "
            "penafsiran teknis)"
        ),
        "uupdp_control_id": "uupdp-004-data-classification",
    },
}


@dataclass(frozen=True)
class _UUPDPBackend:
    """Cached references to the optional ``uupdp_mcp`` package."""

    package_version: str
    catalog_version: str
    catalog: Any
    audit_fn: Any


@lru_cache(maxsize=1)
def _load_uupdp_backend() -> _UUPDPBackend | None:
    """Import and cache ``uupdp_mcp`` if ``uupdp-mcp-skill`` is installed."""
    try:
        import uupdp_mcp  # type: ignore[import-not-found]
    except ImportError:
        return None

    catalog = uupdp_mcp.load_catalog()
    return _UUPDPBackend(
        package_version=str(getattr(uupdp_mcp, "__version__", "unknown")),
        catalog_version=str(uupdp_mcp.get_catalog_version()),
        catalog=catalog,
        audit_fn=uupdp_mcp.audit_uupdp,
    )


def get_uupdp_status() -> tuple[bool, str | None, str | None]:
    """Return ``(installed, package_version, catalog_version)``."""
    backend = _load_uupdp_backend()
    if backend is None:
        return False, None, None
    return True, backend.package_version, backend.catalog_version


def classify_pii_uupdp(entity_type: str) -> dict[str, str]:
    """Return UU PDP Pasal 4 classification metadata for a Sentinel PII entity type."""
    info = _PII_UUPDP_MAP.get(entity_type)
    if info is not None:
        return dict(info)
    return {
        "uupdp_data_class": "umum",
        "uupdp_article": "Pasal 4 ayat (3)",
        "uupdp_category": "Data Pribadi Umum",
        "uupdp_control_id": "uupdp-004-data-classification",
    }


def _is_local_host_url(url: str) -> bool:
    """Return True only when ``url`` points to loopback, RFC1918 private IP, or local hostname."""
    host = (urlparse(url).hostname or "").strip().lower()
    if not host or host == "localhost" or "." not in host:
        return True
    if host.endswith((".local", ".lan", ".home.arpa", ".internal")):
        return True
    try:
        ip = ipaddress.ip_address(host)
        return ip.is_loopback or ip.is_private
    except ValueError:
        return False


def is_cross_border_provider(
    provider: str,
    ollama_base_url: str = "",
    *,
    openai_base_url: str = "https://api.openai.com/v1",
    data_residency: str = "auto",
) -> bool:
    """Determine cross-border transfer posture from explicit residency config or endpoint host."""
    if data_residency == "domestic":
        return False
    if data_residency == "cross_border":
        return True
    if provider == "local-demo":
        return False
    if provider == "gemini":
        return True
    if provider == "openai":
        return not _is_local_host_url(openai_base_url)
    if provider == "ollama":
        return not _is_local_host_url(ollama_base_url)
    return True


def derive_applicable_control_ids(
    entity_types: list[str],
    *,
    cross_border: bool = False,
) -> list[str]:
    """Return canonical ``uupdp-mcp-skill`` control IDs triggered by detected PII & routing."""
    controls: list[str] = []
    if entity_types:
        controls.append("uupdp-004-data-classification")
        controls.append("uupdp-035-security-encryption")
        has_specific = any(
            _PII_UUPDP_MAP.get(et, {}).get("uupdp_data_class") == "spesifik"
            for et in entity_types
        )
        if has_specific:
            controls.append("uupdp-034-dpia")
    if cross_border:
        controls.append("uupdp-056-crossborder-transfer")
    return controls


def build_gateway_recommendations(
    cfg: Settings,
    *,
    provider: str,
    cross_border: bool,
) -> list[str]:
    """Generate actionable UU PDP technical recommendations for the current gateway config."""
    recs: list[str] = []
    if cross_border and not cfg.enable_pii_redaction:
        recs.append(
            f"KRITIS (UU PDP Pasal 56 & Pasal 35): Provider '{provider}' mengirim prompt ke "
            "API cloud lintas negara sementara SENTINEL_ENABLE_PII_REDACTION=false. Aktifkan "
            "redaksi PII agar Data Pribadi mentah tidak keluar dari batas kepercayaan."
        )
    elif cross_border and cfg.enable_pii_redaction:
        recs.append(
            f"Provider '{provider}' beroperasi lintas negara (Pasal 56). Redaksi PII aktif "
            "sebagai langkah minimisasi data; pastikan dasar hukum transfer Pasal 56 ayat (2)-(4) "
            "dan perjanjian pemrosesan data (Pasal 51) tetap terdokumentasi."
        )
    if not cfg.api_key:
        recs.append(
            "Disarankan menyetel SENTINEL_API_KEY untuk kontrol akses endpoint /v1/* dan "
            "/metrics sesuai kewajiban pengamanan teknis UU PDP Pasal 35."
        )
    if cfg.policy_mode in ("allow", "warn"):
        recs.append(
            f"Mode kebijakan aktif adalah '{cfg.policy_mode}'. Pertimbangkan 'block' atau "
            "'redact' di produksi untuk mencegah eksfiltrasi prompt & kebocoran PII."
        )
    return recs


def assess_uupdp_posture(
    cfg: Settings,
    *,
    active_provider: str,
    role: str = "pengendali",
    query: str | None = None,
    processes_specific_data: bool = True,
    automated_decision_making: bool = False,
    public_service: bool = False,
    large_scale_monitoring: bool = False,
    dpo_applicable: bool = False,
    checklist_overrides: dict[str, bool] | None = None,
) -> dict[str, Any]:
    """Evaluate Sentinel's UU PDP & PP 33/2026 posture using ``uupdp-mcp-skill``."""
    backend = _load_uupdp_backend()
    cross_border = is_cross_border_provider(
        active_provider,
        cfg.ollama_base_url,
        openai_base_url=cfg.openai_base_url,
        data_residency=cfg.data_residency,
    )
    normalized_role = role if role in ("pengendali", "prosesor") else "pengendali"

    has_envelope_encryption = bool(cfg.master_key)
    observed_evidence: dict[str, Any] = {
        "pii_redaction_enabled": cfg.enable_pii_redaction,
        "ner_pii_enabled": cfg.enable_ner_pii,
        "api_key_configured": bool(cfg.api_key),
        "admin_api_key_configured": bool(cfg.admin_api_key),
        "policy_mode": cfg.policy_mode,
        "cache_ttl_seconds": cfg.cache_ttl_seconds,
        "sqlite_plaintext_storage": not has_envelope_encryption,
        "encryption_at_rest_verified": has_envelope_encryption,
        "data_residency_mode": cfg.data_residency,
        "cross_border_transfer_inferred": cross_border,
    }
    org_attestation: dict[str, str | bool] = {
        "explicit_consent": "unknown",
        "purpose_limitation": "unknown",
        "retention_policy": "unknown",
        "encryption_at_rest": "unknown",
        "breach_notification_72h": "unknown",
        "dpo_assigned": "unknown",
        "data_subject_rights": "unknown",
    }
    if checklist_overrides:
        for k, v in checklist_overrides.items():
            if k in org_attestation:
                org_attestation[k] = bool(v)

    profile: dict[str, Any] = {
        "role": normalized_role,
        "cross_border_transfer": cross_border,
        "processes_specific_data": processes_specific_data,
        "high_risk_processing": cross_border or processes_specific_data,
        "automated_decision_making": automated_decision_making,
        "public_service": public_service,
        "large_scale_monitoring": large_scale_monitoring,
        "dpo_applicable": dpo_applicable,
    }
    recommendations = build_gateway_recommendations(
        cfg, provider=active_provider, cross_border=cross_border
    )
    recommendations.append(
        "Catatan penyimpanan: SQLite semantic_cache & audit_logs menyimpan teks biasa "
        "(plaintext) tanpa enkripsi at-rest bawaan; gunakan enkripsi disk/volume atau SQLCipher "
        "bila diperlukan."
    )

    if backend is None:
        recommendations.insert(
            0,
            f"Instal paket resmi '{UUPDP_PYPI_PACKAGE}' ({UUPDP_INSTALL_HINT}) atau dari "
            f"{UUPDP_REPO_URL} untuk mengaktifkan katalog kontrol bersitasi pasal UU No. 27/2022 "
            "& PP No. 33/2026 serta MCP server kepatuhan.",
        )
        return {
            "readiness_checklist_only": True,
            "package_installed": False,
            "package_name": UUPDP_PYPI_PACKAGE,
            "package_version": None,
            "catalog_version": None,
            "legal_review_status": None,
            "legal_reviewer": None,
            "law_reference": "UU No. 27 Tahun 2022 tentang Pelindungan Data Pribadi",
            "disclaimer": (
                "Daftar periksa kesiapan teknis, bukan penetapan kepatuhan hukum "
                "atau nasihat hukum."
            ),
            "repository_url": UUPDP_REPO_URL,
            "pypi_url": UUPDP_PYPI_URL,
            "install_hint": UUPDP_INSTALL_HINT,
            "active_provider": active_provider,
            "cross_border_transfer": cross_border,
            "pii_redaction_enabled": cfg.enable_pii_redaction,
            "api_key_configured": bool(cfg.api_key),
            "observed_technical_evidence": observed_evidence,
            "organizational_attestation": org_attestation,
            "system_profile": profile,
            "applicable_controls": [],
            "readiness_audit": None,
            "recommendations": recommendations,
        }

    catalog = backend.catalog
    if query is not None and query.strip():
        matched_controls = catalog.search_obligations(query.strip(), role=normalized_role)
    else:
        matched_controls = catalog.map_system_to_controls(profile)

    # Never infer organizational compliance controls from cache TTL, PII redaction, or DPO trigger
    checklist: dict[str, Any] = {
        "system_name": cfg.app_name,
        "explicit_consent": False,
        "purpose_limitation": False,
        "retention_policy": False,
        "encryption_at_rest": False,
        "breach_notification_72h": False,
        "dpo_assigned": False,
        "data_subject_rights": False,
    }
    if checklist_overrides:
        for k, v in checklist_overrides.items():
            if k in checklist:
                checklist[k] = bool(v)

    readiness = backend.audit_fn(checklist) if checklist_overrides is not None else None

    return {
        "readiness_checklist_only": True,
        "package_installed": True,
        "package_name": UUPDP_PYPI_PACKAGE,
        "package_version": backend.package_version,
        "catalog_version": backend.catalog_version,
        "legal_review_status": getattr(catalog.manifest, "review_status", None),
        "legal_reviewer": getattr(catalog.manifest, "reviewer", None),
        "law_reference": catalog.manifest.law_reference,
        "disclaimer": (
            f"{catalog.manifest.disclaimer} Output ini adalah daftar periksa kesiapan "
            "teknis (bukan penetapan kepatuhan hukum)."
        ),
        "repository_url": UUPDP_REPO_URL,
        "pypi_url": UUPDP_PYPI_URL,
        "install_hint": UUPDP_INSTALL_HINT,
        "active_provider": active_provider,
        "cross_border_transfer": cross_border,
        "pii_redaction_enabled": cfg.enable_pii_redaction,
        "api_key_configured": bool(cfg.api_key),
        "observed_technical_evidence": observed_evidence,
        "organizational_attestation": org_attestation,
        "system_profile": profile,
        "applicable_controls": [ctrl.to_dict() for ctrl in matched_controls],
        "readiness_audit": readiness,
        "recommendations": recommendations,
    }
