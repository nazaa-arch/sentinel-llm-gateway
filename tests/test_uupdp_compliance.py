"""Tests for UU PDP (UU No. 27/2022) & PP 33/2026 integration with ``uupdp-mcp-skill``."""

from __future__ import annotations

from pathlib import Path

import pytest
import uupdp_mcp
from fastapi.testclient import TestClient

from sentinel_gateway import compliance
from sentinel_gateway.api import create_app
from sentinel_gateway.config import Settings
from sentinel_gateway.pii import INDONESIAN_PROVINCE_CODES


class TestUUPDPComplianceIntegration:
    def test_province_code_parity_with_uupdp_mcp_skill(self) -> None:
        assert frozenset(INDONESIAN_PROVINCE_CODES.keys()) == uupdp_mcp.VALID_PROVINCE_CODES

    def test_health_and_compliance_endpoint_with_installed_package(
        self, gateway_client: TestClient
    ) -> None:
        health = gateway_client.get("/health").json()
        assert health["uupdp_catalog_installed"] is True
        assert health["uupdp_catalog_version"] == uupdp_mcp.get_catalog_version()

        resp = gateway_client.get("/v1/compliance/uupdp")
        assert resp.status_code == 200
        data = resp.json()
        assert data["package_installed"] is True
        assert data["package_name"] == "uupdp-mcp-skill"
        assert data["legal_review_status"] == "peer_reviewed_legal_background"
        assert data["legal_reviewer"] == "Alvi Rahmawati, S.H."
        assert data["repository_url"] == "https://github.com/nazaa-arch/uupdp-mcp-skill"
        assert data["pypi_url"] == "https://pypi.org/project/uupdp-mcp-skill/"
        assert data["cross_border_transfer"] is False
        control_ids = {c["id"] for c in data["applicable_controls"]}
        assert "uupdp-004-data-classification" in control_ids
        assert "uupdp-034-dpia" in control_ids
        assert "uupdp-035-security-encryption" in control_ids
        assert "uupdp-056-crossborder-transfer" not in control_ids

    def test_compliance_keyword_search_3x24_breach_notification(
        self, gateway_client: TestClient
    ) -> None:
        resp = gateway_client.get("/v1/compliance/uupdp", params={"q": "3x24"})
        assert resp.status_code == 200
        controls = resp.json()["applicable_controls"]
        assert any(c["id"] == "uupdp-046-breach-notification" for c in controls)

    def test_cross_border_cloud_provider_triggers_pasal_56_control(
        self, tmp_path: Path
    ) -> None:
        cfg = Settings(
            db_path=str(tmp_path / "cb.db"),
            provider="gemini",
            gemini_api_key="test-key",
            enable_pii_redaction=False,
        )
        with TestClient(create_app(cfg)) as client:
            data = client.get("/v1/compliance/uupdp").json()
            assert data["cross_border_transfer"] is True
            control_ids = {c["id"] for c in data["applicable_controls"]}
            assert "uupdp-056-crossborder-transfer" in control_ids
            assert any("KRITIS (UU PDP Pasal 56" in r for r in data["recommendations"])

    def test_interactive_posture_assess_compliant_score(
        self, gateway_client: TestClient
    ) -> None:
        resp = gateway_client.post(
            "/v1/compliance/uupdp/assess",
            json={
                "role": "pengendali",
                "processes_specific_data": True,
                "automated_decision_making": True,
                "dpo_applicable": True,
                "explicit_consent": True,
                "purpose_limitation": True,
                "retention_policy": True,
                "encryption_at_rest": True,
                "breach_notification_72h": True,
                "dpo_assigned": True,
                "data_subject_rights": True,
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        control_ids = {c["id"] for c in body["applicable_controls"]}
        assert "uupdp-010-automated-decision-optout" in control_ids
        assert "uupdp-053-dpo" in control_ids
        assert body["readiness_audit"]["score"] == 100.0
        assert body["readiness_audit"]["status"] == "COMPLIANT"

    def test_guard_inspect_enriches_pasal_4_pii_classification(
        self, gateway_client: TestClient
    ) -> None:
        resp = gateway_client.post(
            "/v1/guard/inspect",
            json={
                "text": "NIK 3174051508950002 dan NPWP 09.254.294.3-407.000",
                "redact_pii": True,
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        by_type = {e["entity_type"]: e["metadata"] for e in body["pii_entities"]}
        assert by_type["NIK"]["uupdp_data_class"] == "umum"
        assert by_type["NIK"]["uupdp_article"] == "Pasal 4 ayat (3)"
        assert "Data Kontak Pribadi" not in by_type["NIK"]["uupdp_category"]
        assert by_type["NPWP"]["uupdp_data_class"] == "spesifik"
        assert by_type["NPWP"]["uupdp_article"] == "Pasal 4 ayat (2)"
        assert "uupdp-034-dpia" in body["uupdp_applicable_controls"]

    def test_graceful_fallback_when_uupdp_package_missing(
        self,
        gateway_client: TestClient,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(compliance, "_load_uupdp_backend", lambda: None)
        resp = gateway_client.get("/v1/compliance/uupdp")
        assert resp.status_code == 200
        data = resp.json()
        assert data["package_installed"] is False
        assert "pip install uupdp-mcp-skill" in data["install_hint"]
        assert "https://github.com/nazaa-arch/uupdp-mcp-skill" in data["recommendations"][0]
