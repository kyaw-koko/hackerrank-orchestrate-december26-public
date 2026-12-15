"""Unit tests for deterministic guardrails, cutoff enforcement, and 5-trigger repair loop."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from code import config
from code.agent import run_case
from code.data_tools import load_case_context, load_requests
from code.metrics_and_guardrails import (
    build_deterministic_allocation_plan,
    compute_deterministic_metrics,
    validate_and_repair_output,
)


@pytest.fixture()
def demo_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Isolate config to examples/ and temporary traces/cache directories."""
    orig_dir = config.DATASET_DIR
    config.configure_data_dir(config.REPO_ROOT / "examples")
    monkeypatch.setattr(config, "TRACES_DIR", tmp_path / "traces")
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(config, "GEMINI_API_KEY", "test-dummy-key")
    yield
    config.configure_data_dir(orig_dir)


def _get_demo_req(case_id: str) -> dict:
    for r in load_requests(sample=True):
        if r["case_id"] == case_id:
            return r
    raise AssertionError(f"Demo request {case_id} not found")


def test_budget_cap_and_shared_scope_clamping(demo_env) -> None:
    """Verify ad_limits, shared scope.max_spend_usd, and total budget_usd clamping."""
    ctx = load_case_context(_get_demo_req("demo_02"))
    det = compute_deterministic_metrics(ctx)

    # demo_02: scope_d3 is ineligible; scope_d5 has max_spend=90 shared across ad_d5 (cap=40) & ad_d4
    bad_candidate = {
        "case_id": "demo_02",
        "allocations_json": [
            {"ad_variant_id": "ad_d3", "scope": {"scope_id": "scope_d3"}, "allocation_usd": 60},
            {"ad_variant_id": "ad_d5", "scope": {"scope_id": "scope_d5"}, "allocation_usd": 75},
            {"ad_variant_id": "ad_d4", "scope": {"scope_id": "scope_d5"}, "allocation_usd": 80},
            {"ad_variant_id": "ad_d4", "scope": {"scope_id": "scope_d4"}, "allocation_usd": 120},
        ],
        "unallocated_budget_usd": 0,
        "decision_metrics_json": [],
        "rationale": "Allocated $170 across eligible scopes.",
    }
    ok, viols, repaired = validate_and_repair_output(ctx, det, bad_candidate)
    assert ok is False
    assert any("ineligible" in v for v in viols)
    assert any("cap 40.0" in v for v in viols)
    assert any("remaining scope cap 50.0" in v for v in viols)

    alloc_map = {
        (a["scope"]["scope_id"], a["ad_variant_id"]): a["allocation_usd"]
        for a in repaired["allocations_json"]
    }
    assert ("scope_d3", "ad_d3") not in alloc_map
    assert alloc_map[("scope_d5", "ad_d5")] == 40.0
    assert alloc_map[("scope_d5", "ad_d4")] == 50.0
    assert alloc_map[("scope_d4", "ad_d4")] == 80.0
    assert repaired["unallocated_budget_usd"] == 0.0


def test_unallocated_spend_on_pending_and_delayed_settlement(demo_env) -> None:
    """Verify delayed/pending reports block spend, preserve None/null, and reconcile unallocated USD."""
    ctx = load_case_context(_get_demo_req("demo_01"))
    det = compute_deterministic_metrics(ctx)

    pending_pair = det["pairs"]["scope_d2::ad_d1"]
    assert pending_pair["has_settled_evidence"] is False
    assert pending_pair["pending_metrics"] == ["secondary"]
    assert pending_pair["secondary_value_pct"] is None
    assert pending_pair["meets_secondary_limit"] is None

    # Candidate tries to fund pending (scope_d2, ad_d1) and failing-SLA (scope_d1, ad_d2)
    cand = {
        "case_id": "demo_01",
        "allocations_json": [
            {"ad_variant_id": "ad_d1", "scope": {"scope_id": "scope_d2"}, "allocation_usd": 90},
            {"ad_variant_id": "ad_d2", "scope": {"scope_id": "scope_d1"}, "allocation_usd": 60},
            {"ad_variant_id": "ad_d1", "scope": {"scope_id": "scope_d1"}, "allocation_usd": 55},
        ],
        "unallocated_budget_usd": 0,
        "decision_metrics_json": [
            {
                "ad_variant_id": "ad_d1",
                "scope": {"scope_id": "scope_d2"},
                "primary": {"name": "cost_per_outcome", "value": 10.0, "unit": "USD", "status": "confirmed"},
                "secondary": {
                    "name": "seven_day_uninstall_rate",
                    "value": 0.0,
                    "unit": "percent",
                    "status": "confirmed",
                    "operator": "<=",
                    "limit": 10.0,
                    "meets_limit": True,
                },
            }
        ],
        "rationale": "Booked settled Boston text ad_d1 ($55) and withheld unconfirmed placements.",
    }
    ok, viols, repaired = validate_and_repair_output(ctx, det, cand)
    assert ok is False
    assert any("no settled evidence" in v for v in viols)
    assert any("fails secondary metric limit" in v for v in viols)
    assert len(repaired["allocations_json"]) == 1
    assert repaired["allocations_json"][0]["ad_variant_id"] == "ad_d1"
    assert repaired["unallocated_budget_usd"] == 125.0

    sec = repaired["decision_metrics_json"][0]["secondary"]
    assert sec["status"] == "pending"
    assert sec["value"] is None
    assert sec["meets_limit"] is None


def test_chronological_ad_limits_and_future_cutoff_exclusions(demo_env) -> None:
    """Verify latest effective ad_limit supersedes older freeze and future reports are excluded."""
    ctx = load_case_context(_get_demo_req("demo_03"))
    assert len(ctx["cutoff_exclusions"]["outcome_reports"]) == 1
    assert ctx["cutoff_exclusions"]["outcome_reports"][0]["report_id"] == "out_d11"
    assert len(ctx["cutoff_exclusions"]["secondary_reports"]) == 1

    det = compute_deterministic_metrics(ctx)
    austin_pair = det["pairs"]["scope_d6::ad_d6"]
    # Provisional $0 freeze on 2026-08-05 was superseded by $90 approval on 2026-08-12 <= as_of (2026-08-15)
    assert austin_pair["effective_max_spend_usd"] == 90.0
    assert austin_pair["net_value_usd"] == 420.0

    plan = build_deterministic_allocation_plan(ctx, det)
    assert plan == [
        {"ad_variant_id": "ad_d6", "scope": {"scope_id": "scope_d6"}, "allocation_usd": 90},
        {"ad_variant_id": "ad_d7", "scope": {"scope_id": "scope_d7"}, "allocation_usd": 60},
    ]


def test_rationale_allocation_mismatch_triggers_repair_loop(demo_env) -> None:
    """Verify rationale-vs-allocation contradiction triggers the repair loop and resolves cleanly."""
    # Seed media cache for demo_01 so zero VLM calls are needed
    cache_file = config.CACHE_DIR / "media_analysis.json"
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(
        json.dumps(
            {
                "media/brewflow_video_thumb.jpg": {
                    "media_path": "media/brewflow_video_thumb.jpg",
                    "media_type": "image",
                    "visual_scene": "Commuter holding espresso cup and smartphone.",
                    "on_screen_text": ["Order Ahead in 30s - Install Now"],
                    "product_or_offer": "BrewFlow mobile pickup",
                    "cta_visibility": "Clear",
                    "quality_or_clarity_issues": "none",
                }
            }
        )
        + "\n",
        encoding="utf-8",
    )

    first_bad_payload = {
        "case_id": "demo_01",
        "allocations_json": [
            {"ad_variant_id": "ad_d2", "scope": {"scope_id": "scope_d1"}, "allocation_usd": 55},
        ],
        "unallocated_budget_usd": 125,
        "decision_metrics_json": [],
        "creative_recommendations_json": [],
        "comparisons_json": [],
        "evidence_refs_json": [{"source_id": "demo_01", "detail": "Initial plan"}],
        "rationale": "Allocated $55 to ad_d2 in Boston because it had the lowest CPA.",
    }
    repaired_good_payload = {
        "case_id": "demo_01",
        "allocations_json": [
            {"ad_variant_id": "ad_d1", "scope": {"scope_id": "scope_d1"}, "allocation_usd": 55},
            {"ad_variant_id": "ad_d2", "scope": {"scope_id": "scope_d2"}, "allocation_usd": 110},
        ],
        "unallocated_budget_usd": 15,
        "decision_metrics_json": [],
        "creative_recommendations_json": [],
        "comparisons_json": [],
        "evidence_refs_json": [{"source_id": "demo_01", "detail": "Repaired plan"}],
        "rationale": "Allocated $55 to ad_d1 in Boston and $110 to ad_d2 in Seattle; $15 left unallocated.",
    }

    calls = {"n": 0}

    class FakeModels:
        def generate_content(self, **kwargs):
            calls["n"] += 1
            payload = first_bad_payload if calls["n"] == 1 else repaired_good_payload
            return SimpleNamespace(
                text=json.dumps(payload),
                usage_metadata=SimpleNamespace(prompt_token_count=100, candidates_token_count=50),
            )

    fake_client = SimpleNamespace(models=FakeModels())

    with patch("code.utils_retry._pace_api_call", return_value=None):
        result = run_case(
            _get_demo_req("demo_01"),
            strategy="B",
            reuse_media_cache=True,
            client=fake_client,
        )

    assert calls["n"] == 2
    trace = json.loads(Path(result["trace_path"]).read_text(encoding="utf-8"))
    assert len(trace["repair_attempts"]) == 1
    viols = trace["repair_attempts"][0]["violations"]
    assert any("fails secondary metric limit" in v for v in viols)
    assert any("Rationale-vs-allocation mismatch" in v for v in viols)
    assert trace["final_violations"] == []
    assert result["output"]["unallocated_budget_usd"] == 15.0
