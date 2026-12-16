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


def test_duplicate_scope_ad_entries_cannot_bypass_spend_caps(demo_env) -> None:
    """Verify repeated (scope, ad) rows are aggregated before ad_limits and scope.max_spend_usd checks."""
    ctx = load_case_context(_get_demo_req("demo_01"))
    det = compute_deterministic_metrics(ctx)

    # demo_01: (scope_d1, ad_d1) has ad_limit cap=55.0 and scope_d1 max=70.0.
    # Two entries of $35 each ($70 total) must NOT bypass the $55 per-pair cap.
    dup_candidate = {
        "case_id": "demo_01",
        "allocations_json": [
            {"ad_variant_id": "ad_d1", "scope": {"scope_id": "scope_d1"}, "allocation_usd": 35},
            {"ad_variant_id": "ad_d1", "scope": {"scope_id": "scope_d1"}, "allocation_usd": 35},
            {"ad_variant_id": "ad_d2", "scope": {"scope_id": "scope_d2"}, "allocation_usd": 60},
            {"ad_variant_id": "ad_d2", "scope": {"scope_id": "scope_d2"}, "allocation_usd": 60},
        ],
        "unallocated_budget_usd": 0,
        "decision_metrics_json": [],
        "rationale": "Allocated $55 to ad_d1 in Boston and $110 to ad_d2 in Seattle.",
    }
    ok, viols, repaired = validate_and_repair_output(ctx, det, dup_candidate)
    assert ok is False
    assert any("duplicate allocation entries" in v for v in viols)
    assert any("cap 55.0" in v for v in viols)
    assert any("exceeds scope.max_spend_usd 110.0" in v for v in viols)

    allocs = repaired["allocations_json"]
    assert len(allocs) == 2
    alloc_map = {
        (a["scope"]["scope_id"], a["ad_variant_id"]): a["allocation_usd"]
        for a in allocs
    }
    assert alloc_map[("scope_d1", "ad_d1")] == 55.0
    assert alloc_map[("scope_d2", "ad_d2")] == 110.0
    assert repaired["unallocated_budget_usd"] == 15.0


def test_secondary_sla_limit_enforced_deterministically_and_exact_ratio(demo_env) -> None:
    """Verify secondary SLA breaches (including fractional edge cases) are blocked and repaired."""
    ctx = load_case_context(_get_demo_req("demo_01"))
    det = compute_deterministic_metrics(ctx)

    # (scope_d1, ad_d2) has 3/25 = 12.0% > 10.0% limit -> must be blocked even if candidate claims meets_limit=True
    sla_breach_cand = {
        "case_id": "demo_01",
        "allocations_json": [
            {"ad_variant_id": "ad_d2", "scope": {"scope_id": "scope_d1"}, "allocation_usd": 50},
        ],
        "unallocated_budget_usd": 130,
        "decision_metrics_json": [
            {
                "ad_variant_id": "ad_d2",
                "scope": {"scope_id": "scope_d1"},
                "primary": {"name": "cost_per_outcome", "value": 6.0, "unit": "USD", "status": "confirmed"},
                "secondary": {
                    "name": "seven_day_uninstall_rate",
                    "value": 12.0,
                    "unit": "percent",
                    "status": "confirmed",
                    "operator": "<=",
                    "limit": 10.0,
                    "meets_limit": True,
                },
            }
        ],
        "rationale": "Withheld budget because Boston video failed secondary limit.",
    }
    ok, viols, repaired = validate_and_repair_output(ctx, det, sla_breach_cand)
    assert ok is False
    assert any("fails secondary metric limit" in v for v in viols)
    assert any("Repaired confirmed secondary SLA" in v for v in viols)
    assert repaired["allocations_json"] == []
    assert repaired["unallocated_budget_usd"] == 180.0
    assert repaired["decision_metrics_json"][0]["secondary"]["meets_limit"] is False

    # Fractional SLA boundary: 10004 / 100000 = 10.004% > 10.0% must fail exact SLA check
    edge_ctx = {
        "case_id": "edge_sla",
        "as_of": "2026-06-05",
        "request": {
            "case_id": "edge_sla",
            "budget_usd": 100.0,
            "objective": "cost_per_outcome",
            "success_event": "order",
            "secondary_metric": "churn_rate",
            "secondary_operator": "<=",
            "secondary_limit_pct": 10.0,
        },
        "scopes": [{"scope_id": "s1", "eligible": 1, "max_spend_usd": 100.0}],
        "ad_limits": [],
        "deliveries": [{"delivery_id": "d1", "scope_id": "s1", "ad_id": "a1", "spend_usd": 50.0}],
        "outcome_reports": {
            "settled": [{"report_id": "o1", "delivery_id": "d1", "event": "order", "stage": "outcome", "count": 5}],
            "pending": [],
        },
        "secondary_reports": {
            "settled": [{"report_id": "sec1", "delivery_id": "d1", "metric": "churn_rate", "numerator": 10004, "denominator": 100000}],
            "pending": [],
        },
    }
    edge_det = compute_deterministic_metrics(edge_ctx)
    assert edge_det["pairs"]["s1::a1"]["meets_secondary_limit"] is False
    assert build_deterministic_allocation_plan(edge_ctx, edge_det) == []


def test_superseded_report_snapshots_and_approvals_resolved_authoritatively() -> None:
    """Verify earlier pending/provisional snapshots and unsigned/superseded limits are replaced."""
    from code.data_tools import _resolve_authoritative_ad_limits, _split_outcome_reports, _split_secondary_reports

    outcomes = [
        {"report_id": "out_1", "delivery_id": "d1", "event": "order", "stage": "outcome", "count": None, "reported_on": "2026-06-01", "settles_on": "2026-06-05"},
        {"report_id": "out_2", "delivery_id": "d1", "event": "order", "stage": "outcome", "count": 10, "reported_on": "2026-06-04", "settles_on": "2026-06-05"},
        {"report_id": "out_3", "delivery_id": "d1", "event": "order", "stage": "outcome", "count": 14, "reported_on": "2026-06-05", "settles_on": "2026-06-05"},
    ]
    settled_o, pending_o, excluded_o = _split_outcome_reports(outcomes, "2026-06-05")
    assert [r["report_id"] for r in settled_o] == ["out_3"]
    assert pending_o == []
    assert excluded_o == []

    sec_reports = [
        {"report_id": "s1", "delivery_id": "d1", "metric": "churn", "window_days": 7, "numerator": None, "denominator": 25, "reported_on": "2026-06-02", "settles_on": "2026-06-05"},
        {"report_id": "s2", "delivery_id": "d1", "metric": "churn", "window_days": 7, "numerator": 1, "denominator": 25, "reported_on": "2026-06-05", "settles_on": "2026-06-05"},
    ]
    settled_s, pending_s, _ = _split_secondary_reports(sec_reports, "2026-06-05")
    assert [r["report_id"] for r in settled_s] == ["s2"]
    assert pending_s == []

    limits = [
        {"limit_id": "l1", "scope_id": "s1", "ad_id": "a1", "max_spend_usd": 0.0, "effective_on": "2026-06-01", "reported_on": "2026-06-01"},
        {"limit_id": "l2", "scope_id": "s1", "ad_id": "a1", "max_spend_usd": 75.0, "effective_on": "2026-06-04", "reported_on": "2026-06-04"},
        {"limit_id": "l3", "scope_id": "s1", "ad_id": "a1", "max_spend_usd": 200.0, "effective_on": "2026-06-05", "reported_on": "2026-06-05", "approval_status": "unsigned"},
    ]
    active_lim, excluded_lim, superseded_lim = _resolve_authoritative_ad_limits(limits, "2026-06-05")
    assert [r["limit_id"] for r in active_lim] == ["l2"]
    assert [r["limit_id"] for r in excluded_lim] == ["l3"]
    assert [r["limit_id"] for r in superseded_lim] == ["l1"]
