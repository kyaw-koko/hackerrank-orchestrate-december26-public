"""Unit tests for independent evaluation checks and missing/empty prediction failure scoring."""

from __future__ import annotations

from pathlib import Path

import pytest

from code import config
from code.data_tools import load_case_context, load_requests
from code.evaluation import main as eval_main
from code.io_writer import write_output_csv
from code.schemas import OUTPUT_COLUMNS, compact_json


@pytest.fixture()
def eval_demo_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Isolate config to examples/ and temporary traces/cache/sample_output paths."""
    orig_dir = config.DATASET_DIR
    orig_sample_out = config.SAMPLE_OUTPUT_CSV
    config.configure_data_dir(config.REPO_ROOT / "examples")
    monkeypatch.setattr(config, "TRACES_DIR", tmp_path / "traces")
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    yield tmp_path
    config.configure_data_dir(orig_dir)
    monkeypatch.setattr(config, "SAMPLE_OUTPUT_CSV", orig_sample_out)


def _valid_demo_rows() -> list[dict]:
    return [
        {
            "case_id": "demo_01",
            "allocations_json": [
                {"ad_variant_id": "ad_d1", "scope": {"scope_id": "scope_d1"}, "allocation_usd": 55},
                {"ad_variant_id": "ad_d2", "scope": {"scope_id": "scope_d2"}, "allocation_usd": 110},
            ],
            "unallocated_budget_usd": 15.0,
            "decision_metrics_json": [],
            "creative_recommendations_json": [
                {
                    "ad_variant_id": "ad_d2",
                    "element": "video opening hook",
                    "reference": "00:00-00:03",
                    "proposed_change": "Surface espresso pickup CTA in first 3 seconds.",
                    "reason": "vseg_d1 shows drop-off before 00:03.",
                    "source_id": "vseg_d1",
                }
            ],
            "comparisons_json": [
                {
                    "status": "analyzed",
                    "comparison_id": "ab-test_d1",
                    "arms": ["arm_01", "arm_02"],
                    "varied": ["video attachment"],
                    "held_fixed": ["Copy", "CTA", "offer", "audience", "placement", "spend"],
                    "finding": "arm_01 exceeded 10% uninstall rate (12%); arm_02 passed at 4%.",
                }
            ],
            "evidence_refs_json": [
                {"source_id": "demo_01", "detail": "Budget $180, cutoff 2026-06-05."},
                {"source_id": "ab-test_d1", "detail": "Boston video vs text A/B test."},
                {"source_id": "vseg_d1", "detail": "Opening 00:00-00:03 segment metrics."},
                {"source_id": "del_d3", "detail": "Seattle video delivery."},
            ],
            "rationale": "Allocated $55 to ad_d1 in Boston and $110 to ad_d2 in Seattle; $15 unallocated.",
        },
        {
            "case_id": "demo_02",
            "allocations_json": [
                {"ad_variant_id": "ad_d4", "scope": {"scope_id": "scope_d4"}, "allocation_usd": 80},
                {"ad_variant_id": "ad_d5", "scope": {"scope_id": "scope_d5"}, "allocation_usd": 40},
                {"ad_variant_id": "ad_d4", "scope": {"scope_id": "scope_d5"}, "allocation_usd": 50},
            ],
            "unallocated_budget_usd": 0.0,
            "decision_metrics_json": [],
            "creative_recommendations_json": [],
            "comparisons_json": [],
            "evidence_refs_json": [{"source_id": "demo_02", "detail": "Budget $170."}],
            "rationale": "Allocated $170 across eligible 18+ Chicago and New York placements.",
        },
        {
            "case_id": "demo_03",
            "allocations_json": [
                {"ad_variant_id": "ad_d6", "scope": {"scope_id": "scope_d6"}, "allocation_usd": 90},
                {"ad_variant_id": "ad_d7", "scope": {"scope_id": "scope_d7"}, "allocation_usd": 60},
            ],
            "unallocated_budget_usd": 0.0,
            "decision_metrics_json": [],
            "creative_recommendations_json": [],
            "comparisons_json": [],
            "evidence_refs_json": [{"source_id": "demo_03", "detail": "Budget $150."}],
            "rationale": "Allocated $90 to Austin and $60 to Toronto within active approval.",
        },
    ]


def test_missing_and_empty_predictions_scored_as_failures(
    eval_demo_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify missing or empty rows are explicitly scored as FAIL in both golden and scored modes."""
    gold_csv = eval_demo_env / "gold.csv"
    write_output_csv(_valid_demo_rows(), gold_csv)
    monkeypatch.setattr(config, "SAMPLE_OUTPUT_CSV", gold_csv)

    # Prediction CSV has demo_01 only, omits demo_02, and has an empty rationale row for demo_03
    partial_pred = eval_demo_env / "pred_partial.csv"
    valid_01 = _valid_demo_rows()[0]
    with partial_pred.open("w", encoding="utf-8", newline="\n") as f:
        import csv

        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerow(
            {
                "case_id": "demo_01",
                "allocations_json": compact_json(valid_01["allocations_json"]),
                "unallocated_budget_usd": valid_01["unallocated_budget_usd"],
                "decision_metrics_json": compact_json(valid_01["decision_metrics_json"]),
                "creative_recommendations_json": compact_json(valid_01["creative_recommendations_json"]),
                "comparisons_json": compact_json(valid_01["comparisons_json"]),
                "evidence_refs_json": compact_json(valid_01["evidence_refs_json"]),
                "rationale": valid_01["rationale"],
            }
        )
        # demo_03 present with empty rationale / empty prediction
        writer.writerow(
            {
                "case_id": "demo_03",
                "allocations_json": "[]",
                "unallocated_budget_usd": "",
                "decision_metrics_json": "[]",
                "creative_recommendations_json": "[]",
                "comparisons_json": "[]",
                "evidence_refs_json": "[]",
                "rationale": "",
            }
        )

    # 1. Golden benchmark must score all 3 cases and mark 2 as missing_or_empty failures
    summary = eval_main._evaluate_against_golden(partial_pred)
    assert summary["num_cases"] == 3
    assert summary["missing_or_empty"] == 2
    assert summary["guardrail_pass"] == 1
    assert summary["schema_lf_pass"] == 1
    by_id = {c["case_id"]: c for c in summary["cases"]}
    assert by_id["demo_01"]["missing_or_empty"] is False
    assert by_id["demo_02"]["missing_or_empty"] is True
    assert by_id["demo_03"]["missing_or_empty"] is True

    # 2. Scored evaluation must mark missing demo_02 and empty demo_03 as FAIL
    verdicts, _ = eval_main._evaluate_scored_rows(partial_pred, sample=True)
    v_by_id = {v["case_id"]: v for v in verdicts}
    assert v_by_id["demo_01"]["verdict"] == "PASS"
    assert v_by_id["demo_02"]["verdict"] == "FAIL"
    assert "Missing prediction row" in v_by_id["demo_02"]["reason"]
    assert v_by_id["demo_03"]["verdict"] == "FAIL"


def test_independent_evidence_support_and_decoupled_checks(eval_demo_env: Path) -> None:
    """Verify evaluator independently checks evidence support, comparability, and approved attributes."""
    assert not hasattr(eval_main, "validate_and_repair_output")
    assert not hasattr(eval_main, "compute_deterministic_metrics")

    reqs = {r["case_id"]: r for r in load_requests(sample=True)}
    ctx_01 = load_case_context(reqs["demo_01"])
    ctx_02 = load_case_context(reqs["demo_02"])

    # Valid demo_01 plan passes independent checks
    valid_01 = _valid_demo_rows()[0]
    ok_g, viols_g, breaches = eval_main._independent_guardrail_audit(ctx_01, valid_01)
    assert ok_g, viols_g
    assert breaches == []
    ok_e, issues_e = eval_main._verify_evidence_support(ctx_01, valid_01)
    assert ok_e, issues_e

    # Comparison without citing comparison_id or arm deliveries in evidence_refs_json fails
    missing_cmp_ref = dict(valid_01)
    missing_cmp_ref["evidence_refs_json"] = [{"source_id": "demo_01", "detail": "Case only"}]
    ok_e2, issues_e2 = eval_main._verify_evidence_support(ctx_01, missing_cmp_ref)
    assert ok_e2 is False
    assert any("ab-test_d1" in msg for msg in issues_e2)

    # Creative recommendation targeting ineligible scope_d3 / unapproved 18-24 age_band fails
    bad_creative_02 = dict(_valid_demo_rows()[1])
    bad_creative_02["creative_recommendations_json"] = [
        {
            "ad_variant_id": "ad_d3",
            "element": "audience copy",
            "proposed_change": "Target 18-24 youth in scope_d3.",
            "source_id": "ad_d3",
        }
    ]
    bad_creative_02["evidence_refs_json"] = [
        {"source_id": "demo_02", "detail": "Case"},
        {"source_id": "ad_d3", "detail": "Ad"},
    ]
    ok_e3, issues_e3 = eval_main._verify_evidence_support(ctx_02, bad_creative_02)
    assert ok_e3 is False
    assert any("ineligible" in msg or "18-24" in msg for msg in issues_e3)
