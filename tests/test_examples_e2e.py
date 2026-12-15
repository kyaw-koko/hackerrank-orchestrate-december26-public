"""End-to-end verification against the self-contained examples/ synthetic dataset."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from code import config
from code.data_tools import load_campaign_brief, load_case_context, load_requests
from code.main import main as cli_main
from code.metrics_and_guardrails import (
    build_baseline_evidence_refs,
    build_canonical_decision_metrics,
    build_deterministic_allocation_plan,
    compute_deterministic_metrics,
    validate_and_repair_output,
)
from code.schemas import OUTPUT_COLUMNS, CampaignPlanRow, compact_json


@pytest.fixture()
def examples_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    orig_dir = config.DATASET_DIR
    config.configure_data_dir(config.REPO_ROOT / "examples")
    monkeypatch.setattr(config, "TRACES_DIR", tmp_path / "traces")
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(config, "GEMINI_API_KEY", "test-dummy-key")
    yield tmp_path
    config.configure_data_dir(orig_dir)


def test_examples_dataset_integrity_and_deterministic_plans(examples_env: Path) -> None:
    """Verify all 3 examples/ campaigns, 8 SQLite DBs, briefs, images, and deterministic plans."""
    assert len(config.SQLITE_DBS) == 8
    for db_path in config.SQLITE_DBS.values():
        assert db_path.is_file()

    reqs = load_requests(sample=True)
    assert [r["case_id"] for r in reqs] == ["demo_01", "demo_02", "demo_03"]

    expected_allocs = {
        "demo_01": {("scope_d1", "ad_d1"): 55.0, ("scope_d2", "ad_d2"): 110.0},
        "demo_02": {("scope_d4", "ad_d4"): 80.0, ("scope_d5", "ad_d5"): 40.0, ("scope_d5", "ad_d4"): 50.0},
        "demo_03": {("scope_d6", "ad_d6"): 90.0, ("scope_d7", "ad_d7"): 60.0},
    }

    for req in reqs:
        cid = req["case_id"]
        brief = load_campaign_brief(req["campaign_id"])
        assert len(brief) > 50
        ctx = load_case_context(req)
        det = compute_deterministic_metrics(ctx)
        plan = build_deterministic_allocation_plan(ctx, det)
        plan_map = {
            (a["scope"]["scope_id"], a["ad_variant_id"]): float(a["allocation_usd"])
            for a in plan
        }
        assert plan_map == expected_allocs[cid]
        assert len(build_canonical_decision_metrics(ctx, det)) > 0
        assert len(build_baseline_evidence_refs(ctx)) > 0


def test_examples_cli_demo_end_to_end_csv_contract(examples_env: Path) -> None:
    """Run full CLI --demo flow with mocked Gemini responses and validate CSV + checkpoints."""
    cache_file = config.CACHE_DIR / "media_analysis.json"
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(
        json.dumps(
            {
                "media/brewflow_video_thumb.jpg": {"media_type": "image", "visual_scene": "Coffee app"},
                "media/homesafe_kit.jpg": {"media_type": "image", "visual_scene": "Anchor kit"},
                "media/pulsedocs_sdk.jpg": {"media_type": "image", "visual_scene": "SDK docs"},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    reqs = {r["case_id"]: r for r in load_requests(sample=True)}

    class FakeDemoModels:
        def generate_content(self, contents, **kwargs):
            # Extract case_id from prompt JSON and return deterministic baseline plan
            for cid, req in reqs.items():
                if f'"{cid}"' in str(contents):
                    ctx = load_case_context(req)
                    det = compute_deterministic_metrics(ctx)
                    plan = build_deterministic_allocation_plan(ctx, det)
                    spent = sum(a["allocation_usd"] for a in plan)
                    payload = {
                        "case_id": cid,
                        "allocations_json": plan,
                        "unallocated_budget_usd": round(float(req["budget_usd"]) - spent, 2),
                        "decision_metrics_json": [],
                        "creative_recommendations_json": [],
                        "comparisons_json": [],
                        "evidence_refs_json": [],
                        "rationale": f"Verified settled allocations for {cid} within budget and limits.",
                    }
                    return SimpleNamespace(
                        text=json.dumps(payload),
                        usage_metadata=SimpleNamespace(prompt_token_count=250, candidates_token_count=80),
                    )
            raise AssertionError("Could not identify case_id in prompt")

    out_csv = examples_env / "demo_output.csv"
    with (
        patch("code.utils_retry._pace_api_call", return_value=None),
        patch("code.llm_client.genai.Client", return_value=SimpleNamespace(models=FakeDemoModels())),
    ):
        rc = cli_main(["--demo", "--output", str(out_csv), "--workers", "1"])
        assert rc == 0

    raw = out_csv.read_bytes()
    assert b"\r\n" not in raw
    with out_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == OUTPUT_COLUMNS
        rows = list(reader)

    assert [r["case_id"] for r in rows] == ["demo_01", "demo_02", "demo_03"]
    for row in rows:
        cand = {
            "case_id": row["case_id"],
            "unallocated_budget_usd": float(row["unallocated_budget_usd"]),
            "rationale": row["rationale"],
        }
        for col in OUTPUT_COLUMNS:
            if col.endswith("_json"):
                parsed = json.loads(row[col])
                assert row[col] == compact_json(parsed)
                cand[col] = parsed
        CampaignPlanRow.model_validate(cand)
        ctx = load_case_context(reqs[row["case_id"]])
        det = compute_deterministic_metrics(ctx)
        ok, viols, _ = validate_and_repair_output(ctx, det, cand)
        assert ok, f"{row['case_id']} failed guardrails: {viols}"
