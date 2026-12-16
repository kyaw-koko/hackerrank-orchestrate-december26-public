"""Unit tests for automatic HTTP 429 multi-model fallback and --resume checkpointing."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from code import config
from code.llm_client import generate_json_with_fallback
from code.main import main as cli_main
from code.utils_retry import UsageTracker


@pytest.fixture()
def isolated_demo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Isolate config to examples/ and temporary checkpoint/cache directories."""
    orig_dir = config.DATASET_DIR
    config.configure_data_dir(config.REPO_ROOT / "examples")
    monkeypatch.setattr(config, "TRACES_DIR", tmp_path / "traces")
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(config, "GEMINI_API_KEY", "test-dummy-key")
    yield tmp_path
    config.configure_data_dir(orig_dir)


def test_http_429_automatic_gemini_model_fallback() -> None:
    """Verify HTTP 429 / daily-quota error on primary automatically falls back to secondary model."""
    seen_models: list[str] = []

    class FakeModels:
        def generate_content(self, model: str, **kwargs):
            seen_models.append(model)
            if model == "gemini-3.5-flash-lite":
                raise RuntimeError(
                    "429 RESOURCE_EXHAUSTED: GenerateRequestsPerDayPerProjectPerModel-FreeTier limit 500"
                )
            return SimpleNamespace(
                text='{"ok": true, "model_used": "gemini-3.1-flash-lite"}',
                usage_metadata=SimpleNamespace(prompt_token_count=120, candidates_token_count=30),
            )

    tracker = UsageTracker()
    with patch("code.utils_retry._pace_api_call", return_value=None):
        resp = generate_json_with_fallback(
            primary_model="gemini-3.5-flash-lite",
            fallback_models=["gemini-3.1-flash-lite", "gemini-2.5-flash"],
            contents="Return JSON.",
            usage_tracker=tracker,
            gemini_client=SimpleNamespace(models=FakeModels()),
            max_retries=1,
        )

    assert seen_models == ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]
    assert resp.provider == "google-genai"
    assert resp.model == "gemini-3.1-flash-lite"
    assert resp.parsed_json["ok"] is True
    assert len(resp.fallback_events) == 1
    assert resp.fallback_events[0]["from_model"] == "gemini-3.5-flash-lite"
    assert resp.fallback_events[0]["to_model"] == "gemini-3.1-flash-lite"

    summary = tracker.summary()
    assert summary["total_calls"] == 1
    assert summary["by_model"][0]["model"] == "gemini-3.1-flash-lite"


def test_openai_compatible_fallback_when_all_gemini_models_exhausted() -> None:
    """Verify secondary OpenAI-compatible fallback activates when all Gemini models return 429."""

    class Always429Models:
        def generate_content(self, model: str, **kwargs):
            raise RuntimeError("429 RESOURCE_EXHAUSTED: PERDAY limit exceeded")

    class FakeHTTPResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {
                "choices": [{"message": {"content": '{"status":"fallback_ok"}'}}],
                "usage": {"prompt_tokens": 200, "completion_tokens": 40},
            }

    tracker = UsageTracker()
    with (
        patch("code.utils_retry._pace_api_call", return_value=None),
        patch("code.llm_client.requests.post", return_value=FakeHTTPResp()) as mock_post,
    ):
        resp = generate_json_with_fallback(
            primary_model="gemini-3.5-flash-lite",
            fallback_models=["gemini-3.1-flash-lite"],
            contents="Return JSON.",
            usage_tracker=tracker,
            gemini_client=SimpleNamespace(models=Always429Models()),
            openai_fallback={
                "base_url": "https://api.example.com/v1",
                "api_key": "dummy-oai-key",
                "model": "gpt-4o-mini",
            },
            max_retries=1,
        )

    assert mock_post.called
    assert resp.provider == "openai-compatible"
    assert resp.model == "gpt-4o-mini"
    assert resp.parsed_json["status"] == "fallback_ok"
    assert len(resp.fallback_events) == 2
    assert tracker.summary()["by_model"][0]["provider"] == "openai-compatible"


def test_checkpoint_and_resume_skips_completed_cases(isolated_demo: Path) -> None:
    """Verify --resume reuses valid per-case JSON checkpoints with 0 duplicate API calls."""
    # Seed valid media cache so no VLM calls run
    cache_file = config.CACHE_DIR / "media_analysis.json"
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(
        json.dumps(
            {
                "media/brewflow_video_thumb.jpg": {"media_type": "image", "visual_scene": "Coffee"},
                "media/homesafe_kit.jpg": {"media_type": "image", "visual_scene": "Anchor kit"},
                "media/pulsedocs_sdk.jpg": {"media_type": "image", "visual_scene": "API docs"},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    api_calls: list[str] = []

    def fake_run_case(request_row, **kwargs):
        cid = request_row["case_id"]
        api_calls.append(cid)
        out = {
            "case_id": cid,
            "allocations_json": [],
            "unallocated_budget_usd": float(request_row["budget_usd"]),
            "decision_metrics_json": [],
            "creative_recommendations_json": [],
            "comparisons_json": [],
            "evidence_refs_json": [{"source_id": cid, "detail": "Demo checkpoint"}],
            "rationale": "Conservative demo holdback.",
        }
        trace_path = config.TRACES_DIR / f"{cid}.json"
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        trace_path.write_text(
            json.dumps({"case_id": cid, "output": out, "usage": {"total_calls": 1}}),
            encoding="utf-8",
        )
        return {
            "case_id": cid,
            "output": out,
            "csv_row": {
                "case_id": cid,
                "allocations_json": "[]",
                "unallocated_budget_usd": float(request_row["budget_usd"]),
                "decision_metrics_json": "[]",
                "creative_recommendations_json": "[]",
                "comparisons_json": "[]",
                "evidence_refs_json": json.dumps(out["evidence_refs_json"], separators=(",", ":")),
                "rationale": out["rationale"],
            },
            "trace_path": str(trace_path),
            "usage": {"total_calls": 1},
        }

    out_csv_1 = isolated_demo / "out1.csv"
    out_csv_2 = isolated_demo / "out2.csv"

    with patch("code.main.run_case", side_effect=fake_run_case):
        # First run processes demo_01 and demo_02 (simulating interruption before demo_03)
        assert cli_main(["--demo", "--limit", "2", "--output", str(out_csv_1), "--workers", "1"]) == 0
        assert api_calls == ["demo_01", "demo_02"]

        # Second run with --resume across all 3 demo cases only calls API for demo_03
        api_calls.clear()
        assert cli_main(["--demo", "--resume", "--output", str(out_csv_2), "--workers", "1"]) == 0
        assert api_calls == ["demo_03"]

    usage_meta = json.loads((config.CACHE_DIR / "last_run_usage.json").read_text(encoding="utf-8"))
    assert usage_meta["resumed_checkpoints"] == 2
    assert usage_meta["num_requests"] == 3


def test_structured_schema_and_malformed_json_recovery_and_batch_fallback(
    isolated_demo: Path,
) -> None:
    """Verify response_schema enforcement, malformed JSON self-repair, and crash-proof batch fallback."""
    import csv
    from code.schemas import CampaignPlanRow

    cache_file = config.CACHE_DIR / "media_analysis.json"
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(
        json.dumps(
            {
                "media/brewflow_video_thumb.jpg": {"media_type": "image", "visual_scene": "Coffee"},
                "media/homesafe_kit.jpg": {"media_type": "image", "visual_scene": "Anchor kit"},
                "media/pulsedocs_sdk.jpg": {"media_type": "image", "visual_scene": "API docs"},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    seen_configs: list[tuple[Any, Any]] = []

    class BatchChaosModels:
        def __init__(self) -> None:
            self.calls_by_case: dict[str, int] = {}

        def generate_content(self, contents, config=None, **kwargs):
            seen_configs.append(
                (
                    getattr(config, "response_mime_type", None),
                    getattr(config, "response_schema", None),
                )
            )
            txt = str(contents)
            cid = "demo_01" if "demo_01" in txt else ("demo_02" if "demo_02" in txt else "demo_03")
            self.calls_by_case[cid] = self.calls_by_case.get(cid, 0) + 1
            n = self.calls_by_case[cid]

            # demo_01: malformed JSON on all 3 attempts -> must emit safe fallback without crashing
            if cid == "demo_01":
                return SimpleNamespace(
                    text='{"case_id": "demo_01", "allocations_json": [BROKEN',
                    usage_metadata=SimpleNamespace(prompt_token_count=90, candidates_token_count=15),
                )

            # demo_02: malformed JSON on attempt 1, valid repaired JSON on attempt 2
            if cid == "demo_02" and n == 1:
                return SimpleNamespace(
                    text="not json at all!!!",
                    usage_metadata=SimpleNamespace(prompt_token_count=90, candidates_token_count=15),
                )
            if cid == "demo_02":
                payload = {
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
                    "evidence_refs_json": [{"source_id": "demo_02", "detail": "Repaired"}],
                    "rationale": "Recovered after malformed output; allocated $170 across eligible scopes.",
                }
                return SimpleNamespace(
                    text=json.dumps(payload),
                    usage_metadata=SimpleNamespace(prompt_token_count=120, candidates_token_count=50),
                )

            # demo_03: valid JSON
            payload = {
                "case_id": "demo_03",
                "allocations_json": [
                    {"ad_variant_id": "ad_d6", "scope": {"scope_id": "scope_d6"}, "allocation_usd": 90},
                    {"ad_variant_id": "ad_d7", "scope": {"scope_id": "scope_d7"}, "allocation_usd": 60},
                ],
                "unallocated_budget_usd": 0.0,
                "decision_metrics_json": [],
                "creative_recommendations_json": [],
                "comparisons_json": [],
                "evidence_refs_json": [{"source_id": "demo_03", "detail": "Valid"}],
                "rationale": "Allocated $150 across Austin and Toronto.",
            }
            return SimpleNamespace(
                text=json.dumps(payload),
                usage_metadata=SimpleNamespace(prompt_token_count=120, candidates_token_count=50),
            )

    out_csv = isolated_demo / "batch_out.csv"
    fake_models = BatchChaosModels()
    with (
        patch("code.utils_retry._pace_api_call", return_value=None),
        patch("code.llm_client.genai.Client", return_value=SimpleNamespace(models=fake_models)),
    ):
        rc = cli_main(["--demo", "--output", str(out_csv), "--workers", "1"])
        assert rc == 0

    # Verify response_mime_type and response_schema were passed on every Gemini call
    assert len(seen_configs) >= 6
    assert all(mime == "application/json" and schema is CampaignPlanRow for mime, schema in seen_configs)

    with out_csv.open("r", encoding="utf-8", newline="") as f:
        rows = {r["case_id"]: r for r in csv.DictReader(f)}

    assert set(rows.keys()) == {"demo_01", "demo_02", "demo_03"}
    # demo_01 fell back safely without aborting the batch
    assert json.loads(rows["demo_01"]["allocations_json"]) == []
    assert float(rows["demo_01"]["unallocated_budget_usd"]) == 180.0
    assert "safe fallback" in rows["demo_01"]["rationale"].lower()
    demo_01_trace = json.loads((config.TRACES_DIR / "demo_01.json").read_text(encoding="utf-8"))
    assert demo_01_trace["safe_fallback_used"] is True
    assert len(demo_01_trace["repair_attempts"]) == 2

    # demo_02 self-repaired after malformed initial output
    assert len(json.loads(rows["demo_02"]["allocations_json"])) == 3
    assert float(rows["demo_02"]["unallocated_budget_usd"]) == 0.0


def test_nested_pydantic_error_caught_inside_recovery_and_falls_back_safely(
    isolated_demo: Path,
) -> None:
    """Verify nested Pydantic ValidationError on comparisons/creatives falls back safely."""
    from code.agent import run_case
    from code.data_tools import load_requests

    cache_file = config.CACHE_DIR / "media_analysis.json"
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(
        json.dumps({"media/brewflow_video_thumb.jpg": {"media_type": "image", "visual_scene": "Coffee"}})
        + "\n",
        encoding="utf-8",
    )

    bad_nested = {
        "case_id": "demo_01",
        "allocations_json": [
            {"ad_variant_id": "ad_d1", "scope": {"scope_id": "scope_d1"}, "allocation_usd": 55},
        ],
        "unallocated_budget_usd": 125.0,
        "decision_metrics_json": [],
        "creative_recommendations_json": [],
        # Invalid status literal triggers nested Pydantic ValidationError
        "comparisons_json": [
            {"status": "invalid_status", "arms": ["arm_01"], "varied": ["v"], "held_fixed": ["h"]}
        ],
        "evidence_refs_json": [{"source_id": "demo_01", "detail": "Test"}],
        "rationale": "Allocated $55 to ad_d1.",
    }

    class BadNestedModels:
        def generate_content(self, **kwargs):
            return SimpleNamespace(
                text=json.dumps(bad_nested),
                usage_metadata=SimpleNamespace(prompt_token_count=80, candidates_token_count=40),
            )

    req_01 = next(r for r in load_requests(sample=True) if r["case_id"] == "demo_01")
    with (
        patch("code.utils_retry._pace_api_call", return_value=None),
        patch("code.llm_client.genai.Client", return_value=SimpleNamespace(models=BadNestedModels())),
    ):
        res = run_case(req_01, strategy="B", reuse_media_cache=True)

    assert res["safe_fallback_used"] is True
    assert res["output"]["allocations_json"] == []
    assert res["output"]["unallocated_budget_usd"] == 180.0
    assert "safe fallback" in res["output"]["rationale"].lower()
