"""Single-case campaign planning agent with verify-and-repair loop and checkpoint tracing."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Optional

from pydantic import ValidationError

from code import config
from code.data_tools import load_case_context
from code.llm_client import generate_json_with_fallback
from code.media_cache import ensure_media_cached, normalize_media_path
from code.metrics_and_guardrails import (
    build_baseline_evidence_refs,
    build_canonical_decision_metrics,
    build_deterministic_allocation_plan,
    compute_deterministic_metrics,
    validate_and_repair_output,
)
from code.prompts import build_case_prompt, build_repair_prompt
from code.schemas import CampaignPlanRow
from code.utils_retry import UsageTracker


def _normalize_candidate_shape(
    candidate: Any, case_id: str
) -> tuple[dict[str, Any], list[str]]:
    """Ensure required top-level keys exist and JSON array fields are safely parsed lists."""
    errors: list[str] = []
    if not isinstance(candidate, dict):
        errors.append(f"Expected JSON object from model, got {type(candidate).__name__}.")
        return {
            "case_id": case_id,
            "allocations_json": [],
            "decision_metrics_json": [],
            "creative_recommendations_json": [],
            "comparisons_json": [],
            "evidence_refs_json": [],
            "rationale": "",
        }, errors

    out = dict(candidate)
    out["case_id"] = case_id
    for key in (
        "allocations_json",
        "decision_metrics_json",
        "creative_recommendations_json",
        "comparisons_json",
        "evidence_refs_json",
    ):
        val = out.get(key)
        if val is None:
            out[key] = []
        elif isinstance(val, str):
            stripped = val.strip()
            if not stripped:
                out[key] = []
            else:
                try:
                    parsed_val = json.loads(stripped)
                    if not isinstance(parsed_val, list):
                        errors.append(f"{key} JSON string did not decode to a list.")
                        out[key] = []
                    else:
                        out[key] = parsed_val
                except Exception as exc:
                    errors.append(f"Malformed JSON in {key}: {exc}")
                    out[key] = []
        elif not isinstance(val, list):
            errors.append(f"Field {key} must be a list, got {type(val).__name__}.")
            out[key] = []

    if out.get("rationale") is None:
        out["rationale"] = ""
    elif not isinstance(out.get("rationale"), str):
        out["rationale"] = str(out["rationale"])
    return out, errors


def _build_safe_fallback_plan(
    case_ctx: dict[str, Any],
    canonical_metrics: list[dict[str, Any]],
    baseline_refs: list[dict[str, str]],
    failure_reasons: list[str],
) -> dict[str, Any]:
    """Build a deterministic, schema-valid zero-allocation safe fallback plan."""
    case_id = str(case_ctx["case_id"])
    budget_usd = round(float(case_ctx["request"]["budget_usd"]), 2)
    summary_reasons = "; ".join(r.strip() for r in failure_reasons if r and r.strip())[:240]
    if not summary_reasons:
        summary_reasons = "Model output failed structured JSON or schema recovery after retries."

    refs = list(baseline_refs) if baseline_refs else [
        {
            "source_id": case_id,
            "detail": f"Safe fallback for {case_id}: budget=${budget_usd:.2f}, as_of={case_ctx.get('as_of')}.",
        }
    ]
    return {
        "case_id": case_id,
        "allocations_json": [],
        "unallocated_budget_usd": budget_usd,
        "decision_metrics_json": list(canonical_metrics),
        "creative_recommendations_json": [],
        "comparisons_json": [],
        "evidence_refs_json": refs,
        "rationale": (
            f"Safe fallback triggered for {case_id}: withheld all new spend "
            f"(${budget_usd:.2f} left unallocated) after recovery failure ({summary_reasons})."
        ),
    }


def _merge_canonical_decision_metrics(
    llm_metrics: list[dict[str, Any]],
    canonical_metrics: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Use deterministic canonical metrics for all eligible-scope pairs, preserving LLM net_value if computed."""
    llm_by_pair: dict[tuple[str, str], dict[str, Any]] = {}
    for m in llm_metrics or []:
        sid = str((m.get("scope") or {}).get("scope_id") or "")
        aid = str(m.get("ad_variant_id") or "")
        if sid and aid:
            llm_by_pair[(sid, aid)] = m

    merged: list[dict[str, Any]] = []
    for cm in canonical_metrics:
        sid = str((cm.get("scope") or {}).get("scope_id") or "")
        aid = str(cm.get("ad_variant_id") or "")
        lm = llm_by_pair.get((sid, aid))
        entry = dict(cm)
        if (
            entry["primary"]["name"] == "net_value"
            and entry["primary"]["status"] == "confirmed"
            and entry["primary"]["value"] is None
            and lm is not None
            and isinstance(lm.get("primary"), dict)
            and lm["primary"].get("value") is not None
        ):
            entry["primary"] = dict(entry["primary"])
            entry["primary"]["value"] = lm["primary"]["value"]
        merged.append(entry)
    return merged


def _merge_evidence_refs(
    llm_refs: list[dict[str, Any]],
    baseline_refs: list[dict[str, str]],
) -> list[dict[str, Any]]:
    """Merge LLM-generated refs with deterministic baseline refs, deduplicated by source_id."""
    merged: list[dict[str, Any]] = []
    seen: set[str] = set()
    for ref in llm_refs or []:
        sid = str(ref.get("source_id") or "").strip()
        detail = str(ref.get("detail") or "").strip()
        if sid and sid not in seen and detail:
            seen.add(sid)
            merged.append({"source_id": sid, "detail": detail})
    for ref in baseline_refs:
        sid = str(ref.get("source_id") or "").strip()
        detail = str(ref.get("detail") or "").strip()
        if sid and sid not in seen and detail:
            seen.add(sid)
            merged.append({"source_id": sid, "detail": detail})
    return merged


def _collect_video_segments_by_path(case_ctx: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Map normalized video media_path -> list of video_segment_metrics rows."""
    ads_by_id = {a["ad_id"]: a for a in case_ctx.get("ads", [])}
    all_deliveries = list(case_ctx.get("deliveries", [])) + list(
        case_ctx.get("peer_context", {}).get("deliveries", [])
    )
    del_to_ad = {d["delivery_id"]: d["ad_id"] for d in all_deliveries}
    all_segments = list(case_ctx.get("video_segments", [])) + list(
        case_ctx.get("peer_context", {}).get("video_segments", [])
    )

    by_path: dict[str, list[dict[str, Any]]] = {}
    for seg in all_segments:
        ad_id = del_to_ad.get(seg.get("delivery_id"))
        ad = ads_by_id.get(ad_id) if ad_id else None
        mpath = ad.get("media_path") if ad else None
        if mpath:
            norm = normalize_media_path(mpath)
            by_path.setdefault(norm, []).append(seg)
    return by_path


def _merge_tracker(outer: Optional[UsageTracker], inner: UsageTracker) -> None:
    """Propagate case-level token/cost records into a batch-level UsageTracker."""
    if outer is None:
        return
    snap = inner.summary()
    for entry in snap["by_model"]:
        outer.record(
            model=entry["model"],
            input_tokens=entry["input_tokens"],
            output_tokens=entry["output_tokens"],
            provider=entry["provider"],
            calls=entry["calls"],
        )


def _write_trace_atomic(trace_path: Path, trace_data: dict[str, Any]) -> None:
    """Write per-case JSON checkpoint/trace safely with UTF-8 + LF."""
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = trace_path.with_suffix(".json.tmp")
    payload = json.dumps(trace_data, indent=2, ensure_ascii=False) + "\n"
    with tmp_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(payload)
    os.replace(tmp_path, trace_path)


def _evaluate_llm_candidate(
    llm_resp: Any,
    case_id: str,
    case_ctx: dict[str, Any],
    det_summary: dict[str, Any],
    canonical_metrics: list[dict[str, Any]],
    baseline_refs: list[dict[str, str]],
    strategy: str,
) -> tuple[bool, bool, bool, list[str], dict[str, Any]]:
    """Parse, normalize, guardrail-check, and Pydantic-validate an LLM response inside recovery.

    Returns (is_valid, has_hard_error, schema_ok, violations, repaired_dict).
    """
    if getattr(llm_resp, "parse_error", None):
        snippet = (getattr(llm_resp, "raw_text", "") or "")[:240]
        viols = [
            f"Malformed JSON output from LLM: {llm_resp.parse_error}. Raw snippet: {snippet}"
        ]
        draft = _build_safe_fallback_plan(
            case_ctx=case_ctx,
            canonical_metrics=canonical_metrics if strategy.upper() == "B" else [],
            baseline_refs=baseline_refs if strategy.upper() == "B" else [],
            failure_reasons=viols,
        )
        return False, True, False, viols, draft

    candidate, shape_errors = _normalize_candidate_shape(llm_resp.parsed_json, case_id)
    if strategy.upper() == "B":
        candidate["decision_metrics_json"] = _merge_canonical_decision_metrics(
            candidate.get("decision_metrics_json", []), canonical_metrics
        )
        candidate["evidence_refs_json"] = _merge_evidence_refs(
            candidate.get("evidence_refs_json", []), baseline_refs
        )

    is_valid, violations, repaired = validate_and_repair_output(
        case_ctx, det_summary, candidate
    )
    if shape_errors:
        violations = shape_errors + violations
        is_valid = False

    schema_ok = True
    try:
        CampaignPlanRow.model_validate(repaired)
    except (ValidationError, ValueError, TypeError) as exc:
        violations.append(f"Schema validation error: {exc}")
        is_valid = False
        schema_ok = False

    return is_valid, bool(shape_errors), schema_ok, violations, repaired


def run_case(
    request_row: dict[str, Any],
    strategy: str = "B",
    reuse_media_cache: bool = True,
    usage_tracker: Optional[UsageTracker] = None,
    client: Optional[Any] = None,
    fallback_models: Optional[list[str]] = None,
) -> dict[str, Any]:
    """Execute retrieval, multimodal inspection, synthesis, 5-trigger repair loop, and checkpoint write."""
    case_id = str(request_row["case_id"])
    case_ctx = load_case_context(request_row)
    det_summary = compute_deterministic_metrics(case_ctx)
    det_alloc_plan = build_deterministic_allocation_plan(case_ctx, det_summary)
    canonical_metrics = build_canonical_decision_metrics(case_ctx, det_summary)
    baseline_refs = build_baseline_evidence_refs(case_ctx)

    media_paths = [
        str(ad["media_path"])
        for ad in case_ctx.get("ads", [])
        if ad.get("media_path")
    ]
    vseg_by_path = _collect_video_segments_by_path(case_ctx)

    case_tracker = UsageTracker()
    fallback_events: list[dict[str, str]] = []

    media_cache = ensure_media_cached(
        media_paths=media_paths,
        video_segments_by_path=vseg_by_path,
        reuse_cache=reuse_media_cache,
        usage_tracker=case_tracker,
        client=client,
    )

    sys_msg, user_msg = build_case_prompt(
        case_ctx=case_ctx,
        deterministic_summary=det_summary,
        media_cache=media_cache,
        strategy=strategy,
        deterministic_allocation_plan=det_alloc_plan,
    )

    repair_attempts: list[dict[str, Any]] = []
    model_used = "deterministic/safe-fallback"
    is_valid = False
    has_hard_error = True
    schema_ok = False
    violations: list[str] = []
    repaired: dict[str, Any] = _build_safe_fallback_plan(
        case_ctx=case_ctx,
        canonical_metrics=canonical_metrics if strategy.upper() == "B" else [],
        baseline_refs=baseline_refs if strategy.upper() == "B" else [],
        failure_reasons=["Synthesis not yet executed."],
    )

    # Attempt 0 = initial synthesis; Attempts 1..2 = targeted self-repair retries
    for attempt_idx in range(0, 3):
        if attempt_idx == 0:
            call_sys, call_user = sys_msg, user_msg
        else:
            if is_valid:
                break
            repair_attempts.append({"attempt": attempt_idx, "violations": list(violations)})
            call_sys, call_user = build_repair_prompt(
                request_row=case_ctx["request"],
                deterministic_summary=det_summary,
                original_output=repaired,
                violations=violations,
                deterministic_allocation_plan=det_alloc_plan,
            )

        try:
            llm_resp = generate_json_with_fallback(
                primary_model=config.GEMINI_TEXT_MODEL,
                contents=call_user,
                system_instruction=call_sys,
                fallback_models=fallback_models,
                temperature=0.1,
                usage_tracker=case_tracker,
                gemini_client=client,
                response_schema=CampaignPlanRow,
                allow_invalid_json=True,
            )
            fallback_events.extend(llm_resp.fallback_events)
            model_used = f"{llm_resp.provider}/{llm_resp.model}"
            is_valid, has_hard_error, schema_ok, violations, repaired = _evaluate_llm_candidate(
                llm_resp=llm_resp,
                case_id=case_id,
                case_ctx=case_ctx,
                det_summary=det_summary,
                canonical_metrics=canonical_metrics,
                baseline_refs=baseline_refs,
                strategy=strategy,
            )
        except Exception as exc:
            err_msg = f"LLM invocation error on attempt {attempt_idx}: {type(exc).__name__}: {exc}"
            is_valid = False
            has_hard_error = True
            schema_ok = False
            violations = [err_msg]
            repaired = _build_safe_fallback_plan(
                case_ctx=case_ctx,
                canonical_metrics=canonical_metrics if strategy.upper() == "B" else [],
                baseline_refs=baseline_refs if strategy.upper() == "B" else [],
                failure_reasons=violations,
            )

        if is_valid:
            break

    # Safe per-campaign fallback if parsing, API calls, or nested Pydantic validation still failed
    safe_fallback_used = False
    if has_hard_error or not schema_ok:
        safe_fallback_used = True
        repaired = _build_safe_fallback_plan(
            case_ctx=case_ctx,
            canonical_metrics=canonical_metrics if strategy.upper() == "B" else [],
            baseline_refs=baseline_refs if strategy.upper() == "B" else [],
            failure_reasons=violations,
        )

    # Deterministic guardrail output is always enforced as final check
    _, final_violations, final_repaired = validate_and_repair_output(
        case_ctx, det_summary, repaired
    )
    try:
        plan_row = CampaignPlanRow.model_validate(final_repaired)
    except (ValidationError, ValueError, TypeError) as exc:
        safe_fallback_used = True
        fallback_plan = _build_safe_fallback_plan(
            case_ctx=case_ctx,
            canonical_metrics=[],
            baseline_refs=baseline_refs,
            failure_reasons=violations + [f"Final schema validation error: {exc}"],
        )
        _, final_violations, final_repaired = validate_and_repair_output(
            case_ctx, det_summary, fallback_plan
        )
        plan_row = CampaignPlanRow.model_validate(final_repaired)

    csv_row = plan_row.to_csv_row()
    validated_output = {
        "case_id": plan_row.case_id,
        "allocations_json": [a.model_dump() for a in plan_row.allocations_json],
        "unallocated_budget_usd": csv_row["unallocated_budget_usd"],
        "decision_metrics_json": [d.to_dict() for d in plan_row.decision_metrics_json],
        "creative_recommendations_json": [
            c.to_dict() for c in plan_row.creative_recommendations_json
        ],
        "comparisons_json": [c.to_dict() for c in plan_row.comparisons_json],
        "evidence_refs_json": [e.model_dump() for e in plan_row.evidence_refs_json],
        "rationale": plan_row.rationale,
    }

    _merge_tracker(usage_tracker, case_tracker)
    case_usage = case_tracker.summary()
    trace_path = config.TRACES_DIR / f"{case_id}.json"
    trace_payload = {
        "case_id": case_id,
        "campaign_id": case_ctx["campaign_id"],
        "as_of": case_ctx["as_of"],
        "strategy": strategy,
        "model_used": model_used,
        "fallback_events": fallback_events,
        "safe_fallback_used": safe_fallback_used,
        "media_paths_used": sorted(media_cache.keys()),
        "cutoff_exclusions": {
            k: len(v) for k, v in case_ctx.get("cutoff_exclusions", {}).items()
        },
        "cutoff_exclusion_details": case_ctx.get("cutoff_exclusions", {}),
        "deterministic_baseline_allocations": det_alloc_plan,
        "deterministic_summary": det_summary,
        "repair_attempts": repair_attempts,
        "final_violations": final_violations,
        "output": validated_output,
        "usage": case_usage,
    }
    _write_trace_atomic(trace_path, trace_payload)

    return {
        "case_id": case_id,
        "output": validated_output,
        "csv_row": csv_row,
        "trace_path": str(trace_path),
        "model_used": model_used,
        "fallback_events": fallback_events,
        "safe_fallback_used": safe_fallback_used,
        "usage": case_usage,
    }
