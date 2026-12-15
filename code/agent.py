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


def _normalize_candidate_shape(candidate: dict[str, Any], case_id: str) -> dict[str, Any]:
    """Ensure required top-level keys exist and JSON array fields are parsed lists."""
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
            out[key] = json.loads(val) if val.strip() else []
    if out.get("rationale") is None:
        out["rationale"] = ""
    return out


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

    llm_resp = generate_json_with_fallback(
        primary_model=config.GEMINI_TEXT_MODEL,
        contents=user_msg,
        system_instruction=sys_msg,
        fallback_models=fallback_models,
        temperature=0.1,
        usage_tracker=case_tracker,
        gemini_client=client,
    )
    fallback_events.extend(llm_resp.fallback_events)
    model_used = f"{llm_resp.provider}/{llm_resp.model}"

    candidate = _normalize_candidate_shape(llm_resp.parsed_json, case_id)
    if strategy.upper() == "B":
        candidate["decision_metrics_json"] = _merge_canonical_decision_metrics(
            candidate.get("decision_metrics_json", []), canonical_metrics
        )
        candidate["evidence_refs_json"] = _merge_evidence_refs(
            candidate.get("evidence_refs_json", []), baseline_refs
        )

    repair_attempts: list[dict[str, Any]] = []

    is_valid, violations, repaired = validate_and_repair_output(
        case_ctx, det_summary, candidate
    )
    try:
        CampaignPlanRow.model_validate(repaired)
    except ValidationError as exc:
        violations.append(f"Schema validation error: {exc}")
        is_valid = False

    # Up to 2 targeted LLM self-repair retries when violations or schema errors occur
    for attempt_idx in range(1, 3):
        if is_valid:
            break
        repair_attempts.append({"attempt": attempt_idx, "violations": list(violations)})
        rep_sys, rep_user = build_repair_prompt(
            request_row=case_ctx["request"],
            deterministic_summary=det_summary,
            original_output=repaired,
            violations=violations,
            deterministic_allocation_plan=det_alloc_plan,
        )
        rep_resp = generate_json_with_fallback(
            primary_model=config.GEMINI_TEXT_MODEL,
            contents=rep_user,
            system_instruction=rep_sys,
            fallback_models=fallback_models,
            temperature=0.1,
            usage_tracker=case_tracker,
            gemini_client=client,
        )
        fallback_events.extend(rep_resp.fallback_events)
        model_used = f"{rep_resp.provider}/{rep_resp.model}"

        candidate = _normalize_candidate_shape(rep_resp.parsed_json, case_id)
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
        try:
            CampaignPlanRow.model_validate(repaired)
        except ValidationError as exc:
            violations.append(f"Schema validation error: {exc}")
            is_valid = False

    # Deterministic guardrail output is always enforced as final fallback
    _, final_violations, final_repaired = validate_and_repair_output(
        case_ctx, det_summary, repaired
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
        "usage": case_usage,
    }
