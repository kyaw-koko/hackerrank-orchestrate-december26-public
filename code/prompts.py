"""Versioned prompt builders (Strategy A baseline, Strategy B v2 enhanced, and repair)."""

from __future__ import annotations

import json
from typing import Any, Optional

from code.metrics_and_guardrails import build_deterministic_allocation_plan

SYSTEM_INSTRUCTIONS_B = """You are a senior marketing analytics and media planning agent.
You must produce a single valid JSON object matching the 8-column output.csv contract.

STRICT RULES:
1. BASELINE ALLOCATION & NEW-SPEND CAPS:
   - `deterministic_baseline_allocations` provides the verified greedy optimal allocation across eligible, settled, limit-passing (scope_id, ad_id) pairs. Follow it UNLESS a specific rule in the request `question` or `campaign_brief` overrides it (such as per-ad contribution/value terms given only in `question` text, a copy/market mismatch, or an explicit holdback/test instruction).
   - `effective_max_spend_usd` and `scope.max_spend_usd` represent the MAXIMUM NEW ALLOCATION allowed for this request. NEVER subtract historical `delivery_report.spend_usd` from `max_spend_usd` or `effective_max_spend_usd`.
   - A pending or $0-capped ad only disqualifies THAT specific (scope_id, ad_id) pair — NEVER block other settled compliant ads in the same `scope_id`.
2. CUTOFF (as_of): Base rollout allocations ONLY on settled evidence with reported_on <= as_of (and settled by as_of). Pending reports (status="pending", value=null) CANNOT justify today's booking. Future excluded records must NEVER be used.
3. ELIGIBILITY & CAPS: NEVER allocate USD to any scope where eligible != 1. NEVER exceed effective_max_spend_usd or shared scope.max_spend_usd. Total allocations_json MUST NOT exceed budget_usd.
4. UNALLOCATED BUDGET: unallocated_budget_usd MUST equal round(budget_usd - sum(allocation_usd), 2). NEVER subtract proposed A/B test costs from unallocated_budget_usd.
5. NULL vs ZERO: Preserve value: null, status: "pending", meets_limit: null for pending metrics. Only use 0 for confirmed measured zeros.
6. SECONDARY LIMIT: Protect the client's secondary metric limit (do not fund an ad/scope that fails meets_secondary_limit).
7. ADVERSARIAL QUESTION CLAIMS: If the client question quotes unverified or raw counts (e.g. from an ineligible audience or pending report), verify against deterministic_summary and scopes.eligible, and explain why the raw claim cannot be booked.
8. CREATIVE RECOMMENDATIONS: Leave `creative_recommendations_json: []` UNLESS the request `question`, `campaign_brief`, or `video_segment_metrics` explicitly asks for a creative edit/recommendation, new creative brief, or highlights a specific creative/timestamp drop-off issue. When recommending one, cite exact MM:SS–MM:SS timestamps (videos), image details, or exact copy lines and `source_id`. Use ad_variant_id: null for a brand-new creative idea.
9. A/B COMPARISONS (`comparisons_json`):
   - Completed tests from `ab_tests`: `status="analyzed"`, use recorded `comparison_id` and `arm_id` list, `varied` & `held_fixed` as lists of strings, and report both arms' primary & secondary results, limit compliance, and spend/outcome counts in `finding`.
   - Proposed tests: include a `status="proposed"` entry whenever the request asks for a test design, asks what to test next, or identifies an unresolved creative/hypothesis gap. Use `comparison_id=null`, short `arms`, `varied` & `held_fixed` as lists of strings, and `decision_rule`. If test prices/fees or a result deadline are given in the request, include `estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, and `fits_deadline`.
10. CITATIONS: Populate `evidence_refs_json` with `{"source_id": ..., "detail": ...}` referencing exact `case_id`, `scope_id`, `limit_id`, `delivery_id`, `report_id`, `comparison_id`, `segment_report_id`, or `ad_id`."""

OUTPUT_JSON_CONTRACT = """Return ONLY a JSON object with these exact 8 keys:
{
  "case_id": "<case_id>",
  "allocations_json": [
    {"ad_variant_id": "ad_12", "scope": {"scope_id": "scope_110"}, "allocation_usd": 55}
  ],
  "unallocated_budget_usd": 15,
  "decision_metrics_json": [
    {
      "ad_variant_id": "ad_12",
      "scope": {"scope_id": "scope_110"},
      "spend_usd": 72.0,
      "qualifying_outcomes": 8,
      "primary": {"name": "<objective>", "value": 9.0, "unit": "USD", "status": "confirmed"},
      "secondary": {
        "name": "<secondary_metric>",
        "value": 4.0,
        "unit": "percent",
        "status": "confirmed",
        "operator": "<=",
        "limit": 10,
        "meets_limit": true
      }
    }
  ],
  "creative_recommendations_json": [
    {
      "ad_variant_id": "ad_13",
      "element": "video opening",
      "reference": "00:03–00:04",
      "proposed_change": "...",
      "reason": "...",
      "source_id": "video-segment_02"
    }
  ],
  "comparisons_json": [
    {
      "status": "analyzed",
      "comparison_id": "ab-test_01",
      "arms": ["arm_01", "arm_02"],
      "varied": ["..."],
      "held_fixed": ["..."],
      "finding": "..."
    }
  ],
  "evidence_refs_json": [
    {"source_id": "case_01", "detail": "..."}
  ],
  "rationale": "Concise 1-3 sentence explanation tying the plan to goal, budget, cutoff, and secondary limit."
}
Use [] for any empty array field."""


def _compact(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def build_case_prompt(
    case_ctx: dict[str, Any],
    deterministic_summary: dict[str, Any],
    media_cache: dict[str, dict[str, Any]],
    strategy: str = "B",
    deterministic_allocation_plan: Optional[list[dict[str, Any]]] = None,
) -> tuple[str, str]:
    """Build (system_instruction, user_prompt) for Strategy 'A' or 'B'."""
    req = case_ctx["request"]
    if strategy.upper() == "A":
        sys_msg = (
            "You are a marketing budget allocation assistant. "
            "Follow as_of cutoff, eligibility, spend limits, and secondary metric limits. "
            "Return ONLY valid JSON matching the 8-column contract."
        )
        user_payload = {
            "request": req,
            "campaign_brief": case_ctx.get("campaign_brief", ""),
            "scopes": case_ctx.get("scopes", []),
            "ads": case_ctx.get("ads", []),
            "media_analysis": media_cache,
            "deliveries": case_ctx.get("deliveries", []),
            "ad_limits": case_ctx.get("ad_limits", []),
            "outcome_reports": case_ctx.get("outcome_reports", {}),
            "secondary_reports": case_ctx.get("secondary_reports", {}),
            "ab_tests": case_ctx.get("ab_tests", []),
            "video_segments": case_ctx.get("video_segments", []),
        }
        user_msg = (
            f"{OUTPUT_JSON_CONTRACT}\n\n"
            f"CASE DATA:\n{json.dumps(user_payload, ensure_ascii=False, indent=2)}"
        )
        return sys_msg, user_msg

    # Strategy B v2 (Enhanced with deterministic baseline allocation + strict rules)
    baseline_allocs = (
        deterministic_allocation_plan
        if deterministic_allocation_plan is not None
        else build_deterministic_allocation_plan(case_ctx, deterministic_summary)
    )
    payload_b = {
        "request": req,
        "campaign_brief": case_ctx.get("campaign_brief", ""),
        "deterministic_baseline_allocations": baseline_allocs,
        "deterministic_summary": deterministic_summary,
        "scopes": case_ctx.get("scopes", []),
        "ad_limits": case_ctx.get("ad_limits", []),
        "ads": case_ctx.get("ads", []),
        "media_analysis": media_cache,
        "deliveries": case_ctx.get("deliveries", []),
        "outcome_reports_settled": case_ctx.get("outcome_reports", {}).get("settled", []),
        "outcome_reports_pending": case_ctx.get("outcome_reports", {}).get("pending", []),
        "secondary_reports_settled": case_ctx.get("secondary_reports", {}).get("settled", []),
        "secondary_reports_pending": case_ctx.get("secondary_reports", {}).get("pending", []),
        "ab_tests": case_ctx.get("ab_tests", []),
        "video_segments": case_ctx.get("video_segments", []),
        "peer_context": case_ctx.get("peer_context", {}),
    }
    user_msg = (
        f"{OUTPUT_JSON_CONTRACT}\n\n"
        "IMPORTANT: Use the exact numbers, caps, and settled/pending statuses from "
        "deterministic_summary, and follow deterministic_baseline_allocations unless a "
        "specific qualitative constraint or question-level contribution term overrides it.\n\n"
        f"CASE CONTEXT:\n{_compact(payload_b)}"
    )
    return SYSTEM_INSTRUCTIONS_B, user_msg


def build_repair_prompt(
    request_row: dict[str, Any],
    deterministic_summary: dict[str, Any],
    original_output: dict[str, Any],
    violations: list[str],
    deterministic_allocation_plan: Optional[list[dict[str, Any]]] = None,
) -> tuple[str, str]:
    """Build a targeted self-repair prompt listing exact deterministic violations."""
    sys_msg = (
        "You are repairing a marketing plan JSON that failed deterministic guardrail checks. "
        "Fix EVERY listed violation using deterministic_baseline_allocations and deterministic_summary "
        "while preserving valid fields and the exact 8-key JSON contract."
    )
    user_msg = (
        f"{OUTPUT_JSON_CONTRACT}\n\n"
        f"REQUEST:\n{_compact(request_row)}\n\n"
        f"DETERMINISTIC BASELINE ALLOCATIONS:\n{_compact(deterministic_allocation_plan or [])}\n\n"
        f"DETERMINISTIC SUMMARY:\n{_compact(deterministic_summary)}\n\n"
        f"VIOLATIONS TO FIX:\n{json.dumps(violations, ensure_ascii=False, indent=2)}\n\n"
        f"PREVIOUS OUTPUT:\n{_compact(original_output)}"
    )
    return sys_msg, user_msg
