"""Deterministic metric aggregation, baseline allocation, and guardrail validation/repair."""

from __future__ import annotations

import copy
import re
from fractions import Fraction
from typing import Any, Optional


def _to_float(val: Any) -> Optional[float]:
    """Convert numeric string/value to float, returning None if blank or None."""
    if val is None or val == "":
        return None
    return float(val)


def _check_operator(
    value: float | Fraction, operator: str, limit: float | Fraction
) -> Optional[bool]:
    """Evaluate secondary metric limit check."""
    op = (operator or "").strip()
    if op == "<=":
        return value <= limit
    if op == "<":
        return value < limit
    if op == ">=":
        return value >= limit
    if op == ">":
        return value > limit
    if op in ("=", "=="):
        return value == limit
    return None


def _select_active_limit(limits: list[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """Select the latest effective ad_limit row for a (scope_id, ad_id) pair."""
    if not limits:
        return None
    return max(
        limits,
        key=lambda r: (
            str(r.get("effective_on") or ""),
            str(r.get("reported_on") or ""),
            str(r.get("limit_id") or ""),
        ),
    )


def _compute_effective_cap(
    eligible: bool,
    scope_max_spend_usd: Optional[float],
    active_limit: Optional[dict[str, Any]],
    cost_per_outcome: Optional[float],
) -> tuple[Optional[float], Optional[float], Optional[int]]:
    """Compute effective USD spend cap from scope and active ad_limit.

    In ad_limits.sqlite, remaining_capacity is an INTEGER fulfillment/unit capacity
    (e.g., 12 remaining units in case_01 where max_spend_usd=55.0, or 0 when exhausted).
    """
    if not eligible:
        ad_max = _to_float(active_limit.get("max_spend_usd")) if active_limit else None
        rem_cap = active_limit.get("remaining_capacity") if active_limit else None
        return 0.0, ad_max, rem_cap

    ad_max = _to_float(active_limit.get("max_spend_usd")) if active_limit else None
    rem_cap = active_limit.get("remaining_capacity") if active_limit else None

    if rem_cap is not None and int(rem_cap) <= 0:
        return 0.0, ad_max, int(rem_cap)

    caps: list[float] = []
    if scope_max_spend_usd is not None:
        caps.append(float(scope_max_spend_usd))
    if ad_max is not None:
        caps.append(float(ad_max))
    if rem_cap is not None and cost_per_outcome is not None and cost_per_outcome > 0:
        caps.append(float(int(rem_cap)) * float(cost_per_outcome))

    effective = round(min(caps), 2) if caps else None
    return effective, ad_max, (int(rem_cap) if rem_cap is not None else None)


def compute_deterministic_metrics(case_ctx: dict[str, Any]) -> dict[str, Any]:
    """Compute per-(scope_id, ad_id) deterministic metrics, caps, and settlement flags."""
    request = case_ctx.get("request", {})
    budget_usd = float(request["budget_usd"])
    success_event = (request.get("success_event") or "").strip()
    objective = (request.get("objective") or "").strip()
    outcome_value_usd = _to_float(request.get("outcome_value_usd"))
    incentive_cost_usd = _to_float(request.get("incentive_cost_usd"))
    secondary_metric = (request.get("secondary_metric") or "").strip()
    secondary_operator = (request.get("secondary_operator") or "<=").strip()
    secondary_limit_pct = _to_float(request.get("secondary_limit_pct"))

    scopes_by_id: dict[str, dict[str, Any]] = {
        s["scope_id"]: s for s in case_ctx.get("scopes", [])
    }

    limits_by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for lim in case_ctx.get("ad_limits", []):
        key = (str(lim["scope_id"]), str(lim["ad_id"]))
        limits_by_pair.setdefault(key, []).append(lim)

    deliveries_by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for d in case_ctx.get("deliveries", []):
        key = (str(d["scope_id"]), str(d["ad_id"]))
        deliveries_by_pair.setdefault(key, []).append(d)

    settled_outcomes_by_del: dict[str, list[dict[str, Any]]] = {}
    for r in case_ctx.get("outcome_reports", {}).get("settled", []):
        settled_outcomes_by_del.setdefault(str(r["delivery_id"]), []).append(r)

    pending_outcomes_by_del: dict[str, list[dict[str, Any]]] = {}
    for r in case_ctx.get("outcome_reports", {}).get("pending", []):
        pending_outcomes_by_del.setdefault(str(r["delivery_id"]), []).append(r)

    settled_sec_by_del: dict[str, list[dict[str, Any]]] = {}
    for r in case_ctx.get("secondary_reports", {}).get("settled", []):
        settled_sec_by_del.setdefault(str(r["delivery_id"]), []).append(r)

    pending_sec_by_del: dict[str, list[dict[str, Any]]] = {}
    for r in case_ctx.get("secondary_reports", {}).get("pending", []):
        pending_sec_by_del.setdefault(str(r["delivery_id"]), []).append(r)

    all_pairs = sorted(set(deliveries_by_pair.keys()) | set(limits_by_pair.keys()))
    pair_summaries: dict[str, dict[str, Any]] = {}

    for scope_id, ad_id in all_pairs:
        scope = scopes_by_id.get(scope_id, {})
        eligible = bool(scope.get("eligible") == 1)
        scope_max_spend = _to_float(scope.get("max_spend_usd"))
        active_limit = _select_active_limit(limits_by_pair.get((scope_id, ad_id), []))
        pair_deliveries = deliveries_by_pair.get((scope_id, ad_id), [])
        delivery_ids = [str(d["delivery_id"]) for d in pair_deliveries]
        spend_usd = round(sum(float(d.get("spend_usd") or 0.0) for d in pair_deliveries), 2)

        # Primary outcome aggregation
        settled_pri: list[dict[str, Any]] = []
        pending_pri: list[dict[str, Any]] = []
        for did in delivery_ids:
            for r in settled_outcomes_by_del.get(did, []):
                if r.get("stage") == "outcome" and (
                    not success_event or r.get("event") == success_event
                ):
                    settled_pri.append(r)
            for r in pending_outcomes_by_del.get(did, []):
                if r.get("stage") == "outcome" and (
                    not success_event or r.get("event") == success_event
                ):
                    pending_pri.append(r)

        pending_metrics: list[str] = []
        qualifying_outcomes: Optional[int] = None
        cost_per_outcome: Optional[float] = None
        net_value_usd: Optional[float] = None

        if pending_pri:
            primary_status = "pending"
            pending_metrics.append("primary")
        elif settled_pri:
            qualifying_outcomes = sum(int(r["count"]) for r in settled_pri)
            primary_status = "confirmed"
            if qualifying_outcomes > 0:
                cost_per_outcome = round(spend_usd / qualifying_outcomes, 2)
            if outcome_value_usd is not None:
                inc = incentive_cost_usd or 0.0
                net_value_usd = round(
                    qualifying_outcomes * (outcome_value_usd - inc) - spend_usd, 2
                )
        else:
            primary_status = "unavailable"

        # Secondary metric aggregation (sum(numerator)/sum(denominator), never coerce None->0)
        settled_sec: list[dict[str, Any]] = []
        pending_sec: list[dict[str, Any]] = []
        for did in delivery_ids:
            for r in settled_sec_by_del.get(did, []):
                if not secondary_metric or r.get("metric") == secondary_metric:
                    settled_sec.append(r)
            for r in pending_sec_by_del.get(did, []):
                if not secondary_metric or r.get("metric") == secondary_metric:
                    pending_sec.append(r)

        sec_num: Optional[int] = None
        sec_den: Optional[int] = None
        secondary_value_pct: Optional[float] = None
        meets_limit: Optional[bool] = None

        if pending_sec:
            secondary_status = "pending"
            pending_metrics.append("secondary")
        elif settled_sec:
            sec_num = sum(int(r["numerator"]) for r in settled_sec)
            sec_den = sum(int(r["denominator"]) for r in settled_sec)
            if sec_den > 0:
                exact_pct = Fraction(sec_num * 100, sec_den)
                secondary_value_pct = round(float(exact_pct), 2)
                secondary_status = "confirmed"
                if secondary_limit_pct is not None:
                    meets_limit = _check_operator(
                        exact_pct, secondary_operator, Fraction(str(secondary_limit_pct))
                    )
            else:
                secondary_status = "unavailable"
        else:
            secondary_status = "unavailable"

        effective_cap, ad_max_spend, remaining_capacity = _compute_effective_cap(
            eligible=eligible,
            scope_max_spend_usd=scope_max_spend,
            active_limit=active_limit,
            cost_per_outcome=cost_per_outcome,
        )

        has_settled_evidence = (
            primary_status == "confirmed"
            and (not secondary_metric or secondary_status == "confirmed")
        )

        pair_key = f"{scope_id}::{ad_id}"
        pair_summaries[pair_key] = {
            "scope_id": scope_id,
            "ad_id": ad_id,
            "eligible": eligible,
            "delivery_ids": delivery_ids,
            "spend_usd": spend_usd,
            "qualifying_outcomes": qualifying_outcomes,
            "cost_per_outcome": cost_per_outcome,
            "net_value_usd": net_value_usd,
            "primary_status": primary_status,
            "secondary_metric": secondary_metric,
            "secondary_numerator": sec_num,
            "secondary_denominator": sec_den,
            "secondary_value_pct": secondary_value_pct,
            "secondary_status": secondary_status,
            "secondary_operator": secondary_operator,
            "secondary_limit_pct": secondary_limit_pct,
            "meets_secondary_limit": meets_limit,
            "scope_max_spend_usd": scope_max_spend,
            "ad_limit_max_spend_usd": ad_max_spend,
            "remaining_capacity": remaining_capacity,
            "effective_max_spend_usd": effective_cap,
            "active_limit_id": active_limit.get("limit_id") if active_limit else None,
            "has_settled_evidence": has_settled_evidence,
            "pending_metrics": pending_metrics,
        }

    return {
        "case_id": case_ctx.get("case_id"),
        "as_of": case_ctx.get("as_of"),
        "budget_usd": budget_usd,
        "objective": objective,
        "pairs": pair_summaries,
    }


def build_deterministic_allocation_plan(
    case_ctx: dict[str, Any], deterministic_summary: dict[str, Any]
) -> list[dict[str, Any]]:
    """Build deterministic greedy allocation baseline across compliant settled pairs.

    effective_max_spend_usd and scope.max_spend_usd represent maximum NEW allocation
    for this request (never subtract historical delivery_report.spend_usd).
    """
    budget_usd = float(deterministic_summary.get("budget_usd") or case_ctx["request"]["budget_usd"])
    objective = (deterministic_summary.get("objective") or "cost_per_outcome").strip()

    remaining_scope_cap: dict[str, Optional[float]] = {}
    for s in case_ctx.get("scopes", []):
        if s.get("eligible") == 1:
            remaining_scope_cap[str(s["scope_id"])] = _to_float(s.get("max_spend_usd"))

    candidates: list[dict[str, Any]] = []
    for p in deterministic_summary.get("pairs", {}).values():
        if not p.get("eligible"):
            continue
        if not p.get("has_settled_evidence"):
            continue
        if p.get("secondary_metric") and p.get("meets_secondary_limit") is not True:
            continue
        eff_cap = p.get("effective_max_spend_usd")
        if eff_cap is not None and float(eff_cap) <= 0:
            continue
        rem_cap = p.get("remaining_capacity")
        if rem_cap is not None and int(rem_cap) <= 0:
            continue
        outcomes = p.get("qualifying_outcomes")
        if outcomes is None or int(outcomes) <= 0:
            continue
        if objective == "net_value" and p.get("net_value_usd") is not None:
            if float(p["net_value_usd"]) <= 0:
                continue
        candidates.append(p)

    def _sort_key(p: dict[str, Any]) -> tuple[float, float, float, str, str]:
        spend = float(p.get("spend_usd") or 0.0)
        outcomes = float(p.get("qualifying_outcomes") or 0.0)
        efficiency = (outcomes / spend) if spend > 0 else 0.0
        if objective == "net_value" and p.get("net_value_usd") is not None and spend > 0:
            primary_score = float(p["net_value_usd"]) / spend
        else:
            cpa = p.get("cost_per_outcome")
            primary_score = (1.0 / float(cpa)) if cpa and float(cpa) > 0 else efficiency
        sec_val = float(p.get("secondary_value_pct") or 0.0)
        sec_tie = -sec_val if p.get("secondary_operator") in ("<=", "<") else sec_val
        return (-primary_score, -efficiency, -sec_tie, str(p["scope_id"]), str(p["ad_id"]))

    candidates.sort(key=_sort_key)

    allocations: list[dict[str, Any]] = []
    remaining_budget = round(budget_usd, 2)

    for p in candidates:
        if remaining_budget <= 0:
            break
        scope_id = str(p["scope_id"])
        ad_id = str(p["ad_id"])
        caps = [remaining_budget]
        if p.get("effective_max_spend_usd") is not None:
            caps.append(float(p["effective_max_spend_usd"]))
        rem_scope = remaining_scope_cap.get(scope_id)
        if rem_scope is not None:
            caps.append(float(rem_scope))

        amt = round(min(caps), 2)
        if amt <= 0:
            continue

        # Represent clean integer USD when exact
        clean_amt: int | float = int(amt) if amt.is_integer() else amt
        allocations.append(
            {
                "ad_variant_id": ad_id,
                "scope": {"scope_id": scope_id},
                "allocation_usd": clean_amt,
            }
        )
        remaining_budget = round(remaining_budget - amt, 2)
        if rem_scope is not None:
            remaining_scope_cap[scope_id] = round(rem_scope - amt, 2)

    return allocations


def build_canonical_decision_metrics(
    case_ctx: dict[str, Any], deterministic_summary: dict[str, Any]
) -> list[dict[str, Any]]:
    """Build exact decision_metrics_json entries for all eligible-scope delivered pairs."""
    objective = (deterministic_summary.get("objective") or "cost_per_outcome").strip()
    entries: list[dict[str, Any]] = []

    for p in deterministic_summary.get("pairs", {}).values():
        if not p.get("eligible") or not p.get("delivery_ids"):
            continue

        if objective == "max_confirmed_outcomes":
            pri_name = "max_confirmed_outcomes"
            pri_unit = "count"
            pri_val: Any = p.get("qualifying_outcomes")
        elif objective == "net_value":
            pri_name = "net_value"
            pri_unit = "USD"
            pri_val = p.get("net_value_usd")
        else:
            pri_name = "cost_per_outcome"
            pri_unit = "USD"
            pri_val = p.get("cost_per_outcome")

        entry: dict[str, Any] = {
            "ad_variant_id": p["ad_id"],
            "scope": {"scope_id": p["scope_id"]},
            "spend_usd": p["spend_usd"],
        }
        if p.get("qualifying_outcomes") is not None:
            entry["qualifying_outcomes"] = p["qualifying_outcomes"]

        entry["primary"] = {
            "name": pri_name,
            "value": pri_val,
            "unit": pri_unit,
            "status": p["primary_status"],
        }
        entry["secondary"] = {
            "name": p["secondary_metric"] or "secondary_metric",
            "value": p["secondary_value_pct"],
            "unit": "percent",
            "status": p["secondary_status"],
            "operator": p["secondary_operator"],
            "limit": p["secondary_limit_pct"] if p["secondary_limit_pct"] is not None else 0.0,
            "meets_limit": p["meets_secondary_limit"],
        }
        entries.append(entry)

    return entries


def build_baseline_evidence_refs(case_ctx: dict[str, Any]) -> list[dict[str, str]]:
    """Extract deterministic source citations for case, scopes, limits, tests, and reports."""
    req = case_ctx.get("request", {})
    case_id = str(case_ctx.get("case_id") or req.get("case_id") or "")
    success_event = (req.get("success_event") or "").strip()
    secondary_metric = (req.get("secondary_metric") or "").strip()

    refs: list[dict[str, str]] = []
    seen_ids: set[str] = set()

    def _add(source_id: Optional[str], detail: str) -> None:
        if not source_id or source_id in seen_ids:
            return
        seen_ids.add(source_id)
        refs.append({"source_id": source_id, "detail": detail})

    _add(
        case_id,
        f"Objective={req.get('objective')}, budget=${req.get('budget_usd')}, as_of={case_ctx.get('as_of')}.",
    )

    eligible_scope_ids: set[str] = set()
    for s in case_ctx.get("eligible_scopes", []):
        sid = str(s["scope_id"])
        eligible_scope_ids.add(sid)
        _add(
            sid,
            f"Eligible scope in {s.get('region') or s.get('country')}; max_spend_usd=${s.get('max_spend_usd')}.",
        )

    for lim in case_ctx.get("ad_limits", []):
        _add(
            lim.get("limit_id"),
            f"Active ad_limit for ({lim.get('scope_id')}, {lim.get('ad_id')}): max_spend_usd=${lim.get('max_spend_usd')}.",
        )

    ab_seen: dict[str, list[str]] = {}
    for row in case_ctx.get("ab_tests", []):
        cid = str(row["comparison_id"])
        ab_seen.setdefault(cid, []).append(str(row["arm_id"]))
    for cid, arms in ab_seen.items():
        _add(cid, f"Completed A/B comparison with arms {sorted(set(arms))}.")

    del_map = {str(d["delivery_id"]): d for d in case_ctx.get("deliveries", [])}
    eligible_del_ids = {
        did for did, d in del_map.items() if str(d.get("scope_id")) in eligible_scope_ids
    }

    for r in case_ctx.get("outcome_reports", {}).get("settled", []) + case_ctx.get(
        "outcome_reports", {}
    ).get("pending", []):
        did = str(r.get("delivery_id"))
        if did not in eligible_del_ids:
            continue
        if r.get("stage") == "outcome" and (not success_event or r.get("event") == success_event):
            d = del_map.get(did, {})
            cnt = r.get("count")
            status_txt = f"count={cnt}" if cnt is not None else f"pending until {r.get('settles_on')}"
            _add(r.get("report_id"), f"Outcome report for {d.get('ad_id')} in {d.get('scope_id')}: {status_txt}.")

    for r in case_ctx.get("secondary_reports", {}).get("settled", []) + case_ctx.get(
        "secondary_reports", {}
    ).get("pending", []):
        did = str(r.get("delivery_id"))
        if did not in eligible_del_ids:
            continue
        if not secondary_metric or r.get("metric") == secondary_metric:
            d = del_map.get(did, {})
            num, den = r.get("numerator"), r.get("denominator")
            if num is not None and den is not None:
                detail = f"Secondary metric {r.get('metric')}: {num}/{den} over {r.get('window_days')}d."
            else:
                detail = f"Secondary metric {r.get('metric')} pending; settles_on={r.get('settles_on')}."
            _add(r.get("report_id"), detail)

    for seg in case_ctx.get("video_segments", []):
        _add(
            seg.get("segment_report_id"),
            f"Video segment {seg.get('segment_start_ms')}-{seg.get('segment_end_ms')}ms: cta_clicks={seg.get('cta_clicks')}.",
        )

    for did in sorted(eligible_del_ids):
        d = del_map[did]
        _add(
            did,
            f"{d.get('ad_id')} ran in {d.get('scope_id')} on {d.get('delivery_date')}: spend=${d.get('spend_usd')}, clicks={d.get('clicks')}.",
        )

    return refs


def _detect_rationale_allocation_mismatch(
    rationale: str,
    cleaned_allocs: list[dict[str, Any]],
    running_total: float,
    removed_ads: set[str],
) -> Optional[str]:
    """Detect contradictions between rationale prose and final validated allocations (Trigger 5)."""
    text = (rationale or "").strip()
    if not text:
        return None
    lower = text.lower()

    if running_total > 0:
        if any(
            phrase in lower
            for phrase in (
                "no budget allocated",
                "no new bookings are approved",
                "zero allocation",
                "$0 allocated",
                "withhold all budget",
            )
        ):
            return (
                f"Rationale-vs-allocation mismatch: rationale states zero allocation "
                f"while total funded allocation is ${running_total}."
            )
    else:
        if re.search(r"\b(?:allocated|funded|booked)\s+\$[1-9]\d*(?:\.\d+)?\b", text, re.I):
            return (
                "Rationale-vs-allocation mismatch: rationale claims funded USD spend "
                "while final allocations_json is empty."
            )

    for ad_id in sorted(removed_ads):
        # Flag positive funding statements naming an ad removed by guardrails
        for m in re.finditer(
            rf"\b(?:fund(?:ed)?|allocat(?:ed|e)|book(?:ed)?)\s+(?:up\s+to\s+)?(?:\$[\d,.]+\s+(?:to|for)\s+)?{re.escape(ad_id)}\b",
            text,
            re.IGNORECASE,
        ):
            prefix = lower[max(0, m.start() - 32) : m.start()]
            if not any(
                neg in prefix
                for neg in ("not ", "never ", "do not ", "don't ", "excluded ", "removed ", "withhold ")
            ):
                return (
                    f"Rationale-vs-allocation mismatch: rationale claims funding for removed "
                    f"ad '{ad_id}'."
                )
    return None


def _aggregate_allocations_by_pair_and_scope(
    raw_allocs: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, float], list[str]]:
    """Group and sum allocations by (scope_id, ad_variant_id) and scope_id before cap checks."""
    violations: list[str] = []
    pair_entries: dict[tuple[str, str], dict[str, Any]] = {}
    pair_counts: dict[tuple[str, str], int] = {}

    for alloc in raw_allocs:
        if not isinstance(alloc, dict):
            violations.append("Removed non-object entry from allocations_json.")
            continue
        ad_id = str(alloc.get("ad_variant_id") or "")
        scope_obj = alloc.get("scope") if isinstance(alloc.get("scope"), dict) else {}
        scope_id = str(scope_obj.get("scope_id") or "")
        raw_amt = float(alloc.get("allocation_usd") or 0.0)
        if raw_amt < 0:
            violations.append(
                f"Clamped negative allocation_usd {raw_amt} for ({scope_id}, {ad_id}) to 0.0."
            )
            raw_amt = 0.0

        key = (scope_id, ad_id)
        pair_counts[key] = pair_counts.get(key, 0) + 1
        if key not in pair_entries:
            merged_entry = copy.deepcopy(alloc)
            merged_entry["ad_variant_id"] = ad_id
            merged_entry["scope"] = {"scope_id": scope_id}
            merged_entry["allocation_usd"] = round(raw_amt, 2)
            pair_entries[key] = merged_entry
        else:
            pair_entries[key]["allocation_usd"] = round(
                float(pair_entries[key]["allocation_usd"]) + raw_amt, 2
            )

    scope_totals: dict[str, float] = {}
    for (scope_id, ad_id), entry in pair_entries.items():
        cnt = pair_counts[(scope_id, ad_id)]
        pair_total = float(entry["allocation_usd"])
        if cnt > 1:
            violations.append(
                f"Aggregated {cnt} duplicate allocation entries for ({scope_id}, {ad_id}) totaling {pair_total}."
            )
        scope_totals[scope_id] = round(scope_totals.get(scope_id, 0.0) + pair_total, 2)

    return list(pair_entries.values()), scope_totals, violations


def validate_and_repair_output(
    case_ctx: dict[str, Any],
    deterministic_summary: dict[str, Any],
    candidate: dict[str, Any],
) -> tuple[bool, list[str], dict[str, Any]]:
    """Validate candidate plan against the 5 deterministic guardrail triggers and repair violations."""
    repaired = copy.deepcopy(candidate)
    violations: list[str] = []

    budget_usd = float(case_ctx["request"]["budget_usd"])
    pairs: dict[str, dict[str, Any]] = deterministic_summary.get("pairs", {})
    scopes_by_id: dict[str, dict[str, Any]] = {
        s["scope_id"]: s for s in case_ctx.get("scopes", [])
    }
    remaining_scope_cap: dict[str, Optional[float]] = {
        sid: _to_float(s.get("max_spend_usd"))
        for sid, s in scopes_by_id.items()
        if s.get("eligible") == 1
    }

    raw_allocs = repaired.get("allocations_json") or []
    grouped_allocs, scope_requested_totals, agg_violations = _aggregate_allocations_by_pair_and_scope(
        raw_allocs
    )
    violations.extend(agg_violations)

    for sid, req_total in scope_requested_totals.items():
        s_cap = remaining_scope_cap.get(sid)
        if s_cap is not None and req_total > float(s_cap) + 1e-9:
            violations.append(
                f"Scope total allocation {req_total} for {sid} exceeds scope.max_spend_usd {s_cap}."
            )

    cleaned_allocs: list[dict[str, Any]] = []
    removed_ads: set[str] = set()
    running_total = 0.0

    for alloc in grouped_allocs:
        ad_id = str(alloc.get("ad_variant_id") or "")
        scope_obj = alloc.get("scope") or {}
        scope_id = str(scope_obj.get("scope_id") or "")
        amt = float(alloc.get("allocation_usd") or 0.0)
        orig_amt = amt
        pair_key = f"{scope_id}::{ad_id}"
        pair = pairs.get(pair_key)
        scope = scopes_by_id.get(scope_id)

        # Trigger 1: Zero funding to ineligible scopes
        is_eligible = pair["eligible"] if pair is not None else bool(scope and scope.get("eligible") == 1)
        if not is_eligible:
            violations.append(
                f"Removed allocation for ({scope_id}, {ad_id}): scope is ineligible."
            )
            if ad_id:
                removed_ads.add(ad_id)
            continue

        # Trigger 2: Zero funding without settled evidence by as_of
        if pair is None or not pair.get("has_settled_evidence"):
            violations.append(
                f"Removed allocation for ({scope_id}, {ad_id}): no settled evidence by as_of."
            )
            if ad_id:
                removed_ads.add(ad_id)
            continue

        # Trigger 3a: Strict secondary SLA limit protection (reject failing or unverified SLA)
        has_sec_rule = bool(pair.get("secondary_metric")) or (
            pair.get("secondary_limit_pct") is not None
        )
        if has_sec_rule and pair.get("meets_secondary_limit") is not True:
            violations.append(
                f"Removed allocation for ({scope_id}, {ad_id}): fails secondary metric limit."
            )
            if ad_id:
                removed_ads.add(ad_id)
            continue

        # Trigger 3b: Clamp to per-pair effective_max_spend_usd
        cap = pair.get("effective_max_spend_usd")
        if cap is not None and amt > float(cap) + 1e-9:
            violations.append(
                f"Clamped allocation for ({scope_id}, {ad_id}) from {amt} to cap {cap}."
            )
            amt = float(cap)

        # Trigger 3c: Enforce shared scope.max_spend_usd across multiple ads in the same scope
        rem_scope = remaining_scope_cap.get(scope_id)
        if rem_scope is not None and amt > float(rem_scope) + 1e-9:
            violations.append(
                f"Clamped allocation for ({scope_id}, {ad_id}) from {amt} to remaining scope cap {rem_scope}."
            )
            amt = max(0.0, float(rem_scope))

        # Trigger 3d: Check remaining_capacity explicitly if unit capacity == 0
        rem_cap = pair.get("remaining_capacity")
        if rem_cap is not None and int(rem_cap) <= 0 and amt > 0:
            violations.append(
                f"Removed allocation for ({scope_id}, {ad_id}): remaining_capacity is {rem_cap}."
            )
            if ad_id:
                removed_ads.add(ad_id)
            continue

        amt = round(amt, 2)
        if amt <= 0:
            if orig_amt > 0:
                violations.append(
                    f"Removed zeroed allocation for ({scope_id}, {ad_id})."
                )
                if ad_id:
                    removed_ads.add(ad_id)
            continue

        # Trigger 4a: Do not exceed budget_usd
        remaining_budget = round(budget_usd - running_total, 2)
        if amt > remaining_budget + 1e-9:
            violations.append(
                f"Clamped allocation for ({scope_id}, {ad_id}) from {amt} to remaining budget {remaining_budget}."
            )
            amt = max(0.0, remaining_budget)
        if amt <= 0:
            if orig_amt > 0:
                violations.append(
                    f"Removed allocation for ({scope_id}, {ad_id}): budget_usd exhausted."
                )
                if ad_id:
                    removed_ads.add(ad_id)
            continue

        running_total = round(running_total + amt, 2)
        if rem_scope is not None:
            remaining_scope_cap[scope_id] = round(float(rem_scope) - amt, 2)

        alloc_copy = copy.deepcopy(alloc)
        alloc_copy["allocation_usd"] = amt
        cleaned_allocs.append(alloc_copy)

    repaired["allocations_json"] = cleaned_allocs

    # Trigger 4b: unallocated_budget_usd must reconcile strictly to budget_usd - sum(allocations)
    expected_unallocated = round(budget_usd - running_total, 2)
    orig_unalloc = repaired.get("unallocated_budget_usd")
    if orig_unalloc is None or abs(float(orig_unalloc) - expected_unallocated) > 1e-6:
        violations.append(
            f"Corrected unallocated_budget_usd from {orig_unalloc} to {expected_unallocated}."
        )
    repaired["unallocated_budget_usd"] = expected_unallocated

    # Trigger 4c: Pending metrics must preserve null/pending, and confirmed secondary SLAs must match
    raw_metrics = repaired.get("decision_metrics_json") or []
    for item in raw_metrics:
        ad_id = str(item.get("ad_variant_id") or "")
        scope_id = str((item.get("scope") or {}).get("scope_id") or "")
        pair = pairs.get(f"{scope_id}::{ad_id}")
        if pair is None:
            continue

        pending_list = pair.get("pending_metrics", [])
        if "primary" in pending_list and isinstance(item.get("primary"), dict):
            pri = item["primary"]
            if pri.get("status") != "pending" or pri.get("value") is not None:
                violations.append(
                    f"Repaired pending primary metric for ({scope_id}, {ad_id}) to null/pending."
                )
                pri["status"] = "pending"
                pri["value"] = None

        if "secondary" in pending_list and isinstance(item.get("secondary"), dict):
            sec = item["secondary"]
            if (
                sec.get("status") != "pending"
                or sec.get("value") is not None
                or sec.get("meets_limit") is not None
            ):
                violations.append(
                    f"Repaired pending secondary metric for ({scope_id}, {ad_id}) to null/pending."
                )
                sec["status"] = "pending"
                sec["value"] = None
                sec["meets_limit"] = None
        elif (
            pair.get("secondary_status") == "confirmed"
            and pair.get("meets_secondary_limit") is not None
            and isinstance(item.get("secondary"), dict)
        ):
            sec = item["secondary"]
            if (
                sec.get("status") != "confirmed"
                or sec.get("meets_limit") != pair["meets_secondary_limit"]
            ):
                violations.append(
                    f"Repaired confirmed secondary SLA status/meets_limit for ({scope_id}, {ad_id})."
                )
                sec["status"] = "confirmed"
                sec["value"] = pair["secondary_value_pct"]
                sec["operator"] = pair["secondary_operator"]
                if pair.get("secondary_limit_pct") is not None:
                    sec["limit"] = pair["secondary_limit_pct"]
                sec["meets_limit"] = pair["meets_secondary_limit"]

    # Trigger 5: Rationale-vs-allocation consistency check
    funded_ads = {str(a.get("ad_variant_id") or "") for a in cleaned_allocs}
    mismatch = _detect_rationale_allocation_mismatch(
        str(repaired.get("rationale") or ""),
        cleaned_allocs,
        running_total,
        removed_ads - funded_ads,
    )
    if mismatch:
        violations.append(mismatch)

    return (len(violations) == 0, violations, repaired)
