"""Evaluator for 37-sample golden benchmark and 500-case scored audit."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from code import config
from code.data_tools import load_case_context, load_requests
from code.schemas import OUTPUT_COLUMNS, CampaignPlanRow, compact_json
from code.utils_retry import DEFAULT_MODEL_PRICING_PER_1M


def _load_csv_rows(csv_path: Path) -> tuple[list[str], list[dict[str, str]], bool]:
    """Load CSV checking UTF-8, LF line endings, and header fields."""
    raw_bytes = csv_path.read_bytes()
    has_crlf = b"\r\n" in raw_bytes
    raw_bytes.decode("utf-8")
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = [dict(r) for r in reader]
    return fieldnames, rows, not has_crlf


def _parse_row_json(row: dict[str, str]) -> tuple[dict[str, Any], list[str]]:
    """Parse all 5 *_json cells and check compact single-line JSON formatting."""
    errors: list[str] = []
    parsed: dict[str, Any] = {
        "case_id": row.get("case_id", ""),
        "rationale": row.get("rationale", ""),
    }
    try:
        parsed["unallocated_budget_usd"] = float(row["unallocated_budget_usd"])
    except Exception as exc:
        errors.append(f"invalid unallocated_budget_usd: {exc}")
        parsed["unallocated_budget_usd"] = 0.0

    for col in OUTPUT_COLUMNS:
        if not col.endswith("_json"):
            continue
        cell = row.get(col, "")
        if "\n" in cell or "\r" in cell:
            errors.append(f"{col} contains newline")
        try:
            obj = json.loads(cell)
            if not isinstance(obj, list):
                errors.append(f"{col} is not a JSON array")
                obj = []
            elif cell != compact_json(obj):
                errors.append(f"{col} is not compact JSON")
            parsed[col] = obj
        except Exception as exc:
            errors.append(f"{col} JSON parse error: {exc}")
            parsed[col] = []

    return parsed, errors


def _alloc_map(allocs: list[dict[str, Any]]) -> dict[tuple[str, str], float]:
    out: dict[tuple[str, str], float] = {}
    for a in allocs:
        sid = str((a.get("scope") or {}).get("scope_id") or "")
        aid = str(a.get("ad_variant_id") or "")
        amt = float(a.get("allocation_usd") or 0.0)
        out[(sid, aid)] = round(out.get((sid, aid), 0.0) + amt, 2)
    return out


def _metric_map(items: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for item in items:
        sid = str((item.get("scope") or {}).get("scope_id") or "")
        aid = str(item.get("ad_variant_id") or "")
        out[(sid, aid)] = item
    return out


def _opt_float(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    return float(val)


def _eval_operator(
    value: Fraction, operator: str, limit: Fraction
) -> Optional[bool]:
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


def _is_empty_prediction_row(raw_row: Optional[dict[str, str]]) -> Optional[str]:
    """Return failure reason if a prediction row is missing or effectively empty."""
    if raw_row is None:
        return "Missing prediction row"
    non_id_vals = [str(raw_row.get(c) or "").strip() for c in OUTPUT_COLUMNS if c != "case_id"]
    if not any(non_id_vals):
        return "Empty prediction row"
    if not str(raw_row.get("unallocated_budget_usd") or "").strip():
        return "Empty unallocated_budget_usd cell"
    if not str(raw_row.get("rationale") or "").strip():
        return "Empty rationale in prediction row"
    for col in OUTPUT_COLUMNS:
        if col.endswith("_json") and not str(raw_row.get(col) or "").strip():
            return f"Empty {col} cell"
    return None


def _build_independent_pair_index(ctx: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    """Independently derive per-(scope_id, ad_id) eligibility, settlement, SLA, and caps from raw ctx."""
    req = ctx.get("request", {})
    success_event = (req.get("success_event") or "").strip()
    secondary_metric = (req.get("secondary_metric") or "").strip()
    secondary_operator = (req.get("secondary_operator") or "<=").strip()
    secondary_limit_pct = _opt_float(req.get("secondary_limit_pct"))

    scopes_by_id = {str(s["scope_id"]): s for s in ctx.get("scopes", [])}
    limits_by_pair: dict[tuple[str, str], dict[str, Any]] = {}
    for lim in ctx.get("ad_limits", []):
        key = (str(lim["scope_id"]), str(lim["ad_id"]))
        prev = limits_by_pair.get(key)
        cur_k = (str(lim.get("effective_on") or ""), str(lim.get("reported_on") or ""), str(lim.get("limit_id") or ""))
        if prev is None:
            limits_by_pair[key] = lim
        else:
            prev_k = (str(prev.get("effective_on") or ""), str(prev.get("reported_on") or ""), str(prev.get("limit_id") or ""))
            if cur_k > prev_k:
                limits_by_pair[key] = lim

    deliveries_by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for d in ctx.get("deliveries", []):
        deliveries_by_pair.setdefault((str(d["scope_id"]), str(d["ad_id"])), []).append(d)

    settled_out: dict[str, list[dict[str, Any]]] = {}
    for r in ctx.get("outcome_reports", {}).get("settled", []):
        settled_out.setdefault(str(r["delivery_id"]), []).append(r)
    pending_out: dict[str, list[dict[str, Any]]] = {}
    for r in ctx.get("outcome_reports", {}).get("pending", []):
        pending_out.setdefault(str(r["delivery_id"]), []).append(r)
    settled_sec: dict[str, list[dict[str, Any]]] = {}
    for r in ctx.get("secondary_reports", {}).get("settled", []):
        settled_sec.setdefault(str(r["delivery_id"]), []).append(r)
    pending_sec: dict[str, list[dict[str, Any]]] = {}
    for r in ctx.get("secondary_reports", {}).get("pending", []):
        pending_sec.setdefault(str(r["delivery_id"]), []).append(r)

    index: dict[tuple[str, str], dict[str, Any]] = {}
    for key in sorted(set(deliveries_by_pair.keys()) | set(limits_by_pair.keys())):
        scope_id, ad_id = key
        scope = scopes_by_id.get(scope_id, {})
        eligible = scope.get("eligible") == 1
        scope_max = _opt_float(scope.get("max_spend_usd"))
        lim = limits_by_pair.get(key)
        dels = deliveries_by_pair.get(key, [])
        dids = [str(d["delivery_id"]) for d in dels]
        spend_usd = sum(float(d.get("spend_usd") or 0.0) for d in dels)

        pri_s = [
            r for did in dids for r in settled_out.get(did, [])
            if r.get("stage") == "outcome" and (not success_event or r.get("event") == success_event)
        ]
        pri_p = [
            r for did in dids for r in pending_out.get(did, [])
            if r.get("stage") == "outcome" and (not success_event or r.get("event") == success_event)
        ]
        pri_settled = bool(pri_s) and not bool(pri_p)
        outcomes = sum(int(r["count"]) for r in pri_s) if pri_settled else None
        cpo = (spend_usd / outcomes) if (outcomes is not None and outcomes > 0) else None

        sec_s = [
            r for did in dids for r in settled_sec.get(did, [])
            if not secondary_metric or r.get("metric") == secondary_metric
        ]
        sec_p = [
            r for did in dids for r in pending_sec.get(did, [])
            if not secondary_metric or r.get("metric") == secondary_metric
        ]
        sec_settled = False
        meets_limit: Optional[bool] = None
        if sec_s and not sec_p:
            num = sum(int(r["numerator"]) for r in sec_s)
            den = sum(int(r["denominator"]) for r in sec_s)
            if den > 0:
                sec_settled = True
                if secondary_limit_pct is not None:
                    meets_limit = _eval_operator(
                        Fraction(num * 100, den),
                        secondary_operator,
                        Fraction(str(secondary_limit_pct)),
                    )

        rem_cap = int(lim["remaining_capacity"]) if (lim and lim.get("remaining_capacity") is not None) else None
        ad_max = _opt_float(lim.get("max_spend_usd")) if lim else None

        if not eligible or (rem_cap is not None and rem_cap <= 0):
            eff_cap: Optional[float] = 0.0
        else:
            caps = [c for c in (scope_max, ad_max) if c is not None]
            if rem_cap is not None and cpo is not None and cpo > 0:
                caps.append(round(rem_cap * cpo, 2))
            eff_cap = round(min(caps), 2) if caps else None

        has_settled = pri_settled and (not secondary_metric or sec_settled)
        index[key] = {
            "eligible": eligible,
            "has_settled": has_settled,
            "pri_pending": bool(pri_p),
            "sec_pending": bool(sec_p),
            "secondary_metric": secondary_metric,
            "secondary_limit_pct": secondary_limit_pct,
            "meets_secondary_limit": meets_limit,
            "remaining_capacity": rem_cap,
            "effective_max_spend_usd": eff_cap,
            "scope_max_spend_usd": scope_max,
        }
    return index


def _independent_guardrail_audit(
    ctx: dict[str, Any], pred: dict[str, Any]
) -> tuple[bool, list[str], list[str]]:
    """Independently verify financial, eligibility, cutoff, SLA, and rationale rules without runtime helpers.

    Returns (guardrail_ok, violations, secondary_limit_breaches).
    """
    violations: list[str] = []
    limit_breaches: list[str] = []

    req = ctx.get("request", {})
    budget_usd = float(req.get("budget_usd") or 0.0)
    scopes_by_id = {str(s["scope_id"]): s for s in ctx.get("scopes", [])}
    pairs = _build_independent_pair_index(ctx)

    # Aggregate allocations by (scope_id, ad_id) and by scope_id so duplicates cannot hide caps
    pair_totals: dict[tuple[str, str], float] = {}
    scope_totals: dict[str, float] = {}
    total_allocated = 0.0

    for alloc in pred.get("allocations_json") or []:
        sid = str((alloc.get("scope") or {}).get("scope_id") or "")
        aid = str(alloc.get("ad_variant_id") or "")
        amt = float(alloc.get("allocation_usd") or 0.0)
        if amt < 0:
            violations.append(f"negative allocation {amt} for ({sid}, {aid})")
        pair_totals[(sid, aid)] = round(pair_totals.get((sid, aid), 0.0) + amt, 2)
        scope_totals[sid] = round(scope_totals.get(sid, 0.0) + amt, 2)
        total_allocated = round(total_allocated + amt, 2)

    for (sid, aid), pair_amt in pair_totals.items():
        if pair_amt <= 0:
            continue
        p = pairs.get((sid, aid))
        scope = scopes_by_id.get(sid)
        is_eligible = p["eligible"] if p is not None else bool(scope and scope.get("eligible") == 1)
        if not is_eligible:
            violations.append(f"funded ineligible scope ({sid}, {aid})")
            continue
        if p is None or not p["has_settled"]:
            violations.append(f"funded unsettled placement ({sid}, {aid})")
            continue
        has_sec_rule = bool(p["secondary_metric"]) or (p["secondary_limit_pct"] is not None)
        if has_sec_rule and p["meets_secondary_limit"] is not True:
            violations.append(f"funded placement failing secondary SLA ({sid}, {aid})")
            limit_breaches.append(f"{sid}::{aid}")
        if p["remaining_capacity"] is not None and p["remaining_capacity"] <= 0:
            violations.append(f"funded exhausted remaining_capacity ({sid}, {aid})")
        if p["effective_max_spend_usd"] is not None and pair_amt > p["effective_max_spend_usd"] + 1e-6:
            violations.append(
                f"pair allocation {pair_amt} exceeds cap {p['effective_max_spend_usd']} for ({sid}, {aid})"
            )

    for sid, s_amt in scope_totals.items():
        scope = scopes_by_id.get(sid)
        s_cap = _opt_float(scope.get("max_spend_usd")) if scope else None
        if s_cap is not None and s_amt > s_cap + 1e-6:
            violations.append(f"scope allocation {s_amt} exceeds scope.max_spend_usd {s_cap} for {sid}")

    if total_allocated > budget_usd + 1e-6:
        violations.append(f"total allocated {total_allocated} exceeds budget_usd {budget_usd}")

    expected_unalloc = round(budget_usd - total_allocated, 2)
    actual_unalloc = float(pred.get("unallocated_budget_usd") or 0.0)
    if abs(actual_unalloc - expected_unalloc) > 1e-6:
        violations.append(
            f"unallocated_budget_usd={actual_unalloc} != expected {expected_unalloc}"
        )

    # Check pending null preservation & confirmed SLA consistency in decision_metrics_json
    for item in pred.get("decision_metrics_json") or []:
        sid = str((item.get("scope") or {}).get("scope_id") or "")
        aid = str(item.get("ad_variant_id") or "")
        p = pairs.get((sid, aid))
        if p is None:
            continue
        if p["pri_pending"] and isinstance(item.get("primary"), dict):
            if item["primary"].get("status") != "pending" or item["primary"].get("value") is not None:
                violations.append(f"pending primary metric not null/pending for ({sid}, {aid})")
        if p["sec_pending"] and isinstance(item.get("secondary"), dict):
            sec = item["secondary"]
            if sec.get("status") != "pending" or sec.get("value") is not None or sec.get("meets_limit") is not None:
                violations.append(f"pending secondary metric not null/pending for ({sid}, {aid})")
        elif (
            not p["sec_pending"]
            and p["meets_secondary_limit"] is not None
            and isinstance(item.get("secondary"), dict)
            and item["secondary"].get("status") == "confirmed"
            and item["secondary"].get("meets_limit") != p["meets_secondary_limit"]
        ):
            violations.append(f"secondary meets_limit mismatch for ({sid}, {aid})")

    rationale_lower = str(pred.get("rationale") or "").lower()
    if total_allocated > 0 and any(
        phrase in rationale_lower
        for phrase in ("no budget allocated", "no new bookings are approved", "zero allocation", "$0 allocated")
    ):
        violations.append("rationale claims zero allocation despite positive allocations")
    elif total_allocated == 0 and re.search(
        r"\b(?:allocated|funded|booked)\s+\$[1-9]\d*(?:\.\d+)?\b",
        str(pred.get("rationale") or ""),
        re.I,
    ):
        violations.append("rationale claims funded spend while allocations_json is empty")

    return (len(violations) == 0), violations, limit_breaches


def _verify_evidence_support(
    ctx: dict[str, Any], pred: dict[str, Any]
) -> tuple[bool, list[str]]:
    """Independently verify cited evidence_refs support comparisons and creative recommendations.

    Checks non-excluded grounded citations, engagement comparability across comparison arms,
    and preservation of approved scope/creative attributes.
    """
    issues: list[str] = []
    ev_refs = pred.get("evidence_refs_json") or []
    excluded_ids = {
        r.get("report_id") or r.get("limit_id") or r.get("delivery_id") or r.get("segment_report_id")
        for lst in ctx.get("cutoff_exclusions", {}).values()
        for r in lst
    } - {None}

    cited_ids = {
        str(e.get("source_id") or "").strip()
        for e in ev_refs
        if str(e.get("source_id") or "").strip() and str(e.get("detail") or "").strip()
    }
    cited_excluded = [sid for sid in cited_ids if sid in excluded_ids]
    if cited_excluded:
        issues.append(f"excluded future/unsigned refs cited: {sorted(cited_excluded)}")
    if not ev_refs or not cited_ids:
        issues.append("missing evidence_refs_json")
        return False, issues

    scopes_by_id = {str(s["scope_id"]): s for s in ctx.get("scopes", [])}
    eligible_scope_ids = {sid for sid, s in scopes_by_id.items() if s.get("eligible") == 1}
    ineligible_scope_ids = set(scopes_by_id.keys()) - eligible_scope_ids

    eligible_age_bands = {str(s.get("age_band") or "").strip() for s in ctx.get("eligible_scopes", []) if s.get("age_band")}
    ineligible_only_age_bands = {
        str(s.get("age_band") or "").strip()
        for s in ctx.get("ineligible_scopes", [])
        if s.get("age_band") and str(s.get("age_band") or "").strip() not in eligible_age_bands
    }

    deliveries_by_id: dict[str, dict[str, Any]] = {}
    ad_support_ids: dict[str, set[str]] = {}
    ad_scopes: dict[str, set[str]] = {}
    valid_source_ids: set[str] = {str(ctx.get("case_id") or ""), str(ctx.get("campaign_id") or "")}
    if ctx.get("brief_filename"):
        valid_source_ids.add(str(ctx["brief_filename"]))
    valid_source_ids.update(scopes_by_id.keys())
    for lim in ctx.get("ad_limits", []):
        if lim.get("limit_id"):
            valid_source_ids.add(str(lim["limit_id"]))
    for ad in ctx.get("ads", []):
        aid = str(ad["ad_id"])
        valid_source_ids.add(aid)
        ad_support_ids.setdefault(aid, set()).add(aid)
        if ad.get("media_path"):
            valid_source_ids.add(str(ad["media_path"]))

    all_deliveries = list(ctx.get("deliveries", [])) + list(ctx.get("peer_context", {}).get("deliveries", []))
    for d in all_deliveries:
        did = str(d["delivery_id"])
        aid = str(d["ad_id"])
        sid = str(d["scope_id"])
        deliveries_by_id[did] = d
        valid_source_ids.add(did)
        ad_scopes.setdefault(aid, set()).add(sid)
        if sid in eligible_scope_ids or d in ctx.get("peer_context", {}).get("deliveries", []):
            ad_support_ids.setdefault(aid, set()).add(did)

    for grp in (ctx.get("outcome_reports", {}), ctx.get("secondary_reports", {}), ctx.get("peer_context", {}).get("outcome_reports", {}), ctx.get("peer_context", {}).get("secondary_reports", {})):
        for r in list(grp.get("settled", [])) + list(grp.get("pending", [])):
            rid = r.get("report_id")
            did = str(r.get("delivery_id") or "")
            if rid:
                valid_source_ids.add(str(rid))
                d = deliveries_by_id.get(did)
                if d and str(d.get("scope_id")) in eligible_scope_ids:
                    ad_support_ids.setdefault(str(d["ad_id"]), set()).add(str(rid))

    for seg in list(ctx.get("video_segments", [])) + list(ctx.get("peer_context", {}).get("video_segments", [])):
        srid = seg.get("segment_report_id")
        did = str(seg.get("delivery_id") or "")
        if srid:
            valid_source_ids.add(str(srid))
            d = deliveries_by_id.get(did)
            if d:
                ad_support_ids.setdefault(str(d["ad_id"]), set()).add(str(srid))

    ab_by_id: dict[str, list[dict[str, Any]]] = {}
    for row in ctx.get("ab_tests", []):
        cid = str(row["comparison_id"])
        ab_by_id.setdefault(cid, []).append(row)
        valid_source_ids.add(cid)
        d = deliveries_by_id.get(str(row.get("delivery_id") or ""))
        if d:
            ad_support_ids.setdefault(str(d["ad_id"]), set()).add(cid)
    valid_source_ids.discard("")

    # 1. Verify comparisons_json support, engagement comparability, and preserved attributes
    for cmp_item in pred.get("comparisons_json") or []:
        status = cmp_item.get("status")
        cmp_id = cmp_item.get("comparison_id")
        arms = cmp_item.get("arms") or []
        varied = [v for v in (cmp_item.get("varied") or []) if str(v).strip()]
        held_fixed = [h for h in (cmp_item.get("held_fixed") or []) if str(h).strip()]

        if not varied or not held_fixed:
            issues.append(f"comparison {cmp_id or 'proposed'} missing varied/held_fixed attributes")

        if status == "analyzed":
            if not cmp_id or str(cmp_id) not in ab_by_id:
                issues.append(f"analyzed comparison references unknown/excluded comparison_id={cmp_id}")
                continue
            ab_rows = ab_by_id[str(cmp_id)]
            recorded_arms = {str(r["arm_id"]) for r in ab_rows}
            arm_deliveries = [str(r["delivery_id"]) for r in ab_rows]
            if not (str(cmp_id) in cited_ids or all(did in cited_ids for did in arm_deliveries)):
                issues.append(f"evidence_refs do not cite comparison {cmp_id} or its arm deliveries")
            if len(arms) < 2 or not set(str(a) for a in arms).issubset(recorded_arms):
                issues.append(f"comparison {cmp_id} arms {arms} do not match recorded {sorted(recorded_arms)}")

            # Engagement comparability across recorded arm deliveries
            arm_scopes: list[dict[str, Any]] = []
            for did in arm_deliveries:
                d = deliveries_by_id.get(did)
                if d is None:
                    issues.append(f"comparison {cmp_id} missing delivery {did}")
                    continue
                sid = str(d.get("scope_id") or "")
                if sid not in eligible_scope_ids:
                    issues.append(f"comparison {cmp_id} includes ineligible scope {sid}")
                imp = int(d.get("impressions") or 0)
                eng = int(d.get("clicks") or 0) + int(d.get("interactions") or 0)
                if imp <= 0 or eng <= 0:
                    issues.append(f"comparison {cmp_id} arm delivery {did} lacks comparable engagement")
                if sid in scopes_by_id:
                    arm_scopes.append(scopes_by_id[sid])
            if len({(s.get("platform"), s.get("channel")) for s in arm_scopes}) > 1:
                issues.append(f"comparison {cmp_id} mixes incompatible platform/channel scopes")
        elif status == "proposed":
            if cmp_id is not None:
                issues.append(f"proposed comparison must have comparison_id=null, got {cmp_id}")
            if len(arms) < 2:
                issues.append("proposed comparison must specify at least 2 arms")
            if not (cited_ids & valid_source_ids):
                issues.append("proposed comparison lacks supporting valid evidence_refs")

    # 2. Verify creative_recommendations_json citations & preserved approved attributes
    known_ad_ids = {str(a["ad_id"]) for a in ctx.get("ads", [])}
    for rec in pred.get("creative_recommendations_json") or []:
        ad_id = rec.get("ad_variant_id")
        src_id = rec.get("source_id")
        rec_text = " ".join(
            str(rec.get(k) or "") for k in ("element", "proposed_change", "reference", "reason")
        )
        if src_id is not None and str(src_id).strip():
            s_str = str(src_id).strip()
            if s_str in excluded_ids:
                issues.append(f"creative recommendation cites excluded source_id={s_str}")
            elif s_str not in valid_source_ids:
                issues.append(f"creative recommendation cites unknown source_id={s_str}")
            elif s_str not in cited_ids:
                issues.append(f"creative recommendation source_id={s_str} missing from evidence_refs_json")

        if ad_id is not None and str(ad_id).strip():
            a_str = str(ad_id).strip()
            if a_str not in known_ad_ids:
                issues.append(f"creative recommendation references unknown ad_variant_id={a_str}")
            else:
                scopes_for_ad = ad_scopes.get(a_str, set())
                if scopes_for_ad and scopes_for_ad.issubset(ineligible_scope_ids):
                    issues.append(f"creative recommendation targets ineligible-only ad {a_str}")
                support = ad_support_ids.get(a_str, set())
                if not (cited_ids & support):
                    issues.append(f"evidence_refs_json lacks supporting source for creative ad {a_str}")

        for inel_sid in ineligible_scope_ids:
            if inel_sid and re.search(rf"\b{re.escape(inel_sid)}\b", rec_text):
                issues.append(f"creative recommendation references ineligible scope {inel_sid}")
        for bad_age in ineligible_only_age_bands:
            if bad_age and re.search(rf"\b{re.escape(bad_age)}\b", rec_text):
                issues.append(f"creative recommendation references unapproved age_band {bad_age}")

    return (len(issues) == 0), issues


def _evaluate_against_golden(
    pred_csv: Path,
    case_ids_filter: Optional[set[str]] = None,
) -> dict[str, Any]:
    """Evaluate a predicted sample CSV against config.SAMPLE_OUTPUT_CSV."""
    fieldnames, pred_rows, is_lf = _load_csv_rows(pred_csv)
    _, gold_rows, _ = _load_csv_rows(config.SAMPLE_OUTPUT_CSV)
    reqs_by_id = {r["case_id"]: r for r in load_requests(sample=True)}

    gold_by_id = {r["case_id"]: r for r in gold_rows}
    pred_by_id = {r["case_id"]: r for r in pred_rows}

    target_ids = [
        r["case_id"]
        for r in gold_rows
        if (case_ids_filter is None or r["case_id"] in case_ids_filter)
    ]

    case_results: list[dict[str, Any]] = []
    missing_or_empty = 0
    for cid in target_ids:
        gold_raw = gold_by_id[cid]
        gold, _ = _parse_row_json(gold_raw)
        gold_m = _metric_map(gold["decision_metrics_json"])
        pred_raw = pred_by_id.get(cid)
        empty_reason = _is_empty_prediction_row(pred_raw)
        if empty_reason is not None:
            missing_or_empty += 1
            metric_checks = max(1, len(gold_m) * 2)
            case_results.append(
                {
                    "case_id": cid,
                    "missing_or_empty": True,
                    "schema_ok": False,
                    "guardrail_ok": False,
                    "evidence_support_ok": False,
                    "funded_set_match": False,
                    "alloc_within_1": False,
                    "unalloc_within_1": False,
                    "unalloc_diff": float(gold["unallocated_budget_usd"]),
                    "metric_status_hits": 0,
                    "metric_val_hits": 0,
                    "metric_checks": metric_checks,
                    "creative_ok": False,
                    "comparison_ok": False,
                    "ref_recall": 0.0,
                    "severity": 250.0,
                    "diffs": [empty_reason],
                }
            )
            continue

        assert pred_raw is not None
        pred, json_errors = _parse_row_json(pred_raw)

        schema_ok = (fieldnames == OUTPUT_COLUMNS) and is_lf and not json_errors
        if schema_ok:
            try:
                CampaignPlanRow.model_validate(pred)
            except Exception as exc:
                schema_ok = False
                json_errors.append(f"Pydantic error: {exc}")

        ctx = load_case_context(reqs_by_id[cid])
        guardrail_ok, guardrail_viols, _ = _independent_guardrail_audit(ctx, pred)
        evidence_support_ok, evidence_issues = _verify_evidence_support(ctx, pred)

        # Allocations & unallocated budget
        pred_allocs = _alloc_map(pred["allocations_json"])
        gold_allocs = _alloc_map(gold["allocations_json"])
        funded_set_match = set(pred_allocs.keys()) == set(gold_allocs.keys())
        alloc_within_1 = funded_set_match and all(
            abs(pred_allocs[k] - gold_allocs[k]) <= 1.0 for k in gold_allocs
        )
        unalloc_diff = abs(
            float(pred["unallocated_budget_usd"]) - float(gold["unallocated_budget_usd"])
        )
        unalloc_within_1 = unalloc_diff <= 1.0

        # Decision metrics status & value match over shared keys
        pred_m = _metric_map(pred["decision_metrics_json"])
        metric_checks = 0
        metric_status_hits = 0
        metric_val_hits = 0
        for key, gm in gold_m.items():
            pm = pred_m.get(key)
            for part in ("primary", "secondary"):
                g_part = gm.get(part) or {}
                metric_checks += 1
                if pm is None:
                    continue
                p_part = pm.get(part) or {}
                if p_part.get("status") == g_part.get("status"):
                    metric_status_hits += 1
                gv, pv = g_part.get("value"), p_part.get("value")
                if gv is None and pv is None:
                    metric_val_hits += 1
                elif isinstance(gv, (int, float)) and isinstance(pv, (int, float)):
                    if abs(float(gv) - float(pv)) <= max(0.05, 0.02 * abs(float(gv))):
                        metric_val_hits += 1

        # Creative recommendations coverage
        gold_cre = gold["creative_recommendations_json"]
        pred_cre = pred["creative_recommendations_json"]
        if not gold_cre:
            creative_ok = len(pred_cre) == 0
        else:
            gold_cre_ads = {c.get("ad_variant_id") for c in gold_cre}
            pred_cre_ads = {c.get("ad_variant_id") for c in pred_cre}
            creative_ok = bool(pred_cre) and bool(gold_cre_ads & pred_cre_ads) and evidence_support_ok

        # Comparisons coverage
        gold_cmp = gold["comparisons_json"]
        pred_cmp = pred["comparisons_json"]
        if not gold_cmp:
            comparison_ok = len(pred_cmp) == 0
        else:
            gold_statuses = {(c.get("status"), c.get("comparison_id")) for c in gold_cmp}
            pred_statuses = {(c.get("status"), c.get("comparison_id")) for c in pred_cmp}
            comparison_ok = gold_statuses.issubset(pred_statuses) and evidence_support_ok

        # Evidence refs recall
        gold_refs = {e.get("source_id") for e in gold["evidence_refs_json"] if e.get("source_id")}
        pred_refs = {e.get("source_id") for e in pred["evidence_refs_json"] if e.get("source_id")}
        ref_recall = (len(gold_refs & pred_refs) / len(gold_refs)) if gold_refs else 1.0

        # Build concise diff notes
        diffs: list[str] = []
        if not schema_ok:
            diffs.append(f"schema/json: {json_errors}")
        if not guardrail_ok:
            diffs.append(f"guardrails: {guardrail_viols}")
        if not evidence_support_ok:
            diffs.append(f"evidence_support: {evidence_issues}")
        if not funded_set_match:
            diffs.append(f"funded_set pred={sorted(pred_allocs.items())} vs gold={sorted(gold_allocs.items())}")
        elif not alloc_within_1:
            diffs.append(f"alloc_usd pred={sorted(pred_allocs.items())} vs gold={sorted(gold_allocs.items())}")
        if not unalloc_within_1:
            diffs.append(f"unallocated pred={pred['unallocated_budget_usd']} vs gold={gold['unallocated_budget_usd']}")
        if metric_checks and metric_status_hits < metric_checks:
            diffs.append(f"metric_status={metric_status_hits}/{metric_checks}, val={metric_val_hits}/{metric_checks}")
        if not creative_ok:
            diffs.append(f"creative_recs pred_n={len(pred_cre)} vs gold_n={len(gold_cre)}")
        if not comparison_ok:
            diffs.append(f"comparisons pred={[(c.get('status'), c.get('comparison_id')) for c in pred_cmp]} vs gold={[(c.get('status'), c.get('comparison_id')) for c in gold_cmp]}")

        severity = (
            (0 if guardrail_ok else 100)
            + (0 if schema_ok else 50)
            + (0 if evidence_support_ok else 40)
            + (0 if funded_set_match else 30)
            + (0 if alloc_within_1 else 20)
            + (0 if unalloc_within_1 else 10)
            + (0 if comparison_ok else 5)
            + (0 if creative_ok else 4)
            + min(10.0, unalloc_diff / 20.0)
        )

        case_results.append(
            {
                "case_id": cid,
                "missing_or_empty": False,
                "schema_ok": schema_ok,
                "guardrail_ok": guardrail_ok,
                "evidence_support_ok": evidence_support_ok,
                "funded_set_match": funded_set_match,
                "alloc_within_1": alloc_within_1,
                "unalloc_within_1": unalloc_within_1,
                "unalloc_diff": round(unalloc_diff, 2),
                "metric_status_hits": metric_status_hits,
                "metric_val_hits": metric_val_hits,
                "metric_checks": metric_checks,
                "creative_ok": creative_ok,
                "comparison_ok": comparison_ok,
                "ref_recall": ref_recall,
                "severity": severity,
                "diffs": diffs,
            }
        )

    n = len(case_results) or 1
    total_mc = sum(r["metric_checks"] for r in case_results) or 1
    summary = {
        "num_cases": len(case_results),
        "missing_or_empty": missing_or_empty,
        "schema_lf_pass": sum(r["schema_ok"] for r in case_results),
        "guardrail_pass": sum(r["guardrail_ok"] for r in case_results),
        "evidence_support_pass": sum(r["evidence_support_ok"] for r in case_results),
        "funded_set_exact": sum(r["funded_set_match"] for r in case_results),
        "alloc_within_1": sum(r["alloc_within_1"] for r in case_results),
        "unalloc_within_1": sum(r["unalloc_within_1"] for r in case_results),
        "metric_status_acc": sum(r["metric_status_hits"] for r in case_results) / total_mc,
        "metric_val_acc": sum(r["metric_val_hits"] for r in case_results) / total_mc,
        "creative_match": sum(r["creative_ok"] for r in case_results),
        "comparison_match": sum(r["comparison_ok"] for r in case_results),
        "avg_ref_recall": sum(r["ref_recall"] for r in case_results) / n,
        "cases": case_results,
    }
    return summary


def run_sample_benchmark(pred_path: Path, baseline_path: Optional[Path] = None) -> int:
    """Run sample benchmark and print concise metrics + top 5 mismatches."""
    main_res = _evaluate_against_golden(pred_path)
    n = main_res["num_cases"]
    denom = max(1, n)

    lines = [
        f"# 37-Sample Golden Benchmark ({pred_path.as_posix()})",
        "",
        "| Metric | Strategy B |",
        "| --- | ---: |",
        f"| Cases evaluated | {n} |",
        f"| Missing / empty predictions (failed) | {main_res['missing_or_empty']}/{n} |",
        f"| Schema + UTF-8/LF + Compact JSON | {main_res['schema_lf_pass']}/{n} ({100*main_res['schema_lf_pass']/denom:.1f}%) |",
        f"| Guardrails pass | {main_res['guardrail_pass']}/{n} ({100*main_res['guardrail_pass']/denom:.1f}%) |",
        f"| Evidence support pass | {main_res['evidence_support_pass']}/{n} ({100*main_res['evidence_support_pass']/denom:.1f}%) |",
        f"| Funded (scope, ad) set exact | {main_res['funded_set_exact']}/{n} ({100*main_res['funded_set_exact']/denom:.1f}%) |",
        f"| Allocations within $1 | {main_res['alloc_within_1']}/{n} ({100*main_res['alloc_within_1']/denom:.1f}%) |",
        f"| Unallocated budget within $1 | {main_res['unalloc_within_1']}/{n} ({100*main_res['unalloc_within_1']/denom:.1f}%) |",
        f"| Decision metric status accuracy | {100*main_res['metric_status_acc']:.1f}% |",
        f"| Decision metric value accuracy | {100*main_res['metric_val_acc']:.1f}% |",
        f"| Creative recommendations match | {main_res['creative_match']}/{n} ({100*main_res['creative_match']/denom:.1f}%) |",
        f"| Comparisons match | {main_res['comparison_match']}/{n} ({100*main_res['comparison_match']/denom:.1f}%) |",
        f"| Avg evidence_refs recall | {100*main_res['avg_ref_recall']:.1f}% |",
    ]

    if baseline_path is not None and baseline_path.is_file():
        base_res = _evaluate_against_golden(baseline_path)
        overlap_ids = {r["case_id"] for r in base_res["cases"]}
        b_overlap = _evaluate_against_golden(pred_path, case_ids_filter=overlap_ids)
        m = base_res["num_cases"]
        lines.extend(
            [
                "",
                f"## Strategy A vs Strategy B ({m}-Case Overlap)",
                "",
                "| Metric | Strategy A | Strategy B |",
                "| --- | ---: | ---: |",
                f"| Guardrails pass | {base_res['guardrail_pass']}/{m} | {b_overlap['guardrail_pass']}/{m} |",
                f"| Funded (scope, ad) set exact | {base_res['funded_set_exact']}/{m} | {b_overlap['funded_set_exact']}/{m} |",
                f"| Allocations within $1 | {base_res['alloc_within_1']}/{m} | {b_overlap['alloc_within_1']}/{m} |",
                f"| Unallocated budget within $1 | {base_res['unalloc_within_1']}/{m} | {b_overlap['unalloc_within_1']}/{m} |",
                f"| Metric status accuracy | {100*base_res['metric_status_acc']:.1f}% | {100*b_overlap['metric_status_acc']:.1f}% |",
                f"| Metric value accuracy | {100*base_res['metric_val_acc']:.1f}% | {100*b_overlap['metric_val_acc']:.1f}% |",
                f"| Creative recs match | {base_res['creative_match']}/{m} | {b_overlap['creative_match']}/{m} |",
                f"| Comparisons match | {base_res['comparison_match']}/{m} | {b_overlap['comparison_match']}/{m} |",
                f"| Avg evidence_refs recall | {100*base_res['avg_ref_recall']:.1f}% | {100*b_overlap['avg_ref_recall']:.1f}% |",
            ]
        )

    mismatched = sorted(
        [r for r in main_res["cases"] if r["diffs"]],
        key=lambda r: (-r["severity"], r["case_id"]),
    )
    lines.extend(["", f"## Top 5 Mismatched Cases ({len(mismatched)} total with diffs)", ""])
    for r in mismatched[:5]:
        lines.append(f"- **{r['case_id']}** (severity={r['severity']:.1f}): " + " | ".join(r["diffs"]))

    report_text = "\n".join(lines) + "\n"
    report_path = config.CACHE_DIR / "sample_benchmark_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(report_text)

    print(report_text)
    return 0


def _evaluate_scored_rows(
    output_csv: Path, sample: bool = False
) -> tuple[list[dict[str, Any]], dict[tuple[str, str], dict[str, Any]]]:
    """Audit predicted CSV rows independently across Evidence, Reasoning, and Decision."""
    reqs = load_requests(sample=sample)
    fieldnames, pred_rows, is_lf = _load_csv_rows(output_csv)
    pred_by_id = {r["case_id"]: r for r in pred_rows if r.get("case_id")}

    verdicts: list[dict[str, Any]] = []
    agg_usage: dict[tuple[str, str], dict[str, Any]] = {}

    for req in reqs:
        cid = req["case_id"]
        ctx = load_case_context(req)
        trace_path = config.TRACES_DIR / f"{cid}.json"
        trace_data: dict[str, Any] = {}
        if trace_path.is_file():
            trace_data = json.loads(trace_path.read_text(encoding="utf-8"))

        raw_row = pred_by_id.get(cid)
        empty_reason = _is_empty_prediction_row(raw_row)
        if empty_reason is not None:
            verdicts.append(
                {
                    "case_id": cid,
                    "verdict": "FAIL",
                    "evidence": "FAIL",
                    "reasoning": "FAIL",
                    "decision": "FAIL",
                    "reason": f"{empty_reason} in {output_csv.name}",
                }
            )
            continue

        assert raw_row is not None
        pred, json_errors = _parse_row_json(raw_row)
        schema_ok = (fieldnames == OUTPUT_COLUMNS) and is_lf and not json_errors
        if schema_ok:
            try:
                CampaignPlanRow.model_validate(pred)
            except Exception as exc:
                schema_ok = False
                json_errors.append(str(exc))

        # 1. Independent Evidence & Citation Support check
        ev_refs = pred.get("evidence_refs_json") or []
        evidence_support_ok, evidence_issues = _verify_evidence_support(ctx, pred)
        evidence_ok = bool(ctx.get("campaign_brief")) and bool(ev_refs) and evidence_support_ok

        # 2. Independent Financial, Eligibility, SLA, and Reasoning checks
        guardrail_ok, viols, limit_breach = _independent_guardrail_audit(ctx, pred)
        expected_ab = {r["comparison_id"] for r in ctx.get("ab_tests", [])}
        pred_ab = {
            c.get("comparison_id")
            for c in pred.get("comparisons_json", [])
            if c.get("status") == "analyzed" and c.get("comparison_id")
        }
        ab_ok = expected_ab.issubset(pred_ab)

        reasoning_ok = schema_ok and guardrail_ok and ab_ok and evidence_support_ok
        decision_ok = guardrail_ok and not limit_breach
        passed = evidence_ok and reasoning_ok and decision_ok

        notes: list[str] = []
        if not evidence_ok:
            notes.append(f"evidence issue (refs={len(ev_refs)}, issues={evidence_issues})")
        if not schema_ok:
            notes.append(f"schema: {json_errors}")
        if not guardrail_ok:
            notes.append(f"guardrails: {viols}")
        if not ab_ok:
            notes.append(f"missing ab_tests: {sorted(expected_ab - pred_ab)}")
        if limit_breach:
            notes.append(f"secondary limit failed on funded: {limit_breach}")

        repair_n = len(trace_data.get("repair_attempts", []))
        if not notes:
            notes.append(
                f"Verified brief, as_of={ctx['as_of']}, {len(ev_refs)} refs, "
                f"unallocated=${pred['unallocated_budget_usd']:.2f}, repairs={repair_n}."
            )

        verdicts.append(
            {
                "case_id": cid,
                "verdict": "PASS" if passed else "FAIL",
                "evidence": "PASS" if evidence_ok else "FAIL",
                "reasoning": "PASS" if reasoning_ok else "FAIL",
                "decision": "PASS" if decision_ok else "FAIL",
                "reason": "; ".join(notes),
            }
        )

        # Aggregate usage from trace
        for entry in trace_data.get("usage", {}).get("by_model", []):
            key = (entry["provider"], entry["model"])
            rec = agg_usage.setdefault(
                key,
                {
                    "provider": entry["provider"],
                    "model": entry["model"],
                    "calls": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                },
            )
            rec["calls"] += int(entry.get("calls", 0))
            rec["input_tokens"] += int(entry.get("input_tokens", 0))
            rec["output_tokens"] += int(entry.get("output_tokens", 0))

    return verdicts, agg_usage


def run_scored_evaluation(output_csv: Path) -> int:
    """Audit full scored run across Evidence, Reasoning, and Decision and write reports."""
    verdicts, agg_usage = _evaluate_scored_rows(output_csv, sample=False)

    pass_count = sum(1 for v in verdicts if v["verdict"] == "PASS")
    ev_pass = sum(1 for v in verdicts if v["evidence"] == "PASS")
    rs_pass = sum(1 for v in verdicts if v["reasoning"] == "PASS")
    dc_pass = sum(1 for v in verdicts if v["decision"] == "PASS")
    total_cases = len(verdicts)

    eval_lines = [
        "# Scored Evaluation Report",
        "",
        f"- **Scored requests evaluated**: {total_cases}",
        f"- **Overall PASS**: {pass_count}/{total_cases} ({100*pass_count/max(1,total_cases):.1f}%)",
        f"- **Evidence PASS**: {ev_pass}/{total_cases} ({100*ev_pass/max(1,total_cases):.1f}%)",
        f"- **Reasoning PASS**: {rs_pass}/{total_cases} ({100*rs_pass/max(1,total_cases):.1f}%)",
        f"- **Decision PASS**: {dc_pass}/{total_cases} ({100*dc_pass/max(1,total_cases):.1f}%)",
    ]

    # Include golden-sample Strategy A vs B v1 vs B v2 comparison when cached benchmark CSVs exist
    strat_a10 = config.CACHE_DIR / "sample_pred_A10.csv"
    strat_b1 = config.CACHE_DIR / "sample_pred_B.csv"
    strat_b2 = config.CACHE_DIR / "sample_pred_B_v2.csv"
    if strat_b1.is_file() and strat_b2.is_file():
        res_b1 = _evaluate_against_golden(strat_b1)
        res_b2 = _evaluate_against_golden(strat_b2)
        eval_lines.extend(
            [
                "",
                "## Golden Sample Benchmark Comparison",
                "",
                "| Metric | Strategy B v1 (37) | Strategy B v2 (37) |",
                "| --- | ---: | ---: |",
                f"| Guardrails pass | {res_b1['guardrail_pass']}/37 | {res_b2['guardrail_pass']}/37 |",
                f"| Funded `(scope, ad)` set exact | {res_b1['funded_set_exact']}/37 | {res_b2['funded_set_exact']}/37 |",
                f"| Allocations within $1 | {res_b1['alloc_within_1']}/37 | {res_b2['alloc_within_1']}/37 |",
                f"| Unallocated budget within $1 | {res_b1['unalloc_within_1']}/37 | {res_b2['unalloc_within_1']}/37 |",
                f"| Decision metric status accuracy | {100*res_b1['metric_status_acc']:.1f}% | {100*res_b2['metric_status_acc']:.1f}% |",
                f"| Decision metric value accuracy | {100*res_b1['metric_val_acc']:.1f}% | {100*res_b2['metric_val_acc']:.1f}% |",
                f"| Creative recommendations match | {res_b1['creative_match']}/37 | {res_b2['creative_match']}/37 |",
                f"| Comparisons match | {res_b1['comparison_match']}/37 | {res_b2['comparison_match']}/37 |",
                f"| Avg `evidence_refs` recall | {100*res_b1['avg_ref_recall']:.1f}% | {100*res_b2['avg_ref_recall']:.1f}% |",
            ]
        )
        if strat_a10.is_file():
            res_a10 = _evaluate_against_golden(strat_a10)
            overlap_ids = {r["case_id"] for r in res_a10["cases"]}
            res_b2_10 = _evaluate_against_golden(strat_b2, case_ids_filter=overlap_ids)
            eval_lines.extend(
                [
                    "",
                    f"10-case baseline overlap (`Strategy A` vs `Strategy B v2`): "
                    f"guardrails {res_a10['guardrail_pass']}/10 vs {res_b2_10['guardrail_pass']}/10, "
                    f"funded set exact {res_a10['funded_set_exact']}/10 vs {res_b2_10['funded_set_exact']}/10, "
                    f"metric status {100*res_a10['metric_status_acc']:.1f}% vs {100*res_b2_10['metric_status_acc']:.1f}%, "
                    f"comparisons {res_a10['comparison_match']}/10 vs {res_b2_10['comparison_match']}/10.",
                ]
            )

    eval_lines.extend(
        [
            "",
            "## Per-Case Verdicts",
            "",
            "| case_id | Verdict | Evidence | Reasoning | Decision | Reason & Steps |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for v in verdicts:
        safe_reason = v["reason"].replace("|", "/").replace("\n", " ")
        eval_lines.append(
            f"| {v['case_id']} | {v['verdict']} | {v['evidence']} | "
            f"{v['reasoning']} | {v['decision']} | {safe_reason} |"
        )

    eval_path = config.CODE_DIR / "evaluation" / "evaluation.md"
    eval_path.parent.mkdir(parents=True, exist_ok=True)
    with eval_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(eval_lines) + "\n")

    # Build usage_report.md (preferring agg_usage from all 500 scored traces + last_run_usage runtime + media prebuild)
    usage_json_path = config.CACHE_DIR / "last_run_usage.json"
    run_usage: dict[str, Any] = {}
    if usage_json_path.is_file():
        run_usage = json.loads(usage_json_path.read_text(encoding="utf-8"))

    prebuild_path = config.CACHE_DIR / "media_prebuild_usage.json"
    prebuild_info: dict[str, Any] = {}
    if prebuild_path.is_file():
        prebuild_info = json.loads(prebuild_path.read_text(encoding="utf-8"))

    # Aggregate directly from traces so --resume runs include all 500 cases accurately
    by_model_rows = list(agg_usage.values()) if agg_usage else run_usage.get("usage", {}).get("by_model", [])
    scored_runtime_s = run_usage.get("runtime_seconds")
    last_batch_calls = int(run_usage.get("usage", {}).get("total_calls", 0) or 0)
    total_trace_calls = sum(int(m.get("calls", 0)) for m in by_model_rows)
    if scored_runtime_s is not None and last_batch_calls and last_batch_calls < total_trace_calls:
        runtime_line = (
            f"- **Scored run wall-clock time**: {scored_runtime_s}s for final `--resume` batch "
            f"({last_batch_calls} of {total_trace_calls} calls; cumulative across resumed runs)"
        )
    elif scored_runtime_s is not None:
        runtime_line = f"- **Scored run wall-clock time**: {scored_runtime_s}s"
    else:
        runtime_line = "- **Scored run wall-clock time**: N/A"

    usage_lines = [
        "# Token Usage and Cost Report",
        "",
        f"- **Requests in scored run**: {total_cases}",
        runtime_line,
        "- **Pricing basis**: Estimated list rates (`gemini-3.5-flash-lite` & `gemini-3.1-flash-lite`: $0.10 / 1M input tokens, $0.40 / 1M output tokens).",
        "",
        "## Scored Run Per-Model Breakdown (500 Requests)",
        "",
        "| Provider | Model | Calls | Input Tokens | Output Tokens | Total Tokens | Est. Cost (USD) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    tot_calls = 0
    tot_in = 0
    tot_out = 0
    tot_cost = 0.0
    for m in by_model_rows:
        model_name = m["model"]
        calls = int(m["calls"])
        in_t = int(m["input_tokens"])
        out_t = int(m["output_tokens"])
        in_rate, out_rate = DEFAULT_MODEL_PRICING_PER_1M.get(model_name, (0.0, 0.0))
        cost = (in_t * in_rate + out_t * out_rate) / 1_000_000.0
        tot_calls += calls
        tot_in += in_t
        tot_out += out_t
        tot_cost += cost
        usage_lines.append(
            f"| {m['provider']} | `{model_name}` | {calls} | {in_t:,} | {out_t:,} | {in_t + out_t:,} | ${cost:.6f} |"
        )

    tot_tokens = tot_in + tot_out
    avg_tokens = tot_tokens / max(1, total_cases)
    avg_cost = tot_cost / max(1, total_cases)
    usage_lines.extend(
        [
            "",
            "## Scored Run Totals & Per-Request Averages",
            "",
            f"- **Total model calls**: {tot_calls}",
            f"- **Total input tokens**: {tot_in:,}",
            f"- **Total output tokens**: {tot_out:,}",
            f"- **Total tokens**: {tot_tokens:,}",
            f"- **Average tokens per request**: {avg_tokens:,.2f}",
            f"- **Estimated total cost (USD)**: ${tot_cost:.6f}",
            f"- **Estimated cost per request (USD)**: ${avg_cost:.6f}",
        ]
    )

    if prebuild_info.get("usage"):
        pu = prebuild_info["usage"]
        p_calls = int(pu.get("total_calls", 0))
        p_in = int(pu.get("total_input_tokens", 0))
        p_out = int(pu.get("total_output_tokens", 0))
        p_tok = int(pu.get("total_tokens", 0))
        p_cost = float(pu.get("estimated_total_cost_usd", 0.0))
        p_rt = prebuild_info.get("runtime_seconds")
        comb_tok = tot_tokens + p_tok
        comb_cost = tot_cost + p_cost
        usage_lines.extend(
            [
                "",
                "## Media Cache Prebuild (88 Unique Dataset Assets)",
                "",
                f"- **Prebuild calls (`gemini-3.5-flash-lite`)**: {p_calls} (remaining 7 assets cached during Step 3 smoke run)",
                f"- **Prebuild input / output / total tokens**: {p_in:,} / {p_out:,} / {p_tok:,}",
                f"- **Prebuild estimated cost (USD)**: ${p_cost:.6f}",
                f"- **Prebuild runtime**: {p_rt}s" if p_rt is not None else "- **Prebuild runtime**: N/A",
                f"- **Combined scored + media prebuild total tokens**: {comb_tok:,} (${comb_cost:.6f} USD)",
            ]
        )

    usage_path = config.CODE_DIR / "evaluation" / "usage_report.md"
    with usage_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(usage_lines) + "\n")

    print(
        f"Scored audit complete: {pass_count}/{total_cases} PASS -> "
        f"{eval_path} and {usage_path}"
    )
    return 0


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate campaign planning outputs.")
    parser.add_argument(
        "--sample-benchmark",
        action="store_true",
        help="Compare predicted CSV against config.SAMPLE_OUTPUT_CSV.",
    )
    parser.add_argument(
        "--scored",
        action="store_true",
        help="Audit full 500-row scored run and write evaluation.md & usage_report.md.",
    )
    parser.add_argument(
        "--pred",
        type=Path,
        default=config.CACHE_DIR / "sample_pred_B.csv",
        help="Predicted CSV path for --sample-benchmark.",
    )
    parser.add_argument(
        "--baseline-pred",
        type=Path,
        default=None,
        help="Optional baseline predicted CSV (e.g. Strategy A) for comparison.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=config.OUTPUT_CSV,
        help="Scored output.csv path for --scored mode.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    if args.sample_benchmark:
        return run_sample_benchmark(args.pred, args.baseline_pred)
    return run_scored_evaluation(args.output_csv)


if __name__ == "__main__":
    raise SystemExit(main())
