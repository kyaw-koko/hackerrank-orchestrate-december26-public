"""Read-only SQLite, CSV, and campaign-brief retrieval with strict as_of cutoff enforcement."""

from __future__ import annotations

import csv
import re
import sqlite3
from pathlib import Path
from typing import Any, Optional

from code import config

_BRIEF_CACHE: Optional[tuple[Path, dict[str, tuple[str, str]]]] = None


def _connect_ro(db_path: Path) -> sqlite3.Connection:
    """Open a SQLite database strictly in read-only URI mode."""
    conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _fetch_all(db_path: Path, query: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
    """Execute a read-only SELECT query and return rows as plain dicts."""
    conn = _connect_ro(db_path)
    try:
        rows = conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def _in_placeholders(items: list[str]) -> str:
    """Return SQL IN placeholders for a non-empty list."""
    return ",".join("?" for _ in items)


def load_requests(sample: bool = False) -> list[dict[str, Any]]:
    """Load marketing requests from sample_marketing_requests.csv or marketing_requests.csv."""
    csv_path = config.SAMPLE_REQUESTS_CSV if sample else config.SCORED_REQUESTS_CSV
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        return [dict(row) for row in csv.DictReader(f)]


def _build_brief_index() -> dict[str, tuple[str, str]]:
    """Index campaign_briefs/*.md by campaign_id (re-indexing automatically if DATA_DIR changes)."""
    global _BRIEF_CACHE
    briefs_dir = config.CAMPAIGN_BRIEFS_DIR
    if _BRIEF_CACHE is not None and _BRIEF_CACHE[0] == briefs_dir:
        return _BRIEF_CACHE[1]

    index: dict[str, tuple[str, str]] = {}
    pattern = re.compile(r"\*\*Campaign ID\*\*\s+`([^`]+)`")
    for md_path in sorted(briefs_dir.glob("*.md")):
        text = md_path.read_text(encoding="utf-8")
        match = pattern.search(text)
        if match:
            index[match.group(1).strip()] = (md_path.name, text)
    _BRIEF_CACHE = (briefs_dir, index)
    return index


def load_campaign_brief(campaign_id: str) -> str:
    """Load the markdown brief text matching campaign_id from CAMPAIGN_BRIEFS_DIR."""
    index = _build_brief_index()
    entry = index.get(campaign_id)
    if entry is None:
        raise KeyError(f"Campaign brief not found for campaign_id={campaign_id!r}")
    return entry[1]


def _resolve_report_snapshots(
    rows: list[dict[str, Any]],
    as_of: str,
    key_fields: tuple[str, ...],
    is_settled_fn: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Resolve report snapshots into (settled, pending, excluded_future, superseded) as of cutoff.

    When multiple snapshots exist for the same logical key by as_of, an authoritative
    settled report supersedes earlier provisional/pending or older settled snapshots.
    """
    excluded_future: list[dict[str, Any]] = []
    by_key: dict[tuple[str, ...], list[dict[str, Any]]] = {}

    for row in rows:
        reported_on = row.get("reported_on")
        if reported_on is None or reported_on > as_of:
            excluded_future.append(row)
            continue
        key = tuple(str(row.get(f) or "") for f in key_fields)
        by_key.setdefault(key, []).append(row)

    settled: list[dict[str, Any]] = []
    pending: list[dict[str, Any]] = []
    superseded: list[dict[str, Any]] = []

    def _recency_key(r: dict[str, Any]) -> tuple[str, str, str]:
        return (
            str(r.get("reported_on") or ""),
            str(r.get("settles_on") or ""),
            str(r.get("report_id") or ""),
        )

    for group in by_key.values():
        settled_candidates = [r for r in group if is_settled_fn(r)]
        if settled_candidates:
            authoritative = max(settled_candidates, key=_recency_key)
            settled.append(authoritative)
            for r in group:
                if r is not authoritative:
                    superseded.append(r)
        else:
            authoritative_pending = max(group, key=_recency_key)
            pending.append(authoritative_pending)
            for r in group:
                if r is not authoritative_pending:
                    superseded.append(r)

    return settled, pending, excluded_future, superseded


def _split_outcome_reports(
    rows: list[dict[str, Any]], as_of: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Split outcome_reports into (settled, pending, excluded_future), replacing superseded snapshots."""
    settled, pending, excluded_future, _ = _resolve_report_snapshots(
        rows=rows,
        as_of=as_of,
        key_fields=("delivery_id", "event", "stage"),
        is_settled_fn=lambda r: (
            (r.get("settles_on") is None or r.get("settles_on") <= as_of)
            and r.get("count") is not None
        ),
    )
    return settled, pending, excluded_future


def _split_secondary_reports(
    rows: list[dict[str, Any]], as_of: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Split secondary_reports into (settled, pending, excluded_future), replacing superseded snapshots."""
    settled, pending, excluded_future, _ = _resolve_report_snapshots(
        rows=rows,
        as_of=as_of,
        key_fields=("delivery_id", "metric", "window_days"),
        is_settled_fn=lambda r: (
            (r.get("settles_on") is None or r.get("settles_on") <= as_of)
            and r.get("numerator") is not None
            and r.get("denominator") is not None
        ),
    )
    return settled, pending, excluded_future


def _is_signed_active_approval(lim: dict[str, Any], as_of: str) -> bool:
    """Return True if an ad_limit approval is effective by as_of and not unsigned/revoked."""
    rep = lim.get("reported_on")
    eff = lim.get("effective_on")
    if rep is None or eff is None or rep > as_of or eff > as_of:
        return False
    if lim.get("signed") is not None and int(lim["signed"]) == 0:
        return False
    for status_field in ("approval_status", "status"):
        val = str(lim.get(status_field) or "").strip().lower()
        if val in {"pending", "unsigned", "revoked", "rejected", "draft"}:
            return False
    return True


def _resolve_authoritative_ad_limits(
    rows: list[dict[str, Any]], as_of: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Resolve signed placement approvals into (active, excluded_future_or_unsigned, superseded)."""
    eligible_rows: list[dict[str, Any]] = []
    excluded_rows: list[dict[str, Any]] = []
    for lim in rows:
        if _is_signed_active_approval(lim, as_of):
            eligible_rows.append(lim)
        else:
            excluded_rows.append(lim)

    by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for lim in eligible_rows:
        key = (str(lim.get("scope_id") or ""), str(lim.get("ad_id") or ""))
        by_pair.setdefault(key, []).append(lim)

    active: list[dict[str, Any]] = []
    superseded: list[dict[str, Any]] = []
    for group in by_pair.values():
        winner = max(
            group,
            key=lambda r: (
                str(r.get("effective_on") or ""),
                str(r.get("reported_on") or ""),
                str(r.get("limit_id") or ""),
            ),
        )
        active.append(winner)
        for r in group:
            if r is not winner:
                superseded.append(r)

    active.sort(
        key=lambda r: (
            str(r.get("scope_id") or ""),
            str(r.get("ad_id") or ""),
            str(r.get("limit_id") or ""),
        )
    )
    return active, excluded_rows, superseded


def load_case_context(request_row: dict[str, Any]) -> dict[str, Any]:
    """Load all SQLite & brief context for a single request with strict as_of cutoff."""
    case_id = str(request_row["case_id"])
    campaign_id = str(request_row["campaign_id"])
    as_of = str(request_row["as_of"])

    brief_index = _build_brief_index()
    brief_entry = brief_index.get(campaign_id)
    brief_filename = brief_entry[0] if brief_entry else None
    campaign_brief = brief_entry[1] if brief_entry else ""

    # 1. Scopes for this case_id
    all_scopes = _fetch_all(
        config.CASE_SCOPES_DB,
        "SELECT * FROM case_scopes WHERE case_id = ? ORDER BY scope_id",
        (case_id,),
    )
    eligible_scopes = [s for s in all_scopes if s.get("eligible") == 1]
    ineligible_scopes = [s for s in all_scopes if s.get("eligible") != 1]
    scope_ids = [s["scope_id"] for s in all_scopes]

    # 2. Ads for this campaign (campaign + peer ads)
    campaign_catalog_ads = _fetch_all(
        config.ADS_DB,
        "SELECT * FROM ads WHERE campaign_id = ? ORDER BY ad_id",
        (campaign_id,),
    )

    # 3. Deliveries for case scopes (filtered by delivery_date <= as_of)
    deliveries: list[dict[str, Any]] = []
    excluded_deliveries: list[dict[str, Any]] = []
    if scope_ids:
        ph = _in_placeholders(scope_ids)
        raw_deliveries = _fetch_all(
            config.DELIVERY_REPORT_DB,
            f"SELECT * FROM delivery_report WHERE scope_id IN ({ph}) ORDER BY delivery_date, delivery_id",
            tuple(scope_ids),
        )
        for d in raw_deliveries:
            if d.get("delivery_date") is not None and d["delivery_date"] <= as_of:
                deliveries.append(d)
            else:
                excluded_deliveries.append(d)

    delivery_ids = [d["delivery_id"] for d in deliveries]

    # Ensure any ad_id seen in deliveries is included in ads lookup
    ads_by_id = {a["ad_id"]: a for a in campaign_catalog_ads}
    delivery_ad_ids = sorted({d["ad_id"] for d in deliveries if d.get("ad_id") not in ads_by_id})
    if delivery_ad_ids:
        ph = _in_placeholders(delivery_ad_ids)
        extra_ads = _fetch_all(
            config.ADS_DB,
            f"SELECT * FROM ads WHERE ad_id IN ({ph}) ORDER BY ad_id",
            tuple(delivery_ad_ids),
        )
        for a in extra_ads:
            ads_by_id[a["ad_id"]] = a

    all_ads = list(ads_by_id.values())
    campaign_ads = [a for a in all_ads if a.get("ad_source") == "campaign"]
    peer_ads = [a for a in all_ads if a.get("ad_source") == "peer"]

    # 4. Signed placement approvals / ad_limits for case scopes
    active_ad_limits: list[dict[str, Any]] = []
    excluded_ad_limits: list[dict[str, Any]] = []
    superseded_ad_limits: list[dict[str, Any]] = []
    if scope_ids:
        ph = _in_placeholders(scope_ids)
        raw_limits = _fetch_all(
            config.AD_LIMITS_DB,
            f"SELECT * FROM ad_limits WHERE scope_id IN ({ph}) ORDER BY effective_on, reported_on, limit_id",
            tuple(scope_ids),
        )
        active_ad_limits, excluded_ad_limits, superseded_ad_limits = _resolve_authoritative_ad_limits(
            raw_limits, as_of
        )

    # 5 & 6. Outcome & secondary reports for case deliveries
    settled_outcomes: list[dict[str, Any]] = []
    pending_outcomes: list[dict[str, Any]] = []
    excluded_outcomes: list[dict[str, Any]] = []
    superseded_outcomes: list[dict[str, Any]] = []

    settled_secondary: list[dict[str, Any]] = []
    pending_secondary: list[dict[str, Any]] = []
    excluded_secondary: list[dict[str, Any]] = []
    superseded_secondary: list[dict[str, Any]] = []

    # 7 & 8. A/B tests and video segment metrics
    ab_tests: list[dict[str, Any]] = []
    excluded_ab_tests: list[dict[str, Any]] = []
    video_segments: list[dict[str, Any]] = []
    excluded_video_segments: list[dict[str, Any]] = []

    if delivery_ids:
        dph = _in_placeholders(delivery_ids)
        raw_outcomes = _fetch_all(
            config.OUTCOME_REPORTS_DB,
            f"SELECT * FROM outcome_reports WHERE delivery_id IN ({dph}) ORDER BY reported_on, report_id",
            tuple(delivery_ids),
        )
        settled_outcomes, pending_outcomes, excluded_outcomes, superseded_outcomes = _resolve_report_snapshots(
            rows=raw_outcomes,
            as_of=as_of,
            key_fields=("delivery_id", "event", "stage"),
            is_settled_fn=lambda r: (
                (r.get("settles_on") is None or r.get("settles_on") <= as_of)
                and r.get("count") is not None
            ),
        )

        raw_secondary = _fetch_all(
            config.SECONDARY_REPORTS_DB,
            f"SELECT * FROM secondary_reports WHERE delivery_id IN ({dph}) ORDER BY reported_on, report_id",
            tuple(delivery_ids),
        )
        settled_secondary, pending_secondary, excluded_secondary, superseded_secondary = _resolve_report_snapshots(
            rows=raw_secondary,
            as_of=as_of,
            key_fields=("delivery_id", "metric", "window_days"),
            is_settled_fn=lambda r: (
                (r.get("settles_on") is None or r.get("settles_on") <= as_of)
                and r.get("numerator") is not None
                and r.get("denominator") is not None
            ),
        )

        comp_rows = _fetch_all(
            config.AB_TESTS_DB,
            f"SELECT DISTINCT comparison_id FROM ab_tests WHERE delivery_id IN ({dph})",
            tuple(delivery_ids),
        )
        comp_ids = [r["comparison_id"] for r in comp_rows]
        if comp_ids:
            cph = _in_placeholders(comp_ids)
            raw_ab = _fetch_all(
                config.AB_TESTS_DB,
                f"SELECT * FROM ab_tests WHERE comparison_id IN ({cph}) ORDER BY comparison_id, arm_id, delivery_id",
                tuple(comp_ids),
            )
            for row in raw_ab:
                if row.get("reported_on") is not None and row["reported_on"] <= as_of:
                    ab_tests.append(row)
                else:
                    excluded_ab_tests.append(row)

        raw_vseg = _fetch_all(
            config.VIDEO_SEGMENT_METRICS_DB,
            f"SELECT * FROM video_segment_metrics WHERE delivery_id IN ({dph}) ORDER BY delivery_id, segment_start_ms",
            tuple(delivery_ids),
        )
        for row in raw_vseg:
            if row.get("reported_on") is not None and row["reported_on"] <= as_of:
                video_segments.append(row)
            else:
                excluded_video_segments.append(row)

    # Peer benchmark context (kept separate from case deliveries/allocations)
    peer_ad_ids = [a["ad_id"] for a in peer_ads]
    peer_deliveries: list[dict[str, Any]] = []
    peer_scopes: list[dict[str, Any]] = []
    peer_outcomes_settled: list[dict[str, Any]] = []
    peer_outcomes_pending: list[dict[str, Any]] = []
    peer_secondary_settled: list[dict[str, Any]] = []
    peer_secondary_pending: list[dict[str, Any]] = []
    peer_video_segments: list[dict[str, Any]] = []

    if peer_ad_ids:
        pph = _in_placeholders(peer_ad_ids)
        peer_deliveries = _fetch_all(
            config.DELIVERY_REPORT_DB,
            f"SELECT * FROM delivery_report WHERE ad_id IN ({pph}) AND delivery_date <= ? ORDER BY delivery_date, delivery_id",
            (*peer_ad_ids, as_of),
        )
        peer_scope_ids = sorted({d["scope_id"] for d in peer_deliveries})
        if peer_scope_ids:
            psph = _in_placeholders(peer_scope_ids)
            peer_scopes = _fetch_all(
                config.CASE_SCOPES_DB,
                f"SELECT * FROM case_scopes WHERE scope_id IN ({psph}) ORDER BY scope_id",
                tuple(peer_scope_ids),
            )
        peer_del_ids = [d["delivery_id"] for d in peer_deliveries]
        if peer_del_ids:
            pdph = _in_placeholders(peer_del_ids)
            raw_po = _fetch_all(
                config.OUTCOME_REPORTS_DB,
                f"SELECT * FROM outcome_reports WHERE delivery_id IN ({pdph}) ORDER BY reported_on, report_id",
                tuple(peer_del_ids),
            )
            peer_outcomes_settled, peer_outcomes_pending, _ = _split_outcome_reports(
                raw_po, as_of
            )
            raw_ps = _fetch_all(
                config.SECONDARY_REPORTS_DB,
                f"SELECT * FROM secondary_reports WHERE delivery_id IN ({pdph}) ORDER BY reported_on, report_id",
                tuple(peer_del_ids),
            )
            peer_secondary_settled, peer_secondary_pending, _ = _split_secondary_reports(
                raw_ps, as_of
            )
            peer_video_segments = _fetch_all(
                config.VIDEO_SEGMENT_METRICS_DB,
                f"SELECT * FROM video_segment_metrics WHERE delivery_id IN ({pdph}) AND reported_on <= ? ORDER BY delivery_id, segment_start_ms",
                (*peer_del_ids, as_of),
            )

    return {
        "case_id": case_id,
        "campaign_id": campaign_id,
        "as_of": as_of,
        "request": dict(request_row),
        "brief_filename": brief_filename,
        "campaign_brief": campaign_brief,
        "scopes": all_scopes,
        "eligible_scopes": eligible_scopes,
        "ineligible_scopes": ineligible_scopes,
        "ads": all_ads,
        "campaign_ads": campaign_ads,
        "peer_ads": peer_ads,
        "deliveries": deliveries,
        "ad_limits": active_ad_limits,
        "outcome_reports": {
            "settled": settled_outcomes,
            "pending": pending_outcomes,
        },
        "secondary_reports": {
            "settled": settled_secondary,
            "pending": pending_secondary,
        },
        "ab_tests": ab_tests,
        "video_segments": video_segments,
        "peer_context": {
            "scopes": peer_scopes,
            "deliveries": peer_deliveries,
            "outcome_reports": {
                "settled": peer_outcomes_settled,
                "pending": peer_outcomes_pending,
            },
            "secondary_reports": {
                "settled": peer_secondary_settled,
                "pending": peer_secondary_pending,
            },
            "video_segments": peer_video_segments,
        },
        "cutoff_exclusions": {
            "deliveries": excluded_deliveries,
            "ad_limits": excluded_ad_limits,
            "outcome_reports": excluded_outcomes,
            "secondary_reports": excluded_secondary,
            "ab_tests": excluded_ab_tests,
            "video_segment_metrics": excluded_video_segments,
        },
        "superseded_records": {
            "ad_limits": superseded_ad_limits,
            "outcome_reports": superseded_outcomes,
            "secondary_reports": superseded_secondary,
        },
    }
