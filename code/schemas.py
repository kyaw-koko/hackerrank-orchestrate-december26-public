"""Pydantic v2 output schemas matching the 8-column output.csv contract."""

from __future__ import annotations

import json
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

OUTPUT_COLUMNS: list[str] = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]

MetricStatus = Literal[
    "confirmed",
    "pending",
    "unavailable",
    "partial_window",
    "projected",
]


def compact_json(data: Any) -> str:
    """Serialize data as compact single-line JSON preserving UTF-8 characters."""
    return json.dumps(data, separators=(",", ":"), ensure_ascii=False)


class ScopeRef(BaseModel):
    """Reference to a delivery scope."""

    scope_id: str


class AllocationItem(BaseModel):
    """Single funded ad/scope allocation in allocations_json."""

    ad_variant_id: str
    scope: ScopeRef
    allocation_usd: float


class MetricDetail(BaseModel):
    """Primary metric entry inside decision_metrics_json."""

    name: str
    value: Optional[float] = None
    unit: str
    status: MetricStatus


class SecondaryMetricDetail(BaseModel):
    """Secondary metric entry with limit check inside decision_metrics_json."""

    name: str
    value: Optional[float] = None
    unit: str
    status: MetricStatus
    operator: str
    limit: float
    meets_limit: Optional[bool] = None


class DecisionMetricItem(BaseModel):
    """Per-(ad, scope) primary and secondary metric record."""

    model_config = ConfigDict(extra="allow")

    ad_variant_id: str
    scope: ScopeRef
    spend_usd: Optional[float] = None
    qualifying_outcomes: Optional[int] = None
    primary: MetricDetail
    secondary: SecondaryMetricDetail

    def to_dict(self) -> dict[str, Any]:
        """Dump preserving nullable metric values while omitting unset optionals."""
        data = self.model_dump()
        if self.spend_usd is None:
            data.pop("spend_usd", None)
        if self.qualifying_outcomes is None:
            data.pop("qualifying_outcomes", None)
        return data


class CreativeRecommendationItem(BaseModel):
    """Creative keep/edit/create recommendation entry."""

    model_config = ConfigDict(extra="allow")

    ad_variant_id: Optional[str] = None
    element: str
    proposed_change: str
    reference: Optional[str] = None
    reason: Optional[str] = None
    source_id: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        """Dump preserving ad_variant_id (including null) while omitting None optionals."""
        data = self.model_dump()
        for opt_key in ("reference", "reason", "source_id"):
            if data.get(opt_key) is None:
                data.pop(opt_key, None)
        return data


class ComparisonItem(BaseModel):
    """Completed ('analyzed') or future ('proposed') A/B comparison entry."""

    model_config = ConfigDict(extra="allow")

    status: Literal["analyzed", "proposed"]
    comparison_id: Optional[str] = None
    arms: list[str]
    varied: list[str]
    held_fixed: list[str]
    finding: Optional[str] = None
    decision_rule: Optional[str] = None
    estimated_cost_usd: Optional[float] = None
    available_for_test_usd: Optional[float] = None
    fits_budget: Optional[bool] = None
    fits_deadline: Optional[bool] = None

    def to_dict(self) -> dict[str, Any]:
        """Dump preserving comparison_id (including null) while omitting None optionals."""
        data = self.model_dump()
        for opt_key in (
            "finding",
            "decision_rule",
            "estimated_cost_usd",
            "available_for_test_usd",
            "fits_budget",
            "fits_deadline",
        ):
            if data.get(opt_key) is None:
                data.pop(opt_key, None)
        return data


class EvidenceRefItem(BaseModel):
    """Source citation entry in evidence_refs_json."""

    source_id: str
    detail: str


class CampaignPlanRow(BaseModel):
    """Full 8-column output.csv row contract for one scored request."""

    case_id: str
    allocations_json: list[AllocationItem] = Field(default_factory=list)
    unallocated_budget_usd: float
    decision_metrics_json: list[DecisionMetricItem] = Field(default_factory=list)
    creative_recommendations_json: list[CreativeRecommendationItem] = Field(
        default_factory=list
    )
    comparisons_json: list[ComparisonItem] = Field(default_factory=list)
    evidence_refs_json: list[EvidenceRefItem] = Field(default_factory=list)
    rationale: str

    def to_csv_row(self) -> dict[str, Any]:
        """Return a dict matching the exact 8-column output.csv schema."""
        return {
            "case_id": self.case_id,
            "allocations_json": compact_json(
                [item.model_dump() for item in self.allocations_json]
            ),
            "unallocated_budget_usd": round(float(self.unallocated_budget_usd), 2),
            "decision_metrics_json": compact_json(
                [item.to_dict() for item in self.decision_metrics_json]
            ),
            "creative_recommendations_json": compact_json(
                [item.to_dict() for item in self.creative_recommendations_json]
            ),
            "comparisons_json": compact_json(
                [item.to_dict() for item in self.comparisons_json]
            ),
            "evidence_refs_json": compact_json(
                [item.model_dump() for item in self.evidence_refs_json]
            ),
            "rationale": self.rationale,
        }
