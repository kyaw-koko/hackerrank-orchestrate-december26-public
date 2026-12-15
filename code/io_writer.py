"""Strict UTF-8 + LF CSV writer matching the 8-column output.csv contract."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from code.schemas import OUTPUT_COLUMNS, CampaignPlanRow


def write_output_csv(rows: list[dict[str, Any]], output_path: Path) -> Path:
    """Write rows to output_path with UTF-8 encoding, LF line endings, and exact 8 columns."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    serialized_rows: list[dict[str, Any]] = []

    for row in rows:
        if all(
            isinstance(row.get(col), str)
            for col in OUTPUT_COLUMNS
            if col.endswith("_json")
        ):
            serialized_rows.append({col: row[col] for col in OUTPUT_COLUMNS})
        else:
            plan = CampaignPlanRow.model_validate(row)
            serialized_rows.append(plan.to_csv_row())

    with output_path.open("w", encoding="utf-8", newline="\n") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=OUTPUT_COLUMNS,
            lineterminator="\n",
            extrasaction="ignore",
        )
        writer.writeheader()
        for r in serialized_rows:
            writer.writerow(r)

    return output_path
