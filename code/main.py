"""CLI entry point for running the campaign budget allocation agent."""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from code import config
from code.agent import run_case
from code.data_tools import load_case_context, load_requests
from code.io_writer import write_output_csv
from code.media_cache import prebuild_all_media_cache
from code.metrics_and_guardrails import (
    compute_deterministic_metrics,
    validate_and_repair_output,
)
from code.schemas import CampaignPlanRow
from code.utils_retry import UsageTracker


def _try_resume_case(
    request_row: dict[str, Any],
    checkpoint_dir: Optional[Path] = None,
) -> Optional[dict[str, Any]]:
    """Reuse an existing JSON checkpoint if present and valid against schema + guardrails."""
    case_id = str(request_row["case_id"])
    base_dir = checkpoint_dir or config.TRACES_DIR
    trace_path = base_dir / f"{case_id}.json"
    if not trace_path.is_file():
        return None
    try:
        trace_data = json.loads(trace_path.read_text(encoding="utf-8"))
        out = trace_data.get("output")
        if not isinstance(out, dict):
            return None
        ctx = load_case_context(request_row)
        det_summary = compute_deterministic_metrics(ctx)
        is_valid, _, _ = validate_and_repair_output(ctx, det_summary, out)
        if not is_valid:
            return None
        plan = CampaignPlanRow.model_validate(out)
        return {
            "case_id": case_id,
            "output": out,
            "csv_row": plan.to_csv_row(),
            "trace_path": str(trace_path),
            "usage": trace_data.get("usage", {}),
            "resumed": True,
        }
    except Exception:
        return None


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Run the Marketing Campaign Budget Allocation AI Agent."
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run against the self-contained examples/ synthetic dataset (3 client campaigns).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Override input data directory (defaults to examples/).",
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Run against sample_marketing_requests.csv / sample_requests.csv.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output CSV path (defaults to output.csv, or examples/demo_output.csv with --demo).",
    )
    parser.add_argument(
        "--case-id",
        action="append",
        default=[],
        help="Filter to specific case_id(s); repeatable or comma-separated.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process only the first N matching requests.",
    )
    parser.add_argument(
        "--reuse-media-cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Reuse existing media_analysis.json cache entries (default: True).",
    )
    parser.add_argument(
        "--prebuild-media-cache",
        action="store_true",
        help="Pre-analyze all unique media files in the active data directory and save cache.",
    )
    parser.add_argument(
        "--strategy",
        choices=["A", "B"],
        default="B",
        help="Prompt strategy: A (baseline) or B (enhanced + deterministic guardrails, default).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=config.MAX_WORKERS,
        help=f"Max concurrent worker threads (default: {config.MAX_WORKERS}).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from valid existing per-case JSON checkpoints without duplicate API calls.",
    )
    parser.add_argument(
        "--text-model",
        type=str,
        default=None,
        help="Override GEMINI_TEXT_MODEL for this run.",
    )
    parser.add_argument(
        "--fallback-models",
        type=str,
        default=None,
        help="Comma-separated fallback models for automatic HTTP 429 failover.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    """Main CLI execution entry point."""
    args = parse_args(argv)
    if args.demo:
        config.configure_data_dir(config.REPO_ROOT / "examples")
    elif args.data_dir is not None:
        resolved = args.data_dir if args.data_dir.is_absolute() else (config.REPO_ROOT / args.data_dir)
        config.configure_data_dir(resolved)

    if args.text_model:
        config.GEMINI_TEXT_MODEL = args.text_model
    fallback_models = (
        [m.strip() for m in args.fallback_models.split(",") if m.strip()]
        if args.fallback_models is not None
        else config.GEMINI_FALLBACK_MODELS
    )

    usage_tracker = UsageTracker()
    run_start = time.monotonic()

    if args.prebuild_media_cache:
        cache = prebuild_all_media_cache(
            reuse_cache=args.reuse_media_cache,
            usage_tracker=usage_tracker,
        )
        prebuild_elapsed = round(time.monotonic() - run_start, 2)
        config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
        (config.CACHE_DIR / "media_prebuild_usage.json").write_text(
            json.dumps(
                {
                    "cached_files": len(cache),
                    "runtime_seconds": prebuild_elapsed,
                    "usage": usage_tracker.summary(),
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        print(
            f"Prebuilt media cache: {len(cache)} media files cached at "
            f"{config.CACHE_DIR / 'media_analysis.json'}"
        )
        if not args.sample and not args.demo and not args.case_id and args.limit is None and args.output is None:
            print("Usage summary:", json.dumps(usage_tracker.summary()))
            return 0

    requests = load_requests(sample=(args.sample or args.demo))

    if args.case_id:
        wanted: set[str] = set()
        for item in args.case_id:
            for part in item.split(","):
                if part.strip():
                    wanted.add(part.strip())
        requests = [r for r in requests if r["case_id"] in wanted]

    if args.limit is not None:
        requests = requests[: max(0, args.limit)]

    if args.output is not None:
        output_path = args.output
    elif args.demo:
        output_path = config.REPO_ROOT / "examples" / "demo_output.csv"
    elif args.sample:
        output_path = config.CACHE_DIR / "sample_pred_output.csv"
    else:
        output_path = config.OUTPUT_CSV

    results_by_case: dict[str, dict[str, Any]] = {}

    def _process(req: dict[str, Any]) -> dict[str, Any]:
        if args.resume:
            resumed = _try_resume_case(req)
            if resumed is not None:
                return resumed
        return run_case(
            request_row=req,
            strategy=args.strategy,
            reuse_media_cache=args.reuse_media_cache,
            usage_tracker=usage_tracker,
            fallback_models=fallback_models,
        )

    workers = max(1, int(args.workers))
    total_reqs = len(requests)
    if workers == 1 or total_reqs <= 1:
        for idx, req in enumerate(requests, 1):
            res = _process(req)
            results_by_case[res["case_id"]] = res
            if total_reqs >= 25 and idx % 25 == 0:
                print(f"Progress: {idx}/{total_reqs} cases completed", flush=True)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_process, req): req["case_id"] for req in requests}
            completed = 0
            for fut in as_completed(futures):
                res = fut.result()
                results_by_case[res["case_id"]] = res
                completed += 1
                if total_reqs >= 25 and (completed % 25 == 0 or completed == total_reqs):
                    print(f"Progress: {completed}/{total_reqs} cases completed", flush=True)

    resumed_count = sum(1 for r in results_by_case.values() if r.get("resumed"))
    ordered_csv_rows = [results_by_case[r["case_id"]]["csv_row"] for r in requests]
    write_output_csv(ordered_csv_rows, output_path)

    runtime_seconds = round(time.monotonic() - run_start, 2)
    run_summary = usage_tracker.summary()
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    usage_out_path = config.CACHE_DIR / "last_run_usage.json"
    with usage_out_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(
            json.dumps(
                {
                    "demo": args.demo,
                    "sample": args.sample,
                    "strategy": args.strategy,
                    "num_requests": len(requests),
                    "resumed_checkpoints": resumed_count,
                    "runtime_seconds": runtime_seconds,
                    "output_path": str(output_path),
                    "usage": run_summary,
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n"
        )

    print(
        f"Wrote {len(ordered_csv_rows)} rows to {output_path} "
        f"(resumed={resumed_count}/{len(requests)}) | "
        f"calls={run_summary['total_calls']} "
        f"tokens={run_summary['total_tokens']} "
        f"est_cost_usd=${run_summary['estimated_total_cost_usd']} "
        f"runtime_s={runtime_seconds}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
