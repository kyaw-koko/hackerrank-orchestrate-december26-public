"""Centralized configuration, dataset/demo paths, and runtime settings."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

REPO_ROOT: Path = Path(__file__).resolve().parent.parent
CODE_DIR: Path = REPO_ROOT / "code"

# Load environment variables from repo root .env without overriding shell env
load_dotenv(REPO_ROOT / ".env")


def _default_data_dir() -> Path:
    env_dir = os.getenv("DATA_DIR", "").strip()
    if env_dir:
        p = Path(env_dir)
        return p if p.is_absolute() else (REPO_ROOT / p)
    return REPO_ROOT / "examples"


DATASET_DIR: Path = _default_data_dir()
CASE_SCOPES_DB: Path = DATASET_DIR / "case_scopes.sqlite"
AD_LIMITS_DB: Path = DATASET_DIR / "ad_limits.sqlite"
ADS_DB: Path = DATASET_DIR / "ads.sqlite"
DELIVERY_REPORT_DB: Path = DATASET_DIR / "delivery_report.sqlite"
OUTCOME_REPORTS_DB: Path = DATASET_DIR / "outcome_reports.sqlite"
SECONDARY_REPORTS_DB: Path = DATASET_DIR / "secondary_reports.sqlite"
AB_TESTS_DB: Path = DATASET_DIR / "ab_tests.sqlite"
VIDEO_SEGMENT_METRICS_DB: Path = DATASET_DIR / "video_segment_metrics.sqlite"
SQLITE_DBS: dict[str, Path] = {}
CAMPAIGN_BRIEFS_DIR: Path = DATASET_DIR / "campaign_briefs"
MEDIA_DIR: Path = DATASET_DIR / "media"
SAMPLE_REQUESTS_CSV: Path = DATASET_DIR / "sample_requests.csv"
SAMPLE_OUTPUT_CSV: Path = DATASET_DIR / "sample_output.csv"
SCORED_REQUESTS_CSV: Path = DATASET_DIR / "marketing_requests.csv"


def configure_data_dir(data_dir: Path) -> None:
    """Point all SQLite, brief, media, and request CSV paths at a given data directory."""
    global DATASET_DIR, CASE_SCOPES_DB, AD_LIMITS_DB, ADS_DB, DELIVERY_REPORT_DB
    global OUTCOME_REPORTS_DB, SECONDARY_REPORTS_DB, AB_TESTS_DB, VIDEO_SEGMENT_METRICS_DB
    global SQLITE_DBS, CAMPAIGN_BRIEFS_DIR, MEDIA_DIR, SAMPLE_REQUESTS_CSV, SAMPLE_OUTPUT_CSV, SCORED_REQUESTS_CSV

    DATASET_DIR = data_dir
    CASE_SCOPES_DB = DATASET_DIR / "case_scopes.sqlite"
    AD_LIMITS_DB = DATASET_DIR / "ad_limits.sqlite"
    ADS_DB = DATASET_DIR / "ads.sqlite"
    DELIVERY_REPORT_DB = DATASET_DIR / "delivery_report.sqlite"
    OUTCOME_REPORTS_DB = DATASET_DIR / "outcome_reports.sqlite"
    SECONDARY_REPORTS_DB = DATASET_DIR / "secondary_reports.sqlite"
    AB_TESTS_DB = DATASET_DIR / "ab_tests.sqlite"
    VIDEO_SEGMENT_METRICS_DB = DATASET_DIR / "video_segment_metrics.sqlite"

    SQLITE_DBS = {
        "case_scopes": CASE_SCOPES_DB,
        "ad_limits": AD_LIMITS_DB,
        "ads": ADS_DB,
        "delivery_report": DELIVERY_REPORT_DB,
        "outcome_reports": OUTCOME_REPORTS_DB,
        "secondary_reports": SECONDARY_REPORTS_DB,
        "ab_tests": AB_TESTS_DB,
        "video_segment_metrics": VIDEO_SEGMENT_METRICS_DB,
    }

    CAMPAIGN_BRIEFS_DIR = DATASET_DIR / "campaign_briefs"
    MEDIA_DIR = DATASET_DIR / "media"
    if (DATASET_DIR / "sample_marketing_requests.csv").is_file():
        SAMPLE_REQUESTS_CSV = DATASET_DIR / "sample_marketing_requests.csv"
    else:
        SAMPLE_REQUESTS_CSV = DATASET_DIR / "sample_requests.csv"
    SAMPLE_OUTPUT_CSV = DATASET_DIR / "sample_output.csv"
    if (DATASET_DIR / "marketing_requests.csv").is_file():
        SCORED_REQUESTS_CSV = DATASET_DIR / "marketing_requests.csv"
    else:
        SCORED_REQUESTS_CSV = SAMPLE_REQUESTS_CSV


configure_data_dir(DATASET_DIR)

# Output and working directories (outside data directory)
OUTPUT_CSV: Path = REPO_ROOT / "output.csv"
TRACES_DIR: Path = CODE_DIR / "traces"
CACHE_DIR: Path = CODE_DIR / "cache"
CHECKPOINTS_DIR: Path = REPO_ROOT / "checkpoints"

# Gemini API, fallback chain & concurrency settings
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
GEMINI_TEXT_MODEL: str = os.getenv("GEMINI_TEXT_MODEL", "gemini-3.5-flash-lite")
GEMINI_MEDIA_MODEL: str = os.getenv("GEMINI_MEDIA_MODEL", "gemini-3.5-flash-lite")
GEMINI_FALLBACK_MODELS: list[str] = [
    m.strip()
    for m in os.getenv("GEMINI_FALLBACK_MODELS", "gemini-3.1-flash-lite,gemini-2.5-flash").split(",")
    if m.strip()
]

# Optional OpenAI-compatible secondary fallback endpoint
OPENAI_FALLBACK_BASE_URL: str = os.getenv("OPENAI_FALLBACK_BASE_URL", "").strip()
OPENAI_FALLBACK_API_KEY: str = os.getenv("OPENAI_FALLBACK_API_KEY", "").strip()
OPENAI_FALLBACK_MODEL: str = os.getenv("OPENAI_FALLBACK_MODEL", "").strip()

MAX_WORKERS: int = int(os.getenv("MAX_WORKERS", "4"))
MAX_RETRIES: int = int(os.getenv("MAX_RETRIES", "5"))
