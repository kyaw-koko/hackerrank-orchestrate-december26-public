# Campaign Allocation Agent (`code/`)

Core implementation for the **Marketing Campaign Budget Allocation AI Agent** ("Model Describes, Deterministic Code Decides"). See the root [README.md](../README.md) for the full architecture diagram, golden batch ablation (`24.3% -> 94.6%`), and competition benchmarks.

## Module Breakdown

- **`data_tools.py`**: Read-only SQLite URI (`mode=ro`) loader across 8 normalized tables, markdown campaign-brief indexer, and strict `as_of` cutoff splitter (`settled` vs `pending` vs `excluded_future`).
- **`metrics_and_guardrails.py`**: Deterministic primary/secondary KPI aggregation (`None` preserved for pending/zero-denominator metrics), chronological `ad_limits` resolver, greedy efficiency planner (`build_deterministic_allocation_plan`), and the **5-Trigger Verify-and-Repair Gate** (`validate_and_repair_output`).
- **`media_cache.py`**: Pillow + OpenCV keyframe extractor aligned to `video_segment_metrics.sqlite` windows with thread-safe atomic JSON caching (`code/cache/media_analysis.json`).
- **`llm_client.py` & `utils_retry.py`**: Resilient LLM wrapper with exponential backoff, RPM pacing, and automatic HTTP 429 multi-model Gemini + OpenAI-compatible fallback.
- **`agent.py` & `prompts.py`**: Single-agent synthesis loop with up to 2 targeted self-repair retries and atomic JSON checkpoints (`code/traces/<case_id>.json`).
- **`main.py` & `io_writer.py`**: CLI runner (`--demo`, `--data-dir`, `--sample`, `--resume`, `--text-model`, `--fallback-models`, `--workers`) and strict UTF-8 + LF compact-JSON CSV writer.
- **`evaluation/main.py`**: Sample benchmark evaluator (`--sample-benchmark`) and full scored trace auditor (`--scored`).

## Commands

Run the self-contained 3-campaign demo (`examples/sample_requests.csv`):

```bash
python code/main.py --demo --resume --workers 2
```

Run against a custom data directory:

```bash
python code/main.py --data-dir examples --strategy B --reuse-media-cache --resume --workers 4
python code/evaluation/main.py --scored
```

Run the unit & integration tests from the repository root:

```bash
pytest -v
```
