# System Architecture & Engineering Design

## 1. Core Design Principle: "Model Describes, Deterministic Code Decides"

Marketing budget allocation requires strict arithmetic precision, temporal cutoff discipline (`as_of`), and hard financial/SLA constraint satisfaction. Relying solely on an LLM to perform multi-table joins, rate arithmetic, and cap reconciliation introduces silent failures (e.g., treating historical spend as remaining budget, funding pending markets, or coercing `null` denominators to `0%`).

This architecture splits responsibilities cleanly across three layers:

| Layer | Modules | Responsibility |
| --- | --- | --- |
| **1. Retrieval & Analysis Tools** | `code/data_tools.py`, `code/media_cache.py` | Read-only SQLite URI (`mode=ro`) queries across 8 normalized tables, markdown campaign-brief indexing, strict `as_of` cutoff splitting (`settled` vs `pending` vs `excluded_future`), peer context isolation, and Pillow/OpenCV keyframe multimodal caching. |
| **2. LLM Evidence Synthesis** | `code/agent.py`, `code/prompts.py`, `code/llm_client.py` | Synthesizes brief constraints, creative details (`MM:SS–MM:SS` video hooks, image copy), completed vs. proposed A/B comparisons, citations, and rationale — backed by automatic HTTP `429` multi-model fallback and atomic JSON checkpoints. |
| **3. Deterministic Guardrails & 5-Trigger Repair Loop** | `code/metrics_and_guardrails.py`, `code/schemas.py` | Precomputes KPIs (`cost_per_outcome`, `net_value`, secondary ratios), greedy shared-scope allocations, and validates/repairs every LLM output across 5 deterministic triggers before Pydantic serialization. |

---

## 2. Data Model & Temporal Cutoff Semantics

All structured inputs live across 8 read-only SQLite tables + markdown campaign briefs:
- **Campaigns & Scopes**: `campaign_briefs/*.md`, `case_scopes.sqlite` (eligibility flag `eligible`, geographic/audience/channel dimensions, shared `max_spend_usd`).
- **Creatives & Media**: `ads.sqlite` (`campaign` vs. `peer` source isolation), `media/` (`.jpg` stills and `.mp4` videos), `video_segment_metrics.sqlite` (timestamp windows and CTA clicks).
- **Performance & Limits**: `delivery_report.sqlite`, `outcome_reports.sqlite`, `secondary_reports.sqlite`, `ad_limits.sqlite`, `ab_tests.sqlite`.

### Key Domain Invariants Enforced in Python
1. **Settlement Semantics**: Settled reports satisfy `reported_on <= as_of` and `(settles_on IS NULL OR settles_on <= as_of)` with non-null counts; pending reports (`settles_on > as_of` or `NULL` numerator/count) preserve `value: null`, `status: "pending"`, `meets_limit: null` and block funding.
2. **Chronological `ad_limits` Overrides**: A `(scope_id, ad_id)` pair can have sequential limit updates; only the latest active row with `reported_on <= as_of AND effective_on <= as_of` applies.
3. **New-Allocation Caps & Shared Scope Budgets**: `scope.max_spend_usd` and `ad_limit.max_spend_usd` represent maximum **new** spend for the current decision (historical `delivery_report.spend_usd` is never subtracted), and multiple ads within a single `scope_id` share that scope's `max_spend_usd`.
4. **Value-Per-Dollar Efficiency Ranking**: Under `net_value`, greedy budget allocation ranks by `net_value_usd / spend_usd` (marginal return per dollar) rather than raw historical totals from unequal spend baselines.

---

## 3. The 5-Trigger Verify-and-Repair Loop

Every LLM JSON candidate passes through `validate_and_repair_output` (with up to 2 targeted LLM self-repair retries before deterministic clamping):

1. **Eligibility Gate**: Drops allocations to any scope where `eligible != 1`.
2. **Settlement & `as_of` Gate**: Drops allocations to `(scope_id, ad_id)` pairs lacking settled primary and secondary evidence by `as_of`.
3. **Secondary SLA & Cap Clamping**: Rejects variants failing `secondary_limit_pct` and clamps allocations to per-pair `effective_max_spend_usd`, shared `scope.max_spend_usd`, and `remaining_capacity`.
4. **Budget & `null` Reconciliation**: Clamps total spend `<= budget_usd`, enforces `unallocated_budget_usd = round(budget_usd - sum(allocations), 2)` (excluding proposed test costs), and restores `null`/`pending` on unsettled metrics.
5. **Rationale–Allocation Consistency Check**: Flags contradictions between `rationale` prose and repaired `allocations_json` (e.g., claiming spend on a removed ad or claiming `$0` spend when allocations are positive) and triggers LLM self-repair so explanations stay aligned with final numbers.

---

## 4. Production Resilience (429 Fallback & Checkpointing)

- **Multi-Model Failover (`code/llm_client.py`)**: Wraps `google-genai` calls with thread-safe RPM pacing, exponential backoff + server `retryDelay` parsing (`code/utils_retry.py`), automatic failover across `GEMINI_FALLBACK_MODELS`, and an optional OpenAI-compatible `/chat/completions` fallback endpoint.
- **First-Class Checkpointing (`--resume`)**: Each request writes an atomic JSON checkpoint under `code/traces/<case_id>.json`. Running with `--resume` validates existing checkpoints against `CampaignPlanRow` and `validate_and_repair_output` and skips re-invoking the LLM for completed requests.
- **Multimodal Caching (`code/media_cache.py`)**: Extracts OpenCV keyframes aligned to `video_segment_metrics.sqlite` windows for `.mp4` assets and encodes `.jpg` stills via Pillow, persisting structured analyses atomically to `code/cache/media_analysis.json` to eliminate redundant VLM calls across batches.

---

## 5. Benchmarks & Validation Summary

- **Golden Batch Ablation (37 worked requests)**:
  - Allocations within `$1`: **`24.3% -> 94.6%`** (`9/37 -> 35/37`)
  - Exact funded `(scope, ad)` set: **`37.8% -> 94.6%`** (`14/37 -> 35/37`)
  - Unallocated budget within `$1`: **`40.5% -> 100.0%`** (`15/37 -> 37/37`)
  - Decision metric status & value accuracy: **`32.2% -> 100.0%`**
  - Evidence citation recall: **`15.1% -> 96.5%`**
- **500-Request Evaluation Audit**: **`500 / 500 PASS (100.0%)`** across Evidence, Reasoning, and Decision (`code/evaluation/evaluation.md`), averaging `~1.01` synthesis calls/request (`3,582,568` tokens, `~$0.47` est. USD) + `88` cached media assets (`286,284` tokens, `~$0.035` est. USD).

---

## 6. Post-Competition v2 Hardening (Addressing Official Judge Review)

To close every gap flagged in the official HackerRank Orchestrate review (`69.0/100`, Code Zip `19.5/30`), v2 adds four production hardening guarantees:

1. **Pre-Cap Aggregation & Exact Secondary SLA Gate (`code/metrics_and_guardrails.py`)**: `validate_and_repair_output` aggregates repeated entries by `(scope_id, ad_variant_id)` and `scope_id` prior to per-pair `effective_max_spend_usd` and shared `scope.max_spend_usd` clamping, and evaluates `secondary_limit_pct` using exact `Fraction` ratios with strict `meets_secondary_limit is True` enforcement.
2. **Authoritative Snapshot & Approval Resolution (`code/data_tools.py`)**: `_resolve_report_snapshots` and `_resolve_authoritative_ad_limits` supersede provisional/older snapshots and unsigned/superseded approvals before downstream metric calculation or prompting.
3. **Structured Output Interface & Crash-Proof Per-Case Fallback (`code/llm_client.py`, `code/agent.py`)**: Enforces `response_mime_type="application/json"` + `response_schema=CampaignPlanRow` at the Gemini API layer, executes JSON parsing and nested Pydantic validation inside the repair loop, and guarantees a schema-valid zero-spend fallback (`allocations_json: []`, `unallocated_budget_usd: budget_usd`) on unrecoverable responses.
4. **Decoupled Evaluation & Citation Support Auditing (`code/evaluation/main.py`)**: Audits predictions independently of `code.metrics_and_guardrails`, scores missing/empty rows explicitly as failures, and verifies engagement comparability and preserved approved attributes across cited `evidence_refs_json`.
