# Marketing Campaign Budget Allocation AI Agent

An evidence-grounded **AI / Backend Agent** for multi-market marketing budget allocation under strict financial, temporal (`as_of`), and secondary SLA guardrails — originally built for **HackerRank Orchestrate December 2026 ("Are the Campaigns Working?")** and hardened into a production-resilient portfolio project.

> **Competition Result:** Ranked **#654 / 4,448 global participants (Top ~15%)** — `69.0 / 100` overall, `21.9 / 30` technical AI architecture interview, `7.6 / 10` engineering workflow.

---

## Overview & Problem Statement

In multi-channel marketing operations, automated planners routinely fail in three production scenarios:
1. **Delayed / Incomplete Market Settlements**: Funding an ad whose conversion or 7-day uninstall/churn report is still `pending` after the `as_of` decision cutoff — or coercing `null` denominators into `0%`.
2. **Ineligible Audience & Cap Confusion**: Treating historical `delivery_report.spend_usd` as remaining budget, ignoring chronological `ad_limits` overrides, or funding ads in ineligible regions/age bands (`eligible == 0`).
3. **Rationale–Allocation Drift**: An LLM generating a valid-sounding prose explanation that contradicts the actual dollar allocations or cites unverified numbers from an adversarial prompt.

This system enforces a clean architectural boundary — **"Model Describes, Deterministic Code Decides"** — combining read-only SQLite retrieval, pre-cached multimodal creative inspection, single-agent LLM synthesis, and a deterministic **5-Trigger Verify-and-Repair Loop**.

---

## System Architecture

```mermaid
flowchart LR
    Req["Request CSV + Campaign Briefs"] --> Orch["Single Agent Orchestrator (code/agent.py)"]

    subgraph Tools["1. Retrieval & Analysis Tools"]
        T1["Brief & Scope Parser<br/>(code/data_tools.py)"]
        T2["Performance Query Aggregator<br/>(as_of cutoff, caps, SLA ratios)"]
        T3["Multimodal Creative Inspector<br/>(code/media_cache.py + OpenCV)"]
    end

    Orch --> T1
    Orch --> T2
    Orch --> T3

    T1 --> Syn["2. LLM Evidence Synthesis<br/>(code/llm_client.py: Gemini + 429 Fallback)"]
    T2 --> Syn
    T3 --> Syn

    Syn --> Guard["3. Deterministic Guardrails &<br/>5-Trigger Repair Loop<br/>(code/metrics_and_guardrails.py)"]

    Guard -->|"Violations <= 2 retries"| Repair["Targeted Self-Repair Prompt"]
    Repair --> Syn
    Guard -->|"Clean / Clamped Fallback"| Out["UTF-8 LF output.csv +<br/>JSON Checkpoints (--resume)"]
```

### Why a Constrained Single-Agent Loop Beats Multi-Agent Chains
- **Deterministic Math Outside the Prompt**: All `cost_per_outcome`, `net_value`, secondary ratios (`sum(numerator) / sum(denominator)`), chronological `ad_limits`, and greedy shared-scope allocations are computed in Python (`metrics_and_guardrails.py`) before the LLM generates a single token.
- **Lower Latency & Token Cost**: A single-agent synthesis pass averages ~1.01 calls/request (vs. 4–6 inter-agent handoffs in planner/critic/executor chains), keeping a 500-request batch at `~3.58M` tokens (`~$0.47` est. USD).
- **Zero Financial Hallucinations**: Even if the LLM drifts on an allocation cap or contradicts its own allocations in `rationale`, the 5-Trigger Repair Gate catches and repairs it deterministically.

### The 5-Trigger Verify-and-Repair Loop
1. **Eligibility Gate**: Removes any allocation to `eligible != 1` scopes.
2. **Settlement & `as_of` Cutoff Gate**: Blocks funding on pending/unsettled metrics (`reported_on <= as_of` and settled by `as_of`) and preserves `value: null`, `status: "pending"`, `meets_limit: null`.
3. **Cap & Secondary SLA Protection**: Enforces per-pair `ad_limits`, shared `scope.max_spend_usd` across multiple ads in one scope, `remaining_capacity`, and rejects ads failing `secondary_limit_pct`.
4. **Budget & Rollout Reconciliation**: Clamps total spend `<= budget_usd` and enforces `unallocated_budget_usd = round(budget_usd - sum(allocations), 2)` (never subtracting proposed A/B test budgets).
5. **Rationale–Allocation Consistency Check**: Detects contradictions between prose `rationale` and repaired `allocations_json` (e.g., claiming a removed ad was funded) and triggers targeted LLM self-repair.

---

## Verified Engineering Benchmarks

### Golden Batch Ablation (37 Worked Sample Requests)

| Metric | Baseline (`Strategy B v1`) | Hardened (`Strategy B v2` + 5-Trigger Repair) | Delta |
| --- | ---: | ---: | ---: |
| **Allocations within `$1`** | `24.3%` (`9/37`) | **`94.6%` (`35/37`)** | **`+70.3 pts`** |
| **Funded `(scope, ad)` set exact** | `37.8%` (`14/37`) | **`94.6%` (`35/37`)** | **`+56.8 pts`** |
| **Unallocated budget within `$1`** | `40.5%` (`15/37`) | **`100.0%` (`37/37`)** | **`+59.5 pts`** |
| **Decision metric status & value accuracy** | `32.2%` | **`100.0%`** | **`+67.8 pts`** |
| **Creative recommendations match** | `21.6%` (`8/37`) | **`86.5%` (`32/37`)** | **`+64.9 pts`** |
| **A/B comparisons match** | `86.5%` (`32/37`) | **`94.6%` (`35/37`)** | **`+8.1 pts`** |
| **Avg `evidence_refs` citation recall** | `15.1%` | **`96.5%`** | **`+81.4 pts`** |
| **Guardrail compliance** | `83.8%` (`31/37`) | **`100.0%` (`37/37`)** | **`+16.2 pts`** |

### Full-Scale Validation (500 Scored Requests)
- **Evaluator Audit (`code/evaluation/main.py --scored`)**: **`500 / 500 PASS (100.0%)`** across Evidence, Reasoning, and Decision (`5/500` LLM self-repair triggers resolved cleanly to `0` final violations).
- **Multimodal Caching**: Pre-analyzing all `88` unique creative assets (`60` images + `28` OpenCV keyframe-sampled videos) in `media_analysis.json` eliminated redundant VLM calls across the 500-request batch (`286,284` prebuild tokens, `~$0.035` est. USD).
- **Scored Run Totals**: `506` synthesis calls across `500` requests (`3,582,568` tokens, `7,165` avg tokens/request, `~$0.47` est. USD at Flash-Lite list rates).

---

## Lessons Learned & Post-Competition Upgrades

During the live 500-row competition run, the pipeline processed **`455 / 500`** requests cleanly before hitting Google's Free Tier **500 requests/day** limit on `gemini-3.5-flash-lite`, requiring manual intervention to finish the final `45` rows on `gemini-3.1-flash-lite`.

Post-competition, the LLM transport layer was refactored into [`code/llm_client.py`](code/llm_client.py) to solve this permanently:
- **Automatic HTTP 429 / Quota Model Fallback**: Catches `429 RESOURCE_EXHAUSTED` / daily-quota errors and seamlessly fails over across `GEMINI_FALLBACK_MODELS` (`gemini-3.5-flash-lite` -> `gemini-3.1-flash-lite` -> `gemini-2.5-flash`) and an optional **OpenAI-compatible fallback endpoint** (`OPENAI_FALLBACK_BASE_URL`), with exponential backoff + server `retryDelay` pacing.
- **First-Class JSON Checkpointing & `--resume`**: Every completed case is atomically persisted under `code/traces/<case_id>.json`; passing `--resume` validates existing checkpoints against Pydantic schemas and deterministic guardrails, resuming interrupted batches with zero duplicate API calls.
- **Self-Contained `examples/` Demo Dataset**: Added 3 synthetic client campaigns (`BrewFlow`, `HomeSafe`, `PulseDocs`) with all 8 SQLite databases, briefs, and generated creative assets so anyone can clone and run the full pipeline without private contest data.

### Post-Competition v2 Hardening (Addressing Official Judge Review)

Following the official HackerRank Orchestrate evaluation (`69.0 / 100`, Rank `#654 / 4,448`, Code Zip `19.5 / 30`), every technical gap identified in the judge review was resolved directly in production code:
- **Duplicate Placement Aggregation & Exact Secondary SLA Enforcement (`code/metrics_and_guardrails.py`)**: `validate_and_repair_output` now groups and sums `allocations_json` by `(scope_id, ad_variant_id)` and `scope_id` before evaluating `ad_limits` or shared `scope.max_spend_usd`, eliminating multi-entry cap bypasses; `compute_deterministic_metrics` evaluates secondary SLA limits with exact `Fraction` ratios (preventing rounding-induced SLA slips) and blocks/repairs every non-passing or unverified secondary placement.
- **Authoritative Snapshot & Approval Resolution (`code/data_tools.py`)**: Superseded provisional/pending report snapshots and historical `ad_limits` rows are replaced by authoritative settled reports and signed active placement approvals before KPI aggregation, booking forecasts, and cap enforcement.
- **Model-Interface Schema & Crash-Proof Recovery (`code/llm_client.py`, `code/agent.py`)**: Gemini calls enforce `response_mime_type="application/json"` with `response_schema=CampaignPlanRow`; JSON parsing and nested Pydantic validation run inside the retry/repair loop, falling back deterministically to a schema-valid zero-allocation safe plan (`allocations_json: []`, `unallocated_budget_usd: budget_usd`) if recovery fails so one bad response never aborts a batch.
- **Decoupled Independent Evaluation (`code/evaluation/main.py`)**: Removed runtime guardrail coupling, scored missing/empty predictions explicitly as `FAIL`, and independently verified that cited `evidence_refs_json` support stated comparisons (engagement comparability) and creative recommendations (preserved approved attributes).

---

## Repository Structure

> For deep implementation details on data semantics, cutoff invariants, and fallback mechanics, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

```text
├── code/
│   ├── agent.py                   # Single-agent orchestration, verify-and-repair loop, checkpointing
│   ├── config.py                  # Paths, DATA_DIR / --demo switching, fallback model config
│   ├── data_tools.py              # Read-only SQLite URI queries, brief parser, as_of cutoff splitting
│   ├── io_writer.py               # UTF-8 + LF compact-JSON CSV writer
│   ├── llm_client.py              # Gemini + 429 multi-model & OpenAI-compatible fallback wrapper
│   ├── main.py                    # CLI entry point (--demo, --resume, --strategy, --workers)
│   ├── media_cache.py             # Image + OpenCV video keyframe VLM analyzer & atomic JSON cache
│   ├── metrics_and_guardrails.py  # Deterministic KPI math, greedy planner, 5-trigger repair gate
│   ├── prompts.py                 # Strategy A/B prompt templates & targeted repair prompt
│   ├── schemas.py                 # Pydantic v2 output contract
│   ├── utils_retry.py             # Exponential backoff, RPM pacer, thread-safe UsageTracker
│   ├── requirements.txt
│   └── evaluation/
│       ├── main.py                # Sample diff & full-batch audit generator
│       ├── evaluation.md          # 500/500 scored audit summary
│       └── usage_report.md        # Token & estimated USD cost report
├── docs/
│   └── ARCHITECTURE.md            # Deep-dive system design & domain invariants
├── examples/                      # Self-contained 3-campaign synthetic dataset (SQLite + briefs + images)
├── tests/                         # Offline pytest suite (guardrails, repair loop, 429 fallback, resume)
├── pyproject.toml
└── .env.example
```

---

## Quickstart & Demo

### 1. Setup Environment

```bash
git clone git clone https://github.com/kyaw-koko/hackerrank-orchestrate-december26-public.git
cd hackerrank-orchestrate-december26-public
cd hackerrank-orchestrate-december26

python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r code/requirements.txt
cp .env.example .env
# Add your GEMINI_API_KEY in .env (and optional fallback settings)
```

### 2. Run the Offline Test Suite

```bash
pytest -v
```

Covers deterministic budget/cap clamping, delayed settlement blocking, rationale-vs-allocation mismatch repair, automatic 429 multi-model fallback, `--resume` checkpoint recovery, and end-to-end validation on `examples/`.

### 3. Run the Self-Contained Demo (`examples/sample_requests.csv`)

```bash
# Pre-analyze synthetic creative images & run all 3 demo campaigns
python code/main.py --demo --prebuild-media-cache
python code/main.py --demo --resume --workers 2
```

Outputs are written to `examples/demo_output.csv` (UTF-8, LF line endings, compact single-line JSON) and per-case checkpoints under `code/traces/`.
