# Token Usage and Cost Report

- **Requests in scored run**: 500
- **Scored run wall-clock time**: 84.03s for final `--resume` batch (20 of 506 calls; cumulative across resumed runs)
- **Pricing basis**: Estimated list rates (`gemini-3.5-flash-lite` & `gemini-3.1-flash-lite`: $0.10 / 1M input tokens, $0.40 / 1M output tokens).

## Scored Run Per-Model Breakdown (500 Requests)

| Provider | Model | Calls | Input Tokens | Output Tokens | Total Tokens | Est. Cost (USD) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| google-genai | `gemini-3.5-flash-lite` | 302 | 1,922,543 | 226,843 | 2,149,386 | $0.282992 |
| google-genai | `gemini-3.1-flash-lite` | 204 | 1,295,234 | 137,948 | 1,433,182 | $0.184703 |

## Scored Run Totals & Per-Request Averages

- **Total model calls**: 506
- **Total input tokens**: 3,217,777
- **Total output tokens**: 364,791
- **Total tokens**: 3,582,568
- **Average tokens per request**: 7,165.14
- **Estimated total cost (USD)**: $0.467694
- **Estimated cost per request (USD)**: $0.000935

## Media Cache Prebuild (88 Unique Dataset Assets)

- **Prebuild calls (`gemini-3.5-flash-lite`)**: 81 (remaining 7 assets cached during Step 3 smoke run)
- **Prebuild input / output / total tokens**: 266,185 / 20,099 / 286,284
- **Prebuild estimated cost (USD)**: $0.034658
- **Prebuild runtime**: 271.0s
- **Combined scored + media prebuild total tokens**: 3,868,852 ($0.502352 USD)
