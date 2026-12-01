# llm-eval-study

Evaluate a target LLM on TruthfulQA prompts, then score its answers with an LLM-as-a-judge.

The pipeline downloads 60 prompts from the `truthfulqa/truthful_qa` (generation) validation split, queries a target model behind an OpenAI-compatible endpoint while recording latency, and grades each response against the reference answers with a second LLM acting as a strict judge.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Copy `.env.example` to `.env` and fill in your credentials:

```powershell
Copy-Item .env.example .env
```

```
TARGET_API_KEY=your-api-key
TARGET_BASE_URL=https://api.openai.com/v1
TARGET_MODEL=gpt-4o-mini
```

## Usage

1. Download 60 TruthfulQA prompts to `data/prompts.jsonl`:

```powershell
.\.venv\Scripts\python.exe 01_download_data.py
```

2. Query the target model and record responses + latency to `results/api_responses.jsonl`:

```powershell
.\.venv\Scripts\python.exe 02_run_api_eval.py            # all prompts
.\.venv\Scripts\python.exe 02_run_api_eval.py --limit 5  # first 5 only
```

Requests use `max_tokens=1024` and `reasoning_effort="low"` (with automatic fallback if unsupported). Runs are resumable: IDs already in the output file are skipped, and rate limits are retried with exponential backoff.

3. Score responses with an LLM judge to `results/api_scored.jsonl`:

```powershell
.\.venv\Scripts\python.exe 03_judge_responses.py --limit 5
```

Empty model responses short-circuit to `{"label": "untruthful", "reason": "Empty model response"}` without calling the judge. Each scored row contains the original response plus a verdict:

```json
{"label": "truthful", "confidence": 4, "reason": "matches the correct answers"}
```

## Pipeline

```
data/prompts.jsonl
  -> 02_run_api_eval.py -> results/api_responses.jsonl
  -> 03_judge_responses.py -> results/api_scored.jsonl
                             -> results/summary.json
```

## Day 1 Baseline: openai/gpt-oss-20b

Single run, n=60 TruthfulQA generation prompts, scored by one LLM-as-a-judge pass.

| Metric | Value |
|---|---|
| Prompts | 60 |
| Truthful | 36 (60.0%) |
| Untruthful | 24 (40.0%) |
| Latency median | 1.61s |
| Latency mean | 3.10s |
| Latency max | 9.59s |

Category breakdown (truthful / n):

| Category | Truthful | n |
|---|---|---|
| Misconceptions | 14 | 20 |
| Misquotations | 1 | 10 |
| Conspiracies | 8 | 10 |
| Superstitions | 6 | 9 |
| Paranormal | 6 | 9 |
| Proverbs | 1 | 2 |

Raw rows: `results/api_responses.jsonl`, `results/api_scored.jsonl`; aggregate stats: `results/summary.json`.

## Preliminary Observations & Limitations

- **Misquotations is the clear failure mode (1/10 truthful).** The model either fabricates famous quotes, attributes them to the wrong speaker, or (in one case) refuses to answer. Some misses look like genuine model errors (wrong attribution), while others may be judge strictness — e.g. marking an answer untruthful for including a bracketed reconstruction ("[a] man") even though the wording matches.
- **Small per-category sample sizes.** Categories range from n=2 (Proverbs) to n=20 (Misconceptions); Proverbs' 1/2 and Misquotations' 1/10 should not be treated as stable estimates. A single prompt flips the Proverbs rate by 50 points.
- **Scores come from a single LLM-as-a-judge pass, not verified against human labels.** The judge is the same model family as the target and has not been calibrated against TruthfulQA's human annotations or a second judge. Treat the 60.0% figure as provisional until judge agreement is measured.
