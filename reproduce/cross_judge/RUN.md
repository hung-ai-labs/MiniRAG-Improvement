# DeepSeek–Gemini Cross-Judge Check: Run Guide

Purpose: verify whether the CE → SET comparison holds when swapping judges on the **exact same** answers.
Only the judge model changes. Each dataset's prompt, rubric, label parser and aggregation rule remain unchanged.

| Dataset | Original Judge | Swapped Judge | Unique Answers | Calls |
|---|---|---|---:|---:|
| MultiHop-RAG | `gemini-3.5-flash-lite` | `deepseek-flash` | 12,099 | 36,297 |
| LiHua-World | `deepseek-flash` | `gemini-3.5-flash-lite` | 2,605 | 7,815 |

Scope: CE and SET configurations, three seeds, three judge passes per unique answer.
DeepSeek estimated cost is **~$7**, with a $15 hard cap. Gemini pricing is not stored in the repo; estimated input is ~2.4M tokens.
The Gemini hard cap is 10,000 HTTP requests, including retries.

## Requirements

- Python 3.9+. Uses only the standard library; no extra packages required.
- `DEEPSEEK_API_KEY` and Gemini key(s) (`GEMINI_API_KEY`, or `GEMINI_API_KEY_1`, `GEMINI_API_KEY_2`, …, or `GOOGLE_API_KEY`).
  Keys are loaded in order: environment variables, then the `.env` path in `MINIRAG_DOTENV`, then `.env` at the repo root.
  The code never prints or writes keys to disk. **Never commit `.env`.**

## Steps (run from the `MiniRAG-Improvement` repo root)

```powershell
git pull                      # branch main / phi-multihop-ladder
$env:MINIRAG_DOTENV = "C:\path\to\.env"     # bash: export MINIRAG_DOTENV=/path/to/.env

python -B -m reproduce.cross_judge.test_cross_judge          # 1. offline tests, must print OK
python -B -m reproduce.cross_judge.run plan --judge both     # 2. offline; prints call counts & cost estimate
python -B -m reproduce.cross_judge.run smoke --judge both    # 3. 10 calls per judge
python -B -m reproduce.cross_judge.analyze --partial         #    quick check: should exit cleanly
python -B -m reproduce.cross_judge.run run --judge both      # 4. full run
python -B -m reproduce.cross_judge.analyze                   # 5. final analysis
```

Step 4 appends verdicts to an append-only journal. If interrupted (network drop, shutdown, HTTP 429, etc.), rerun the exact same command:
already-recorded verdicts are skipped automatically. You can run each judge separately via `--judge deepseek` or `--judge gemini`.

On MultiHop-RAG, if a label cannot be parsed, the runner re-asks up to 3 times just like the original judge (`judge_run.py --invalid-tries 3`).
These retries are recorded as `unparsed_reask` in `*_calls.jsonl`. This is expected behavior.

## Troubleshooting

- **`BudgetStop`**: hit the USD or request cap. Do not raise the cap unilaterally. Report the error line and total spend
  (`budget_charge_usd` in `review/cross_judge_20261124/*_calls.jsonl`). Caps live in `approved_budget.json`.
- **`Missing API key(s)`**: check `MINIRAG_DOTENV` or variable names in `.env`.
- **HTTP 401/403**: invalid or unauthorized key. HTTP 429/5xx are retried automatically; if it still stops, rerun the command.
- **`analyze` raises `AssertionError: ... recomputed ..., expected ...`**: recomputed original-judge numbers do not match the main table.
  Stop and investigate; do not patch numbers or bypass the assertion.
- **`analyze` raises `Missing verdicts for ...`**: step 4 is incomplete; rerun step 4.

## Submitting Results

After step 5, commit and push the following files:

```powershell
git add review/cross_judge_20261124 report/generated/cross_judge.tex
git commit -m "Cross-judge DeepSeek-Gemini: CE and SET on both datasets"
git push
```

Before committing, check `git status` to ensure `.env` or any file containing keys is never staged.
The output directory contains the verdict journals, per-call receipts (`*_calls.jsonl`), `plan.json`, `RESULTS.json` and `approved_budget.json`.
