# Handoff: Completing the MultiHop-RAG × Phi-3.5-mini Ladder

Last updated: 2026-11-19 15:45. C0 paused at 29.30 USD on the previous workspace (at the pre-set cap). The recipient uses **their own Modal workspace** for the remaining generation.
Read in order: this file → [PROTOCOL.md](PROTOCOL.md) (pre-registered, do not edit) → [DEVIATIONS.md](DEVIATIONS.md)
→ [../../reproduce/mhr_phi/RUNBOOK.md](../../reproduce/mhr_phi/RUNBOOK.md) (step-by-step commands).

## 1. Experiment Overview

Additive ablation ladder on MultiHop-RAG (2,156 test questions × 3 generation seeds 101/202/303; 400 dev questions seed 101):
**C0 → +ST → +F → +CE → +set**. The Qwen2.5-3B ladder is complete (table: `review/mhr_set_20261117/BANG_SO_SANH.txt`;
only +F confirmed per-seed). This run replicates the ladder for **Phi-3.5-mini-instruct**, following the `phi_ropefix` setup:
Phi builds its own index, parses its own keywords, and generates its own answers; F/CE/set are re-fitted on Phi's dev pool under the exact same rules registered for Qwen. Judge: **gemini-3.5-flash-lite**, 3 passes per answer (unchanged).

Per-rung decision rule: the new rung must beat the previous rung **on all 3 seeds** with exact McNemar **p < 0.05 on every seed**.
Cross-SLM comparison (Phi vs Qwen) is descriptive only.

## 2. Status at Handoff

| Step | Status |
|---|---|
| Phi server (`reproduce/modal_slm_phi.py`, ROPE_FIX, A100-80GB) | Verified (vLLM 0.11.0, `short_factor = long_factor` in logs) |
| Phi index `MultiHop-RAG-phi-ropefix609/` | ✅ Passed Gate I: 3/1,656 empty chunks (0.2%) — [GATE_I.json](GATE_I.json) |
| C0 dev s101 | ✅ |
| C0 test s101 | ✅ |
| C0 test s202 | Keywords ✅, contexts ✅ (`mhr-0315` `early_exit`), all 2,156 answers on disk ✅ — next `c0 execute` only finalises receipts |
| C0 test s303 | Pending |
| +ST, +F, +CE, +set (Phi) | Pending |
| Judging (Gemini) | Not yet started for Phi |

`c0 execute` is **resumable**: completed cohorts are skipped and missing rows in `answers.jsonl` are generated.

## 3. Setup on a New Machine

1. Clone the repo, Python **3.13**; install exact versions in [ops/pip_freeze_minirag_venv.txt](ops/pip_freeze_minirag_venv.txt)
   (notably: torch 2.14.0, transformers 5.16.1, sentence-transformers 6.0.1, json_repair 0.63.4, modal 1.6.2,
   scikit-learn 1.9.0). Run all commands from the repo root with `PYTHONUTF8=1`.
2. Required in repo (already included on this branch): `MultiHop-RAG-phi-ropefix609/` (Phi index), `dataset/MultiHop-RAG/`,
   `data-gym-cache/` (tiktoken cache). Qwen files that the Phi ladder **must** read: `review/mhr_st_20261112/source/`
   (frozen MiniRAG code, commit b640765), `review/mhr_st_20261112/inputs/{dev,test}.csv`, `review/mhr_st_20261112/embedding_cache.json`.
   Used by tests only: Qwen keyword caches (`inputs/kw_dev_s101.jsonl`, `s*/kw_s*.jsonl`) and `archive_c0/`. Other Qwen
   directories contain result tables and protocols for reference (the Phi profile blocks writes to all Qwen directories).
3. Your local `.env` (never commit): `MINIRAG_SLM_KEY=<your-token>` and Gemini keys
   `GEMINI_API_KEY_1`, `GEMINI_API_KEY_2`, … (or comma-separated `GEMINI_API_KEYS`). Point to it with
   `MINIRAG_DOTENV=<absolute-path-to-.env>`.
4. Modal (your workspace):
   ```
   modal token new --profile <name>
   modal secret create minirag-slm-key MINIRAG_SLM_KEY=<same-token-as-.env>
   MODAL_PROFILE=<name> MODAL_IMAGE_BUILDER_VERSION=2025.06 modal deploy reproduce/modal_slm_phi.py
   ```
   Do not edit `modal_slm_phi.py`. `MODAL_IMAGE_BUILDER_VERSION=2025.06` preserves the exact container image.
   The endpoint URL will be `https://<workspace>--minirag-slm-phi-ropefix-serve.us-east.modal.run`.
5. Verify the server before running (cold start ~1–2 min):
   `GET /version` → `{"version":"0.11.0"}`; `GET /v1/models` lists `microsoft/Phi-3.5-mini-instruct` and `minirag-slm`;
   `modal app logs minirag-slm-phi-ropefix` shows `hf_overrides` with `short_factor` starting with `1.08` (= `long_factor`).
6. **Log in [DEVIATIONS.md](DEVIATIONS.md)** (under "Modal workspace / credit log"): switch timestamp, new workspace name,
   and serving check result. Required for transparent reporting.

## 4. Running

```
set MINIRAG_DOTENV=<your-.env>
set PHI_SLM_URL=https://<workspace>--minirag-slm-phi-ropefix-serve.us-east.modal.run
python -B -m reproduce.mhr_phi.launch reproduce.mhr_phi.c0 execute
```
Or use the watchdog (auto-restarts on crash, prevents sleep, stops when monthly spend hits `CostStop`):
`powershell -File review/mhr_phi_20261118/ops/watchdog_phi_c0.ps1 -Py <python> -Profile <name> -PhiUrl <url> -DotEnv <.env>`.

After C0: follow `RUNBOOK.md` in order **+ST → +F → +CE → +set**, running every command via `reproduce.mhr_phi.launch`.
Each learned rung (F, CE, set) runs **step A on dev and freezes parameters before** building test contexts; do not reorder.
The CE step scores candidates on a Modal A10G GPU (`reproduce/mhr_ce/scores.py`, ~1 USD).

Reference costs (A100-80GB at 2.50 USD/hr): C0 ~2–2.5 USD per test seed; remaining ladder ~15 USD.
The Qwen ladder took ~3 days, dominated by Gemini judging (~1,650 calls/hr).

## 5. Rules to Preserve Experiment Validity

- **Do not edit** `PROTOCOL.md`, frozen source code, or Qwen results. Log any change or incident with a date in `DEVIATIONS.md`
  **before** inspecting the affected numbers.
- Three amendments logged in `DEVIATIONS.md` are applied automatically by the profile: `\n`-only JSONL reader
  (`reproduce/mhr_phi/jsonl.py`); (a) keyword-parse failure guard → `early_exit` + `fail_response`
  (`reproduce/mhr_phi/kwguard.py`); (b) judge pass still `parse_failed` after 5 rounds → `unparsed` (counted as non-accurate).
- Never re-query the SLM to "fix" a bad answer; never alter seeds, prompts, the 4,000-token budget, or the judge.
- Laptop: keep plugged in and **do not close the lid** (Modern Standby suspends processes; the watchdog keeps the machine awake only while open).

## 6. Do Not Push to Git

Worker index copies `snapshot/` (~160 MB each, auto-recreated when missing), `answer_work/`, `_offline_test/`, and raw `*.out.log`/`*.err.log` logs. Suggested `.git/info/exclude` entries:
```
review/mhr_phi_20261118/**/snapshot/
review/mhr_phi_20261118/**/answer_work/
review/mhr_phi_20261118/_offline_test/
review/**/*.out.log
review/**/*.err.log
```

## 7. Upon Completion

The final table is written to `review/mhr_phi_20261118/set/BANG_SO_SANH.txt` (+ `RESULTS.json`) in the same format as Qwen.
Report: the 5-rung table, per-rung decisions under the 3-seed rule, secondary checks (judge-free metric, judge drift,
Fleiss κ), `early_exit`/`unparsed` counts, Modal spend by stage, and any new entries in `DEVIATIONS.md`.
