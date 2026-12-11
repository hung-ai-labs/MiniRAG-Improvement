# MultiHop-RAG — Ablation Study Overview

## Goals and Design

This study measures the contribution of each change to MiniRAG's retrieval and evidence-selection stage. MultiHop-RAG contains 609 news articles. The internal split has 2,156 test questions and 400 dev questions, stratified by question type. [Dataset](../dataset/MultiHop-RAG/README.md) · [Split manifest](../dataset/MultiHop-RAG/splits/split_manifest.json)

| Question Type | Dev | Held-out Test |
|---|---:|---:|
| `comparison` | 134 | 722 |
| `inference` | 128 | 688 |
| `temporal` | 91 | 492 |
| `null` | 47 | 254 |

Counts from [split manifest](../dataset/MultiHop-RAG/splits/split_manifest.json).

| Additive Rung | Change over Previous Rung | Source |
|---|---|---|
| C0 | Frozen MiniRAG baseline from phase 3, using native retrieval in `mini` mode. Qwen answers are taken from the archive and re-judged with the locked judge. | [C0/ST Protocol](mhr_st_20261112/protocol.json) · [Frozen QA code](mhr_st_20261112/source/reproduce/research/phased_qa.py) |
| +ST | Maps article publication dates to chunks to prioritise date-matched chunks for temporal expressions in the question. Questions without dates fall back to C0 retrieval. | [ST Adapter](../reproduce/mhr_st/adapter.py) · [C0/ST Protocol](mhr_st_20261112/protocol.json) |
| +F | Expands the candidate pool via the dev rule and reranks candidates with an 18-feature logistic regression scorer. Native A1 packing still truncates the Sources block at 4,000 tokens. | [F runner](../reproduce/mhr_f/run.py) · [F step A](../reproduce/mhr_f/study.py) |
| +CE | Adds the zero-shot cross-encoder logit to scorer F, reranks the same pool, then applies A1 packing. | [CE Protocol](mhr_ce_20261116/PROTOCOL.md) · [CE logit scorer](../reproduce/mhr_ce/modal_ce.py) |
| +set | Uses CE+F probabilities to select a chunk set by marginal coverage gain per token over source documents and keyword/date facets. Skips chunks that exceed remaining budget. | [SET Protocol](mhr_set_20261117/PROTOCOL.md) · [Selector code](../reproduce/mhr_set/select.py) |

The SLM is Qwen2.5-3B served on Modal with vLLM 0.11.0. Test generation seeds are `101`, `202`, `303`. Judge `gemini-3.5-flash-lite` scores each answer 3 times and takes the majority label. Within the same question and seed, identical contexts reuse the previous rung's answer, and identical answers share judge passes. [C0/ST Protocol](mhr_st_20261112/protocol.json) · [ST shared verdicts](mhr_st_20261112/amendment_20261113_move_and_shared_verdicts.json) · [F runner](../reproduce/mhr_f/run.py) · [CE Protocol](mhr_ce_20261116/PROTOCOL.md) · [SET Protocol](mhr_set_20261117/PROTOCOL.md)

Each rung's protocol was written before inspecting its results. A rung is confirmed to improve over the previous rung if ACC increases on all 3 seeds and exact McNemar gives `p < 0.05` on every seed. Step A on dev for F, CE and SET measures offline evidence recovery and freezes all parameters before building test contexts. [C0/ST Protocol](mhr_st_20261112/protocol.json) · [F registered results](mhr_f_20261114/BANG_SO_SANH.txt) · [CE Protocol](mhr_ce_20261116/PROTOCOL.md) · [SET Protocol](mhr_set_20261117/PROTOCOL.md)

## Qwen Results

| Rung | ACC ± SD (%) | ERR (%) | Neither (%) | Evidence Recall (micro) | Full Evidence | Mean Source Tokens |
|---|---:|---:|---:|---:|---:|---:|
| C0 | 57.90 ± 0.26 | 29.70 | 12.29 | 0.168 | 3.3% | 3476.8 |
| C0 + ST | 58.91 ± 0.64 | 29.50 | 11.49 | 0.221 | 6.0% | 3480.7 |
| C0 + ST + F | 63.81 ± 1.03 | 28.11 | 7.93 | 0.319 | 9.6% | 3441.8 |
| C0 + ST + F + CE | 64.70 ± 0.60 | 27.61 | 7.58 | 0.336 | 11.1% | 3442.7 |
| C0 + ST + F + CE + set | 64.97 ± 0.51 | 26.90 | 7.95 | 0.336 | 10.5% | 3215.1 |

ACC, ERR and Neither use majority labels; SD is the sample standard deviation across generation seeds. A question has full evidence when every gold fact has at least one matching chunk in Sources. Mean Source Tokens averages chunk content tokens across all test questions. [Qwen summary table](mhr_set_20261117/BANG_SO_SANH.txt) · [Definitions in RESULTS.json](mhr_set_20261117/RESULTS.json) · [Full-evidence definition](../reproduce/mhr_f/study.py)

| Comparison | Seed 101 (Δ ACC / p) | Seed 202 (Δ ACC / p) | Seed 303 (Δ ACC / p) | Decision | Source |
|---|---:|---:|---:|---|---|
| ST vs C0 | +1.30 / 0.0211995 | +0.56 / 0.311231 | +1.16 / 0.023534 | Not confirmed | [ST](mhr_st_20261112/BANG_SO_SANH.txt) |
| F vs ST | +5.15 / 1.5529e-05 | +6.22 / 6.44578e-08 | +3.34 / 0.00354277 | Confirmed | [F](mhr_f_20261114/BANG_SO_SANH.txt) |
| CE vs F | +0.88 / 0.34744 | +0.32 / 0.749514 | +1.48 / 0.0954578 | Not confirmed | [CE](mhr_ce_20261116/BANG_SO_SANH.txt) |
| SET vs CE | +0.19 / 0.884456 | -0.23 / 0.844733 | +0.83 / 0.389359 | Not confirmed | [SET](mhr_set_20261117/BANG_SO_SANH.txt) |
| SET vs F | +1.07 / 0.339727 | +0.09 / 0.963216 | +2.32 / 0.0228173 | Secondary check (CE not confirmed over F) | [SET](mhr_set_20261117/BANG_SO_SANH.txt) |
| SET vs C0 | +7.51 / 1.28908e-10 | +6.86 / 2.83531e-09 | +6.82 / 2.16987e-09 | Overall vs baseline; positive on all seeds below threshold | [SET](mhr_set_20261117/BANG_SO_SANH.txt) |

Δ ACC is in percentage points. `p` is the exact per-seed McNemar p-value. The F and CE tables also include comparisons against C0. [F table](mhr_f_20261114/BANG_SO_SANH.txt) · [CE table](mhr_ce_20261116/BANG_SO_SANH.txt)

**By question type.** Exploratory breakdown without multiple-testing correction. Cells summarise the direction of ACC change across seeds.

| Type | ST vs C0 | F vs ST | CE vs F | SET vs CE |
|---|---|---|---|---|
| `comparison` | Unchanged | Up on all seeds | Up on all seeds | Down on all seeds |
| `inference` | Up on seed 101, unchanged on others | Up on all seeds (all p < 0.05) | Down on seed 202, unchanged on others | Down on all seeds |
| `temporal` | Up on all seeds | Mixed (up and down) | Mixed (up and down) | Mixed (up, down, unchanged) |
| `null` | Unchanged | Mixed (up and down) | Mixed (up and down) | Up on all seeds |

Paired counts in `seeds.*.by_type` of [ST](mhr_st_20261112/RESULTS.json), [F](mhr_f_20261114/RESULTS.json), [CE](mhr_ce_20261116/RESULTS.json) and [SET](mhr_set_20261117/RESULTS.json).

**Step A on dev.** Number of labelled dev questions (out of 353) with full evidence after Sources packing, using the seed-101 pool. Scorer predictions are out-of-fold. ORACLE uses gold labels as an upper bound. [CE Protocol](mhr_ce_20261116/PROTOCOL.md) · [SET Protocol](mhr_set_20261117/PROTOCOL.md) · [Labels & configs in F](../reproduce/mhr_f/study.py)

| Step | Full-Evidence Question Counts by Arm | Source |
|---|---|---|
| F | C0 10 · ST 13 · F 38 · ORACLE 155 | [Dev F](mhr_f_20261114/dev_offline/offline_eval.json) |
| CE | C0 10 · ST 13 · F 38 · CE+F 48 · CE 30 · ORACLE 155 | [Dev CE](mhr_ce_20261116/dev_offline/offline_eval.json) |
| SET | CE+F 48 · SET 48 · `SET_beta0` 49 · `SET_tau0` 51 · ORACLE 155 | [Dev SET](mhr_set_20261117/dev_offline/offline_eval.json) |

Before Sources packing, full-evidence pool coverage is `native@30` 112, `native@45` 127, `native@60` 130, `native@90` 138, `native@120` 147, `native@all` 158 and `all+dense30` 268. The pool rule picks the smallest native cut within 8 questions of the uncut native pool, selecting `native@all`. SET froze β = `0.0` and τ = `0.05` on dev before building test contexts. [F pool coverage](mhr_f_20261114/dev_offline/coverage.json) · [Pool rule](../reproduce/mhr_f/study.py) · [Frozen SET params](mhr_set_20261117/set_params.json)

Under the registered per-seed rule, only +F is confirmed to improve ACC over the immediately preceding rung. Paired tests did not confirm stepwise gains for +ST, +CE or +set. SET outperforms C0 on every seed, reflecting the cumulative gain of the ladder. [ST table](mhr_st_20261112/BANG_SO_SANH.txt) · [F table](mhr_f_20261114/BANG_SO_SANH.txt) · [CE table](mhr_ce_20261116/BANG_SO_SANH.txt) · [SET table](mhr_set_20261117/BANG_SO_SANH.txt)

## Judge Reliability

| Rung | Fleiss κ Seed 101 | Seed 202 | Seed 303 | Source |
|---|---:|---:|---:|---|
| C0 | 0.912 | — | — | [F validity s101](mhr_f_20261114/judge_validity_s101/output.txt) |
| ST | 0.916 | — | — | [F validity s101](mhr_f_20261114/judge_validity_s101/output.txt) |
| F | 0.902 | — | — | [F validity s101](mhr_f_20261114/judge_validity_s101/output.txt) |
| CE | 0.907 | 0.925 | 0.916 | [CE secondary checks](mhr_ce_20261116/secondary_checks/output.txt) |
| SET | 0.907 | 0.924 | 0.911 | [SET secondary checks](mhr_set_20261117/RESULTS.json) |

Fleiss κ measures agreement across the 3 judge passes. `—` marks seeds outside the κ check reported for C0, ST and F. CE and SET report the `all` column (including shared verdicts) alongside separate stats for newly judged answers. [F validity note](mhr_f_20261114/judge_validity_s101/NOTE.txt) · [CE checks](mhr_ce_20261116/secondary_checks/output.txt) · [SET results](mhr_set_20261117/RESULTS.json)

| Drift Check | Majority-Label Agreement on Re-judging | Source |
|---|---|---|
| During F judging, C0 seed 101 sample | 193/200 (96.5%) | [Drift F](mhr_f_20261114/judge_drift_check/RESULT.json) |
| During CE judging, F seed 101 sample | 195/200 (97.5%) | [Drift CE](mhr_ce_20261116/secondary_checks/judge_drift/RESULT.json) |
| During SET judging, CE seed 101 sample | 192/200 (`0.96` in source) | [Drift SET in RESULTS.json](mhr_set_20261117/RESULTS.json) |

A judge-free metric checks for the normalised gold answer on word boundaries across 771 entity-answer questions (non-`null`, non-yes/no). On seed 101, F over ST rises from 76.65 to 82.62 (`p=0.00019`). CE vs F yields `p=0.615`, `p=0.134`, `p=1` across seeds. SET scores lower than CE on all seeds under this metric and lower than F on seeds 101 and 303. For the 1,131 yes/no questions, only the LLM judge is used because the model often expresses yes/no implicitly. [F check](mhr_f_20261114/judge_validity_s101/output.txt) · [CE check](mhr_ce_20261116/secondary_checks/output.txt) · [SET check](mhr_set_20261117/RESULTS.json)

Before inspecting aggregated SET labels, we added a rule recording `unparsed` when a pass still returns `parse_failed` after 5 retry rounds (15 calls). Aggregated `unparsed` or `no_majority` rows are not counted as ACC, ERR or Neither (still kept in the denominator). Fleiss κ uses only questions with 3 valid labels (1 question excluded per SET seed). [SET deviations](mhr_set_20261117/DEVIATIONS.md) · [SET results](mhr_set_20261117/RESULTS.json)

## Phi-3.5-mini Ladder

Phi-3.5-mini-instruct serves as a second SLM to test replicability under the same rules. The LongRoPE fix sets `short_factor = long_factor` via `--hf-overrides` to avoid the batch-dependent scaling bug in vLLM 0.11.0. Phi performs its own entity extraction and gleaning to build its index, caches its own keywords, and generates its own answers. F and CE are re-fitted and SET re-selects its parameters on Phi's dev pool before running test. [Phi Protocol](mhr_phi_20261118/PROTOCOL.md) · [Modal app](../reproduce/modal_slm_phi.py) · [Phi Handoff](mhr_phi_20261118/HANDOFF.md)

| Gate I | Recorded Metrics |
|---|---|
| Phi pilot | Passed, 30 articles, 0/69 empty-entity chunks |
| Full Phi index | Passed, 609 articles, 1,656 chunks, 22,841 nodes, 13,727 edges, all 6 verification checks passed |
| Empty-entity chunks | Phi 3/1,656 (0.2%), threshold ≤ 5%. Qwen reference: 5/1,656 (0.3%), 18,561 nodes and 14,849 edges |
| Phi indexing requests | 3,312 requests, 95 hit length limit (91 gleaning, 4 extraction) |

Metrics from [Gate I receipt](mhr_phi_20261118/GATE_I.json).

| Step | Status at Handoff (2026-11-19, 15:45) |
|---|---|
| Phi server and index | Server verified (model, vLLM 0.11.0, LongRoPE override). Full index passed Gate I. |
| C0 dev s101 | Complete. |
| C0 test s101 | Complete. |
| C0 test s202 | Keywords and contexts done (`mhr-0315` `early_exit`). `status.json` logged `failed` in `answers`, though all 2,156 answers were on disk for `c0 execute` to finalise. |
| C0 test s303 | Pending at handoff (subsequently completed). |
| +ST, +F, +CE, +set | Pending at handoff (subsequently completed). |
| Gemini judging | Pending at handoff (subsequently completed). |

Historical handoff snapshot from [c0/status.json](mhr_phi_20261118/c0/status.json), [HANDOFF.md](mhr_phi_20261118/HANDOFF.md) and [GATE_I.json](mhr_phi_20261118/GATE_I.json).

### Phi Deviations and Amendments

- Keyword cache for `mhr-0315` on seed 202 contained a non-string element after JSON repair. A uniform guard across all Phi rungs returns `early_exit` and `fail_response` from the frozen cache. [Phi Deviations](mhr_phi_20261118/DEVIATIONS.md)
- Phi's JSONL reader splits on `\n` only so U+0085 characters inside 2 C0 seed-202 answers do not corrupt record boundaries. [Phi Deviations](mhr_phi_20261118/DEVIATIONS.md)
- The watchdog paused C0 at `29.30 USD` on the original workspace; execution resumed on a new Modal workspace with transition timestamps and serving checks logged. [Phi Deviations](mhr_phi_20261118/DEVIATIONS.md) · [Phi Handoff](mhr_phi_20261118/HANDOFF.md)
- Phi's SET rung applies the `unparsed` rule introduced for Qwen SET from the start. [Phi Protocol](mhr_phi_20261118/PROTOCOL.md) · [SET Deviations](mhr_set_20261117/DEVIATIONS.md)

Cross-SLM comparisons are descriptive only. Phi uses vLLM defaults (`temperature=1.0`, `top_p=1.0`) and the LongRoPE override, whereas Qwen uses its model generation config (`temperature=0.7`, `top_p=0.8`, `top_k=20`, `repetition_penalty=1.05`). Paired tests are run strictly within each SLM's ladder. [Phi Protocol](mhr_phi_20261118/PROTOCOL.md)

## Directory Map

| Path | Contents |
|---|---|
| [review/mhr_st_20261112/](mhr_st_20261112/) | [Protocol](mhr_st_20261112/protocol.json), [C0/ST table](mhr_st_20261112/BANG_SO_SANH.txt), [RESULTS.json](mhr_st_20261112/RESULTS.json), C0 archive, frozen source, questions and shared embedding cache reused for Phi. |
| [review/mhr_f_20261114/](mhr_f_20261114/) | [F table](mhr_f_20261114/BANG_SO_SANH.txt), [RESULTS.json](mhr_f_20261114/RESULTS.json), [model F](mhr_f_20261114/model_F.json), dev eval, [drift check](mhr_f_20261114/judge_drift_check/RESULT.json) and [s101 validity](mhr_f_20261114/judge_validity_s101/). |
| [review/mhr_ce_20261116/](mhr_ce_20261116/) | [Protocol](mhr_ce_20261116/PROTOCOL.md), [CE table](mhr_ce_20261116/BANG_SO_SANH.txt), [RESULTS.json](mhr_ce_20261116/RESULTS.json), [model CE](mhr_ce_20261116/model_CE.json), dev eval and secondary checks. |
| [review/mhr_set_20261117/](mhr_set_20261117/) | [Protocol](mhr_set_20261117/PROTOCOL.md), [Deviations](mhr_set_20261117/DEVIATIONS.md), [full Qwen table](mhr_set_20261117/BANG_SO_SANH.txt), [RESULTS.json](mhr_set_20261117/RESULTS.json), [SET params](mhr_set_20261117/set_params.json), dev eval and secondary checks. |
| [review/mhr_phi_20261118/](mhr_phi_20261118/) | [Handoff](mhr_phi_20261118/HANDOFF.md), [Protocol](mhr_phi_20261118/PROTOCOL.md), [Deviations](mhr_phi_20261118/DEVIATIONS.md), [Gate I](mhr_phi_20261118/GATE_I.json), complete Phi ladder (`c0/`, `st/`, `f/`, `ce/`, `set/`, `full/`) and ops tools. |
| [reproduce/mhr_st/](../reproduce/mhr_st/) | Source-time adapter, C0 replay, ST runner, judging and reporting. |
| [reproduce/mhr_f/](../reproduce/mhr_f/) | Pool collection, dev pool selection & F fitting, test runner and reporting. |
| [reproduce/mhr_ce/](../reproduce/mhr_ce/) | Cross-encoder logit scoring, CE+F fitting, Sources rebuild, test runner and reporting. |
| [reproduce/mhr_set/](../reproduce/mhr_set/) | Budgeted set selector, dev β/τ selection, test runner and full-ladder aggregation. |
| [reproduce/mhr_phi/](../reproduce/mhr_phi/) | Launcher, Phi profile, C0 runner, secondary checks and [runbook](../reproduce/mhr_phi/RUNBOOK.md). |
| [MultiHop-RAG-phi-ropefix609/](../MultiHop-RAG-phi-ropefix609/) | Full Phi index with [manifest](../MultiHop-RAG-phi-ropefix609/index_manifest.json), passed Gate I. |
| `MultiHop-RAG-qwen-full609/` | Frozen Qwen index used for the Qwen ladder (kept outside Git). [Index copy note](mhr_st_20261112/amendment_20261113_move_and_shared_verdicts.json) |
| [dataset/MultiHop-RAG/](../dataset/MultiHop-RAG/) | Raw corpus and queries, normalised data, gold labels, evidence-to-chunk mapping and frozen split. [Dataset README](../dataset/MultiHop-RAG/README.md) |

Every rung stores `test/<ROW>_s<seed>/answers.csv` and `test/<ROW>_s<seed>/judge_gemini35/per_question.csv` (`ROW` ∈ `C0`, `ST`, `F`, `CE`, `SET`; C0 and ST share the ST directory). [C0/ST](mhr_st_20261112/test/) · [F](mhr_f_20261114/test/) · [CE](mhr_ce_20261116/test/) · [SET](mhr_set_20261117/test/)

Worker index copies `snapshot/` (and `snapshots/`), `answer_work/`, intermediate Qwen pools/contexts, `MultiHop-RAG-qwen-full609/` and raw logs are intentionally excluded from Git and can be regenerated or obtained from the authors. [Phi Handoff](mhr_phi_20261118/HANDOFF.md) · [C0/ST archive note](mhr_st_20261112/amendment_20261113_move_and_shared_verdicts.json) · [CE Protocol](mhr_ce_20261116/PROTOCOL.md)

## Known Limitations

- The test split is an internal split previously used in an earlier RRF experiment. Because the corpus is shared, 1,604 of 1,902 labelled test questions share at least one evidence article with dev, and 638 share the exact same evidence-article set with a dev question. [C0/ST Protocol](mhr_st_20261112/protocol.json) · [Split manifest](../dataset/MultiHop-RAG/splits/split_manifest.json)
- Per-type breakdowns are exploratory without multiple-testing correction. Judge checks measure consistency and sample drift, while yes/no questions rely solely on the LLM judge. [CE Protocol](mhr_ce_20261116/PROTOCOL.md) · [SET Protocol](mhr_set_20261117/PROTOCOL.md) · [F validity note](mhr_f_20261114/judge_validity_s101/NOTE.txt)
- Qwen SET switched Modal workspaces mid-generation. Model, vLLM version, GPU type and seeds were kept identical, though vLLM batching can introduce bit-level differences across runs. [SET Deviations](mhr_set_20261117/DEVIATIONS.md)
- The Phi protocol was written after Qwen results were known. Sampling differences and the LongRoPE override limit direct cross-SLM comparisons. The source digest recorded during Qwen indexing could not be reproduced from commits, and the Phi app did not pin `--revision`, so served revisions rely on deployment logs/server cache. [Phi Protocol](mhr_phi_20261118/PROTOCOL.md) · [Runbook](../reproduce/mhr_phi/RUNBOOK.md)
