<div align="center">

# MiniRAG-ES: Budgeted Evidence Selection for MiniRAG

### Learning What Small Language Models Read under a Context Budget

*Code, data, paper manuscript (`report/`), and reproducible artifacts*

[Summary](#summary) · [Methodology](#2-methodology) · [Results](#4-results) · [Verification](#5-reproducibility-verification) · [Structure](#6-directory-structure) · [Reproduction](#7-installation-and-reproduction) · [Limitations](#9-limitations-and-threats-to-validity)

</div>

---

## Summary

MiniRAG [1] is a graph-based RAG system designed for **small language models (SLMs)**. After graph retrieval, MiniRAG ranks text chunks by the **sum of scores of all seed entities pointing to each chunk**, then packs chunks into the *Sources* block in that order and stops at the first chunk that exceeds the token budget.

Diagnostic analysis on the LiHua-World development split shows that the main bottleneck lies in **ranking and truncation**, not retrieval. Within the top 45 retrieved chunks, 117/177 labelled dev questions contain all gold evidence chunks, yet only 88/177 retain full evidence after truncation at 4,000 tokens.

We propose **MiniRAG-ES**, an **evidence-selection framework** that replaces MiniRAG's heuristic packing step (while keeping the graph index, retrieval, prompt, SLM and 4,000-token budget unchanged):
1. **Source-time anchoring (`+ST`):** links explicit dates in the question to source timestamps via a temporal index.
2. **Learned evidence scorer (`+F` & `+CE`):** an 18-feature logistic regression model over pipeline signals (retrieval, graph, temporal and structural features), optionally extended with a zero-shot cross-encoder logit as the 19th feature.
3. **Budgeted coverage-aware set selection (`+SET`):** cost-scaled greedy selection maximising expected submodular coverage of source documents and question facets per token under the 4,000-token budget.

For the full English journal manuscript (Springer JIIS) covering both **LiHua-World** and **MultiHop-RAG** plus the **DeepSeek–Gemini cross-judge check**, see [`report/README.md`](report/README.md) and [`review/MULTIHOP_README.md`](review/MULTIHOP_README.md).

**Main held-out results across both benchmarks and both SLMs** (mean ± SD across 3 generation runs, same frozen index, 4,000-token budget and judge within each column; all C0 → +SET gains have Holm-adjusted **p < 0.001**):

| Benchmark (Held-Out) | SLM | MiniRAG† (C0) ACC / ERR | MiniRAG-ES (+SET) ACC / ERR | Δ ACC (95% CI) |
|---|---|---:|---:|---|
| **LiHua-World** (n = 435, `deepseek-flash`) | Phi-3.5-mini | 42.30 / 29.22 | **55.43** / **26.41** | **+13.13 pp** [+9.12, +17.32] |
| **LiHua-World** (n = 435, `deepseek-flash`) | Qwen2.5-3B | 47.20 / 27.05 | **58.93** / **26.16** | **+11.72 pp** [+7.64, +15.79] |
| **MultiHop-RAG** (n = 2,156, `gemini-3.5-flash-lite`) | Phi-3.5-mini | 57.56 / 20.90 | **65.69** / **20.19** | **+8.13 pp** [+6.73, +9.49] |
| **MultiHop-RAG** (n = 2,156, `gemini-3.5-flash-lite`) | Qwen2.5-3B | 57.90 / 29.70 | **64.97** / **26.90** | **+7.07 pp** [+5.57, +8.60] |

- **Full question sets** (out-of-fold dev + held-out; Appendix A of [`report/main.tex`](report/main.tex)): LiHua-World (635 qs.) rises from 42.78 → 54.94% (Phi) and 46.84 → 59.58% (Qwen); MultiHop-RAG (2,556 qs.) rises from 57.60 → **65.41%** (Phi) and 57.41 → **64.79%** (Qwen).
- **Judge reliability & cross-judge check** ([`review/cross_judge_20261124/RESULTS.json`](review/cross_judge_20261124/RESULTS.json)): 3-pass self-consistency Fleiss' κ = 0.88–0.92; swapping `deepseek-flash` and `gemini-3.5-flash-lite` on Qwen2.5-3B (+CE and +SET, 7,815 + 36,297 calls) yields **90.60%** agreement (Cohen's **κ = 0.828**) on LiHua-World and **84.10%** (**κ = 0.709**) on MultiHop-RAG.

**Side finding.** vLLM 0.11.0 serves Phi-3.5-mini incorrectly under concurrent batching due to how it selects LongRoPE scaling factors, causing sparse entity graphs during indexing. We diagnosed, patched and verified this via an A/B test: empty-extraction chunks dropped from 96/96 to 1/96.

## Highlights

- **Controlled attribution.** All three components modify only the Sources block; every other variable is held fixed across rows of Table 1.
- **No test leakage.** Scorers are fitted on the 200-question dev split (5-fold cross-fit grouped by conversation) with nested selection of (β, τ), then frozen for the 435 held-out test questions.
- **Paired statistical testing.** Exact McNemar per question across 3 independent generation runs (plus pooled paired bootstrap CIs and Holm-adjusted permutation tests in `report/`).
- **Byte-level verification.** `python -m reproduce.verify_results` runs offline in ~30 seconds and checks the entire chain: index → context → request → raw server response → judge API receipts → result tables.

---

## 1. Problem and Motivation

Offline full-evidence coverage on 177 labelled LiHua-World dev questions with Qwen2.5-3B:

| Sources Block | Full Evidence / 177 |
|---|---:|
| Baseline: MiniRAG + source-time, A1@4000 truncation | 88 |
| Oracle upper bound: evidence **present in top-45 pool** | 117 |

Thus **29 questions** already had all evidence retrieved in the top-45 pool but lost it during packing, for two reasons:
1. `kwd2chunk` sums scores across **all seed entities** pointing to a chunk (~100 seeds per question, many weakly related), pushing entity-dense "hub" chunks to the top.
2. Native A1 truncation **stops at the first chunk that does not fit**. Chunk lengths are heavily skewed (median ~274 tokens, top 10% ≥ 1,200 tokens), so a single long chunk blocks shorter evidence chunks behind it.

## 2. Methodology

```
Question ─► [MiniRAG] query parsing → seed entities → graph → kwd2chunk             (unchanged)
         ─► [+ source-time] promote chunks whose Time: matches question dates       (baseline)
         ─► Expanded candidate pool (top-45 on LiHua-World)
              ├─► ① Scorer F: 18 pipeline features → p(chunk is evidence)
              ├─► ② + cross-encoder logit (19th feature, same logistic scorer)
              └─► ③ Budgeted set selection under 4,000 tokens                       (replaces A1)
         ─► rag_response prompt (Entities + Sources) ─► SLM ─► answer               (unchanged)
```

### 2.1 Scorer F (18 Pipeline Features)

Logistic regression: `StandardScaler` followed by `LogisticRegression(C=1)` with no hyperparameter search, over 18 features in four groups:

| Group | Features |
|---|---|
| Graph (10) | `native_rank`, `native_rank_log`, `in_native30`, `graph_rank`, `graph_score`, `graph_score_rel`, `in_graph`, `n_seed_paths`, `n_keyword_groups`, `is_path_head` |
| Temporal (2) | `date_match`, `time_boosted` |
| Dense (2) | `in_dense30`, `dense_rank` |
| Conversation structure (4) | `is_continuation`, `chunk_order`, `doc_chunks`, `tokens` |

- **Labels:** chunks containing the `Time:` timestamp(s) from the Evidence column (used for training only; never read at inference).
- **Code:** [`features.py`](reproduce/evidence_set/features.py), [`quick_scorer.py`](reproduce/evidence_set/quick_scorer.py).

### 2.2 Semantic Feature (+CE)

Frozen local cross-encoder `cross-encoder/ms-marco-MiniLM-L6-v2` (22M parameters, zero-shot). Its logit is appended as the 19th feature of the same logistic scorer. Graph features capture entity connectivity; the cross-encoder captures direct query–passage relevance (see Section 4.3).

### 2.3 Budgeted Set Selection (+SET)

Given candidate pool *P*, evidence probabilities *p_c*, and token budget *B* = 4,000, we select *S* ⊆ *P* with Σ_{c∈S} tok(c) ≤ *B* to maximise:

```
F(S) = Σ_d [1 − Π_{c∈S, doc(c)=d} (1 − p_c)]                    document coverage (diminishing returns)
     + β · Σ_f w_f [1 − Π_{c∈S, c supports f} (1 − p_c)]        question facet coverage
```

- **Facets *f*:** question keywords (via seed-entity paths) and date anchors in the question.
- **Weights:** w_f = log(1 + |P| / |supp(f)|), giving rarer facets higher weight.
- **Properties:** both terms are probabilistic coverage functions, so *F* is monotone and submodular.
- **Algorithm:** cost-scaled greedy selection by (F(S∪{c}) − F(S)) / tok(c). Chunks that do not fit are **skipped** rather than terminating packing.
- **Parameters (β, τ):** selected nested inside dev folds (LiHua-World: Qwen `(2, 0)`, Phi `(0, 0)`; MultiHop-RAG: Qwen `(0, 0.05)`, Phi `(0.5, 0.1)`).
- **Code:** [`select.py`](reproduce/evidence_set/select.py).

---

## 3. Experimental Setup

| Item | Setting |
|---|---|
| Dataset | LiHua-World [1]: 442 conversations, 637 questions (635 unique), Single / Multi / Null |
| Split | **dev 200** (stratified, seed 13, [`logs/devset.csv`](logs/devset.csv)) for scorer training only. **Held-out 435** used once for evaluation (385/435 have Evidence labels). |
| SLMs | `Qwen/Qwen2.5-3B-Instruct` and `microsoft/Phi-3.5-mini-instruct`, served with vLLM 0.11.0 on Modal |
| Index | Each SLM **builds its own index**, as in [1]. Embeddings: `all-MiniLM-L6-v2` (384-d). |
| Generation | MiniRAG's `rag_response` prompt, `max_tokens=1024`. 3 runs; run *r* uses seed `13 + id + 100000·(r−1)`. |
| Judge | `deepseek-flash`, `JUDGE_PROMPT` from [`Step_2_evaluate.py`](reproduce/Step_2_evaluate.py). Blind, shuffled across configurations, 3 independent passes per answer. |
| Metrics | ACC, ERR, Neither (%). Averaged across 3 generation runs × 3 judge passes; ± is sample SD across generation runs. |
| Tests | Two-sided exact McNemar on per-run majority verdicts, reported as `wins/losses`. A component is confirmed only if **same sign and significant on all 3 runs**. |

**Controlled variables.** Every row for a given SLM shares the same frozen index, cached query-parser output, Entities table, prompt, SLM, 4,000-token budget, judge and seeds. Only the **list of chunks in the Sources block** differs.

---

## 4. Results

### 4.1 Table 1: Additive Ablation on LiHua-World Held-Out Set (435 Questions)

**Qwen2.5-3B-Instruct**

| # | Configuration | Full Evidence (/385) | ACC ↑ | ERR ↓ | Neither | ACC vs. Baseline (Run 1 / 2 / 3) |
|---|---|---:|---:|---:|---:|---|
| 1 | C0: MiniRAG | 167 | 47.20 ± 0.96 | 27.05 | 25.75 | 3/27 · 1/26 · 0/26 (p ≤ 8.4·10⁻⁶) |
| 2 | + source-time (*baseline*) | 196 | 52.92 ± 0.95 | 25.72 | 21.35 | — |
| 3 | + ① scorer F | 229 | 56.02 ± 0.78 | 25.13 | 18.85 | 52/40 · 52/36 · 57/42 (p = 0.25 · 0.11 · 0.16) |
| 4 | + ② semantic feature (CE) | 238 | **59.05 ± 1.00** | 26.39 | 14.56 | 58/36 · 67/30 · 61/36 (p ≤ 0.03) |
| 5 | + ③ set selection (*full*) | **241** | 58.93 ± 0.20 | 26.16 | 14.92 | 61/37 · 66/34 · 65/35 (p ≤ 0.02) |

**Phi-3.5-mini-instruct**

| # | Configuration | Full Evidence (/385) | ACC ↑ | ERR ↓ | Neither | ACC vs. Baseline (Run 1 / 2 / 3) |
|---|---|---:|---:|---:|---:|---|
| 1 | C0: MiniRAG | 128 | 42.30 ± 0.80 | 29.22 | 28.48 | 0/18 · 1/18 · 1/15 (p ≤ 5.2·10⁻⁴) |
| 2 | + source-time (*baseline*) | 147 | 46.03 ± 0.62 | 28.02 | 25.95 | — |
| 3 | + ① scorer F | 202 | 53.72 ± 0.61 | 26.39 | 19.90 | 70/37 · 64/31 · 77/42 (p ≤ 0.002) |
| 4 | + ② semantic feature (CE) | 211 | 55.33 ± 1.59 | 26.23 | 18.44 | 69/35 · 68/28 · 82/33 (p ≤ 0.001) |
| 5 | + ③ set selection (*full*) | **212** | **55.43 ± 1.35** | 26.41 | 18.16 | 72/27 · 72/34 · 78/35 (p ≤ 3·10⁻⁴) |

Judge noise (SD across the 3 judge passes of the baseline ACC) is 0.32 (Qwen) and 0.22 (Phi).

### 4.2 Stepwise Contribution (vs. Immediately Preceding Row)

| Comparison | Qwen ACC (Run 1 / 2 / 3) | Phi ACC (Run 1 / 2 / 3) | Conclusion |
|---|---|---|---|
| ① F vs. baseline | 52/40 · 52/36 · 57/42 | 70/37 · 64/31 · 77/42 | Significant on Phi; same direction on Qwen (not yet significant) |
| ② CE vs. ① | 41/31 · 43/22 · 37/27 | 29/28 · 34/27 · 40/26 | Significant on 1/6 runs only |
| ③ Set selection vs. ② | 32/30 · 27/32 · 32/27 | 29/18 · 27/29 · 20/26 | **Indistinguishable** |

Stepwise ERR differences are non-significant across all comparisons. The overall effect (row 5 vs. row 2) is robust; isolated QA-level gains for ② and ③ on LiHua-World are reported as trends only.

### 4.3 Offline Dev Analysis (Cross-Fit, 0 API Calls)

Full-evidence question counts out of 177 labelled dev questions (vs. baseline 88):

| Configuration | Qwen | Phi | Notes |
|---|---:|---:|---|
| Baseline (A1@4000) | 88 | 71 | |
| ① F sorted by p → A1 | 103 | 97 | 5-fold mean AUC: Qwen 0.934 |
| CE alone → A1 | 103 | 95 | Qwen: 25 up / **10 down** |
| ①+② sorted by p → A1 | **110** | 97 | Qwen: 25 up / 3 down, p = 2.7·10⁻⁵; AUC 0.961 |
| ①+②+③ set selection | 109 | 96 | Median chunks 6 → 11, budget used 3,689 → 3,955 tokens |
| *Control: BM25 rerank → A1* | *108* | ***102*** | *outside proposed method* |
| *Ceiling: oracle in top-45 pool* | *117* | *109* | |

**Feature-group ablation** from ①+② (Qwen dev, sorted by p, full = 110):

| Dropped Group | Conversation Structure | Dense | Graph | Temporal |
|---|---:|---:|---:|---:|
| Remaining Full Evidence | 105 (−5) | 109 (−1) | 109 (−1) | 110 (0) |

The temporal group adds nothing on top of `+ST` because source-time anchoring already exploits timestamp matches.

### 4.4 Breakdown by Question Type (ACC, Held-Out Test)

| Configuration | Qwen Single (347) | Multi (43) | Null (45) | Phi Single | Multi | Null |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 53.70 | 29.72 | 69.14 | 44.28 | 34.37 | 70.62 |
| Full | 61.51 | 28.17 | 68.40 | 56.10 | 37.21 | 67.65 |

- Gains come **almost entirely from Single questions**.
- Multi has n = 43 and varies across configurations.
- Null drops slightly on Phi as more topical chunks reduce abstentions.

### 4.5 Side Finding: LongRoPE Bug Serving Phi-3.5-mini on vLLM

**Symptom.** The initial Phi index had 167/516 chunks with zero extracted entities (85/116 for chunks ≥ 800 tokens), compared to only 9 empty chunks for Qwen.

**Root cause.** `phi3_long_rope_scaled_rope.py` in vLLM 0.11.0 chooses *short* vs. *long* RoPE factors via `torch.any(positions > 4096)` across the **entire batch**. Consequently, a sequence's KV cache mixes two positional encodings depending on co-batched sequences, hitting long extraction prompts (~4,170 tokens) hardest.

**Fix** ([`modal_slm_phi.py`](reproduce/modal_slm_phi.py), `ROPE_FIX`): set `short_factor = long_factor` via `--hf-overrides` (matching llama.cpp), leaving weights, prompts and pipeline unchanged.

**A/B verification** ([`review/phi_rope_ab_20261112/`](review/phi_rope_ab_20261112/summary.json)): 96 chunks, 32 concurrent requests.

| Server | Empty Chunks (≥ 800 tok) | Empty Chunks (< 300 tok) | Entities | Relations |
|---|---:|---:|---:|---:|
| Unpatched | 48/48 | 48/48 | 0 | 0 |
| Patched | **0/48** | **1/48** | 1,257 | 419 |

Re-indexing Phi on the patched server produced 2,856 nodes, 2,138 edges and 4/516 empty chunks (Qwen: 1,556 nodes, 1,509 edges). All reported Phi results use the patched server; unpatched runs were discarded.

---

## 5. Reproducibility Verification

```bash
python -m reproduce.verify_results                   # ~30s, offline, no API keys required
python -m reproduce.verify_results --recapture 435   # adds step [6] on all 435 questions (~1.5h/SLM, needs torch)
```

The verifier makes zero API calls and overwrites nothing; all recomputations run in a temporary directory.

**Verified evidence chain** (per SLM):

```
index ──[6]──► retrieval pool ──[2]──► 5-config contexts ──[3]──► vLLM requests ──[3]──► raw responses
                    ▲                                                                        │
             scorer ──[5]── trained on dev200 only                                           ▼
                                         table ◄──[1]── verdicts ◄──[4]── DeepSeek receipts
```

| # | Check | Pass Criterion | Meaning |
|---|---|---|---|
| 1 | TABLE | Recomputed `results.json` == stored file | Tables are computed from verdicts, not hand-typed |
| 2 | CONTEXT | sha256(`contexts.jsonl`) rebuilt == `build.json` | All 5 contexts are outputs of this exact code |
| 3 | ANSWER | For all 6,525 answers: sha256(prompt+context+question+seed) == `body_sha256`; `raw.json` is an authentic vLLM response matching the answer | Each answer was generated from its exact context |
| 4 | JUDGE | For all 15,900 verdicts: request sha256 has an `ok` receipt in `deepseek/calls.jsonl` | Every verdict corresponds to a paid API call |
| 5 | SCORER | Re-training on dev200 yields identical weights (Δ = 0) | No test-set leakage |
| 6 | RECAPTURE | Re-running MiniRAG retrieval on the index (LLM blocked) reproduces contexts byte-for-byte | Pools and contexts come from the packaged index |

**Verification output** (full log in [`VERIFY_LOG.txt`](VERIFY_LOG.txt)):

```
=== Qwen2.5-3B-Instruct
  [OK ] [1] TABLE recomputed == results.json: C0 47.20, BASELINE 52.92, F 56.02, CE0F 59.05, CE0F_SET 58.93
  [OK ] [2] CONTEXT rebuilt, sha256 == build.json: afaa67a8dc98e14f
  [OK ] [3] ANSWER ... 6525 answers (3 runs), created 2026-11-11 15:02 UTC -> 2026-11-11 16:38 UTC
  [OK ] [4] JUDGE every verdict has a DeepSeek receipt: 15900 verdicts
  [OK ] [5] SCORER retrained on dev200 == used model: max|Δcoeff| = 0
  [OK ] [6] RECAPTURE baseline: 435/435 questions match byte-for-byte
=== Phi-3.5-mini-instruct (LongRoPE fix)
  [OK ] [1]–[5] ... created 2026-11-12 13:39 UTC -> 2026-11-12 15:48 UTC
RESULT: ALL CHECKS PASSED
```

**Package integrity.** `shasum -a 256 -c MANIFEST_SHA256.txt` verifies every packaged file.

**Scope of offline verification.** Steps [1]–[6] prove end-to-end internal consistency; independent external verification can be done by (1) cross-checking DeepSeek/Modal billing logs from 2026-11-11–12 (55,459 successful DeepSeek calls, 21.5M tokens, $4.46 total) or (2) regenerating a sample of answers per Section 7.

---

## 6. Directory Structure

```
MiniRAG-Improvement/
├── minirag/                         MiniRAG library (with SLM bug fixes, Section 8)
├── report/                          English JIIS manuscript (Springer sn-jnl), tables & scripts
├── reproduce/
│   ├── Step_0_index.py              Indexing (upstream)
│   ├── Step_1_QA.py                 QA (upstream)
│   ├── Step_2_evaluate.py           JUDGE_PROMPT used for evaluation
│   ├── evidence_set/                ★ Proposed method & LiHua-World pipeline
│   │   ├── pool.py                  Native retrieval recording full rankings
│   │   ├── features.py              18 features (Section 2.1)
│   │   ├── quick_scorer.py          Scorer F / CE0+F, 5-fold cross-fit
│   │   ├── select.py                Budgeted set selection (Section 2.3)
│   │   ├── evaluate.py              Offline dev evaluation (Section 4.3)
│   │   ├── pipeline.py              capture → score → build → generate → judge → report
│   │   ├── run_ladder.sh            Single command for a full SLM ladder
│   │   └── deepseek_judge.py        Judge runner with per-call receipts
│   ├── mhr_{st,f,ce,set,phi}/       MultiHop-RAG 2-SLM ladder runners
│   ├── cross_judge/                 DeepSeek–Gemini cross-judge verification
│   ├── verify_results.py            ★ Offline verifier (Section 5)
│   ├── modal_slm.py                 vLLM server for Qwen2.5-3B
│   ├── modal_slm_phi.py             vLLM server for Phi-3.5-mini with ROPE_FIX
│   ├── phi_longrope_fix.py          LongRoPE CLI helper for self-hosted vLLM (Section 10)
│   ├── phi_rope_ab.py               A/B experiment (Section 4.5)
│   └── index_health.py              Empty-chunk index health check (Section 10)
├── dataset/                         LiHua-World and MultiHop-RAG datasets & splits
├── LiHua-World-qwen-modal/          Index built by Qwen2.5-3B
├── LiHua-World-phi-ropefix/         Index built by Phi-3.5-mini (patched server)
├── MultiHop-RAG-phi-ropefix609/     MultiHop-RAG index built by Phi-3.5-mini
├── logs/devset.csv                  200 LiHua-World dev questions
├── review/                          All saved results, journals, receipts & protocols
├── baseline.yaml                    Frozen baseline configuration
├── VERIFY_LOG.txt                   Output of verify_results
├── MANIFEST_SHA256.txt              SHA-256 manifest
└── requirements.lock.txt            Locked Python 3.13 environment
```

The directory name `review/evidence_set_20261111/` is preserved as originally run so packaged scripts match the exact code that produced the results.

---

## 7. Installation and Reproduction

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.lock.txt
```

**Offline (free):**

```bash
# Recompute all JIIS paper statistics & LaTeX tables (Tables 1-8 & Appendix A)
cd report
python scripts/make_journal_stats.py      # paired bootstrap CIs + Holm permutation tests (~1-8 min)
python scripts/make_journal_tables.py     # regenerates report/tab_*.tex & report/numbers.tex
cd ..

# Verify the LiHua-World evidence chain end-to-end (Section 5)
python -m reproduce.verify_results
MINIRAG_EVSET_SLM=qwen        python -m reproduce.evidence_set.pipeline report --split nondev
MINIRAG_EVSET_SLM=phi_ropefix python -m reproduce.evidence_set.pipeline report --split nondev

# Re-run cross-judge analysis offline
python -B -m reproduce.cross_judge.analyze
```

**From scratch** (requires Modal GPU + DeepSeek/Gemini API keys):
1. `modal deploy reproduce/modal_slm.py`, or `modal_slm_phi.py` for Phi.
2. Save endpoint URL to `~/.config/minirag/slm_url` (Phi: `phi_ropefix_url`) and token to `~/.config/minirag/slm_key`.
3. Add `DEEPSEEK_API_KEY=…` (and Gemini keys) to `.env`.
4. Run:
   ```bash
   zsh reproduce/evidence_set/run_ladder.sh qwen          # or phi_ropefix
   ```

Every step is resumable and cached answers in `qwen_cache/` are not re-sent. Move `qa_nondev435/` aside to force fresh generation.

---

## 8. Changes in `minirag/` Relative to Upstream MiniRAG

| Change | File | Category |
|---|---|---|
| Fix O(N²) bug in `ainsert`: upstream re-extracted the entire corpus on every document insert (reduced ~68,000 calls to 653). | `minirag.py` | bug fix |
| Fix case-sensitive answer-type matching (previously matched 0 nodes). | `operate.py` | bug fix |
| Guard against list-typed JSON returned by Phi (routed to existing malformed-JSON fallback). | `operate.py` | bug fix |
| Truncate Sources at 4,000 tokens (A1@4000) across all rows of Table 1. | `operate.py` | config |
| **Source-time anchoring**: promote chunks matching question dates (row 2). | `temporal.py` | baseline enhancement |
| Cache keyword-parser output by prompt SHA-256 for deterministic retrieval. | `operate.py` | infrastructure |
| OpenAI-compatible backend (Gemini / vLLM); `c0` / `baseline` profiles. | `llm/gemini.py`, `production.py` | infrastructure |

Other experimental modules (`leef.py`, `path_*.py`, `p0_*`, `p2_*`, `graph_flow.py`, …) are **disabled by default** and explicitly cleared by the `c0`/`baseline` profiles (`pool.py` asserts RRF, path pruning and extractive context are off). Thus **"C0: MiniRAG"** is upstream MiniRAG plus the required SLM bug fixes and A1@4000.

---

## 9. Limitations and Threats to Validity

1. **Different judge from the original paper.** LiHua-World uses `deepseek-flash` (MultiHop-RAG uses `gemini-3.5-flash-lite`), whereas [1] used GPT-4o judging three systems per prompt. Absolute numbers are not directly comparable to [1]; all within-column comparisons share the same judge, and a full DeepSeek–Gemini cross-judge check is included in `review/cross_judge_20261124/`.
2. **Isolated gains of ② and ③ on LiHua-World** are not confirmed at the QA level (Section 4.2); on MultiHop-RAG, `+SET` is confirmed on Phi-3.5-mini (+2.83 pp, Holm-adjusted p < 0.001) and shortens the source block for both SLMs.
3. **BM25 control.** Offline on LiHua-World dev, BM25 reranking recovers 108 vs. 110 full-evidence questions (Qwen) and **102 vs. 97 (Phi)**. We did not run BM25 at the QA level under our protocol.
4. **Question types.** On LiHua-World, gains concentrate in Single questions; Multi has n = 43.
5. **Development labels.** The scorer requires gold evidence labels on a small development split; cross-dataset zero-shot transfer is untested.
6. **Qwen LiHua-World index misses one conversation** (441/442) due to an interrupted indexing call; Phi has 442/442. All Qwen configurations share the same index.
7. **Excluded from the repository:** fine-tuned scorer checkpoints (~1 GB), Gemini-built indexes, discarded unpatched-Phi runs, and raw execution logs.

---

## 10. Using on Other Datasets

1. **Serve Phi with the patched server:**
   - Modal: `modal_slm_phi.py` (`ROPE_FIX = True` by default).
   - Self-hosted vLLM: `python -m reproduce.phi_longrope_fix` prints the `vllm serve … --hf-overrides …` command (reports no fix needed for non-LongRoPE models like Qwen or Llama).
   - ollama/llama.cpp are not affected by this bug.
2. **Index:** `python reproduce/Step_0_index.py --workingdir ./<index> …` with `GEMINI_API_BASE` pointing to the SLM server (see `run_ladder.sh`).
3. **Verify index health immediately after indexing:**
   ```bash
   python -m reproduce.index_health ./<index>        # exits 1 if >5% of chunks have no entities
   ```
   Reference numbers on LiHua-World:

   | Index | Empty Chunks |
   |---|---:|
   | Phi, unpatched server | 167/516 |
   | Phi, patched server | 4/516 |
   | Qwen | 9/514 |

4. **Re-fit the scorer:** requires a dev split with Evidence labels. Run `pipeline.py capture --split dev200`, then `score`.

Phi occasionally formats extraction records imperfectly (e.g. placing `##` inside parentheses), which MiniRAG's parser skips; this minor issue is left untouched to preserve the measured pipeline.

---

## References

[1] T. Fan, J. Wang, X. Ren, C. Huang. *MiniRAG: Towards Extremely Simple Retrieval-Augmented Generation.* arXiv:2501.06713, 2025 (ACL 2026 camera-ready: `2026.acl-long.1721`). Source: https://github.com/HKUDS/MiniRAG

```bibtex
@article{fan2025minirag,
  title   = {MiniRAG: Towards Extremely Simple Retrieval-Augmented Generation},
  author  = {Fan, Tianyu and Wang, Jingyuan and Ren, Xubin and Huang, Chao},
  journal = {arXiv preprint arXiv:2501.06713},
  year    = {2025}
}
```

## Acknowledgements and License

Built on [MiniRAG](https://github.com/HKUDS/MiniRAG) (HKUDS) and the LiHua-World / MultiHop-RAG benchmarks. Released under the MIT License (see [`LICENSE`](LICENSE)).
