# English Manuscript for Journal of Intelligent Information Systems (Springer)

Template: Springer Nature LaTeX template, December 2024 release (`sn-jnl.cls`, numbered `sn-basic` bibliography style, per JIIS guidelines), downloaded from the LaTeX author support page linked in the JIIS submission instructions.
Flat directory layout with no subdirectories (required by JIIS for LaTeX source submission).

## Building

```bash
cd report
python scripts/make_journal_stats.py    # paired tests -> generated/journal_stats.json (~1 min)
python scripts/make_journal_tables.py   # tables + number macros -> report/*.tex
pdflatex Fig1.tex && pdftops -eps Fig1.pdf Fig1.eps   # Figure 1, Helvetica font
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex   # or: latexmk -pdf main.tex
python scripts/flatten_journal.py       # submission bundle -> report/submission/ (single flat .tex)
```

Do not hand-edit `numbers.tex` or `tab_*.tex`. All numbers in the paper come from these files, except those listed in the evidence log below.

## Evidence Log (Summary)

Common conditions: held-out sets (LiHua-World 435 questions, MultiHop-RAG 2,156 questions), same index, 4,000-token source budget and judge within each column, 3 generation runs.
Tests: 10,000 paired bootstrap resamples and 10,000 sign-flip permutations on per-question scores (averaged over 3 runs), Holm-adjusted across the 4 settings.
Because these pooled tests were specified after the runs, the highest evidence level is A-kp (exploratory/post-hoc).

| Claim | Numbers | Level | Wording in Paper |
|---|---|---|---|
| MiniRAG-ES outperforms reproduced MiniRAG (C0→SET) | +7.07 to +13.13 pp, all CIs > 0, p_H < 0.001 | A-kp | "improves … (all Holm-adjusted p < 0.001)" |
| ST (C1) | +1.00 to +5.72 pp, p_H ≤ 0.004 in all 4 settings | A-kp | "improves accuracy in all four settings" |
| F (C2) | Significant in 3/4 settings; LiHua/Qwen +3.09 [−0.31, +6.49] | A-kp / C | "not confirmed there" for LiHua/Qwen |
| CE | No setting significant after Holm | D | "cannot attribute a gain to the cross-encoder" |
| SET (C3) | Only MHR/Phi +2.83 [+1.67, +3.99]; others indistinguishable from zero | A-kp / D | "depends on the generator and the dataset" |
| Original MiniRAG paper numbers (BM25, RAPTOR, HippoRAGv2, GraphRAG, LightRAG, MiniRAG) | Table 1 of ACL 2026 camera-ready (2026.acl-long.1721, p. 37126), GPT-4o judge; all 24 cells verified against PDF | G | Table 1 block (a), italicised, unbolded, no differences computed |
| 93.7% / 47.3% answer-bearing chunks | LiHua dev, Qwen (diagnostic) | diagnostic | Reported as diagnostic on dev questions |
| Source evidence, tokens, question types, judge self-consistency & cross-judge | `generated/selection_evidence.tex`, `selection_by_type.tex`, `judge_agreement.tex`, `cross_judge.tex`; Phi numbers from verified results | descriptive | No hypothesis tests |

## Remaining Items Before Submission

- Author names, emails, ORCID, affiliations (`[CHECK]` in `main.tex`), acknowledgements, funding, and author contributions.
- AI-assisted writing disclosure (JIIS requires stating this in Methods or an equivalent section).
- JIIS prefers figures in EPS/TIFF: Figure 1 is drawn with TikZ in `fig_overview.tex` and exported to `Fig1.eps` if requested by editors.
- No controlled QA-level comparison with NaiveRAG/BM25/RRF under the same protocol yet (noted in Section 4.6).
