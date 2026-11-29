# Operational deviations / amendments, Phi ladder (review/mhr_phi_20261118)

## 2026-11-19 ~11:45 (UTC+7): keyword output that crashes MiniRAG's own query code (amendment, before any Phi verdict)
- Test seed 202, mhr-0315: Phi's keyword reply is malformed JSON (an unescaped quote inside a list item). MiniRAG's
  minirag_query repairs it with json_repair, which yields a non-string item (the integer 2023) among the first five
  entities_from_query; the embedding call then raises ValueError and the context worker dies (deterministically; 8
  watchdog restarts). Scan of all Phi caches so far: dev s101 0, test s101 0, test s202 1 (this one) of 4,712.
- Rule: a query whose frozen keyword reply, parsed exactly as minirag_query parses it (json_repair.loads, the
  answer_type_keywords list, entities_from_query[:5]), contains a non-string item is treated as MiniRAG's own
  keyword-parse failure: no retrieval, status `early_exit`, answer = PROMPTS["fail_response"] (what minirag_query
  returns on every other keyword-parse error). The keyword reply is not re-asked or edited. The same rule applies in
  every Phi row (C0, ST, F, CE, set share the frozen caches), so the query stays a failure throughout; counts are
  reported per seed. Qwen caches contain no such reply (checked), so the Qwen ladder is unaffected.

## Modal workspace / credit log
- 2026-11-18 22:20 – 2026-11-19 03:47: full Phi index on workspace nguyenhuuanhtai426 (cost of month 6.03 → 19.81 USD).
- 2026-11-19 03:50 – ~09:45: C0 dev s101, test s101, keywords s202 on the same workspace (month cost 25.73 USD at 11:24;
  hard cap 30 USD). Remaining Phi generation moves to another workspace (same app file, logged here when it happens).

## 2026-11-19 ~15:40 (UTC+7): JSONL reader fix (no data changed; before any Phi verdict)
- Test seed 202 C0: Phi wrote the character U+0085 (NEL) inside 2 of 2,156 answers. The writer is correct
  (json.dumps(ensure_ascii=False) + "\n"; 2,156 records, one per "\n"), but three frozen readers split with
  str.splitlines(), which also breaks on U+0085 (and U+2028/2029, \x0b, \x0c, \x1c-\x1e): phased_qa.read_jsonl,
  judge_run.read_records, reproduce.mhr_st.common.records. The s202 answer step therefore failed when it re-read its own
  complete file (14:25-14:56, after all 2,156 answers had been written).
- Fix: reproduce/mhr_phi/jsonl.py replaces the three readers in memory under the Phi profile with copies that split on
  "\n" only. Test (reproduce/mhr_phi/test_jsonl.py): the only file with such characters is s202 answers.jsonl (2) and it
  now reads as 2,156 records; 26 other Phi and Qwen JSONL files read identically with old and new readers. The Qwen
  ladder never met such a character, so its results are unaffected.
- 2026-11-19 15:01: C0 paused by the cost watchdog at 29.30 USD on workspace nguyenhuuanhtai426 (user-set stop 29,
  cap 30). s202 answers are complete on disk; the next `c0 execute` (new workspace) finalizes s202 without new
  generation, then runs s303.

## 2026-11-20 15:20 (UTC+7): workspace switch to `djicz` (operational; before any Phi verdict)
- Both earlier workspaces are retired (nguyenhuuanhtai36 disabled by Modal on 2026-11-17, nguyenhuuanhtai426 out of
  credit). Remaining Phi (and Qwen full-evaluation) generation runs on workspace `djicz`, Modal profile `djicz`.
- Deployed unchanged app files (identical to HEAD): reproduce/modal_slm_phi.py sha256 296a45f1…f17f45a8 as app
  `minirag-slm-phi-ropefix` (ROPE_FIX = True), reproduce/modal_slm.py sha256 ac7ac494…c5b63a4e3421 as `minirag-slm`.
  Same Secret name `minirag-slm-key` (value reset to the operator's key) and same Volume names; the workspace's
  `minirag-hf-cache` volume predates this run. Hugging Face `main` of microsoft/Phi-3.5-mini-instruct checked at the
  switch: 2fe192450127e6a83f7441aef6e3ca586c338b77, the registered revision.
- Metered cost of the month on `djicz` at the switch: 1.71 USD (prior use by the workspace owner). The serving check
  of the next `c0 execute` records model names and vLLM version on the new endpoint.
- New guard reproduce/modal_account.py (called by reproduce/mhr_phi/launch.py for online stages and by
  reproduce/mhr_full_online.py): refuses to run unless the SLM URL and the active Modal profile both belong to
  MODAL_WORKSPACE and neither is listed in MODAL_RETIRED_WORKSPACES. It sends no SLM or judge request and changes no
  ladder input.
- Served-revision evidence on `djicz` (endpoint exposes no revision field): the `minirag-hf-cache` volume holds one
  Phi snapshot, hub/models--microsoft--Phi-3.5-mini-instruct/snapshots/2fe192450127e6a83f7441aef6e3ca586c338b77, and
  refs/main reads the same commit (checked 2026-11-20 23:40). The running container's `vllm serve` command line
  carries `--hf-overrides` with rope_type longrope and short_factor == long_factor (48 factors), checked 21:00.
- C0 test s202 finalized from the stored answers and C0 test s303 ran on `djicz` (2026-11-20 19:04–23:35). Two
  transient stops, both resumed by the watchdog without re-asking a stored request: a Modal "Missing request" error
  during s303 keywords (19:24) and repeated cold-start timeouts of the serving check before s303 answers (~21:30–22:40).
  Month cost on `djicz` 2.23 → 6.36 USD.

## 2026-11-21 12:00 (UTC+7): +CE/+set read the frozen Phi +F pool (implementation of the registered clarification; before any Phi CE logit, CE/SET context or answer existed)
- The registered rule on Phi dev400 chose `native@120` (coverage.json: native@120 132, native@all 139 full-evidence
  of 353 labelled, tolerance 8; f/dev_offline/coverage.json sha256 19d7015c…, f/model_F.json pool native@120,
  sha256 4a933b4d…). +F test contexts and answers were built with it (2026-11-21 01:00–09:20).
- PROTOCOL.md "Clarification (2026-11-18 23:00)" fixes the Phi meaning of "the pool": the pool the rule selects on Phi
  dev, frozen in +F and used unchanged by +CE and +set. The Qwen CE/SET code spells that pool as the literal
  'native@all' (four gates plus provenance labels), which the RUNBOOK lists under "Blocked".
- Implementation: reproduce/mhr_phi/profile.py (sha256 880d06e8…) rewrites, in memory and only under the Phi profile,
  each exact 'native@all' literal in mhr_ce.offline, mhr_ce.run, mhr_ce.verify_offline, mhr_set.study, mhr_set.run and
  mhr_set.verify_offline to `_phi.f_pool()`, which returns the pool recorded in both coverage.json and model_F.json
  (and fails if they differ). Checked: 9 literals → 9 calls, none left; Qwen files under reproduce/mhr_ce, mhr_set and
  mhr_f unchanged (git diff empty); reproduce.mhr_phi.test_profile passes. CE logits are computed on each pool
  record's full candidate list (`final_full`), a superset of native@120, so the scoring step is unaffected.
- Consequence for reporting: within the Phi ladder F, CE and set share one pool, so each paired step changes one
  component, as on Qwen. Qwen (native@all) and Phi (native@120) differ in pool size; cross-SLM statements stay
  descriptive, as registered.

## 2026-11-21 12:40 (UTC+7): CE offline checks under Phi, kwguard event log in add-only steps (operational; before any CE answer or verdict)
- reproduce.mhr_ce.verify_offline asserts 83845 cross-fitted dev rows, the Qwen dev400 native@all pair count. Under
  Phi it was run with that one literal replaced by the count computed from the Phi dev pools and the frozen pool
  (native@120: 47705), which equals model_CE.json rows. All other checks unchanged and passed
  (ce/offline_validation.json). CE step A: model_CE.json pool native@120, GPU/CPU logit gap 9.5e-6.
- CE contexts s202 first failed at mhr-0315 (the registered keyword-guard query): kwguard appends a copy of each
  guard event to review/mhr_phi_20261118/kwguard_events.jsonl, which the CE add-only audit guard refuses (write outside
  CE directories). No context was written. reproduce/mhr_phi/kwguard.py (sha256 974f7a09…) now skips that shared
  event-log append only when the CE/SET add-only guard refuses it; the record still carries 'keyword_guard' and the
  summaries count it. The failure marker was moved, not deleted, to ce/failed_attempts/. Rerun s202 and s303
  passed all checks. Keyword-guard queries: s202 mhr-0315, s303 mhr-1978 (one each, same rule in every Phi row).

## 2026-11-21 17:20 (UTC+7): all Phi generation complete on `djicz`
- C0 (s303 + s202 finalize), ST, F, CE and SET contexts and answers for test seeds 101/202/303 are complete. Every
  row's new answers were screened before judging (empty, U+FFFD/control characters, 6+ word loops, CJK): CE has one
  local word loop (s101 mhr-2249) and one stray CJK token (s303 mhr-1092) in 5,172 new answers, at the base rate of
  earlier Phi answers (9 of 19,404 with a 4+ word repeat); answers are kept unchanged, as registered. The vllm serve
  command line was re-read on the container that served CE: --hf-overrides longrope, short_factor == long_factor.
- SET step A on Phi dev (pool native@120) froze beta 0.5, tau 0.1; reproduce.mhr_set.verify_offline passed unchanged.
- Credits used on `djicz` this month: 27.19 USD at 17:12 (1.42 before the switch). App minirag-slm-phi-ropefix stopped
  at 17:15; the remaining steps (Gemini judging, secondary checks, reports) make no SLM request.

## 2026-11-21 18:20 (UTC+7): `unparsed` rule extended to every Phi row (amendment; before any Phi majority, ACC or McNemar number was computed or viewed)
- C0 test s202, mhr-2074: all three passes return the fenced reply
  "```markdown\nneither\n```" on every ask (30+ attempt cycles, 6,465 of 6,468 slots otherwise parsed), which the
  strict one-label contract of judge_run marks parse_failed, so `mhr_st.finish` cannot complete.
- The registered Phi protocol applies the 2026-11-18 SET amendment (a (query, pass) still parse_failed after 5 attempt
  cycles is recorded as `unparsed`, counts as NOT accurate and as neither ERR nor Neither; Fleiss kappa over rows
  with three parsed labels) to +set only. Decision (operator, 2026-11-21): apply the same rule, unchanged, to every
  Phi row's judging (C0, ST, F, CE, SET), so all rows share one judging contract. The parser and prompt are unchanged
  and no free-text or fenced reply is mapped to a label. Counts of unparsed slots are reported per row and seed.
- Expected effect: the slot's raw replies already say "neither" (not accurate), so ACC is the same under either
  reading; ERR/Neither exclude it. With identical-answer verdict sharing, a shared answer carries the same label in
  both rows of a pair.
- Implementation (in memory, Phi profile only; Qwen and frozen files unchanged): reproduce/mhr_phi/unparsed.py
  (sha256 0ca7c735…) wraps judge_run.read_records after the JSONL fix: a slot whose journal holds >= 5 parse_failed
  records and no ok record reads as status ok, label 'unparsed', with 'unparsed_rule' and 'parse_failed_cycles'.
  reproduce/mhr_phi/profile.py (sha256 c17f0fd1…) loads judge_run with it and adds 'unparsed' to the allowed per-question
  majorities in the ST and CE report checks (mhr_st.report, mhr_ce.run). Checked on st/test/C0_s202: 6,465 slots
  unchanged, the 3 mhr-2074 slots (24 parse_failed cycles each) read as unparsed, majority unparsed, summary rates
  sum to 99.95% (1/2156 outside accurate/error/neither/no_majority). test_profile and test_jsonl pass. Fleiss kappa
  in the Phi secondary checks is to be computed over rows with three parsed labels, as for SET.

## 2026-11-26 (UTC+7): Modal workspace for the full 2,556-question supplement

- The `djicz` profile failed authentication. Baseline dev judging continued with the archived Phi C0 replies. The user authenticated workspace `nguyenhuuanhtai23` for the remaining 1,166 distinct Phi generations at seed 101. The starting metered and billed costs both read 0.00 on that workspace.
- The original deployment failed to build because the Modal PyPI mirror timed out. Deployment succeeded with a temporary copy of `reproduce/modal_slm_phi.py` specifying `https://pypi.org/simple` as the package index. It used Modal image builder 2025.06 and retained vLLM 0.11.0, `huggingface_hub` 0.35.3, the A100-80GB, and the LongRoPE override. The resulting image installed Transformers 4.57.6. Before deployment the Hugging Face model API reported revision `2fe192450127e6a83f7441aef6e3ca586c338b77`.
- The running container's `minirag-hf-cache` volume included that model snapshot. The app log showed identical `short_factor` and `long_factor` arrays. The run recorded the two registered served model names and vLLM 0.11.0 in `full/serving_checks.jsonl`.
- Generation completed with all 1,166 successful response records identifying `microsoft/Phi-3.5-mini-instruct`. Together with 400 archived C0 answers there were 1,566 unique context responses, all with context status `ok`. Identical answers yielded 1,162 distinct new answers for Gemini to judge three times. Modal billing reported $1.30 metered and $0.00 billed immediately after generation.
