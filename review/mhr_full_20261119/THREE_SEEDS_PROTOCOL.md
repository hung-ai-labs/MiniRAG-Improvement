# Full MultiHop-RAG Evaluation Across Three Generation Seeds

Each configuration (C0, ST, F, CE and SET) is scored on all 2,556 questions for each SLM and each generation seed (101, 202, 303). The full set combines the 2,156 held-out test questions and 400 development questions with locked IDs and splits. The 2,156 held-out test results are kept separate for generalisation claims.

Saved test verdicts for each seed are reused unchanged. On the 400 development questions, the locked seed-101 dev contexts are reused across all three generation seeds. F and CE use out-of-fold scores; SET selects its parameters inside each outer fold's training split. Because dev contexts are held fixed, variation on the dev slice reflects answer generation and judging under that setting. Phi retains the same LongRoPE configuration used in the seed-101 evaluation.

Judging uses `gemini-3.5-flash-lite` with the locked Step 2 rubric. The prompt supplies the question, gold answer and model answer. The judge runs three passes and takes the majority label. Configurations producing identical answers to the same question within a seed share verdicts. The retry policy and `unparsed` rule from the SET protocol are preserved.

For each seed and configuration, ACC and ERR are the percentages of `accurate` and `error` majority labels over all 2,556 questions. The denominator includes every question, including `no_majority` and `unparsed` outcomes. Tables report the mean and sample standard deviation (`±`) across the three generation seeds for each SLM.

Seed-101 results remain at each run's root directory. Hashed inputs, generation logs, three-pass judge logs and results for seeds 202 and 303 live in `s202/` and `s303/`. The `aggregate` command re-reads per-question verdicts, verifies all 2,556 IDs for every seed, and writes `results_three_seeds.json` with input SHA-256 digests. Serving logs record the model and vLLM version for every additional run.

## Execution Log

- Phi seeds 202 and 303 each have 1,566 valid generation responses. Prompt hashes match seed 101 across all 1,566 requests per seed. Responses confirm model `microsoft/Phi-3.5-mini-instruct` and the 1,024-token output cap, with 283 and 284 responses respectively hitting the cap.
- Phi seed 303 was resumed after two transient Modal API errors; logs preserve both the errors and the successful responses per request.
