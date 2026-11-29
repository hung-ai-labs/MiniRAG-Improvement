"""Generation and judging of the development cohort for the full evaluation."""
from __future__ import annotations

import os

from reproduce import mhr_full as full
from reproduce.mhr_st.common import append, read, records, sha, write


def setup():
    from reproduce.mhr_set import deferred, offline

    offline.guard(network=True)
    # Redirect the existing operators' serving log and judge paths to this run.
    deferred.r.OUT = full.OUT
    return deferred


def inputs():
    whole, dev, _ = full.questions()
    path = full.dev_contexts_path()
    manifest = read(full.OUT / "context_manifest.json")
    if manifest["generation_seed"] != full.SEED or sha(path) != manifest["contexts_sha256"]:
        raise ValueError("Prepared contexts do not match the fixed evaluation")
    if full.SEED != full.FROZEN_SEED and manifest.get("dev_context_manifest_sha256") != sha(
            full.FROZEN_OUT / "context_manifest.json"):
        raise ValueError("Prepared contexts do not identify the frozen out-of-fold manifest")
    if full.PHI and manifest.get("model") != full.profile.MODEL:
        raise ValueError("Prepared contexts do not identify the registered Phi model")
    context_rows = full.keyed(records(path))
    if set(context_rows) != set(dev) or any(set(r["contexts"]) != set(full.ARMS) for r in context_rows.values()):
        raise ValueError("Incomplete contexts for an evaluation configuration")
    return {qid: whole[qid] for qid in whole if qid in dev}, context_rows


def distinct_rows(dev, contexts):
    inputs, mapping, values = [], {}, {}
    for qid, row in dev.items():
        unique = {}
        mapping[qid] = {}
        for arm in full.ARMS:
            context = contexts[qid]["contexts"][arm]
            if context not in unique:
                key = f"{qid}-ctx{len(unique)}"
                unique[context] = key
                inputs.append(row | {"query_id": key})
                values[key] = {"status": "ok", "context": context}
            mapping[qid][arm] = unique[context]
    return inputs, values, mapping


def phi_c0_answers(contexts):
    context_path = full.DEV_C0 / "contexts.jsonl"
    answer_path = full.DEV_C0 / "answers.jsonl"
    summary = read(full.DEV_C0 / "answers_summary.json")
    if (summary["contexts_sha256"] != sha(context_path)
            or summary["files_sha256"][answer_path.name] != sha(answer_path)):
        raise ValueError("Frozen Phi C0 answers changed")
    c0 = full.keyed(records(context_path))
    if set(c0) != set(contexts) or any(c0[qid]["context"] != row["contexts"]["C0"] for qid, row in contexts.items()):
        raise ValueError("Prepared Phi contexts differ from frozen C0 answers")
    answers = full.keyed(records(answer_path))
    if set(answers) != set(c0) or any(row["context_status"] != "ok" for row in answers.values()):
        raise ValueError("Incomplete development Phi C0 answers")
    return answers


def answers():
    dev, contexts = inputs()
    rows, values, mapping = distinct_rows(dev, contexts)
    destination = full.OUT / "generation"
    path = destination / "answers.jsonl"
    cached = full.keyed(records(path))
    if set(cached) - set(values):
        raise ValueError("Generation journal contains unrelated questions")
    if full.PHI and full.SEED == full.FROZEN_SEED:
        for qid, row in phi_c0_answers(contexts).items():
            key = mapping[qid]["C0"]
            answer = row | {"query_id": key}
            if key not in cached:
                append(path, answer)
                cached[key] = answer
            elif cached[key] != answer:
                raise ValueError(f"Cached Phi C0 answer differs for {qid}")
    pending = [row for row in rows if row["query_id"] not in cached]
    if pending:
        missing = [name for name in ("MINIRAG_SLM_URL", "MINIRAG_SLM_KEY") if not os.environ.get(name)]
        if missing:
            raise SystemExit("SLM serving environment is missing: " + ", ".join(missing))
        if not full.PHI:
            from reproduce import modal_account
            modal_account.check({"MINIRAG_SLM_URL": os.environ["MINIRAG_SLM_URL"]})
        operator = setup()
        import phased_qa as phased
        from minirag.base import QueryParam

        destination.mkdir(parents=True, exist_ok=True)
        phased.apply_env("C0", full.SEED)
        operator.configure_slm(phased, full.SEED)
        rag = phased.build(destination / "work", llm_max_async=32)
        phased.traced(destination, lambda: phased.answer_phase(rag.llm_model_func, rows, values, "mini", path,
                                                                QueryParam().response_type))
    if set(full.keyed(records(path))) != set(values):
        raise ValueError("Generation incomplete")
    print(f"Generated {len(values)} distinct contexts for {len(dev)} questions across five configurations.")


def judge_batch(operator, destination, question_rows, answer_rows, rounds):
    operator.ensure_csv(destination / "questions.csv", list(question_rows[0]), question_rows)
    operator.ensure_csv(destination / "answers.csv", list(answer_rows[0]), answer_rows)
    run_dir = destination / "run"
    operator.run_judge(destination / "questions.csv", destination / "answers.csv", run_dir, rounds)
    expected = {(row["query_id"], p) for row in question_rows for p in (1, 2, 3)}
    records_by_pass = {}
    for row in records(run_dir / "judge.jsonl"):
        key = (row["query_id"], row["pass"])
        if key in records_by_pass or row["status"] not in {"ok", "unparsed"}:
            raise ValueError(f"Invalid judge record for {key}")
        records_by_pass[key] = row["label"]
    if records_by_pass.keys() != expected:
        raise ValueError(f"Judge pass coverage differs for {destination}")
    return records_by_pass


def judge(rounds, *, phi_baseline=False):
    if rounds < 1:
        raise ValueError("At least one judge attempt round is required")
    dev, contexts = inputs()
    _, values, mapping = distinct_rows(dev, contexts)
    if phi_baseline:
        mapping = {qid: {"C0": arms["C0"]} for qid, arms in mapping.items()}
        answers = {mapping[qid]["C0"]: row for qid, row in phi_c0_answers(contexts).items()}
    else:
        answers = full.keyed(records(full.OUT / "generation/answers.jsonl"))
        if set(answers) != set(values):
            raise ValueError("Run the complete generation phase before judging")
    batches = {"baseline": ([], []), "other": ([], [])}
    by_arm = {}
    for qid, row in dev.items():
        unique = {}
        by_arm[qid] = {}
        for arm, key in mapping[qid].items():
            prediction = answers[key]["answer"]
            if prediction not in unique:
                key = f"{qid}-answer{len(unique)}"
                unique[prediction] = key
                use_archived_baseline = full.PHI and full.SEED == full.FROZEN_SEED and arm == "C0"
                question_rows, answer_rows = batches["baseline" if use_archived_baseline else "other"]
                question_rows.append(row | {"query_id": key})
                answer_rows.append({"Question": row["Question"], "Gold Answer": row["Gold Answer"],
                                    "minirag": prediction})
            by_arm[qid][arm] = unique[prediction]
    operator = setup()
    destination = full.OUT / "judging"
    records_by_pass = {}
    for batch, (question_rows, answer_rows) in batches.items():
        if question_rows:
            path = destination / "c0" if batch == "baseline" else destination
            records_by_pass.update(judge_batch(operator, path, question_rows, answer_rows, rounds))
    result = []
    for qid in dev:
        verdicts = {arm: full.majority([records_by_pass[key, p] for p in (1, 2, 3)])
                    for arm, key in by_arm[qid].items()}
        result.append({"query_id": qid, "verdicts": verdicts})
    if phi_baseline:
        _, _, test = full.questions()
        manifest = read(full.OUT / "context_manifest.json")
        labels = full.verified_test_labels("C0", test, manifest)
        labels.update({row["query_id"]: row["verdicts"]["C0"] for row in result})
        summary = full.quality(labels)
        write(full.OUT / "c0_results.json", {"model": manifest["model"], "generation_seed": full.SEED,
                                             "judge": full.JUDGE, "C0": summary})
        print(f"Phi C0: {summary['n']} questions, ACC {summary['acc']:.2f}%, ERR {summary['err']:.2f}%.")
        return
    path = full.OUT / "dev_verdicts.jsonl"
    if not path.exists():
        operator.offline.jsonl(path, result)
    elif records(path) != result:
        raise ValueError("Stored dev verdicts differ")
    full.summarize()
