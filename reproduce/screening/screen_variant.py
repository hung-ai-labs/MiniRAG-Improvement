"""Staged retrieval-variant screening (Stages A-C, pre-registered 2026-09-14).

    reproduce/screening/run_screen.sh --variant b1 --stage offline   # Stage A (CPU; populates parser cache if missing)
    reproduce/screening/run_screen.sh --variant v3 --stage canary    # freeze V3 canary -- once
    reproduce/screening/run_screen.sh --variant b1 --stage canary    # Stage B, sequential batches 40 / 40 / 20
    reproduce/screening/run_screen.sh --variant v3 --stage dev       # expand frozen V3 to dev 200 -- once
    reproduce/screening/run_screen.sh --variant b1 --stage dev       # Stage C (only if canary PROMOTE)

- Accepts only questions in logs/devset.csv (asserted). No Stage D here: the 435 held-out questions use separate commands.
- Deterministic screening mode: parser cached by prompt SHA-256, generation uses seed 20260914.
- Questions whose chunk list, context SHA-256 and prompt SHA-256 match frozen V3 reuse V3's answer and verdict;
  only questions with changed context are generated and judged (1 pass).
- Reports: logs/screening/<variant>/<stage>_report.{txt,json}; answers: logs/screening/<variant>/answers.jsonl.
"""
import argparse, asyncio, csv, hashlib, json, math, os, statistics as st, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "reproduce"))
sys.path.insert(0, ROOT)

SEED = 20260914
D = 0.209                      # flip rate between two runs of the same config (fixed V3 repeats)
T_NONDEV = 4.18                # generation-noise threshold on 435 questions (reporting only)
VARIANTS = {"v3": "rrf", "vec": "vector", "b1": "rrf_bm25", "b2": "vector_bm25", "ce1": "vector_bm25",
            "ce1_lite": "vector_bm25"}
# Experimental reranking modes. Variants not listed here have MINIRAG_RERANK unset so B2 is untouched.
RERANK = {"ce1": "ce1", "ce1_lite": "ce1_lite"}
ADVISORY = "(advisory) "                # gate still runs and prints, but does not block decision
BASE_ENV = {"MINIRAG_ANSWER_TYPE_FIX": "1", "MINIRAG_PATH2CHUNK_FIX": "0", "MINIRAG_CHUNK_CUT": ""}
PREDICTION = {"b1": "full-evidence 72.8% · chunk retention 75.8% (dev probe)", "b2": "full-evidence 83.9% · chunk retention 86.0% (dev probe)"}
OUT = os.path.join(ROOT, "logs", "screening")
KW_CACHE = os.path.join(OUT, "cache", "kw_cache.jsonl")
FROZEN = os.path.join(OUT, "frozen", "v3.jsonl")
# Reference baseline for canary/dev. Defaults to frozen V3; CE1 compares against B2 to isolate one variable.
BASES = {"v3": FROZEN, "b2": os.path.join(OUT, "b2", "answers.jsonl")}
DEV_W = {"Single": 159 / 200, "Multi": 21 / 200, "Null": 20 / 200}
LABELS = ("accurate", "error", "neither")


def sigma(m):
    return math.sqrt(D * m)


def mcnemar_p(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)


def med(xs):
    xs = [x for x in xs if x is not None]
    return st.median(xs) if xs else None


def load_jsonl(path):
    out = {}
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                out[r["question"]] = r            # last record wins (resume)
    return out


def append_jsonl(path, rec):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def cache_size():
    return sum(1 for l in open(KW_CACHE, encoding="utf-8") if l.strip()) if os.path.exists(KW_CACHE) else 0


# ---------------------------------------------------------------- question set (dev only)
def dev_rows():
    rows = list(csv.DictReader(open(os.path.join(ROOT, "logs", "devset.csv"), encoding="utf-8")))
    assert len(rows) == 200 and len({r["Question"] for r in rows}) == 200
    return rows


def question_set(stage):
    dev = {r["Question"] for r in dev_rows()}
    if stage == "canary":
        rows = list(csv.DictReader(open(os.path.join(HERE, "canary100.csv"), encoding="utf-8")))
        assert len(rows) == 100
    else:
        rows = [dict(r, batch="1") for r in dev_rows()]
    for r in rows:
        assert r["Question"] in dev, f"non-dev question blocked: {r['Question'][:70]}"
    return rows


def gold_map():
    g = {}
    for line in open(os.path.join(ROOT, "logs", "diag_path2chunk.jsonl"), encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            if r.get("gold"):
                g[r["question"]] = r["gold"]
    return g


# ---------------------------------------------------------------- retrieval, generation, judging
def set_env(variant, ctx_log, cache_only):
    os.environ.update(BASE_ENV)
    os.environ.update({"MINIRAG_CHUNK_FUSION": VARIANTS[variant], "MINIRAG_CONTEXT_LOG": ctx_log,
                       "MINIRAG_KW_CACHE": KW_CACHE, "MINIRAG_SLM_SEED": str(SEED)})
    if variant in RERANK:
        os.environ["MINIRAG_RERANK"] = RERANK[variant]
    else:
        os.environ.pop("MINIRAG_RERANK", None)
    for k in ("MINIRAG_TRUNCATE_SOURCES", "MINIRAG_MAX_TOKEN_TEXT_UNIT"):
        os.environ.pop(k, None)
    if cache_only:
        os.environ["MINIRAG_KW_CACHE_ONLY"] = "1"
    else:
        os.environ.pop("MINIRAG_KW_CACHE_ONLY", None)


async def run_query(rag, q, variant, only_ctx, cache_only):
    from minirag import QueryParam
    log = os.path.join(OUT, "cache", f"ctx_{os.getpid()}.jsonl")
    os.makedirs(os.path.dirname(log), exist_ok=True)
    if os.path.exists(log):
        os.remove(log)
    set_env(variant, log, cache_only)
    t0 = time.perf_counter()
    out = await rag.aquery(q, QueryParam(mode="mini", only_need_context=only_ctx))
    ms = 1000 * (time.perf_counter() - t0)
    lines = [l for l in open(log, encoding="utf-8") if l.strip()] if os.path.exists(log) else []
    return out, (json.loads(lines[-1]) if lines else None), ms


def prompt_sha(q, ctx):
    from minirag import QueryParam
    from minirag.prompt import PROMPTS
    sp = PROMPTS["rag_response"].format(context_data=ctx, response_type=QueryParam().response_type)
    return hashlib.sha256((sp + "\x00" + q).encode("utf-8")).hexdigest()


async def contexts(rag, rows, variant, cache_only):
    res = {}
    for r in rows:
        q = r["Question"]
        out, rec, _ = await run_query(rag, q, variant, True, cache_only)
        if rec is None:        # parser failed or graph returned no nodes/edges -> fixed fail_response
            res[q] = {"none": True, "context_sha256": "NONE", "prompt_sha256": "NONE", "chunk_ids": [],
                      "ranked_ids": [], "tokens": None, "sources_tok": None, "retrieval_ms": None,
                      "graph_seeds": None, "graph_paths": None, "rerank_ms": None}
        else:
            res[q] = {"none": False, "context_sha256": rec["context_sha256"], "prompt_sha256": prompt_sha(q, out),
                      "chunk_ids": rec["chunk_ids"], "ranked_ids": rec["ranked_ids"],
                      "tokens": rec["sources_tok"] + rec["entities_tok"], "sources_tok": rec["sources_tok"],
                      "retrieval_ms": rec["retrieval_ms"], "graph_seeds": rec.get("graph_seeds"),
                      "graph_paths": rec.get("graph_paths"), "rerank_ms": rec.get("rerank_ms")}
    return res


def same_context(a, b):
    return (a["context_sha256"] == b["context_sha256"] and a["chunk_ids"] == b["chunk_ids"]
            and a["prompt_sha256"] == b["prompt_sha256"])


def wait_for_qa():
    while subprocess.run(["pgrep", "-f", "Step_1_QA.py"], capture_output=True).returncode == 0:
        print(time.strftime("%H:%M"), "Step_1_QA is running -- waiting 60s (no parallel generation)", flush=True)
        time.sleep(60)


async def generate(rag, q, variant, ctx):
    from minirag.prompt import PROMPTS
    if ctx["none"]:
        return {"answer": PROMPTS["fail_response"].replace("\n", "").replace("\r", ""), "gen_ms": 0.0,
                "generated": False}
    for attempt in range(3):
        try:
            out, rec, ms = await run_query(rag, q, variant, False, True)
            break
        except Exception as e:     # noqa: BLE001
            print(f"  generation error ({attempt + 1}/3): {e}", flush=True)
            await asyncio.sleep(30)
    else:
        return None
    sha = rec["context_sha256"] if rec else "NONE"
    if sha != ctx["context_sha256"]:
        sys.exit(f"ASSERT: generation context hash mismatch ({q[:60]}) -- non-deterministic pipeline, stopping")
    return {"answer": (out or "").replace("\n", "").replace("\r", ""), "gen_ms": round(ms, 1), "generated": True,
            "endpoint": os.environ.get("MINIRAG_SLM_URL", "")}


def judge(items, tag, vdir):
    """1 judge pass via Step_2_evaluate.py (clean env without SLM vars). items: [(question, gold, answer)]."""
    if not items:
        return {}
    os.makedirs(vdir, exist_ok=True)
    inp, outp = os.path.join(vdir, f"judge_{tag}.csv"), os.path.join(vdir, f"judge_{tag}_judged.csv")
    with open(inp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Question", "Gold Answer", "minirag"])
        w.writerows(items)
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("MINIRAG_") and k not in ("GEMINI_API_BASE", "GEMINI_API_KEY_ONLY")}
    env.update(GEMINI_RPM="13", GEMINI_TPM="3000", PYTHONUNBUFFERED="1")
    for attempt in range(3):
        rc = subprocess.run([sys.executable, os.path.join(ROOT, "reproduce", "Step_2_evaluate.py"), "--inputpath", inp,
                             "--output", outp, "--repeats", "1"], cwd=ROOT, env=env,
                            stdout=subprocess.DEVNULL).returncode
        if rc == 0:
            break
        print(f"  judge had failed calls -- waiting 120s before retry ({attempt + 1}/3)", flush=True)
        time.sleep(120)
    got = {}
    if os.path.exists(outp):
        for r in csv.DictReader(open(outp, encoding="utf-8")):
            if r["run"] == "1" and r["verdict"] in LABELS:
                got[r["question"]] = r["verdict"]
    return got


# ---------------------------------------------------------------- statistics and gates
def compare(rows, base, var):
    types = {r["Question"]: r["Type"] for r in rows}
    qs = [r["Question"] for r in rows if base.get(r["Question"]) in LABELS and var.get(r["Question"]) in LABELS]
    acc = lambda d, q: d[q] == "accurate"  # noqa: E731

    def updown(qq):
        u = sum(acc(var, q) and not acc(base, q) for q in qq)
        dn = sum(acc(base, q) and not acc(var, q) for q in qq)
        return u, dn

    def rate(d, qq, lab):
        return 100 * sum(d[q] == lab for q in qq) / len(qq) if qq else None

    up, down = updown(qs)
    by = {}
    for t in DEV_W:
        tq = [q for q in qs if types[q] == t]
        u, dn = updown(tq)
        by[t] = {"n": len(tq), "base_acc": rate(base, tq, "accurate"), "var_acc": rate(var, tq, "accurate"),
                 "up": u, "down": dn, "net": u - dn}
    adj = lambda d: sum(DEV_W[t] * (rate(d, [q for q in qs if types[q] == t], "accurate") or 0) for t in DEV_W)  # noqa: E731
    return {"n": len(qs), "excluded": len(rows) - len(qs), "up": up, "down": down, "net": up - down,
            "mcnemar_p": mcnemar_p(up, down), "base": {l: rate(base, qs, l) for l in LABELS},
            "var": {l: rate(var, qs, l) for l in LABELS},
            "err_delta_count": sum(var[q] == "error" for q in qs) - sum(base[q] == "error" for q in qs),
            "by_type": by, "adj_base_acc": adj(base), "adj_var_acc": adj(var)}


def safety(s, var_ctx, base_ctx, rows, stage, variant=None):
    qs = [r["Question"] for r in rows]
    vt, bt = med(var_ctx[q]["tokens"] for q in qs), med(base_ctx[q]["tokens"] for q in qs)
    vm, bm = med(var_ctx[q]["retrieval_ms"] for q in qs), med(base_ctx[q]["retrieval_ms"] for q in qs)
    err_lim = 3 if stage == "canary" else 4
    checks = {"Null net ≥ −3": s["by_type"]["Null"]["net"] >= -3,
              "Multi net ≥ −3": s["by_type"]["Multi"]["net"] >= -3,
              f"error count delta <= +{err_lim}": s["err_delta_count"] <= err_lim,
              "median context tokens +/-5%": bool(vt and bt and abs(vt / bt - 1) <= 0.05)}
    def rerank_time_gates():
        # Reranker timing gates: 50 ms gate is advisory (calibrated for BM25); actual gates are CE1 <= 3000 ms and p95 <= 2x baseline.
        checks[ADVISORY + "extra retrieval <= 50 ms"] = bool(vm is not None and bm is not None and vm - bm <= 50)
        rr = [c["rerank_ms"] for c in var_ctx.values() if c.get("rerank_ms") is not None]
        checks["rerank time <= 3000 ms/question (CE1 gate 8)"] = bool(rr) and max(rr) <= 3000
        pv = sorted(c["retrieval_ms"] for c in var_ctx.values() if c["retrieval_ms"] is not None)
        pb = sorted(c["retrieval_ms"] for c in base_ctx.values() if c["retrieval_ms"] is not None)
        p95 = lambda x: x[min(len(x) - 1, int(0.95 * len(x)))]  # noqa: E731
        checks["total retrieval p95 <= 2x baseline"] = bool(pv and pb) and p95(pv) <= 2 * p95(pb)

    if stage == "dev":
        if variant in RERANK:
            # Interleaved Stage B timing amendment (B2-specific); reranker variants use CE2 timing gates above.
            rerank_time_gates()
        else:
            # Pre-registered 2026-09-15 amendment: Stage C timing gate uses interleaved Stage B measurement.
            amd = os.path.join(OUT, variant or "", "canary_amendment.json")
            a = json.load(open(amd, encoding="utf-8")) if variant and os.path.exists(amd) else {}
            checks["retrieval timing: interleaved Stage B passed T1 & T2"] = bool(a.get("T1") and a.get("T2"))
        checks["Single net ≥ 0"] = s["by_type"]["Single"]["net"] >= 0
    elif variant in RERANK:
        rerank_time_gates()
    else:
        checks["extra retrieval <= 50 ms"] = bool(vm is not None and bm is not None and vm - bm <= 50)
    # Record percentiles so timing gates remain auditable afterwards.
    q95 = lambda xs: (sorted(xs)[min(len(xs) - 1, int(0.95 * len(xs)))] if xs else None)  # noqa: E731
    rv = [c["retrieval_ms"] for c in var_ctx.values() if c["retrieval_ms"] is not None]
    rb = [c["retrieval_ms"] for c in base_ctx.values() if c["retrieval_ms"] is not None]
    rr_all = [c["rerank_ms"] for c in var_ctx.values() if c.get("rerank_ms") is not None]
    return checks, {"tokens_var": vt, "tokens_base": bt, "retrieval_ms_var": vm, "retrieval_ms_base": bm,
                    "retrieval_p95_var": q95(rv), "retrieval_p95_base": q95(rb),
                    "rerank_p50": med(rr_all) if rr_all else None, "rerank_p95": q95(rr_all),
                    "rerank_max": max(rr_all) if rr_all else None}


def evidence(rows, ctxs, gold):
    rs = [r["Question"] for r in rows if r["Question"] in gold]
    G = sum(len(gold[q]) for q in rs)
    kept = sum(g in ctxs[q]["chunk_ids"] for q in rs for g in gold[q])
    full = sum(all(g in ctxs[q]["chunk_ids"] for g in gold[q]) for q in rs)
    return {"questions": len(rs), "gold_chunks": G, "retention": 100 * kept / G if G else None,
            "full": 100 * full / len(rs) if rs else None}


def fmt(x, nd=2):
    return "–" if x is None else f"{x:.{nd}f}".replace(".", ",")


def run_meta():
    """Record who ran the screening and against which endpoint (never logs keys)."""
    name = subprocess.run(["git", "config", "user.name"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return {"endpoint": os.environ.get("MINIRAG_SLM_URL", ""), "ran_by": name}


def write_report(vdir, stage, rep, lines):
    meta = run_meta()
    rep = {**rep, **meta}
    lines = lines[:2] + [f"Endpoint: {meta['endpoint'] or '-'} · ran by: {meta['ran_by'] or '-'}"] + lines[2:]
    os.makedirs(vdir, exist_ok=True)
    json.dump(rep, open(os.path.join(vdir, f"{stage}_report.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    open(os.path.join(vdir, f"{stage}_report.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def qa_lines(s, gens, judges, gens_total, judges_total, extra=()):
    bt = s["by_type"]
    t = lambda k: f"{bt[k]['up']} up / {bt[k]['down']} down (acc {fmt(bt[k]['base_acc'], 1)} -> {fmt(bt[k]['var_acc'], 1)}, n = {bt[k]['n']})"  # noqa: E731
    return ["QA:",
            f"- evaluated questions: {s['n']} (excluded {s['excluded']})",
            f"- new generations: {gens} (variant cumulative: {gens_total}) · judge calls: {judges} (cumulative: {judges_total})",
            f"- acc: {fmt(s['base']['accurate'])} → {fmt(s['var']['accurate'])} (Δ {fmt(s['var']['accurate'] - s['base']['accurate'])});"
            f" dev-weighted: {fmt(s['adj_base_acc'])} -> {fmt(s['adj_var_acc'])}",
            f"- err: {fmt(s['base']['error'])} -> {fmt(s['var']['error'])} (delta count {s['err_delta_count']:+d});"
            f" neither {fmt(s['base']['neither'])} → {fmt(s['var']['neither'])}",
            f"- Single: {t('Single')}", f"- Multi: {t('Multi')}", f"- Null: {t('Null')}",
            f"- paired: {s['up']} up / {s['down']} down, net {s['net']:+d} (McNemar p = {fmt(s['mcnemar_p'], 3)} -- reference only)",
            *extra]


def savings_line(gens_total, judges_total):
    return (f"Savings vs. 637 x 3 for this variant: generated {gens_total}/637 ({fmt(100 * (1 - gens_total / 637), 1)}% fewer),"
            f" judged {judges_total}/1,911 ({fmt(100 * (1 - judges_total / 1911), 1)}% fewer).")


# ---------------------------------------------------------------- freeze V3
async def freeze(rag, rows, stage, gold):
    frozen = load_jsonl(FROZEN)
    qid = {}
    for i, r in enumerate(csv.DictReader(open(os.path.join(ROOT, "dataset", "LiHua-World", "qa", "query_set.csv"),
                                          encoding="utf-8"))):
        qid.setdefault(r["Question"], i)
    new = [r for r in rows if r["Question"] not in frozen]
    print(f"Frozen V3: already have {len(rows) - len(new)}/{len(rows)} questions, need {len(new)} more", flush=True)
    parser_before, gens = cache_size(), 0
    if new:
        wait_for_qa()
        ctxs = await contexts(rag, new, "v3", cache_only=False)
        for r in new:
            q = r["Question"]
            g = await generate(rag, q, "v3", ctxs[q])
            if g is None:
                print("  skipping (3 generation failures):", q[:60], flush=True)
                continue
            gens += g["generated"]
            append_jsonl(FROZEN, {"question": q, "qid": qid[q], "type": r["Type"], "gold": r["Gold Answer"],
                                  "seed": SEED, "fusion": "rrf", **ctxs[q], **g, "verdict": None,
                                  "frozen_at": time.strftime("%Y-%m-%d %H:%M")})
        det_path = os.path.join(OUT, "frozen", "determinism.json")
        if stage == "canary" and not os.path.exists(det_path):
            frozen = load_jsonl(FROZEN)
            sample = [r["Question"] for r in rows if not frozen[r["Question"]]["none"]][:20]
            same = 0
            for q in sample:
                g2 = await generate(rag, q, "v3", frozen[q])
                gens += 1
                same += g2 is not None and g2["answer"] == frozen[q]["answer"]
            json.dump({"sample": len(sample), "identical": same}, open(det_path, "w"), indent=1)
            print(f"determinism check: {same}/{len(sample)} answers identical on rerun with same seed", flush=True)
    frozen = load_jsonl(FROZEN)
    todo = [r for r in rows if r["Question"] in frozen and frozen[r["Question"]]["verdict"] is None]
    got = judge([(r["Question"], r["Gold Answer"], frozen[r["Question"]]["answer"]) for r in todo], f"v3_{stage}",
                os.path.join(OUT, "v3"))
    for r in todo:
        if r["Question"] in got:
            append_jsonl(FROZEN, {**frozen[r["Question"]], "verdict": got[r["Question"]]})
    frozen = load_jsonl(FROZEN)
    verdicts = {q: frozen[q]["verdict"] for q in frozen}
    s = compare(rows, verdicts, verdicts)
    ev = evidence([r for r in rows if r["Question"] in frozen], frozen, gold)
    det = json.load(open(os.path.join(OUT, "frozen", "determinism.json"))) if os.path.exists(
        os.path.join(OUT, "frozen", "determinism.json")) else None
    lines = [f"Variant: v3 (frozen, screening seed {SEED})", f"Stage: {stage}",
             f"- judged questions: {s['n']}/{len(rows)} (missing {s['excluded']})",
             f"- acc / err / neither: {fmt(s['base']['accurate'])} / {fmt(s['base']['error'])} / {fmt(s['base']['neither'])};"
             f" dev-weighted: {fmt(s['adj_base_acc'])}",
             "- by type: " + " · ".join(f"{t} {fmt(v['base_acc'], 1)} (n = {v['n']})" for t, v in s["by_type"].items()),
             f"- evidence: chunk retention {fmt(ev['retention'], 1)}% · full-evidence {fmt(ev['full'], 1)}% ({ev['questions']} labelled questions)",
             f"- new generations: {gens} · new parser calls: {cache_size() - parser_before} · judge calls: {len(todo)}",
             f"- determinism check (same seed): {det['identical']}/{det['sample']} identical" if det else "- determinism check: not run",
             "Decision: " + ("FROZEN" if s["excluded"] == 0 else "INCOMPLETE -- rerun to finish missing items")]
    write_report(os.path.join(OUT, "v3"), stage, {"stage": stage, "decision": "FROZEN" if s["excluded"] == 0 else "INCOMPLETE",
                                                  "summary": s, "evidence": ev, "determinism": det}, lines)


# ---------------------------------------------------------------- Stage A
async def stage_offline(rag, variant, gold):
    done = os.path.join(OUT, variant, "offline_report.json")
    if os.path.exists(done) and os.environ.get("SCREEN_FORCE") != "1":
        sys.exit(f"{variant} offline report already exists ({done}) -- refusing to overwrite committed results. "
                 "Set SCREEN_FORCE=1 to override.")
    rows = [r for r in dev_rows() if r["Question"] in gold]
    parser_before = cache_size()
    try:
        base = await contexts(rag, rows, "v3", cache_only=True)
    except RuntimeError:
        print("parser cache missing dev questions -- populating once (fixed seed)", flush=True)
        wait_for_qa()
        base = await contexts(rag, rows, "v3", cache_only=False)
    var = await contexts(rag, rows, variant, cache_only=True)
    types = {r["Question"]: r["Type"] for r in rows}
    full = lambda c, q: all(g in c[q]["chunk_ids"] for g in gold[q])  # noqa: E731
    qs = [r["Question"] for r in rows]
    b = sum(full(var, q) and not full(base, q) for q in qs)
    c = sum(full(base, q) and not full(var, q) for q in qs)
    by = {t: (sum(full(var, q) and not full(base, q) for q in qs if types[q] == t),
              sum(full(base, q) and not full(var, q) for q in qs if types[q] == t)) for t in ("Single", "Multi")}
    eb, ev = evidence(rows, base, gold), evidence(rows, var, gold)

    def rank_med(ctx):
        ranks = [ctx[q]["ranked_ids"].index(g) + 1 for q in qs for g in gold[q] if g in ctx[q]["ranked_ids"]]
        return med(ranks), sum(g in ctx[q]["ranked_ids"][:30] for q in qs for g in gold[q]) / eb["gold_chunks"] * 100

    (rb, r30b), (rv, r30v) = rank_med(base), rank_med(var)
    stb, stv = med(base[q]["sources_tok"] for q in qs), med(var[q]["sources_tok"] for q in qs)
    msb, msv = med(base[q]["retrieval_ms"] for q in qs), med(var[q]["retrieval_ms"] for q in qs)
    gates = {"R1 full-evidence net >= +9 and McNemar p < 0.01": b - c >= 9 and mcnemar_p(b, c) < 0.01,
             "R2 chunk retention >= +3 pp": ev["retention"] - eb["retention"] >= 3,
             "R3 median Sources tokens +/-5%": abs(stv / stb - 1) <= 0.05,
             "R4 Single down <= up; Multi net >= -1": by["Single"][1] <= by["Single"][0] and by["Multi"][0] - by["Multi"][1] >= -1,
             "R5 extra retrieval <= 50 ms, no extra LLM calls": msv - msb <= 50}
    decision = "CONTINUE TO CANARY" if all(gates.values()) else "STOP"
    lines = [f"Variant: {variant} ({VARIANTS[variant]})", "Stage: offline (Stage A, 180 labelled dev questions, parser cache, 0 judge)",
             "Retrieval:",
             f"- chunk retention after 4,000-token cut: {fmt(eb['retention'], 1)}% -> {fmt(ev['retention'], 1)}%",
             f"- full-evidence questions: {fmt(eb['full'], 1)}% -> {fmt(ev['full'], 1)}% ({b} up / {c} down, p = {mcnemar_p(b, c):.2g});"
             f" Single {by['Single'][0]}/{by['Single'][1]} · Multi {by['Multi'][0]}/{by['Multi'][1]}",
             f"- recall@30 in fused order: {fmt(r30b, 1)}% -> {fmt(r30v, 1)}% · median gold rank: {fmt(rb, 0)} -> {fmt(rv, 0)}",
             f"- median Sources tokens: {fmt(stb, 0)} -> {fmt(stv, 0)} · median chunks: {fmt(med(len(base[q]['chunk_ids']) for q in qs), 0)} -> {fmt(med(len(var[q]['chunk_ids']) for q in qs), 0)}",
             f"- median retrieval (context build): {fmt(msb, 1)} -> {fmt(msv, 1)} ms · median graph seeds {fmt(med(base[q]['graph_seeds'] for q in qs), 0)}, paths {fmt(med(base[q]['graph_paths'] for q in qs), 0)}",
             f"- probe prediction: {PREDICTION.get(variant, '-')}",
             f"- new parser calls (cache fill): {cache_size() - parser_before}",
             "Gates:"] + [f"- {'PASS' if ok else 'FAIL'}: {k}" for k, ok in gates.items()] + [f"Decision: {decision}"]
    write_report(os.path.join(OUT, variant), "offline", {"gates": gates, "decision": decision, "up": b, "down": c,
                                                         "evidence_base": eb, "evidence_var": ev}, lines)


# ---------------------------------------------------------------- Stages B and C
async def stage_screen(rag, variant, stage, gold, base_name="v3"):
    rows = question_set(stage)
    vdir = os.path.join(OUT, variant)
    done = os.path.join(vdir, f"{stage}_report.json")
    prior = json.load(open(done)).get("decision") if os.path.exists(done) else None
    if prior in ("PROMOTE", "STOP") and os.environ.get("SCREEN_FORCE") != "1":
        sys.exit(f"{variant} {stage} already decided as {prior} ({done}) -- refusing to overwrite committed report. "
                 "Set SCREEN_FORCE=1 to override.")
    fz3 = load_jsonl(FROZEN)
    if stage == "dev":
        # Pre-registered 2026-09-15 timing amendment: canary_amendment.json overrides the original decision if present.
        can, amd = os.path.join(vdir, "canary_report.json"), os.path.join(vdir, "canary_amendment.json")
        src = amd if os.path.exists(amd) else can
        if not os.path.exists(src) or json.load(open(src))["decision"] != "PROMOTE":
            sys.exit(f"Stage C requires canary decision PROMOTE ({os.path.basename(src)})")
    print(f"rebuilding baseline {base_name} contexts (parser cache) for determinism & latency check...", flush=True)
    base_ctx = await contexts(rag, rows, base_name, cache_only=True)
    if base_name == "v3":
        frozen = fz3
    else:
        # Non-V3 baseline: its canary/dev only generated answers for questions whose context differed from V3.
        # Thus baseline records come from its answers.jsonl when hashes match, otherwise from frozen V3.
        bans = load_jsonl(BASES[base_name])
        frozen, unresolved = {}, []
        for r in rows:
            q = r["Question"]
            if q in bans and same_context(base_ctx[q], bans[q]):
                frozen[q] = bans[q]
            elif q in fz3 and same_context(base_ctx[q], fz3[q]):
                frozen[q] = fz3[q]          # baseline context matches V3 -> baseline answer IS V3 answer
            else:
                unresolved.append(q)
        if unresolved:
            sys.exit(f"ASSERT: {len(unresolved)} questions have baseline {base_name} context matching neither {base_name} nor V3 -- stopping")
    missing = [r for r in rows if frozen.get(r["Question"], {}).get("verdict") not in LABELS]
    if missing:
        sys.exit(f"missing baseline {base_name} verdicts for {len(missing)} questions -- run --variant {base_name} --stage {stage} first")
    bad = [q for q, c in base_ctx.items() if not same_context(c, frozen[q])]
    if bad:
        sys.exit(f"ASSERT: rebuilt {base_name} context diverged from frozen hash on {len(bad)} questions -- non-deterministic retrieval")
    var_ctx = await contexts(rag, rows, variant, cache_only=True)
    changed = {q: not same_context(var_ctx[q], frozen[q]) for q in var_ctx}
    ans_path = os.path.join(vdir, "answers.jsonl")
    answers = load_jsonl(ans_path)
    gens = judges = 0
    base = {r["Question"]: frozen[r["Question"]]["verdict"] for r in rows}

    def variant_verdicts(subset):
        return {r["Question"]: (frozen[r["Question"]]["verdict"] if not changed[r["Question"]]
                                else answers.get(r["Question"], {}).get("verdict")) for r in subset}

    async def run_batch(brows, tag):
        nonlocal gens, judges
        need = [r for r in brows if changed[r["Question"]] and answers.get(r["Question"], {}).get("verdict") not in LABELS]
        to_gen = [r for r in need if "answer" not in answers.get(r["Question"], {})]
        if any(not var_ctx[r["Question"]]["none"] for r in to_gen):
            wait_for_qa()
        for r in to_gen:
            q = r["Question"]
            g = await generate(rag, q, variant, var_ctx[q])
            if g is None:
                continue
            gens += g["generated"]
            answers[q] = {"question": q, "type": r["Type"], **var_ctx[q], **g, "verdict": None}
            append_jsonl(ans_path, answers[q])
        items = [(r["Question"], r["Gold Answer"], answers[r["Question"]]["answer"]) for r in need if r["Question"] in answers]
        got = judge(items, f"{stage}_{tag}", vdir)
        judges += len(items)
        for q, v in got.items():
            answers[q]["verdict"] = v
            append_jsonl(ans_path, answers[q])

    m_total = sum(changed.values())
    decision, batch_log, processed, net_b1 = None, [], [], None
    if m_total == 0:
        decision = "STOP"
        batch_log.append("m = 0: variant did not change generator input on any question")
    batches = ["1", "2", "3"] if stage == "canary" else ["1"]
    for b in batches if decision is None else []:
        brows = [r for r in rows if r["batch"] == b]
        await run_batch(brows, f"b{b}")
        processed += brows
        s = compare(processed, base, variant_verdicts(processed))
        m = sum(changed[r["Question"]] for r in processed)
        sg = sigma(m)
        checks, eff = safety(s, var_ctx, base_ctx, processed, stage, variant)
        invalid = s["excluded"] > 0.01 * len(processed)
        note = f"after {len(processed)} questions: m = {m}, net {s['net']:+d}, sigma(m) = {fmt(sg)}, excluded {s['excluded']}"
        if invalid:
            decision = "INVALID"
        elif stage == "dev":
            decision = "PROMOTE" if s["net"] >= 1.0 * sg and all(v for k, v in checks.items() if not k.startswith(ADVISORY)) else "STOP"
        elif b == "1":
            net_b1 = s["net"]
            if m > 0 and s["net"] <= -1.0 * sg:
                decision = "STOP"
        elif b == "2":
            if m > 0 and s["net"] <= -0.5 * sg:
                decision = "STOP"
            elif m > 0 and s["net"] >= 2.0 * sg and net_b1 > 0 and all(v for k, v in checks.items() if not k.startswith(ADVISORY)):
                decision = "PROMOTE"
        else:
            decision = "PROMOTE" if s["net"] >= 1 and all(v for k, v in checks.items() if not k.startswith(ADVISORY)) else "STOP"
        batch_log.append(note + (f" -> {decision}" if decision else " -> continuing"))
        print(batch_log[-1], flush=True)
        if decision:
            break

    s = compare(processed or rows, base, variant_verdicts(processed or rows))
    checks, eff = safety(s, var_ctx, base_ctx, processed or rows, stage, variant)
    gens_total = sum(1 for a in answers.values() if a.get("generated"))
    judges_total = sum(1 for a in answers.values() if a.get("verdict") in LABELS)
    extra = []
    vec_j = os.path.join(ROOT, "logs", "qwen637_vec_judged.csv")
    if variant == "b2" and os.path.exists(vec_j):
        vec = {r["question"]: r["verdict"] for r in csv.DictReader(open(vec_j, encoding="utf-8")) if r["run"] == "1"}
        sv = compare(processed, vec, variant_verdicts(processed))
        extra.append(f"- secondary: vs. vector-only (official run = 1, unseeded): {sv['up']} up / {sv['down']} down")
    other = {"b1": "b2", "b2": "b1"}.get(variant)
    if other and os.path.exists(os.path.join(OUT, other, "answers.jsonl")):
        oans = load_jsonl(os.path.join(OUT, other, "answers.jsonl"))
        octx = await contexts(rag, processed, other, cache_only=True)
        ov = {r["Question"]: (frozen[r["Question"]]["verdict"] if same_context(octx[r["Question"]], frozen[r["Question"]])
                              else oans.get(r["Question"], {}).get("verdict")) for r in processed}
        so = compare(processed, ov, variant_verdicts(processed))
        m_diff = sum(not same_context(octx[r["Question"]], var_ctx[r["Question"]]) for r in processed)
        extra.append(f"- secondary: {variant} vs. {other} on {so['n']} shared questions: {so['up']} up / {so['down']} down,"
                     f" net {so['net']:+d}, m_diff = {m_diff}, sigma = {fmt(sigma(m_diff))}")
    ev_b, ev_v = evidence(processed or rows, base_ctx, gold), evidence(processed or rows, var_ctx, gold)
    lines = [f"Variant: {variant} ({VARIANTS[variant]}"
             + (f" + rerank={RERANK[variant]}" if variant in RERANK else "") + f") · baseline: {base_name}",
             f"Stage: {stage} ({len(processed)}/{len(rows)} questions; 1 generation seed {SEED} x 1 judge pass; screening evidence only)",
             "Retrieval:",
             f"- chunk retention: {fmt(ev_b['retention'], 1)}% -> {fmt(ev_v['retention'], 1)}% · full-evidence: {fmt(ev_b['full'], 1)}% -> {fmt(ev_v['full'], 1)}% ({ev_v['questions']} labelled questions)",
             f"- median context tokens: {fmt(eff['tokens_base'], 0)} -> {fmt(eff['tokens_var'], 0)}",
             f"- median retrieval: {fmt(eff['retrieval_ms_base'], 1)} -> {fmt(eff['retrieval_ms_var'], 1)} ms",
             f"- contexts changed vs. {base_name}: {m_total}/{len(rows)} questions (unchanged questions reuse baseline answer + verdict)",
             *qa_lines(s, gens, judges, gens_total, judges_total, extra),
             "Sequential gates:", *[f"- {x}" for x in batch_log],
             "Safety:", *[f"- {'PASS' if ok else 'FAIL'}: {k}" for k, ok in checks.items()],
             "Decision: " + {"PROMOTE": "CONTINUE TO DEV200" if stage == "canary" else "FINALIST (pending Stage D approval)",
                             "STOP": "STOP", "INVALID": "INVALID (missing verdicts > 1% -- rerun to fill)"}.get(decision, str(decision)),
             savings_line(gens_total, judges_total)]
    write_report(vdir, stage, {"stage": stage, "decision": decision, "processed": len(processed), "m_total": m_total,
                               "summary": s, "safety": checks, "efficiency": eff, "batches": batch_log,
                               "gens_total": gens_total, "judges_total": judges_total,
                               "contexts": {q: {"sha": c["context_sha256"], "changed": changed[q]} for q, c in var_ctx.items()}},
                 lines)


async def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    ap.add_argument("--stage", required=True, choices=["offline", "canary", "dev"])
    ap.add_argument("--base", default="v3", choices=sorted(BASES),
                    help="reference baseline for canary/dev; CE1 must use b2 to isolate one variable")
    own, rest = ap.parse_known_args()
    sys.argv = [sys.argv[0]] + rest
    from gemini_common import build_rag, get_args
    rag = build_rag(get_args("screen_variant"))
    gold = gold_map()
    if own.variant == "v3":
        if own.stage == "offline":
            sys.exit("V3 is the baseline; offline stage runs for variants only")
        await freeze(rag, question_set(own.stage), own.stage, gold)
    elif own.stage == "offline":
        await stage_offline(rag, own.variant, gold)
    else:
        await stage_screen(rag, own.variant, own.stage, gold, own.base)


if __name__ == "__main__":
    asyncio.run(main())
