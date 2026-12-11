"""Paired statistics for the English journal manuscript (held-out questions only).

For each (dataset, SLM) setting the per-question score of an arm is the share of
"accurate" labels averaged over generation rounds (LiHua-World: and over the
three judge passes; MultiHop-RAG: the per-seed majority label), exactly as in the
existing tables. For every comparison we report the mean difference in
percentage points, a 95% paired bootstrap CI over questions (10,000 resamples),
and a two-sided sign-flip permutation p-value pooled over rounds (10,000
permutations). Holm correction is applied over the four settings for the
primary contrast (C0 vs SET) and, separately, within each family of stepwise
contrasts.

Outputs: report/generated/journal_stats.json and journal_stats.tex
"""
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

REPORT = Path(__file__).resolve().parents[1]
REVIEW = REPORT.parent / "review"
OUT = REPORT / "generated"
ARMS = ("C0", "ST", "F", "CE", "SET")
LIHUA_ALIAS = {"C0": "C0", "ST": "BASELINE", "F": "F", "CE": "CE0F", "SET": "CE0F_SET"}
SEEDS = ("101", "202", "303")
B = 10_000
rng = random.Random(20261204)


def lihua_scores(ladder):
    verdicts = defaultdict(list)
    for line in (ladder / "judgments_deepseek.jsonl").open(encoding="utf-8"):
        d = json.loads(line)
        verdicts[d["prediction_sha256"]].append(d["verdict"])
    per = {arm: defaultdict(list) for arm in ARMS}
    inv = {v: k for k, v in LIHUA_ALIAS.items()}
    for line in (ladder / "answers.jsonl").open(encoding="utf-8"):
        d = json.loads(line)
        arm = inv.get(d["arm"])
        if arm is None:
            continue
        v = verdicts[d["prediction_sha256"]]
        if not v:
            raise ValueError(f"missing verdicts for {d['id']}")
        per[arm][str(d["id"])].append(100.0 * sum(x == "accurate" for x in v) / len(v))
    return {arm: {q: sum(s) / len(s) for q, s in per[arm].items()} for arm in ARMS}, \
        {arm: per[arm] for arm in ARMS}


def mhr_paths(model):
    if model == "phi":
        root = REVIEW / "mhr_phi_20261118"
        return {arm: [root / ("st" if arm == "C0" else arm.lower()) / f"test/{arm}_s{s}/judge_gemini35/per_question.csv"
                      for s in SEEDS] for arm in ARMS}
    dirs = {"C0": "mhr_st_20261112", "ST": "mhr_st_20261112", "F": "mhr_f_20261114",
            "CE": "mhr_ce_20261116", "SET": "mhr_set_20261117"}
    return {arm: [REVIEW / dirs[arm] / f"test/{arm}_s{s}/judge_gemini35/per_question.csv" for s in SEEDS]
            for arm in ARMS}


def mhr_scores(model):
    per = {arm: defaultdict(list) for arm in ARMS}
    for arm, paths in mhr_paths(model).items():
        for p in paths:
            with p.open(encoding="utf-8-sig", newline="") as h:
                rows = list(csv.DictReader(h))
            assert len(rows) == 2156, (p, len(rows))
            for r in rows:
                per[arm][r["query_id"]].append(100.0 if r["majority"] == "accurate" else 0.0)
    return {arm: {q: sum(s) / len(s) for q, s in per[arm].items()} for arm in ARMS}, per


def compare(sc, a, b):
    qs = sorted(set(sc[a]) & set(sc[b]))
    assert len(qs) == len(sc[a]) == len(sc[b])
    diffs = [sc[b][q] - sc[a][q] for q in qs]
    n = len(diffs)
    obs = sum(diffs) / n
    boots = []
    for _ in range(B):
        boots.append(sum(diffs[rng.randrange(n)] for _ in range(n)) / n)
    boots.sort()
    lo, hi = boots[int(0.025 * B)], boots[int(0.975 * B) - 1]
    nz = [d for d in diffs if d != 0]
    extreme = 0
    for _ in range(B):
        s = sum(d if rng.random() < 0.5 else -d for d in nz) / n
        if abs(s) >= abs(obs) - 1e-12:
            extreme += 1
    p = (extreme + 1) / (B + 1)
    return {"n": n, "delta": obs, "ci": [lo, hi], "p": p,
            "mean_a": sum(sc[a][q] for q in qs) / n, "mean_b": sum(sc[b][q] for q in qs) / n}


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj = [0.0] * len(ps)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj


def main():
    settings = {
        ("LiHua-World", "Qwen2.5-3B"): lihua_scores(REVIEW / "evidence_set_20261111/qa_nondev435/ladder")[0],
        ("LiHua-World", "Phi-3.5-mini"): lihua_scores(REVIEW / "evidence_set_20261111/phi_ropefix/qa_nondev435/ladder")[0],
        ("MultiHop-RAG", "Qwen2.5-3B"): mhr_scores("qwen")[0],
        ("MultiHop-RAG", "Phi-3.5-mini"): mhr_scores("phi")[0],
    }
    contrasts = [("C0", "SET"), ("C0", "ST"), ("ST", "F"), ("F", "CE"), ("CE", "SET"), ("ST", "SET")]
    res = {}
    for key, sc in settings.items():
        res[" / ".join(key)] = {f"{a}->{b}": compare(sc, a, b) for a, b in contrasts}
        res[" / ".join(key)]["means"] = {arm: sum(sc[arm].values()) / len(sc[arm]) for arm in ARMS}
    for c in [f"{a}->{b}" for a, b in contrasts]:
        keys = list(res)
        adj = holm([res[k][c]["p"] for k in keys])
        for k, pa in zip(keys, adj):
            res[k][c]["p_holm"] = pa
    OUT.mkdir(exist_ok=True)
    (OUT / "journal_stats.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    def pfmt(p):
        return r"$<$0.001" if p < 0.001 else f"{p:.3f}"

    lines = [r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrcc@{}}", r"\toprule",
             r"Setting & Contrast & $\Delta$ACC (pp) & 95\% CI & $p_{\mathrm{Holm}}$\\", r"\midrule"]
    names = {"C0->SET": "C0 $\\rightarrow$ +SET (full)", "C0->ST": "C0 $\\rightarrow$ +ST",
             "ST->F": "+ST $\\rightarrow$ +F", "F->CE": "+F $\\rightarrow$ +CE", "CE->SET": "+CE $\\rightarrow$ +SET"}
    for k in res:
        first = True
        for c, label in names.items():
            r = res[k][c]
            lines.append(f"{k if first else ''} & {label} & {r['delta']:+.2f} & [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}] & {pfmt(r['p_holm'])}\\\\")
            first = False
        lines.append(r"\midrule" if k != list(res)[-1] else r"\bottomrule")
    lines.append(r"\end{tabular*}")
    (OUT / "journal_stats.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for k in res:
        print(k, {a: round(v, 2) for a, v in res[k]["means"].items()})
        for c in names:
            r = res[k][c]
            print(f"   {c:8s} d={r['delta']:+.2f} CI=[{r['ci'][0]:+.2f},{r['ci'][1]:+.2f}] p={r['p']:.4f} holm={r['p_holm']:.4f}")


if __name__ == "__main__":
    main()
