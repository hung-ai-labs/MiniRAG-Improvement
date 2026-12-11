"""English tables and number macros for the JIIS manuscript (report/journal/).

Every number comes from the verified result files already used by
make_full_mhr_table.py, from generated/journal_stats.json (make_journal_stats.py),
or from tables that earlier scripts generated. Paper-reported numbers of the
original MiniRAG (reference only, different judge and protocol) are copied from
Table 1 of the ACL 2026 version (2026.acl-long.1721) and are never used to
compute a difference.

Run from report/:  python scripts/make_journal_tables.py
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_full_mhr_table as base  # noqa: E402

REPORT = HERE.parent
GEN = REPORT / "generated"
OUT = REPORT
ARMS = base.ARMS
ARM_NAME = {"C0": "MiniRAG$^{\\dagger}$ (C0)", "ST": "+ ST", "F": "+ F", "CE": "+ CE", "SET": "+ SET (MiniRAG-ES)"}

# Reported in Fan et al., ACL 2026 camera-ready (aclanthology 2026.acl-long.1721), Table 1, p. 37126.
# Means of acc and err in %; the paper also reports +/- SD. None = "/" (no effective response).
# Judge in the original: GPT-4o. Order of methods as in that table.
PAPER_METHODS = ("BM25", "RAPTOR", "HippoRAGv2", "GraphRAG", "LightRAG", "MiniRAG")
PAPER = {
    "LiHua": {
        "Phi": {"BM25": (41.60, 21.19), "RAPTOR": (37.23, 22.21), "HippoRAGv2": (36.77, 27.14),
                "GraphRAG": None, "LightRAG": (40.03, 25.59), "MiniRAG": (50.71, 24.65)},
        "Qwen": {"BM25": (40.97, 24.33), "RAPTOR": (37.49, 21.73), "HippoRAGv2": (36.58, 26.77),
                 "GraphRAG": None, "LightRAG": (41.76, 30.77), "MiniRAG": (46.78, 24.33)},
    },
    "MHR": {
        "Phi": {"BM25": (38.03, 26.37), "RAPTOR": (40.15, 28.63), "HippoRAGv2": (30.58, 23.52),
                "GraphRAG": None, "LightRAG": (26.76, 10.84), "MiniRAG": (52.74, 30.79)},
        "Qwen": {"BM25": (38.58, 23.71), "RAPTOR": (39.50, 28.18), "HippoRAGv2": (38.56, 29.84),
                 "GraphRAG": None, "LightRAG": (21.87, 14.71), "MiniRAG": (50.94, 35.49)},
    },
}


def f2(x):
    return f"{x:.2f}"


def load_all():
    s = base.SOURCES
    held = {
        ("LiHua", "Phi"): base.load_lihua(s["lihua_held_phi"]),
        ("LiHua", "Qwen"): base.load_lihua(s["lihua_held_qwen"]),
        ("MHR", "Qwen"): base.load_mhr_held_qwen(s["mhr_held_qwen"]),
        ("MHR", "Phi"): base.load_mhr_held_phi(s["mhr_phi_root"])[0],
    }
    full = {
        ("LiHua", "Phi"): base.load_lihua(s["lihua_full_phi"]),
        ("LiHua", "Qwen"): base.load_lihua(s["lihua_full_qwen"]),
        ("MHR", "Phi"): base.load_mhr_full_3seeds(s["mhr_full_phi"]),
        ("MHR", "Qwen"): base.load_mhr_full_3seeds(s["mhr_full_qwen"]),
    }
    return held, full


ORDER = [("LiHua", "Phi"), ("LiHua", "Qwen"), ("MHR", "Phi"), ("MHR", "Qwen")]


def main_table(held):
    head = [
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lcccccccc@{}}",
        r"\toprule",
        r"& \multicolumn{4}{c}{LiHua-World} & \multicolumn{4}{c}{MultiHop-RAG}\\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
        r"& \multicolumn{2}{c}{Phi-3.5-mini} & \multicolumn{2}{c}{Qwen2.5-3B} & \multicolumn{2}{c}{Phi-3.5-mini} & \multicolumn{2}{c}{Qwen2.5-3B}\\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
        r"Method & acc$\uparrow$ & err$\downarrow$ & acc$\uparrow$ & err$\downarrow$ & acc$\uparrow$ & err$\downarrow$ & acc$\uparrow$ & err$\downarrow$\\",
        r"\midrule",
        r"\multicolumn{9}{@{}l}{\textit{(a) Reported by Fan et al.~\cite{fan2026minirag} (reference only)}}\\",
    ]
    rows = []
    for m in PAPER_METHODS:
        cells = []
        for ds, mdl in ORDER:
            v = PAPER[ds][mdl][m]
            cells += ["/", "/"] if v is None else [r"\textit{" + f2(v[0]) + "}", r"\textit{" + f2(v[1]) + "}"]
        rows.append(f"\\textit{{{m}}} & " + " & ".join(cells) + r"\\")
    rows.append(r"\midrule")
    rows.append(r"\multicolumn{9}{@{}l}{\textit{(b) Our runs (held-out questions)}}\\")
    for arm, name in (("C0", r"MiniRAG$^{\dagger}$"), ("SET", r"MiniRAG-ES (ours)")):
        cells = []
        for key in ORDER:
            other = "SET" if arm == "C0" else "C0"
            acc, err = held[key][arm]["acc"][0], held[key][arm]["err"][0]
            acc_o, err_o = held[key][other]["acc"][0], held[key][other]["err"][0]
            cells.append((r"\textbf{%s}" if acc > acc_o else r"\underline{%s}") % f2(acc))
            cells.append((r"\textbf{%s}" if err < err_o else r"\underline{%s}") % f2(err))
        rows.append(f"{name} & " + " & ".join(cells) + r"\\")
    tail = [r"\bottomrule", r"\end{tabular*}"]
    return "\n".join(head + rows + tail) + "\n"


def ladder_table(held, ds):
    keys = [(ds, "Phi"), (ds, "Qwen")]
    marks = {}
    for k in keys:
        for metric, best_high in (("acc", True), ("err", False)):
            vals = sorted({round(held[k][a][metric][0], 2) for a in ARMS}, reverse=best_high)
            marks[(k, metric)] = (vals[0], vals[1])

    def cell(k, a, metric):
        v = round(held[k][a][metric][0], 2)
        sd = held[k][a][metric][1]
        b, s = marks[(k, metric)]
        txt = f2(v)
        if v == b:
            txt = r"\textbf{" + txt + "}"
        elif v == s:
            txt = r"\underline{" + txt + "}"
        return txt + r"\,{\footnotesize$\pm$" + f2(sd) + "}"

    lines = [
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lcccc@{}}",
        r"\toprule",
        r"& \multicolumn{2}{c}{Phi-3.5-mini-instruct} & \multicolumn{2}{c}{Qwen2.5-3B-Instruct}\\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"Configuration & acc (\%)$\uparrow$ & err (\%)$\downarrow$ & acc (\%)$\uparrow$ & err (\%)$\downarrow$\\",
        r"\midrule",
    ]
    for a in ARMS:
        lines.append(ARM_NAME[a] + " & " + " & ".join(cell(k, a, m) for k in keys for m in ("acc", "err")) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular*}"]
    return "\n".join(lines) + "\n"


def full_table(full):
    lines = [
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lcccccccc@{}}",
        r"\toprule",
        r"& \multicolumn{4}{c}{LiHua-World (635)} & \multicolumn{4}{c}{MultiHop-RAG (2{,}556)}\\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
        r"& \multicolumn{2}{c}{Phi-3.5-mini} & \multicolumn{2}{c}{Qwen2.5-3B} & \multicolumn{2}{c}{Phi-3.5-mini} & \multicolumn{2}{c}{Qwen2.5-3B}\\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
        r"Config. & acc & err & acc & err & acc & err & acc & err\\",
        r"\midrule",
    ]
    for a in ARMS:
        cells = []
        for k in ORDER:
            cells += [f2(full[k][a]["acc"][0]), f2(full[k][a]["err"][0])]
        lines.append(ARM_NAME[a].replace(" (MiniRAG-ES)", "") + " & " + " & ".join(cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular*}"]
    return "\n".join(lines) + "\n"


def stats_table(stats):
    names = [("C0->ST", r"C0 $\rightarrow$ +ST"), ("ST->F", r"+ST $\rightarrow$ +F"),
             ("F->CE", r"+F $\rightarrow$ +CE"), ("CE->SET", r"+CE $\rightarrow$ +SET"),
             ("C0->SET", r"C0 $\rightarrow$ +SET")]
    setting = {"LiHua-World / Phi-3.5-mini": ("LiHua", "Phi"), "LiHua-World / Qwen2.5-3B": ("LiHua", "Qwen"),
               "MultiHop-RAG / Phi-3.5-mini": ("MHR", "Phi"), "MultiHop-RAG / Qwen2.5-3B": ("MHR", "Qwen")}
    inv = {v: k for k, v in setting.items()}

    def p(x):
        return r"$<$0.001" if x < 0.001 else f"{x:.3f}"

    lines = [
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lcccc@{}}",
        r"\toprule",
        r"& \multicolumn{2}{c}{LiHua-World ($n=435$)} & \multicolumn{2}{c}{MultiHop-RAG ($n=2{,}156$)}\\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"Step & Phi-3.5-mini & Qwen2.5-3B & Phi-3.5-mini & Qwen2.5-3B\\",
        r"\midrule",
    ]
    for key, label in names:
        cells, pcells = [], []
        for k in ORDER:
            r = stats[inv[k]][key]
            cells.append(f"{r['delta']:+.2f} [{r['ci'][0]:+.2f},\\,{r['ci'][1]:+.2f}]")
            pcells.append(r"{\footnotesize $p_\mathrm{H}$=" + p(r["p_holm"]) + "}")
        if key == "C0->SET":
            lines.append(r"\midrule")
        lines.append(label + " & " + " & ".join(cells) + r"\\")
        lines.append(" & " + " & ".join(pcells) + r"\\[2pt]")
    lines += [r"\bottomrule", r"\end{tabular*}"]
    return "\n".join(lines) + "\n"


def translate_existing():
    out = {}
    cj = (GEN / "cross_judge.tex").read_text(encoding="utf-8")
    cj = re.sub(r"(\d),(\d)", r"\1.\2", cj)
    cj = cj.replace("\\begin{tabular}{lrrrrrrrcrrr}", "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lrrrrrrrcrrr@{}}")
    cj = cj.replace("\\end{tabular}", "\\end{tabular*}").replace("\\setlength{\\tabcolsep}{3pt}", "\\setlength{\\tabcolsep}{2pt}\\footnotesize")
    out["cross_judge_en.tex"] = cj

    ja = (GEN / "judge_agreement.tex").read_text(encoding="utf-8")
    ja = re.sub(r"(\d),(\d)", r"\1.\2", ja)
    ja = ja.replace("Cấu hình", "Configuration").replace("Trùng nhãn (\\%)", "Agree. (\\%)")
    out["judge_agreement_en.tex"] = ja

    bt = (GEN / "selection_by_type.tex").read_text(encoding="utf-8")
    bt = re.sub(r"(\d),(\d)", r"\1.\2", bt)
    for vi, en in (("Loại câu hỏi", "Question type"), ("Suy luận", "Inference"), ("So sánh", "Comparison"),
                   ("Thời gian", "Temporal"), ("Thiếu thông tin", "Null"), ("\\linewidth", "\\textwidth")):
        bt = bt.replace(vi, en)
    out["by_type_en.tex"] = bt

    ev = (GEN / "selection_evidence.tex").read_text(encoding="utf-8")
    ev = re.sub(r"(\d),(\d)", r"\1.\2", ev)
    ev = ev.replace("Cấu hình", "Config.").replace("Đủ (câu)", "Full (qs.)").replace("Đủ (\\%)", "Full (\\%)")
    ev = ev.replace("Token TB", "Mean tokens").replace("LiHua", "LiHua-World")
    out["evidence_en.tex"] = ev
    return out


def macros(held, full, stats):
    m = {}
    tag = {("LiHua", "Phi"): "LP", ("LiHua", "Qwen"): "LQ", ("MHR", "Phi"): "MP", ("MHR", "Qwen"): "MQ"}
    for k, t in tag.items():
        for a in ARMS:
            m[f"acc{t}{a}"] = f2(held[k][a]["acc"][0])
            m[f"err{t}{a}"] = f2(held[k][a]["err"][0])
            m[f"fullacc{t}{a}"] = f2(full[k][a]["acc"][0])
            m[f"fullerr{t}{a}"] = f2(full[k][a]["err"][0])
    setting = {("LiHua", "Phi"): "LiHua-World / Phi-3.5-mini", ("LiHua", "Qwen"): "LiHua-World / Qwen2.5-3B",
               ("MHR", "Phi"): "MultiHop-RAG / Phi-3.5-mini", ("MHR", "Qwen"): "MultiHop-RAG / Qwen2.5-3B"}
    for k, t in tag.items():
        for c, short in (("C0->SET", "Tot"), ("C0->ST", "ST"), ("ST->F", "F"), ("F->CE", "CE"), ("CE->SET", "SET")):
            r = stats[setting[k]][c]
            m[f"d{t}{short}"] = f"{r['delta']:+.2f}"
            m[f"lo{t}{short}"] = f"{r['ci'][0]:+.2f}"
            m[f"hi{t}{short}"] = f"{r['ci'][1]:+.2f}"
    lines = ["% Generated by scripts/make_journal_tables.py. Do not edit."]
    for k, v in sorted(m.items()):
        name = re.sub(r"[^A-Za-z]", "", k.replace("0", "Zero"))
        lines.append(f"\\newcommand{{\\{name}}}{{{v}}}")
    return "\n".join(lines) + "\n"


def main():
    OUT.mkdir(exist_ok=True)
    held, full = load_all()
    stats = json.loads((GEN / "journal_stats.json").read_text(encoding="utf-8"))
    files = {
        "tab_main.tex": main_table(held),
        "tab_ladder_lihua.tex": ladder_table(held, "LiHua"),
        "tab_ladder_mhr.tex": ladder_table(held, "MHR"),
        "tab_full.tex": full_table(full),
        "tab_stats.tex": stats_table(stats),
        "numbers.tex": macros(held, full, stats),
    }
    files.update({"tab_" + k: v for k, v in translate_existing().items()})
    for name, text in files.items():
        (OUT / name).write_text(text, encoding="utf-8")
        print("wrote", name)


if __name__ == "__main__":
    main()
