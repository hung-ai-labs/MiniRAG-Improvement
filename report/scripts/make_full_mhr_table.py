"""Render the full-dataset and held-out two-SLM tables from verified JSON/CSV results."""
import csv
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean, stdev

REPORT = Path(__file__).resolve().parents[1]
ROOT = REPORT.parent
REVIEW = ROOT / "review"
OUTPUT = REPORT / "generated"

ARMS = ("C0", "ST", "F", "CE", "SET")
LIHUA_ALIAS = {"C0": "C0", "ST": "BASELINE", "F": "F", "CE": "CE0F", "SET": "CE0F_SET"}
SEEDS = ("101", "202", "303")

SOURCES = {
    "lihua_full_phi": REVIEW / "evidence_set_20261111/phi_ropefix/qa_full635/results_deepseek.json",
    "lihua_full_qwen": REVIEW / "evidence_set_20261111/qa_full635/results_deepseek.json",
    "lihua_held_phi": REVIEW / "evidence_set_20261111/phi_ropefix/qa_nondev435/ladder/results.json",
    "lihua_held_qwen": REVIEW / "evidence_set_20261111/qa_nondev435/ladder/results.json",
    "mhr_full_phi": REVIEW / "mhr_phi_20261118/full/results_three_seeds.json",
    "mhr_full_qwen": REVIEW / "mhr_full_20261119/results_three_seeds.json",
    "mhr_held_qwen": REVIEW / "mhr_set_20261117/RESULTS.json",
    "mhr_phi_root": REVIEW / "mhr_phi_20261118",
    "mhr_qwen_s101": REVIEW / "mhr_full_20261119/results.json",
}


def fmt(value, digits=2):
    return f"{value:.{digits}f}".replace(".", "{,}")


def fmt_text(value, digits=2):
    return f"{value:.{digits}f}".replace(".", ",")


def cell_pm(avg, sd, bold=False):
    val = fmt_text(avg)
    sd_s = fmt_text(sd)
    if bold:
        return rf"\textbf{{{val}}}\,$\pm$\,{sd_s}"
    return rf"{val}\,$\pm$\,{sd_s}"


def load_lihua(path):
    data = json.loads(path.read_text(encoding="utf-8"))["table"]["all"]
    out = {}
    for arm in ARMS:
        entry = data[LIHUA_ALIAS[arm]]
        out[arm] = {
            "acc": (entry["accurate"]["mean"], entry["accurate"]["sd_rounds"]),
            "err": (entry["error"]["mean"], entry["error"]["sd_rounds"]),
        }
    return out


def load_mhr_full_3seeds(path):
    data = json.loads(path.read_text(encoding="utf-8"))["generation_mean_sd"]
    return {
        arm: {
            "acc": (data[arm]["acc"]["mean"], data[arm]["acc"]["sd"]),
            "err": (data[arm]["err"]["mean"], data[arm]["err"]["sd"]),
        }
        for arm in ARMS
    }


def load_mhr_held_qwen(path):
    data = json.loads(path.read_text(encoding="utf-8"))["generation_mean_sd"]
    return {
        arm: {
            "acc": (data[arm]["accurate"]["mean"], data[arm]["accurate"]["sd"]),
            "err": (data[arm]["error"]["mean"], data[arm]["error"]["sd"]),
        }
        for arm in ARMS
    }


def load_mhr_held_phi(phi_root):
    per_arm_seed = {arm: {} for arm in ARMS}
    for arm in ARMS:
        sub = "st" if arm == "C0" else arm.lower()
        for seed in SEEDS:
            csv_path = phi_root / f"{sub}/test/{arm}_s{seed}/judge_gemini35/per_question.csv"
            with csv_path.open(encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
            if len(rows) != 2156:
                raise ValueError(f"Expected 2156 held-out Phi rows in {csv_path}, got {len(rows)}")
            per_arm_seed[arm][seed] = {r["query_id"]: r["majority"] for r in rows}
    summary = {}
    for arm in ARMS:
        accs, errs = [], []
        for seed in SEEDS:
            counts = Counter(per_arm_seed[arm][seed].values())
            n = len(per_arm_seed[arm][seed])
            accs.append(100.0 * counts["accurate"] / n)
            errs.append(100.0 * counts["error"] / n)
        summary[arm] = {
            "acc": (mean(accs), stdev(accs)),
            "err": (mean(errs), stdev(errs)),
        }
    return summary, per_arm_seed


def render_single_dataset_table(rows):
    model_names = [name for name, _ in rows]
    bests = [
        (
            max(round(metrics[a]["acc"][0], 2) for a in ARMS),
            min(round(metrics[a]["err"][0], 2) for a in ARMS),
        )
        for _, metrics in rows
    ]
    lines = [
        r"\renewcommand{\arraystretch}{1.24}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrr@{}}",
        r"\toprule",
        rf"\textbf{{Cấu hình}} & \multicolumn{{2}}{{c}}{{\textbf{{{model_names[0]}}}}} & \multicolumn{{2}}{{c}}{{\textbf{{{model_names[1]}}}}}\\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r" & \accup\ (\%) & \errdn\ (\%) & \accup\ (\%) & \errdn\ (\%)\\",
        r"\midrule",
    ]
    for arm in ARMS:
        arm_label = "C0" if arm == "C0" else f"+{arm}"
        cells = []
        for (_, metrics), (best_acc, best_err) in zip(rows, bests):
            acc_m, acc_s = metrics[arm]["acc"]
            err_m, err_s = metrics[arm]["err"]
            cells.append(cell_pm(acc_m, acc_s, bold=round(acc_m, 2) == best_acc))
            cells.append(cell_pm(err_m, err_s, bold=round(err_m, 2) == best_err))
        lines.append(" & ".join([arm_label, *cells]) + r"\\")
    lines.extend([r"\bottomrule", r"\end{tabular*}"])
    return "\n".join(lines) + "\n"


def render_dataset_figure(dataset_title, judge_name, phi_metrics, qwen_metrics, acc_cfg, err_cfg):
    """Render a publication-grade two-panel TikZ chart (ACC and ERR) for one dataset+judge."""
    panel_w = 5.7
    panel_h = 4.5
    x_positions = [0.45 + i * 1.20 for i in range(len(ARMS))]
    arm_labels = ["C0", "+ST", "+F", "+CE", "+SET"]
    dx_phi, dx_qwen = -0.075, 0.075
    col_qwen = "teal!75!black"
    col_phi = "orange!78!red!85!black"

    lines = [
        r"\begin{tikzpicture}[x=1cm,y=1cm,font=\small]",
        rf"\definecolor{{qwenCol}}{{named}}{{teal}}",
        # Header banner / shared legend centered across both panels (panel1: 0..5.7, panel2: 7.7..13.4 -> center 6.7)
        rf"\node[font=\footnotesize\bfseries,text=black!80] at (6.7, {panel_h + 1.32:.2f}) {{{dataset_title} \quad|\quad Giám khảo: \texttt{{{judge_name}}}}};",
        # Legend row
        rf"\draw[{col_qwen},very thick] (1.35,{panel_h + 0.84:.2f}) -- (2.00,{panel_h + 0.84:.2f});",
        rf"\fill[{col_qwen}] (1.675,{panel_h + 0.84:.2f}) circle (2.2pt);",
        rf"\node[anchor=west,font=\footnotesize] at (2.08,{panel_h + 0.84:.2f}) {{Qwen2.5-3B-Instruct}};",
        rf"\draw[{col_phi},very thick,densely dashed] (5.55,{panel_h + 0.84:.2f}) -- (6.20,{panel_h + 0.84:.2f});",
        rf"\filldraw[fill=white,draw={col_phi},thick] (5.875,{panel_h + 0.84:.2f}) ++(-2.0pt,-2.0pt) rectangle ++(4.0pt,4.0pt);",
        rf"\node[anchor=west,font=\footnotesize] at (6.28,{panel_h + 0.84:.2f}) {{Phi-3.5-mini-instruct}};",
        rf"\draw[black!55,semithick] (9.75,{panel_h + 0.84:.2f}) ++(0,-0.11) -- ++(0,0.22);",
        rf"\draw[black!55,semithick] (9.75,{panel_h + 0.84:.2f}) ++(-0.06,0.11) -- ++(0.12,0);",
        rf"\draw[black!55,semithick] (9.75,{panel_h + 0.84:.2f}) ++(-0.06,-0.11) -- ++(0.12,0);",
        rf"\node[anchor=west,font=\footnotesize,text=black!75] at (9.90,{panel_h + 0.84:.2f}) {{$\pm$ độ lệch chuẩn (3 lượt sinh)}};",
    ]

    panels = [
        (0.0, "acc", r"Độ chính xác \accup\ (\%)", acc_cfg, max),
        (7.7, "err", r"Tỷ lệ lỗi \errdn\ (\%)", err_cfg, min),
    ]

    for x0, metric, title, cfg, best_fn in panels:
        ymin, ymax, ticks = cfg["ymin"], cfg["ymax"], cfg["ticks"]
        yspan = ymax - ymin

        def map_y(v):
            return panel_h * (v - ymin) / yspan

        lines.append(rf"\begin{{scope}}[shift={{({x0:.2f},0)}}]")
        # Panel subtitle
        lines.append(rf"\node[font=\small\bfseries,text=black!85] at ({panel_w / 2:.2f}, {panel_h + 0.34:.2f}) {{{title}}};")
        # Subtle panel background & gridlines
        lines.append(rf"\fill[black!1.5] (0,0) rectangle ({panel_w:.2f},{panel_h:.2f});")
        for tv in ticks:
            yy = map_y(tv)
            lines.append(rf"\draw[black!12,thin] (0,{yy:.3f}) -- ({panel_w:.2f},{yy:.3f});")
            lines.append(rf"\draw[black!60,thin] (-0.08,{yy:.3f}) -- (0,{yy:.3f});")
            lines.append(rf"\node[anchor=east,font=\footnotesize,text=black!75] at (-0.11,{yy:.3f}) {{{tv}}};")
        # Axes
        lines.append(rf"\draw[black!65,semithick] (0,{panel_h:.2f}) -- (0,0) -- ({panel_w:.2f},0);")
        # X-ticks & labels
        for xp, albl in zip(x_positions, arm_labels):
            lines.append(rf"\draw[black!60,thin] ({xp:.3f},0) -- ({xp:.3f},-0.08);")
            lines.append(rf"\node[anchor=north,font=\footnotesize] at ({xp:.3f},-0.11) {{{albl}}};")

        best_phi = best_fn(round(phi_metrics[a][metric][0], 2) for a in ARMS)
        best_qwen = best_fn(round(qwen_metrics[a][metric][0], 2) for a in ARMS)

        # Lines connecting means
        phi_pts = " -- ".join(
            f"({xp + dx_phi:.3f},{map_y(phi_metrics[a][metric][0]):.3f})"
            for xp, a in zip(x_positions, ARMS)
        )
        qwen_pts = " -- ".join(
            f"({xp + dx_qwen:.3f},{map_y(qwen_metrics[a][metric][0]):.3f})"
            for xp, a in zip(x_positions, ARMS)
        )
        lines.append(rf"\draw[{col_phi},very thick,densely dashed] {phi_pts};")
        lines.append(rf"\draw[{col_qwen},very thick] {qwen_pts};")

        # Error bars, markers, and non-overlapping numeric labels
        for idx, (xp, arm) in enumerate(zip(x_positions, ARMS)):
            pm, ps = phi_metrics[arm][metric]
            qm, qs = qwen_metrics[arm][metric]
            x_phi = xp + dx_phi
            x_qwen = xp + dx_qwen

            # Draw Phi error bar + square marker
            y_pm, y_p_lo, y_p_hi = map_y(pm), map_y(pm - ps), map_y(pm + ps)
            lines.append(rf"\draw[{col_phi},semithick] ({x_phi:.3f},{y_p_lo:.3f}) -- ({x_phi:.3f},{y_p_hi:.3f});")
            lines.append(rf"\draw[{col_phi},semithick] ({x_phi - 0.055:.3f},{y_p_lo:.3f}) -- ({x_phi + 0.055:.3f},{y_p_lo:.3f});")
            lines.append(rf"\draw[{col_phi},semithick] ({x_phi - 0.055:.3f},{y_p_hi:.3f}) -- ({x_phi + 0.055:.3f},{y_p_hi:.3f});")
            lines.append(rf"\filldraw[fill=white,draw={col_phi},thick] ({x_phi:.3f},{y_pm:.3f}) ++(-2.0pt,-2.0pt) rectangle ++(4.0pt,4.0pt);")

            # Draw Qwen error bar + filled circle marker
            y_qm, y_q_lo, y_q_hi = map_y(qm), map_y(qm - qs), map_y(qm + qs)
            lines.append(rf"\draw[{col_qwen},semithick] ({x_qwen:.3f},{y_q_lo:.3f}) -- ({x_qwen:.3f},{y_q_hi:.3f});")
            lines.append(rf"\draw[{col_qwen},semithick] ({x_qwen - 0.055:.3f},{y_q_lo:.3f}) -- ({x_qwen + 0.055:.3f},{y_q_lo:.3f});")
            lines.append(rf"\draw[{col_qwen},semithick] ({x_qwen - 0.055:.3f},{y_q_hi:.3f}) -- ({x_qwen + 0.055:.3f},{y_q_hi:.3f});")
            lines.append(rf"\fill[{col_qwen}] ({x_qwen:.3f},{y_qm:.3f}) circle (2.2pt);")

            # Smart label placement: higher mean above its upper cap, lower mean below its lower cap
            p_lbl = fmt_text(pm)
            if round(pm, 2) == best_phi:
                p_lbl = rf"\textbf{{{p_lbl}}}"
            q_lbl = fmt_text(qm)
            if round(qm, 2) == best_qwen:
                q_lbl = rf"\textbf{{{q_lbl}}}"

            pad = 0.06
            if qm >= pm:
                hi = ("qwen", x_qwen, y_q_hi, y_q_lo, q_lbl, col_qwen)
                lo = ("phi", x_phi, y_p_hi, y_p_lo, p_lbl, col_phi)
            else:
                hi = ("phi", x_phi, y_p_hi, y_p_lo, p_lbl, col_phi)
                lo = ("qwen", x_qwen, y_q_hi, y_q_lo, q_lbl, col_qwen)

            # Higher label
            hi_anchor = "south"
            hi_x = hi[1]
            lines.append(
                rf"\node[anchor={hi_anchor},font=\scriptsize,text={hi[5]},fill=white,fill opacity=0.82,text opacity=1,inner sep=1pt,rounded corners=1pt] at ({hi_x:.3f},{hi[2] + pad:.3f}) {{{hi[4]}}};"
            )

            # Lower label: choose open whitespace based on nearby error bars and incoming/outgoing slopes
            lo_anchor = "north"
            lo_x = lo[1]
            lo_y = lo[3] - pad
            lo_series = qwen_metrics if lo[0] == "qwen" else phi_metrics
            cur_val = lo_series[arm][metric][0]
            prev_val = lo_series[ARMS[idx - 1]][metric][0] if idx > 0 else cur_val
            next_val = lo_series[ARMS[idx + 1]][metric][0] if idx + 1 < len(ARMS) else cur_val
            dy_left = map_y(cur_val) - map_y(prev_val)   # > 0 means line rises steeply from left
            dy_right = map_y(cur_val) - map_y(next_val)  # > 0 means line drops steeply to right

            if lo[3] > hi[3] - 0.25:
                if dy_left > 0.35:
                    # Steep rise from left (e.g., +ST -> +F): place slightly right under flatter outgoing segment
                    lo_anchor = "north west"
                    lo_x = lo[1] + 0.02
                elif lo[0] == "qwen":
                    lo_anchor = "north west"
                    lo_x = lo[1] - 0.02
                else:
                    lo_anchor = "north"
                    lo_y = min(lo[3], hi[3]) - pad - 0.03
            elif dy_right > 0.35 and idx == 0:
                # Drops steeply to right from first point: nudge slightly lower/left clear of falling line
                lo_x = lo[1] - 0.06
                lo_y = lo[3] - pad - 0.05
            elif dy_left < -0.35 and dy_right < -0.35:
                # Local minimum
                lo_anchor = "north"
            elif dy_right < -0.45 and idx > 0:
                # Rising steeply to the right (e.g., +ST -> +F): nudge slightly left
                lo_anchor = "north east"
                lo_x = lo[1] + 0.08
            lines.append(
                rf"\node[anchor={lo_anchor},font=\scriptsize,text={lo[5]},fill=white,fill opacity=0.82,text opacity=1,inner sep=1pt,rounded corners=1pt] at ({lo_x:.3f},{lo_y:.3f}) {{{lo[4]}}};"
            )

        lines.append(r"\end{scope}")

    lines.append(r"\end{tikzpicture}")
    return "\n".join(lines) + "\n"


def render_vertical_two_slm(blocks):
    # Each block is (dataset_title, [(model1_name, metrics1), (model2_name, metrics2)])
    model_names = [name for name, _ in blocks[0][1]]
    lines = [
        r"\renewcommand{\arraystretch}{1.24}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrr@{}}",
        r"\toprule",
        rf"\textbf{{Cấu hình}} & \multicolumn{{2}}{{c}}{{\textbf{{{model_names[0]}}}}} & \multicolumn{{2}}{{c}}{{\textbf{{{model_names[1]}}}}}\\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r" & \accup\ (\%) & \errdn\ (\%) & \accup\ (\%) & \errdn\ (\%)\\",
    ]
    for title, rows in blocks:
        lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{5}}{{l}}{{\textbf{{{title}}}}}\\[2pt]")
        bests = []
        for _, metrics in rows:
            bests.append((
                max(round(metrics[a]["acc"][0], 2) for a in ARMS),
                min(round(metrics[a]["err"][0], 2) for a in ARMS),
            ))
        for arm in ARMS:
            arm_label = "C0" if arm == "C0" else f"+{arm}"
            cells = []
            for (_, metrics), (best_acc, best_err) in zip(rows, bests):
                acc_m, acc_s = metrics[arm]["acc"]
                err_m, err_s = metrics[arm]["err"]
                cells.append(cell_pm(acc_m, acc_s, bold=round(acc_m, 2) == best_acc))
                cells.append(cell_pm(err_m, err_s, bold=round(err_m, 2) == best_err))
            lines.append(" & ".join([arm_label, *cells]) + r"\\")
    lines.extend([r"\bottomrule", r"\end{tabular*}"])
    return "\n".join(lines) + "\n"


render_minirag_style = render_vertical_two_slm


def mcnemar_exact(up, down):
    total = up + down
    if total == 0:
        return 1.0
    k = min(up, down)
    p = 2.0 * sum(math.comb(total, i) for i in range(k + 1)) / (2 ** total)
    return min(1.0, p)


def render_pairs_two_slm(phi_per_arm_seed):
    qwen_comparisons = [
        ("mhr_st_20261112", "ST_vs_C0", "ST so với C0"),
        ("mhr_f_20261114", "F_vs_ST", "F so với ST"),
        ("mhr_ce_20261116", "CE_vs_F", "CE so với F"),
        ("mhr_set_20261117", "SET_vs_CE", "SET so với CE"),
    ]
    lines = [
        r"\begin{tabular}{llrrr}\toprule",
        r"Mô hình & Bước so sánh & Seed 101 & Seed 202 & Seed 303\\\midrule",
    ]
    for idx, (directory, key, label) in enumerate(qwen_comparisons):
        reports = json.loads((REVIEW / directory / "RESULTS.json").read_text(encoding="utf-8"))["seeds"]
        cells = []
        for seed in SEEDS:
            res = reports[seed][key]
            delta = res["delta_acc_pp"]
            pval = res["p_exact"]
            pstr = "$<0{,}001$" if pval < 0.001 else fmt_text(pval, 3)
            cells.append(f"{delta:+.2f}".replace(".", ",") + f" ({pstr})")
        model_cell = r"\multirow{4}{*}{Qwen2.5-3B}" if idx == 0 else ""
        lines.append(" & ".join([model_cell, label, *cells]) + r"\\")
    lines.append(r"\midrule")
    phi_steps = [("C0", "ST", "ST so với C0"), ("ST", "F", "F so với ST"),
                 ("F", "CE", "CE so với F"), ("CE", "SET", "SET so với CE")]
    for idx, (prev, curr, label) in enumerate(phi_steps):
        cells = []
        for seed in SEEDS:
            a0, a1 = phi_per_arm_seed[prev][seed], phi_per_arm_seed[curr][seed]
            up = sum(a0[q] != "accurate" and a1[q] == "accurate" for q in a0)
            dn = sum(a0[q] == "accurate" and a1[q] != "accurate" for q in a0)
            delta = 100.0 * (up - dn) / len(a0)
            pval = mcnemar_exact(up, dn)
            pstr = "$<0{,}001$" if pval < 0.001 else fmt_text(pval, 3)
            cells.append(f"{delta:+.2f}".replace(".", ",") + f" ({pstr})")
        model_cell = r"\multirow{4}{*}{Phi-3.5-mini}" if idx == 0 else ""
        lines.append(" & ".join([model_cell, label, *cells]) + r"\\")
    lines.append(r"\bottomrule\end{tabular}")
    return "\n".join(lines) + "\n"


def render_single_seed_scoretable(scores):
    lines = [r"\begin{scoretable}{Mô hình}"]
    best = {"acc": max(scores[arm]["acc"] for arm in ARMS), "err": min(scores[arm]["err"] for arm in ARMS)}
    cells = []
    for arm in ARMS:
        for metric in ("acc", "err"):
            value = scores[arm][metric]
            formatted = fmt_text(value)
            cells.append(rf"\textbf{{{formatted}}}" if value == best[metric] else formatted)
    lines.extend([" & ".join(["Qwen2.5-3B-Instruct", *cells]) + r"\\", r"\end{scoretable}"])
    return "\n".join(lines) + "\n"


def main():
    OUTPUT.mkdir(exist_ok=True)
    lihua_full_phi = load_lihua(SOURCES["lihua_full_phi"])
    lihua_full_qwen = load_lihua(SOURCES["lihua_full_qwen"])
    lihua_held_phi = load_lihua(SOURCES["lihua_held_phi"])
    lihua_held_qwen = load_lihua(SOURCES["lihua_held_qwen"])
    mhr_full_phi = load_mhr_full_3seeds(SOURCES["mhr_full_phi"])
    mhr_full_qwen = load_mhr_full_3seeds(SOURCES["mhr_full_qwen"])
    mhr_held_qwen = load_mhr_held_qwen(SOURCES["mhr_held_qwen"])
    mhr_held_phi, phi_per_arm_seed = load_mhr_held_phi(SOURCES["mhr_phi_root"])

    full_lihua_table = render_single_dataset_table([
        ("Phi-3.5-mini-instruct", lihua_full_phi),
        ("Qwen2.5-3B-Instruct", lihua_full_qwen),
    ])
    full_mhr_table = render_single_dataset_table([
        ("Phi-3.5-mini-instruct", mhr_full_phi),
        ("Qwen2.5-3B-Instruct", mhr_full_qwen),
    ])
    heldout_lihua_table = render_single_dataset_table([
        ("Phi-3.5-mini-instruct", lihua_held_phi),
        ("Qwen2.5-3B-Instruct", lihua_held_qwen),
    ])
    heldout_mhr_table = render_single_dataset_table([
        ("Phi-3.5-mini-instruct", mhr_held_phi),
        ("Qwen2.5-3B-Instruct", mhr_held_qwen),
    ])

    fig_lihua_full = render_dataset_figure(
        "LiHua-World (toàn tập 635 câu)",
        "deepseek-flash",
        lihua_full_phi,
        lihua_full_qwen,
        acc_cfg={"ymin": 38, "ymax": 64, "ticks": [40, 45, 50, 55, 60]},
        err_cfg={"ymin": 22, "ymax": 33, "ticks": [22, 24, 26, 28, 30, 32]},
    )
    fig_mhr_full = render_dataset_figure(
        "MultiHop-RAG (toàn tập 2.556 câu)",
        "gemini-3.5-flash-lite",
        mhr_full_phi,
        mhr_full_qwen,
        acc_cfg={"ymin": 53, "ymax": 69, "ticks": [54, 57, 60, 63, 66, 69]},
        err_cfg={"ymin": 18, "ymax": 33, "ticks": [18, 21, 24, 27, 30, 33]},
    )

    full_table = render_minirag_style([
        ("LiHua-World (635)", [("Phi-3.5-mini-instruct", lihua_full_phi),
                               ("Qwen2.5-3B-Instruct", lihua_full_qwen)]),
        ("MultiHop-RAG (2.556)", [("Phi-3.5-mini-instruct", mhr_full_phi),
                                  ("Qwen2.5-3B-Instruct", mhr_full_qwen)]),
    ])
    heldout_table = render_minirag_style([
        ("LiHua-World (435)", [("Phi-3.5-mini-instruct", lihua_held_phi),
                               ("Qwen2.5-3B-Instruct", lihua_held_qwen)]),
        ("MultiHop-RAG (2.156)", [("Phi-3.5-mini-instruct", mhr_held_phi),
                                  ("Qwen2.5-3B-Instruct", mhr_held_qwen)]),
    ])
    pairs_two_slm = render_pairs_two_slm(phi_per_arm_seed)

    (OUTPUT / "full_lihua_table.tex").write_text(full_lihua_table, encoding="utf-8")
    (OUTPUT / "full_mhr_table.tex").write_text(full_mhr_table, encoding="utf-8")
    (OUTPUT / "heldout_lihua_table.tex").write_text(heldout_lihua_table, encoding="utf-8")
    (OUTPUT / "heldout_mhr_table.tex").write_text(heldout_mhr_table, encoding="utf-8")
    (OUTPUT / "fig_lihua_full.tex").write_text(fig_lihua_full, encoding="utf-8")
    (OUTPUT / "fig_mhr_full.tex").write_text(fig_mhr_full, encoding="utf-8")
    (OUTPUT / "full_two_slm_table.tex").write_text(full_table, encoding="utf-8")
    (OUTPUT / "heldout_two_slm_table.tex").write_text(heldout_table, encoding="utf-8")
    (OUTPUT / "selection_pairs_two_slm.tex").write_text(pairs_two_slm, encoding="utf-8")
    (OUTPUT / "mhr_full_main.tex").write_text(full_table, encoding="utf-8")
    (OUTPUT / "mhr_full_status.tex").write_text("\\newif\\ifFullResults\n\\FullResultstrue\n", encoding="utf-8")
    print("Generated per-dataset figures and tables in", OUTPUT)


if __name__ == "__main__":
    main()
