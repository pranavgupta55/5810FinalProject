"""Plot the sweep from eval_students.py output: accuracy vs latency, and how much KD helped each (arch, res).

  .venv/bin/python3 scripts/plot_sweep.py reports/sweep          # reads students.csv + kd_gain.csv, writes sweep.png

Panel (a): every student, val mAP50-95 vs batch-1 latency on the M4 CPU (log scale). Colour = input resolution,
marker = parameter tier, filled = KD, hollow = GT-only twin (twins share an x, the mean of their two timings: the
same network timed 0.65-1.45x apart on the laptop); the grey line is the Pareto front (no other student is
both faster and more accurate). Panel (b): KD minus GT mAP50-95 per arch x resolution (blue = KD better).
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

RES = (160, 320, 480, 640, 960)
RES_COLOR = dict(zip(RES, ("#9ec5f4", "#6da7ec", "#3987e5", "#1c5cab", "#0d366b")))  # sequential blue 200..700
TIERS = {"stock-n": ("s", "stock-n (2.6M)"), "2p6M": ("o", "2p6M"), "260k": ("^", "260k"), "26k": ("D", "26k")}
ARCHS = ["stock-n"] + [f"{t}-{s}" for t in ("2p6M", "260k", "26k") for s in ("default", "deep", "p2")]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def tier(arch: str) -> str:
    return "stock-n" if arch == "stock-n" else arch.split("-")[0]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", type=Path)
    a = ap.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    from matplotlib.lines import Line2D

    rows = list(csv.DictReader(open(a.dir / "students.csv")))
    for r in rows:
        r["res"], r["map"] = int(r["res"]), float(r["map50_95"])
    # KD and GT twins are the same network, but laptop timings of the same network varied up to ~1.45x between
    # measurements, so each twin pair is placed at the mean of its two CPU timings.
    pair = {}
    for r in rows:
        pair.setdefault((r["arch"], r["res"]), []).append(float(r["cpu_ms"]))
    for r in rows:
        r["ms"] = sum(pair[(r["arch"], r["res"])]) / len(pair[(r["arch"], r["res"])])
    gains = {(g["arch"], int(g["res"])): float(g["gain_map50_95"]) for g in csv.DictReader(open(a.dir / "kd_gain.csv"))}

    teachers = []  # eval_teachers.py: the YOLO11n teacher re-trained at each resolution, as a reference
    if (a.dir / "teachers.csv").exists():
        teachers = list(csv.DictReader(open(a.dir / "teachers.csv")))
        for t in teachers:
            t["res"], t["map"], t["gf"], t["ms"] = (int(t["res"]), float(t["map50_95"]), float(t["gflops"]),
                                                    float(t["cpu_ms"]))

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(14, 6.2), gridspec_kw={"width_ratios": [1.45, 1]})
    fig.patch.set_facecolor("#fcfcfb")

    # (a) accuracy vs latency
    for r in rows:
        m, _ = TIERS[tier(r["arch"])]
        c = RES_COLOR[r["res"]]
        ax.scatter(r["ms"], r["map"], marker=m, s=46, linewidths=1.6, zorder=3,
                   facecolors=c if r["mode"] == "kd" else "none", edgecolors=c if r["mode"] == "gt" else "#fcfcfb")
    front, best = [], -1.0
    for r in sorted(rows, key=lambda r: (r["ms"], -r["map"])):
        if r["map"] > best:
            front.append(r)
            best = r["map"]
    ax.plot([r["ms"] for r in front], [r["map"] for r in front], color="#a3a29c", lw=1.2, zorder=2, ds="steps-post")
    for r in front[-5:]:  # label the accurate end of the front, above-left (the steps run right, then up)
        ax.annotate(f"{r['arch']}@{r['res']} {r['mode'].upper()}", (r["ms"], r["map"]), xytext=(-6, 5), ha="right",
                    textcoords="offset points", fontsize=7.5, color=MUTED)
    if teachers:
        ax.plot([t["ms"] for t in teachers], [t["map"] for t in teachers], color=INK, lw=1.2, ls="--", zorder=4,
                marker="*", ms=13, mfc="#fcfcfb", mec=INK, mew=1.4)
        for t in teachers:
            ax.annotate(f"teacher {t['res']}", (t["ms"], t["map"]), xytext=(-8, 4), ha="right",
                        textcoords="offset points", fontsize=7.5, color=INK, fontweight="bold")
    ax.set_xscale("log")
    ax.set_xlabel("latency, M4 CPU, batch 1 (ms, log scale; mean of the KD/GT twins, ~±40% timing noise)")
    ax.set_ylabel("val mAP50-95 (300 images, at the run's own resolution)")
    ax.grid(True, color=GRID, lw=0.6, zorder=0)
    ax.set_title("(a) Accuracy vs latency: 100 students (25 epochs) and the teacher at each resolution",
                 loc="left", color=INK, fontsize=10.5)
    h = [Line2D([], [], ls="", marker="o", ms=7, mfc=RES_COLOR[x], mec=RES_COLOR[x], label=f"{x} px") for x in RES]
    h += [Line2D([], [], ls="", marker=m, ms=7, mfc=MUTED, mec=MUTED, label=lab) for m, lab in TIERS.values()]
    h += [Line2D([], [], ls="", marker="o", ms=7, mfc=MUTED, mec=MUTED, label="filled = KD"),
          Line2D([], [], ls="", marker="o", ms=7, mfc="none", mec=MUTED, mew=1.6, label="hollow = GT only"),
          Line2D([], [], color="#a3a29c", lw=1.2, label="students' Pareto front")]
    if teachers:
        h.append(Line2D([], [], color=INK, lw=1.2, ls="--", marker="*", ms=11, mfc="#fcfcfb", mec=INK,
                        label="teacher (YOLO11n re-trained per res)"))
    ax.legend(handles=h, loc="upper left", fontsize=7.5, frameon=False, ncol=3, title="colour = resolution, "
              "marker = tier", title_fontsize=7.5)

    # (b) KD gain heatmap
    import numpy as np

    z = np.array([[gains.get((arch, res), np.nan) for res in RES] for arch in ARCHS])
    lim = max(0.01, np.nanmax(np.abs(z)))
    cmap = LinearSegmentedColormap.from_list("div", ["#e34948", "#f0efec", "#2a78d6"])
    bx.imshow(z, cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    for i in range(len(ARCHS)):
        for j in range(len(RES)):
            if not np.isnan(z[i, j]):
                bx.text(j, i, f"{z[i, j]:+.3f}", ha="center", va="center", fontsize=8,
                        color="#fcfcfb" if abs(z[i, j]) > 0.6 * lim else INK)
    bx.set_xticks(range(len(RES)), [f"{x} px" for x in RES])
    bx.set_yticks(range(len(ARCHS)), ARCHS)
    bx.tick_params(length=0)
    for s in bx.spines.values():
        s.set_visible(False)
    bx.set_xlabel("input resolution")
    bx.set_title("(b) KD gain: KD minus GT-only twin, mAP50-95\n     blue = distillation helped, red = it hurt",
                 loc="left", color=INK, fontsize=10.5)
    fig.tight_layout()
    out = a.dir / "sweep.png"
    fig.savefig(out, dpi=160, facecolor=fig.get_facecolor())
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
