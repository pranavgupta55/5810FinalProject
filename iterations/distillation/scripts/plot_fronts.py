"""Pareto fronts per resolution and per model size, so similar students can be compared with each other.

  .venv/bin/python3 scripts/plot_fronts.py reports/sweep          # reads students.csv, writes fronts.png

A front joins the students of one group (one resolution, or one parameter tier) that no other student *in that
group* beats on both cost and accuracy; every student in the group is drawn as a dot (filled = KD, hollow = GT).
Rows: x = GFLOPs per image (noise-free compute; on a CPU-only board like a Pi 4 latency roughly follows it), and
x = M4 CPU latency (twin mean, ~±40% timing noise). Columns: grouped by resolution, grouped by parameter tier.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

RES = (160, 320, 480, 640, 960)
RES_COLOR = dict(zip(RES, ("#9ec5f4", "#6da7ec", "#3987e5", "#1c5cab", "#0d366b")))  # sequential blue 200..700
TIER_COLOR = {"stock-n": "#2a78d6", "2p6M": "#eb6834", "260k": "#1baf7a", "26k": "#eda100"}  # categorical slots 1-4
INK, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def tier(arch: str) -> str:
    return "stock-n" if arch == "stock-n" else arch.split("-")[0]


def front(pts: list[dict], x: str) -> list[dict]:
    out, best = [], -1.0
    for p in sorted(pts, key=lambda p: (p[x], -p["map"])):
        if p["map"] > best:
            out.append(p)
            best = p["map"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", type=Path)
    a = ap.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = list(csv.DictReader(open(a.dir / "students.csv")))
    pair: dict = {}
    for r in rows:
        r["res"], r["map"], r["gf"] = int(r["res"]), float(r["map50_95"]), float(r["gflops"])
        pair.setdefault((r["arch"], r["res"]), []).append(float(r["cpu_ms"]))
    for r in rows:
        v = pair[(r["arch"], r["res"])]
        r["ms"] = sum(v) / len(v)

    teachers = []  # eval_teachers.py: the YOLO11n teacher re-trained at each resolution, as a reference
    if (a.dir / "teachers.csv").exists():
        teachers = list(csv.DictReader(open(a.dir / "teachers.csv")))
        for t in teachers:
            t["res"], t["map"], t["gf"], t["ms"] = (int(t["res"]), float(t["map50_95"]), float(t["gflops"]),
                                                    float(t["cpu_ms"]))

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(14, 10.5), sharey=True)
    fig.patch.set_facecolor(SURF)
    groupings = (("resolution", RES, lambda r: r["res"], lambda g: RES_COLOR[g], lambda g: f"{g} px"),
                 ("parameter tier", tuple(TIER_COLOR), lambda r: tier(r["arch"]), lambda g: TIER_COLOR[g],
                  lambda g: {"stock-n": "stock-n (2.6M)"}.get(g, g)))
    xs = (("gf", "compute per image (GFLOPs, log scale)"),
          ("ms", "latency, M4 CPU, batch 1 (ms, log scale; twin mean, ~±40% noise)"))
    letters = iter("abcd")
    for i, (x, xlabel) in enumerate(xs):
        for j, (gname, groups, key, color, label) in enumerate(groupings):
            ax = axes[i][j]
            for g in groups:
                pts = [r for r in rows if key(r) == g]
                c = color(g)
                for r in pts:
                    ax.scatter(r[x], r["map"], s=22, zorder=3, linewidths=1.2, alpha=0.9,
                               facecolors=c if r["mode"] == "kd" else "none", edgecolors=c)
                f = front(pts, x)
                ax.plot([p[x] for p in f], [p["map"] for p in f], color=c, lw=2, zorder=4, ds="steps-post")
                end = f[-1]
                ax.annotate(label(g), (end[x], end["map"]), xytext=(6, 0), textcoords="offset points",
                            va="center", fontsize=8.5, color=INK, fontweight="bold", zorder=6,
                            bbox=dict(boxstyle="round,pad=0.15", fc=SURF, ec=c, lw=1))
            if teachers:  # same reference line in every panel
                ax.plot([t[x] for t in teachers], [t["map"] for t in teachers], color=INK, lw=1.4, ls="--",
                        zorder=5, marker="*", ms=12, mfc=SURF, mec=INK, mew=1.3)
                for t in teachers:
                    ax.annotate(str(t["res"]), (t[x], t["map"]), xytext=(-7, 3), ha="right",
                                textcoords="offset points", fontsize=7.5, color=INK)
                if i == 0 and j == 0:
                    ax.annotate("teacher (YOLO11n re-trained per res;\nnumbers = resolution)",
                                (teachers[1][x], teachers[1]["map"]), xytext=(-60, 30), textcoords="offset points",
                                ha="right", fontsize=8, color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
            ax.set_xscale("log")
            ax.grid(True, color=GRID, lw=0.6, zorder=0)
            ax.set_xlabel(xlabel)
            if j == 0:
                ax.set_ylabel("val mAP50-95")
            ax.set_title(f"({next(letters)}) one front per {gname}; x = {'GFLOPs' if x == 'gf' else 'M4 CPU latency'}",
                         loc="left", color=INK, fontsize=10.5)
            ax.margins(x=0.12)
    fig.text(0.01, 0.005, "Each line: best accuracy reachable within that group at a given cost (step = a better "
             "student appears). Dots: every student in the group, filled = KD, hollow = GT only. Label at each "
             "line's most accurate end.\nBlack dashed stars: the teacher re-trained at each resolution.",
             fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    out = a.dir / "fronts.png"
    fig.savefig(out, dpi=150, facecolor=SURF)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
