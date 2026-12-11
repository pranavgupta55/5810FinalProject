"""Plot distill-init-v1: mAP50-95 vs training length, COCO-init vs from-scratch, per resolution.

  .venv/bin/python3 scripts/plot_init.py reports/init-v1          # reads runs.csv, curves.csv (+ ../sweep/teachers.csv)

Panels (a)-(c): one per resolution; x = epochs trained (separate runs of 25, 50, 100 epochs), y = val mAP50-95 of
best.pt. Colour = architecture, solid = KD, dashed = GT only; black = stock-n started from COCO weights; grey dotted
= the teacher at that resolution. Panel (d): per-epoch val mAP50-95 of the 100-epoch runs at 480 px (from training),
to show which runs had flattened out.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

RES = (320, 480, 960)
ARCH_COLOR = {"stock-n": "#2a78d6", "2p6M-default": "#eb6834", "260k-default": "#1baf7a"}  # categorical slots 1-3
INK, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
SERIES = [("coco", "gt", "stock-n")] + [("scratch", m, a) for a in ARCH_COLOR for m in ("kd", "gt")]


def style(init, mode, arch):
    if init == "coco":
        return dict(color=INK, ls="-", lw=2.4, marker="*", ms=11), "stock-n from COCO (GT)"
    return (dict(color=ARCH_COLOR[arch], ls="-" if mode == "kd" else "--", lw=1.8, marker="o", ms=5),
            f"{arch} scratch {mode.upper()}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", type=Path)
    a = ap.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = list(csv.DictReader(open(a.dir / "runs.csv")))
    idx = {(r["init"], r["mode"], r["arch"], int(r["res"]), int(r["epochs"])): float(r["map50_95"]) for r in rows}
    tpath = a.dir.parent / "sweep" / "teachers.csv"
    teach = {int(t["res"]): float(t["map50_95"]) for t in csv.DictReader(open(tpath))} if tpath.exists() else {}
    curves: dict = {}
    for c in csv.DictReader(open(a.dir / "curves.csv")):
        curves.setdefault(c["run"], []).append(float(c["val_map50_95"]))

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 4, figsize=(18, 5.6), gridspec_kw={"width_ratios": [1, 1, 1, 1.25]})
    fig.patch.set_facecolor(SURF)
    eps = (25, 50, 100)
    for k, (ax, res) in enumerate(zip(axes, RES)):
        for init, mode, arch in SERIES:
            kw, lab = style(init, mode, arch)
            ax.plot(eps, [idx[(init, mode, arch, res, e)] for e in eps], label=lab, zorder=3, **kw)
        if res in teach:
            ax.axhline(teach[res], color=MUTED, ls=":", lw=1.5, zorder=2)
            ax.annotate(f"teacher {res} ({teach[res]:.3f})", (100, teach[res]), xytext=(0, -11), ha="right",
                        textcoords="offset points", fontsize=7.5, color=MUTED)
        ax.set_xticks(eps)
        ax.set_xlabel("epochs trained (separate runs)")
        ax.grid(True, color=GRID, lw=0.6, zorder=0)
        ax.set_title(f"({'abc'[k]}) {res} px", loc="left", color=INK, fontsize=10.5)
        ax.set_ylim(0, 0.7)
        if k == 0:
            ax.set_ylabel("val mAP50-95 (best.pt, 300 images)")
    axes[0].legend(loc="upper left", fontsize=7.5, frameon=False)
    ax = axes[3]
    for init, mode, arch in SERIES:
        kw, lab = style(init, mode, arch)
        kw = {**kw, "marker": None}
        run = f"ie-{'coco' if init == 'coco' else mode}-{arch}-480-e100"
        y = curves[run]
        ax.plot(range(1, len(y) + 1), y, zorder=3, **kw)
    ax.set_xlabel("epoch (within the 100-epoch run)")
    ax.set_title("(d) 480 px, 100-epoch runs: val mAP50-95 per epoch", loc="left", color=INK, fontsize=10.5)
    ax.grid(True, color=GRID, lw=0.6, zorder=0)
    ax.set_ylim(0, 0.7)
    fig.suptitle("distill-init-v1: COCO-initialised vs from-scratch training, 25 / 50 / 100 epochs (one seed each)",
                 x=0.01, ha="left", color=INK, fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = a.dir / "init.png"
    fig.savefig(out, dpi=150, facecolor=SURF)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
