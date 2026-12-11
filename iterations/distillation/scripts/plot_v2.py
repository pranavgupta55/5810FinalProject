"""Updated plots after distill-init-v1: the 25-epoch sweep plus the 100-epoch and COCO-initialised runs.

  .venv/bin/python3 scripts/plot_v2.py          # writes reports/sweep-100ep.png, fronts-100ep.png, recommendations.png

Reads reports/sweep/{students,teachers}.csv and reports/init-v1/runs.csv. x is GFLOPs per image throughout (the
init-v1 runs weren't timed, laptop latency was noisy, and a CPU-only Pi's latency roughly follows GFLOPs).
The p2 shapes are left out of the recommendations: their GFLOPs understate CPU latency (2.4x slower than default
for 1.5x the GFLOPs on the M4).
"""
from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports"
INK, MUTED, GRID, SURF, FAINT = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb", "#c9c8c2"
ARCH_COLOR = {"stock-n": "#2a78d6", "2p6M-default": "#eb6834", "260k-default": "#1baf7a"}  # categorical slots 1-3
RES_MARK = {160: "v", 320: "o", 480: "s", 640: "P", 960: "D"}
TIERS = {"stock-n": "#2a78d6", "2p6M": "#eb6834", "260k": "#1baf7a", "26k": "#eda100"}
PI4_MS_PER_GF, PI5_MS_PER_GF, FIXED_MS = 40, 14, 5  # from ~85-95 ms for YOLO11n@640 on a Pi 5 (NCNN/OpenVINO)


def load():
    students = list(csv.DictReader(open(REP / "sweep" / "students.csv")))
    gf = {(r["arch"], int(r["res"])): float(r["gflops"]) for r in students}
    pool = []  # every model we have, one entry per trained run
    for r in students:
        pool.append(dict(name=f"{r['arch']}@{r['res']} {r['mode'].upper()}", arch=r["arch"], res=int(r["res"]),
                         mode=r["mode"], init="scratch", epochs=25, gf=float(r["gflops"]),
                         map=float(r["map50_95"]), map50=float(r["map50"])))
    for r in csv.DictReader(open(REP / "init-v1" / "runs.csv")):
        coco = r["init"] == "coco"
        pool.append(dict(name=(f"YOLO11n@{r['res']} from COCO" if coco else f"{r['arch']}@{r['res']} {r['mode'].upper()}"),
                         arch=r["arch"], res=int(r["res"]), mode=r["mode"], init=r["init"], epochs=int(r["epochs"]),
                         gf=gf[(r["arch"], int(r["res"]))], map=float(r["map50_95"]), map50=float(r["map50"])))
    teachers = []
    for t in csv.DictReader(open(REP / "sweep" / "teachers.csv")):
        e = dict(name=f"teacher-n-{t['res']}", arch="teacher", res=int(t["res"]), mode="teacher", init="coco",
                 epochs=30 if t["res"] == "960" else 40, gf=float(t["gflops"]), map=float(t["map50_95"]),
                 map50=float(t["map50"]))
        teachers.append(e)
        pool.append(e)
    return pool, teachers


def front(pts):
    out, best = [], -1.0
    for p in sorted(pts, key=lambda p: (p["gf"], -p["map"])):
        if p["map"] > best:
            out.append(p)
            best = p["map"]
    return out


def setup():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
    return plt


def ref_lines(ax, pool, teachers):
    ax.plot([t["gf"] for t in teachers], [t["map"] for t in teachers], color=INK, ls="--", lw=1.3, marker="*",
            ms=12, mfc=SURF, mec=INK, mew=1.3, zorder=5, label="teacher (COCO → 30 ep @960 → 10 ep @res)")
    coco = sorted((p for p in pool if p["init"] == "coco" and p["mode"] != "teacher" and p["epochs"] == 100),
                  key=lambda p: p["gf"])
    ax.plot([p["gf"] for p in coco], [p["map"] for p in coco], color=INK, ls="-", lw=2.2, marker="*", ms=13,
            zorder=6, label="YOLO11n from COCO, 100 ep (320/480/960)")
    for p in coco + teachers:
        ax.annotate(str(p["res"]), (p["gf"], p["map"]), xytext=(-7, 3), ha="right", textcoords="offset points",
                    fontsize=7, color=INK)


def fig_sweep(pool, teachers):
    plt = setup()
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    from matplotlib.lines import Line2D
    import numpy as np

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(15, 6.4), gridspec_kw={"width_ratios": [1.6, 1]})
    fig.patch.set_facecolor(SURF)
    old = [p for p in pool if p["epochs"] == 25 and p["init"] == "scratch" and p["mode"] in ("kd", "gt")]
    ax.scatter([p["gf"] for p in old], [p["map"] for p in old], s=14, color=FAINT, zorder=2)
    new = [p for p in pool if p["epochs"] == 100 and p["init"] == "scratch"]
    for p in new:
        c = ARCH_COLOR[p["arch"]]
        ax.scatter(p["gf"], p["map"], marker=RES_MARK[p["res"]], s=60, linewidths=1.6, zorder=4,
                   facecolors=c if p["mode"] == "kd" else "none", edgecolors=c)
    ref_lines(ax, pool, teachers)
    f = front(old + new + teachers + [p for p in pool if p["init"] == "coco" and p["mode"] != "teacher"])
    ax.plot([p["gf"] for p in f], [p["map"] for p in f], color="#a3a29c", lw=1.2, ds="steps-post", zorder=1)
    ax.set_xscale("log")
    ax.set_xlabel("compute per image (GFLOPs, log scale)")
    ax.set_ylabel("val mAP50-95 (300 images, at the model's own resolution)")
    ax.grid(True, color=GRID, lw=0.6, zorder=0)
    ax.set_title("(a) Accuracy vs compute: 100-epoch students vs teachers and COCO-started YOLO11n", loc="left",
                 color=INK, fontsize=10.5)
    h = [Line2D([], [], ls="", marker="o", ms=7, color=c, label=f"{a}, 100 ep") for a, c in ARCH_COLOR.items()]
    h += [Line2D([], [], ls="", marker=m, ms=7, mfc=MUTED, mec=MUTED, label=f"{r} px") for r, m in RES_MARK.items()
          if r in (320, 480, 960)]
    h += [Line2D([], [], ls="", marker="o", ms=7, mfc=MUTED, mec=MUTED, label="filled = KD"),
          Line2D([], [], ls="", marker="o", ms=7, mfc="none", mec=MUTED, mew=1.6, label="hollow = GT only"),
          Line2D([], [], ls="", marker="o", ms=5, color=FAINT, label="25-ep sweep students (old)"),
          Line2D([], [], color="#a3a29c", lw=1.2, label="Pareto front of everything")]
    h += ax.get_legend_handles_labels()[0]
    ax.legend(handles=h, loc="upper left", fontsize=7.5, frameon=False, ncol=2)

    runs = {(r["init"], r["mode"], r["arch"], int(r["res"]), int(r["epochs"])): float(r["map50_95"])
            for r in csv.DictReader(open(REP / "init-v1" / "runs.csv"))}
    rows = [(a, r) for a in ARCH_COLOR for r in (320, 480, 960)]
    z = np.array([[runs[("scratch", "kd", a, r, e)] - runs[("scratch", "gt", a, r, e)] for e in (25, 50, 100)]
                  for a, r in rows])
    lim = float(np.abs(z).max())
    bx.imshow(z, cmap=LinearSegmentedColormap.from_list("d", ["#e34948", "#f0efec", "#2a78d6"]),
              norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    for i in range(z.shape[0]):
        for j in range(z.shape[1]):
            bx.text(j, i, f"{z[i, j]:+.3f}", ha="center", va="center", fontsize=8.5,
                    color=SURF if abs(z[i, j]) > 0.6 * lim else INK)
    bx.set_xticks(range(3), ["25 ep", "50 ep", "100 ep"])
    bx.set_yticks(range(len(rows)), [f"{a} @{r}" for a, r in rows])
    bx.tick_params(length=0)
    for s in bx.spines.values():
        s.set_visible(False)
    bx.set_xlabel("training length")
    bx.set_title("(b) KD gain (KD minus GT, mAP50-95) by training length\n     blue = distillation helped, red = it hurt",
                 loc="left", color=INK, fontsize=10.5)
    fig.tight_layout()
    fig.savefig(REP / "sweep-100ep.png", dpi=150, facecolor=SURF)


def fig_fronts(pool, teachers):
    plt = setup()
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2), sharey=True)
    fig.patch.set_facecolor(SURF)
    # best known version of each (arch, res): any recipe (25-ep sweep, 25/50/100-ep scratch, KD or GT)
    students = [p for p in pool if p["init"] == "scratch"]
    res_colors = dict(zip((160, 320, 480, 640, 960), ("#9ec5f4", "#6da7ec", "#3987e5", "#1c5cab", "#0d366b")))
    groupings = (("resolution", res_colors, lambda p: p["res"], lambda g: f"{g} px"),
                 ("parameter tier", TIERS, lambda p: "stock-n" if p["arch"] == "stock-n" else p["arch"].split("-")[0],
                  lambda g: {"stock-n": "stock-n (2.6M)"}.get(g, g)))
    for k, (ax, (gname, colors, key, label)) in enumerate(zip(axes, groupings)):
        for g, c in colors.items():
            pts = [p for p in students if key(p) == g]
            ax.scatter([p["gf"] for p in pts], [p["map"] for p in pts], s=10, color=c, alpha=0.35, zorder=2)
            f = front(pts)
            ax.plot([p["gf"] for p in f], [p["map"] for p in f], color=c, lw=2, ds="steps-post", zorder=4)
            ax.annotate(label(g), (f[-1]["gf"], f[-1]["map"]), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=8.5, fontweight="bold", zorder=7,
                        bbox=dict(boxstyle="round,pad=0.15", fc=SURF, ec=c, lw=1))
        ref_lines(ax, pool, teachers)
        ax.set_xscale("log")
        ax.grid(True, color=GRID, lw=0.6, zorder=0)
        ax.set_xlabel("compute per image (GFLOPs, log scale)")
        ax.set_title(f"({'ab'[k]}) one student front per {gname}, best recipe of each (up to 100 ep, KD or GT)",
                     loc="left", color=INK, fontsize=10.5)
        ax.margins(x=0.1)
    axes[0].set_ylabel("val mAP50-95")
    axes[0].legend(loc="upper left", fontsize=8, frameon=False)
    fig.text(0.01, 0.01, "Lines: best from-scratch student reachable within the group at a given compute (all "
             "recipes pooled: 25-ep sweep, 25/50/100-ep init-v1). Dots: every student run. Only stock-n, 2p6M-default "
             "and 260k-default were trained past 25 epochs.", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(REP / "fronts-100ep.png", dpi=150, facecolor=SURF)


def fig_recs(pool):
    plt = setup()
    cands = [p for p in pool if "-p2" not in p["arch"]]
    best: dict = {}  # best recipe per (model, res)
    for p in cands:
        k = ("coco" if p["init"] == "coco" and p["mode"] != "teacher" else p["arch"], p["res"])
        if k not in best or p["map"] > best[k]["map"]:
            best[k] = p
    bands = [0.25, 0.5, 1.0, 2.0, 4.0, 7.0, 16.0]

    def recipe(p):
        if p["mode"] == "teacher":
            return "current teacher: COCO start, 40 ep"
        if p["init"] == "coco":
            return f"COCO start, {p['epochs']} ep"
        return f"scratch {p['mode'].upper()}, {p['epochs']} ep"

    def label(p):
        return p["name"] if p["init"] == "coco" and p["mode"] != "teacher" else (
            p["name"] if p["mode"] == "teacher" else f"{p['arch']}@{p['res']}")

    cells, prev = [], 0
    for b in bands:
        top = sorted((p for p in best.values() if p["gf"] <= b), key=lambda p: -p["map"])[:3]
        fps4 = 1000 / (PI4_MS_PER_GF * b + FIXED_MS)
        fps5 = 1000 / (PI5_MS_PER_GF * b + FIXED_MS)
        picks = [f"{label(p)}\nmAP {p['map']:.3f} / {p['map50']:.3f}  ·  {p['gf']:.2f} GFLOPs\n{recipe(p)}" for p in top]
        picks += [""] * (3 - len(picks))
        cells.append([f"≤ {b:g} GFLOPs", f"Pi 4: ≥ {fps4:.0f} FPS\nPi 5: ≥ {fps5:.0f} FPS", *picks])
    fig, ax = plt.subplots(figsize=(16, 9.5))
    fig.patch.set_facecolor(SURF)
    ax.axis("off")
    cols = ["Compute\nbudget", "Est. speed\n(model only)", "1st pick", "2nd pick", "3rd pick"]
    tb = ax.table(cellText=cells, colLabels=cols, loc="upper center", cellLoc="left", colLoc="left",
                  colWidths=[0.1, 0.11, 0.263, 0.263, 0.263], bbox=[0, 0.07, 1, 0.9])
    tb.auto_set_font_size(False)
    tb.set_fontsize(8.6)
    for (r, c), cell in tb.get_celld().items():
        cell.set_edgecolor(GRID)
        cell.set_facecolor(SURF if r % 2 else "#f4f3f0")
        if r == 0:
            cell.set_facecolor("#e9e8e4")
            cell.set_text_props(fontweight="bold", color=INK)
        elif c == 2:
            cell.set_text_props(fontweight="bold", color=INK)
    ax.set_title("Recommended detectors by compute budget (val mAP50-95 / mAP50 on 300 synthetic val images)",
                 loc="left", color=INK, fontsize=12, pad=12)
    ax.text(0, 0.0,
             "FPS = 1000 / (ms per GFLOP x budget + 5 ms): Pi 4 ~40 ms/GFLOP, Pi 5 ~14 ms/GFLOP, scaled from reported "
             "YOLO11n@640 ~85-95 ms on a Pi 5 (NCNN/OpenVINO export).\nEstimates only, model forward pass only (no "
             "capture/NMS); measure on the Pi. One seed per run (gaps < ~0.03 are noise). p2 shapes excluded (CPU "
             "latency far above their GFLOPs).\nPicks: best recipe of each model/resolution from the 25-ep sweep, "
             "distill-init-v1 (25/50/100 ep, COCO or scratch) and the current teachers.",
             fontsize=8, color=MUTED, transform=ax.transAxes, va="bottom")
    fig.savefig(REP / "recommendations.png", dpi=150, facecolor=SURF, bbox_inches="tight")


def main() -> None:
    pool, teachers = load()
    fig_sweep(pool, teachers)
    fig_fronts(pool, teachers)
    fig_recs(pool)
    print("wrote", *(REP / n for n in ("sweep-100ep.png", "fronts-100ep.png", "recommendations.png")))


if __name__ == "__main__":
    main()
