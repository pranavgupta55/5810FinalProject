"""Post-midterm analysis graphs.   .venv/bin/python analysis/make_analysis.py   (run from the FinalProject folder)

  compute_vs_accuracy.png   accuracy against real compute cost (operations and measured inference time)
  metric_correlations.png   each other metric against mAP50, with the models that sit off the trend labelled
  models.csv                the table behind both, including rough Raspberry Pi 4B / 5 time estimates

Compute numbers come from measure_compute.py (this Mac, one 960x960 image, forward pass only). Raspberry Pi times
are the Mac's CPU time multiplied by one constant per board, so only the PROPORTIONS between models mean anything.
"""
import csv, json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "MidtermReport"))
import style
from style import C_ATTN, C_CNN, C_REF, GRID, INK, INK2, SURFACE

style.setup()
FAM = {"cnn": ("Our CNN (from scratch)", C_CNN), "attn": ("Our attention backbones + dense head", C_ATTN),
       "ref": ("Published detectors (COCO weights)", C_REF)}
# Pi 5: Ultralytics lists ~300 ms for a nano YOLO in PyTorch at 640 px; the same class of model takes ~42 ms on this
# Mac's CPU, so x7. Pi 4B: assumed 2.5x slower than the Pi 5 (no measured source). Rough on purpose.
PI5_FACTOR, PI4_FACTOR = 7.0, 17.5


def pool(tag):
    ss = [json.loads((ROOT / "results/pool" / f"{tag}-{c}" / "summary.json").read_text()) for c in ("c1", "c2")]
    m = lambda k: float(np.mean([s["best"][k] for s in ss]))
    return {"mAP50": m("mAP50"), "mAP50_95": m("mAP50_95"), "P": m("P"), "R": m("R"), "F1": m("F1"),
            "best_epoch": float(np.mean([s["best"]["epoch"] for s in ss])), "epochs": ss[0]["epochs_run"],
            "train_min": float(np.mean([s["total_min"] for s in ss]))}


def table():
    comp = {}
    for f in ("compute_custom.json", "compute_yolo.json"):
        for r in json.loads((HERE / f).read_text())["rows"]:
            comp[r["name"]] = r
    spec = [  # label, short label, family, pool tag, compute row
        ("Grid CNN, original head (baseline)", "Grid CNN baseline", "cnn", "gridcnn-yolov1-e30", "Grid CNN, original head"),
        ("Grid CNN, dense head, no flips/rotations", "Grid CNN dense, no aug", "cnn", "gridcnn-dense-noaug-e100", "Grid CNN, dense head"),
        ("Grid CNN, dense head", "Grid CNN dense", "cnn", "gridcnn-dense-e100", "Grid CNN, dense head"),
        ("Plain ViT-tiny", "Plain ViT-tiny", "attn", "vit-e60", "Plain ViT-tiny"),
        ("TinyViT-5M, from scratch", "TinyViT scratch", "attn", "tinyvit-scratch-e60", "TinyViT-5M"),
        ("TinyViT-5M, no flips/rotations", "TinyViT no aug", "attn", "tinyvit-noaug-e60", "TinyViT-5M"),
        ("TinyViT-5M", "TinyViT-5M", "attn", "tinyvit-e60", "TinyViT-5M"),
        ("PVTv2-b0", "PVTv2-b0", "attn", "pvt-e60", "PVTv2-b0"),
        ("DEIMv2 Pico, default lr", "DEIMv2 default lr", "ref", "deimv2-pico-e50", "DEIMv2 Pico"),
        ("DEIMv2 Pico, 5x lr", "DEIMv2 Pico", "ref", "deimv2-pico-hilr-e50", "DEIMv2 Pico"),
    ]
    rows = []
    for label, short, fam, tag, c in spec:
        rows.append({"model": label, "short": short, "family": fam, **pool(tag), **{k: comp[c][k] for k in ("params_M", "gflops", "cpu_ms", "mps_ms")}})
    # YOLO: metrics re-scored with our code (results/RESULTS.md); training time from the pool job summaries
    for label, m in [("YOLO11n", dict(mAP50=0.850, mAP50_95=0.620, P=0.866, R=0.790, F1=0.826, best_epoch=float("nan"), epochs=100, train_min=float("nan"))),
                     ("YOLO12n", dict(mAP50=0.894, mAP50_95=0.660, P=0.892, R=0.851, F1=0.871, best_epoch=90.0, epochs=100, train_min=53.7))]:
        rows.append({"model": label, "short": label, "family": "ref", **m, **{k: comp[label][k] for k in ("params_M", "gflops", "cpu_ms", "mps_ms")}})
    for r in rows:
        r["pi5_s"], r["pi4_s"] = r["cpu_ms"] * PI5_FACTOR / 1000, r["cpu_ms"] * PI4_FACTOR / 1000
    return rows, comp


def scatter(ax, rows, xk, yk, labels, logx=False):
    for r in rows:
        ax.scatter(r[xk], r[yk], s=60, color=FAM[r["family"]][1], edgecolor=SURFACE, linewidth=1.8, zorder=3)
        if r["short"] in labels:
            dx, dy, ha = labels[r["short"]]
            ax.annotate(r["short"], (r[xk], r[yk]), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                        fontsize=7.6, color=INK)
    if logx:
        ax.set_xscale("log")
    ax.grid(True, color=GRID, linewidth=0.8, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def legend(fig, y=0.985):
    h = [plt.Line2D([], [], marker="o", linestyle="", color=c, markersize=7) for _, c in FAM.values()]
    fig.legend(h, [n for n, _ in FAM.values()], loc="upper center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, y))


def compute_figure(rows, comp):
    main = [r for r in rows if "no aug" not in r["short"] and "scratch" not in r["short"] and "default lr" not in r["short"]]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.2), dpi=200)
    R, L = "left", "right"
    scatter(axes[0, 0], main, "gflops", "mAP50", {"Grid CNN baseline": (8, 0, R), "Grid CNN dense": (8, -2, R), "Plain ViT-tiny": (-8, 0, L),
            "TinyViT-5M": (8, -6, R), "PVTv2-b0": (-8, 4, L), "DEIMv2 Pico": (2, -12, "center"), "YOLO11n": (9, -1, R), "YOLO12n": (8, 6, R)})
    axes[0, 0].set(xlabel="Operations per image (GFLOPs, 960 px)", ylabel="mAP50", ylim=(0, 1), xlim=(0, 100), title="")
    axes[0, 0].set_title("Accuracy vs operations", loc="left", fontsize=10, color=INK)
    scatter(axes[0, 1], main, "cpu_ms", "mAP50", {"Grid CNN baseline": (8, 0, R), "Grid CNN dense": (8, -6, R), "Plain ViT-tiny": (-8, -6, L),
            "TinyViT-5M": (-2, -11, L), "PVTv2-b0": (-8, 6, L), "DEIMv2 Pico": (-8, -9, L), "YOLO11n": (-8, 0, L), "YOLO12n": (8, 6, R)})
    axes[0, 1].set(xlabel="CPU time per image on this Mac (ms)   [Pi 5 ~ x7, Pi 4B ~ x17.5]", ylim=(0, 1), xlim=(0, 620))
    axes[0, 1].set_title("Accuracy vs CPU inference time", loc="left", fontsize=10, color=INK)
    scatter(axes[1, 0], main, "mps_ms", "mAP50", {"Grid CNN baseline": (8, 0, R), "Grid CNN dense": (-8, -5, L), "Plain ViT-tiny": (0, -12, "center"),
            "TinyViT-5M": (0, 10, "center"), "PVTv2-b0": (0, 10, "center"), "DEIMv2 Pico": (8, 5, R), "YOLO11n": (8, -6, R), "YOLO12n": (8, 6, R)})
    axes[1, 0].set(xlabel="GPU time per image on this Mac (ms, Apple MPS)", ylabel="mAP50", ylim=(0, 1), xlim=(0, 80))
    axes[1, 0].set_title("Accuracy vs GPU inference time", loc="left", fontsize=10, color=INK)
    allc = [dict(short=n, family=f, params_M=comp[c]["params_M"], cpu_ms=comp[c]["cpu_ms"]) for n, f, c in [
        ("Grid CNN baseline", "cnn", "Grid CNN, original head"), ("Grid CNN dense", "cnn", "Grid CNN, dense head"), ("Plain ViT-tiny", "attn", "Plain ViT-tiny"),
        ("TinyViT-5M", "attn", "TinyViT-5M"), ("PVTv2-b0", "attn", "PVTv2-b0"), ("DEIMv2 Pico", "ref", "DEIMv2 Pico"), ("D-FINE-N", "ref", "D-FINE-N"),
        ("YOLO11n", "ref", "YOLO11n"), ("YOLO12n", "ref", "YOLO12n")]]
    scatter(axes[1, 1], allc, "params_M", "cpu_ms", {"Grid CNN baseline": (-4, -12, "center"), "Grid CNN dense": (8, 6, R), "Plain ViT-tiny": (-8, 0, L),
            "TinyViT-5M": (8, 0, R), "PVTv2-b0": (-8, 6, L), "DEIMv2 Pico": (8, -9, R), "D-FINE-N": (8, 6, R), "YOLO11n": (8, -4, R), "YOLO12n": (8, 8, R)})
    axes[1, 1].set(xlabel="Parameters (millions)", ylabel="CPU time per image (ms)", xlim=(0, 7), ylim=(0, 620))
    axes[1, 1].set_title("Parameters do not predict compute", loc="left", fontsize=10, color=INK)
    legend(fig)
    fig.tight_layout(rect=(0, 0, 1, 0.955), h_pad=1.6, w_pad=1.4)
    fig.savefig(HERE / "compute_vs_accuracy.png")
    plt.close(fig)


def correlation_figure(rows):
    """For each accuracy metric: how far each model sits from the straight-line trend of that metric against mAP50.
    The baseline (mAP50 0.157) is left out: it is so far from the others that it alone would set the line."""
    rows = [r for r in rows if r["mAP50"] > 0.5]
    panels = [("mAP50_95", "mAP50-95 (tight boxes)"), ("P", "Precision"), ("R", "Recall"), ("F1", "F1")]
    x = np.array([r["mAP50"] for r in rows])
    fig, axes = plt.subplots(1, 4, figsize=(13, 4.9), dpi=200, sharey=True)
    ypos = np.arange(len(rows))[::-1]
    out = []
    for ax, (k, name) in zip(axes, panels):
        y = np.array([r[k] for r in rows])
        a, b = np.polyfit(x, y, 1)
        resid = y - (a * x + b)
        z = resid / resid.std()
        rho = np.corrcoef(x, y)[0, 1]
        lim = max(0.05, float(np.abs(resid).max()) * 1.45)
        for yi, r, d, zi in zip(ypos, rows, resid, z):
            ax.barh(yi, d, height=0.6, color=FAM[r["family"]][1], zorder=3)
            ax.text(d + (lim * 0.04 if d >= 0 else -lim * 0.04), yi, f"{d:+.3f}", va="center", ha="left" if d >= 0 else "right",
                    fontsize=7.8, color=INK, fontweight="bold" if abs(zi) >= 1.5 else "normal")
            out.append({"metric": k, "model": r["model"], "value": float(r[k]),
                        "trend": float(a * r["mAP50"] + b), "residual": float(d), "z": float(zi)})
        ax.axvline(0, color=INK2, linewidth=0.9, zorder=2)
        ax.set_xlim(-lim, lim)
        ax.set_title(f"{name}\nr = {rho:+.2f} with mAP50", loc="left", fontsize=9.5, color=INK)
        ax.set_xlabel("above / below the trend")
        ax.xaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
    axes[0].set_yticks(ypos)
    axes[0].set_yticklabels([r["model"] for r in rows], fontsize=8.6, color=INK)
    legend(fig, 0.995)
    fig.text(0.5, 0.012, "Each bar: the model's metric minus what its mAP50 predicts (straight-line fit over these 11 models; baseline "
             "excluded). Bold = more than 1.5 standard deviations from the trend.", ha="center", fontsize=8.3, color=INK2)
    fig.tight_layout(rect=(0, 0.035, 1, 0.94), w_pad=1.2)
    fig.savefig(HERE / "metric_correlations.png")
    plt.close(fig)
    return out


if __name__ == "__main__":
    rows, comp = table()
    compute_figure(rows, comp)
    res = correlation_figure(rows)
    cols = ["model", "family", "params_M", "gflops", "cpu_ms", "mps_ms", "pi5_s", "pi4_s", "mAP50", "mAP50_95", "P", "R", "F1", "best_epoch", "epochs", "train_min"]
    with open(HERE / "models.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    with open(HERE / "correlation_residuals.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(res[0])); w.writeheader()
        for r in res:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    print(f"{'model':40s} {'M':>5s} {'GFLOP':>6s} {'cpu ms':>7s} {'mps ms':>7s} {'Pi5 s':>6s} {'Pi4 s':>6s} {'mAP50':>6s}")
    seen = set()
    for r in rows:
        print(f"{r['model']:40s} {r['params_M']:5.2f} {r['gflops']:6.1f} {r['cpu_ms']:7.0f} {r['mps_ms']:7.1f} {r['pi5_s']:6.1f} {r['pi4_s']:6.1f} {r['mAP50']:6.3f}")
    print("top outliers:")
    for r in sorted(res, key=lambda r: -abs(r["z"]))[:10]:
        print(f"  {r['metric']:9s} {r['model']:40s} resid {r['residual']:+.3f} z {r['z']:+.2f}")
