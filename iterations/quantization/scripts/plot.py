"""Plots of the quantization results (results/<tag>.json) into plots/.

  .venv/bin/python scripts/plot.py
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "plots"
ARCHS = ["tinyvit", "vit", "pvt"]
NAMES = {"tinyvit": "TinyViT-5M", "vit": "ViT-tiny (windowed)", "pvt": "PVTv2-b0"}
# plasma samples (user's choice); the pale-yellow end is skipped, it vanishes on the light background
COLORS = {a: matplotlib.colormaps["plasma"](t) for a, t in zip(("tinyvit", "vit", "pvt"), (0.1, 0.5, 0.8))}
TORCH = ["fp32", "fp16", "w8", "w4", "w8a8"]
ORT = ["ort-fp32", "ort-int8-dyn", "ort-int8-st"]
LABELS = {"fp32": "fp32", "fp16": "fp16", "w8": "int8 weights", "w4": "int4 weights", "w8a8": "int8 w+act\n(simulated)",
          "ort-fp32": "ORT fp32", "ort-int8-dyn": "ORT int8\ndynamic", "ort-int8-st": "ORT int8\nstatic"}
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.titlecolor": INK, "axes.titlelocation": "left", "legend.frameon": False,
})


def load():
    runs = defaultdict(lambda: defaultdict(list))  # arch -> variant -> [result per copy]
    for f in sorted((ROOT / "results").glob("*-e60-c*.json")):
        for v, r in json.loads(f.read_text()).items():
            if v in TORCH + ORT:
                runs[f.stem.split("-")[0]][v].append(r)
    return runs


def mean(rs, k):
    return float(np.mean([r[k] for r in rs]))


def grouped_bars(ax, runs, variants, value, ylabel, title, label_fmt="{:+.3f}", copies=False):
    n, width = len(ARCHS), 0.26
    x = np.arange(len(variants))
    for i, a in enumerate(ARCHS):
        vals = [value(runs[a], v) for v in variants]
        xs = x + (i - (n - 1) / 2) * width
        ax.bar(xs, vals, width - 0.03, color=COLORS[a], label=NAMES[a], zorder=2)
        if copies:  # each trained copy as a dot: shows c1 / c2 disagreement
            for xi, v in zip(xs, variants):
                ax.scatter([xi] * len(runs[a][v]), [r["mAP50"] for r in runs[a][v]], s=14, color=INK, zorder=3,
                           linewidths=0)
        for xi, val in zip(xs, vals):
            if label_fmt and abs(val) >= 0.01:
                ax.annotate(label_fmt.format(val), (xi, val), xytext=(0, -11 if val < 0 else 3),
                            textcoords="offset points", ha="center", fontsize=7.5, color=MUTED)
    ax.set_xticks(x, [LABELS[v] for v in variants])
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.axhline(0, color=MUTED, linewidth=1, zorder=2)
    ax.grid(axis="x", visible=False)


def drop(metric):
    def f(rs, v):
        ref = "ort-fp32" if v.startswith("ort") else "fp32"
        return mean(rs[v], metric) - mean(rs[ref], metric)
    return f


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=160)
    plt.close(fig)
    print("wrote", OUT / name)


def main():
    OUT.mkdir(exist_ok=True)
    runs = load()
    variants = [v for v in TORCH + ORT if v not in ("fp32", "ort-fp32")]

    for metric, nice in (("mAP50", "mAP50"), ("mAP50_95", "mAP50-95")):
        fig, ax = plt.subplots(figsize=(11, 4.8))
        grouped_bars(ax, runs, variants, drop(metric), f"Change in {nice} vs fp32",
                     f"{nice} lost to quantization (mean of 2 trained copies, 300 val images)")
        ax.axvline(3.5, color=GRID, linewidth=1.5)
        ax.text(1.5, 0.04, "PyTorch (simulated, vs PyTorch fp32)", ha="center", color=MUTED, fontsize=9)
        ax.text(5, 0.04, "ONNX Runtime (real int8, vs ORT fp32)", ha="center", color=MUTED, fontsize=9)
        ax.set_ylim(-0.95, 0.09)
        ax.legend(loc="lower left")
        save(fig, f"drop_{metric}.png")

    fig, ax = plt.subplots(figsize=(11, 4.8))
    grouped_bars(ax, runs, TORCH + ORT, lambda rs, v: mean(rs[v], "mAP50"), "mAP50",
                 "mAP50 per variant (bars = mean, dots = each trained copy)", label_fmt="{:.2f}", copies=True)
    ax.set_ylim(0, 1.05)
    ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.17))
    save(fig, "map50_absolute.png")

    # accuracy vs CPU latency for the real ONNX Runtime models
    markers = {"ort-fp32": "o", "ort-int8-dyn": "s", "ort-int8-st": "^"}
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for a in ARCHS:
        pts = [(mean(runs[a][v], "latency_ms"), mean(runs[a][v], "mAP50")) for v in ORT]
        ax.annotate("", xy=pts[2], xytext=pts[0], zorder=1,  # fp32 -> static int8
                    arrowprops=dict(arrowstyle="->", color=COLORS[a], linewidth=1.2, alpha=0.6, shrinkA=7, shrinkB=7))
        for v, (lat, m) in zip(ORT, pts):
            ax.scatter(lat, m, marker=markers[v], s=80, color=COLORS[a], edgecolors=SURFACE, linewidths=2, zorder=3)
        ax.annotate(NAMES[a], pts[0], xytext=(8, 4), textcoords="offset points", color=INK, fontsize=9)
    for v, mk in markers.items():
        ax.scatter([], [], marker=mk, s=60, color=MUTED, label=LABELS[v].replace("\n", " "))
    for a in ARCHS:
        ax.scatter([], [], marker="o", s=60, color=COLORS[a], label=NAMES[a])
    ax.set_xlabel("CPU latency, ms/img (M4, 4 threads, batch 1; noisy ±25 %)")
    ax.set_ylabel("mAP50")
    ax.set_title("ONNX Runtime: accuracy vs speed (arrow = fp32 → int8 static)")
    ax.set_ylim(0, 1)
    ax.legend(loc="lower right", fontsize=8.5)
    save(fig, "ort_accuracy_vs_latency.png")

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    grouped_bars(ax, runs, ORT, lambda rs, v: mean(rs[v], "size_mb"), "File size, MB",
                 "ONNX file size", label_fmt="{:.1f}")
    ax.legend(loc="upper right")
    save(fig, "ort_size.png")


if __name__ == "__main__":
    main()
