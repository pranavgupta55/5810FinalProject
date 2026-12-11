"""Summarise results/<tag>.json into results/summary.csv and a markdown table (results/table.md).

  --pool DIR [DIR ...]: merge OSPool job outputs instead. Each DIR holds outputs_<tag>/<tag>/results.json (the
  unpacked tarballs). quant-v5 splits one tag over a torch job (<tag>) and ONNX Runtime jobs (<tag>__<prefix>-<group>);
  their variants are merged per tag into results/pool/<tag>.json (memory peaks under "_memory" keyed by job), and a
  table of every variant's mAP50 / mAP50-95 goes to results/pool/summary.csv.

Numbers are the mean of the two trained copies (c1 / c2), as in the 5810 results. Drops are vs the same pipeline's
fp32 (torch variants vs torch fp32, ORT variants vs ORT fp32).

  .venv/bin/python scripts/report.py
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ["fp32", "fp16", "w8", "w4", "w8a8", "ort-fp32", "ort-int8-dyn", "ort-int8-st"]
NAMES = {"tinyvit": "TinyViT-5M", "vit": "ViT-tiny (windowed)", "pvt": "PVTv2-b0"}


def merge_pool(dirs):
    merged = defaultdict(dict)
    for d in dirs:
        for f in sorted(Path(d).glob("outputs_*/*/results.json")):
            tag = f.parent.name
            base = tag.split("__")[0]
            r = json.loads(f.read_text())
            for k, v in r.items():
                if k.startswith("_"):
                    merged[base].setdefault(k, {})[tag] = v
                elif k in merged[base] and merged[base][k] != v:
                    print(f"warning: {base}: variant {k} differs between jobs; keeping the first")
                else:
                    merged[base].setdefault(k, v)
    out = ROOT / "results" / "pool"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for base, r in sorted(merged.items()):
        (out / f"{base}.json").write_text(json.dumps(r, indent=2))
        for k, v in r.items():
            if isinstance(v, dict) and "mAP50" in v:
                rows.append({"tag": base, "variant": k, "mAP50": round(v["mAP50"], 4), "mAP50_95": round(v["mAP50_95"], 4)})
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["tag", "variant", "mAP50", "mAP50_95"])
        w.writeheader()
        w.writerows(rows)
    print(f"merged {len(merged)} tags, {len(rows)} variants -> {out}")
    return merged


def main():
    import sys

    if sys.argv[1:2] == ["--pool"]:
        merge_pool(sys.argv[2:])
        return
    runs = defaultdict(lambda: defaultdict(list))  # arch -> variant -> [result per copy]
    for f in sorted((ROOT / "results").glob("*-e60-c*.json")):
        arch = f.stem.split("-")[0]
        for v, r in json.loads(f.read_text()).items():
            if v in VARIANTS:
                runs[arch][v].append(r)

    rows = []
    for arch in ("tinyvit", "vit", "pvt"):
        for v in VARIANTS:
            rs = runs[arch].get(v)
            if not rs:
                continue
            ref = runs[arch]["ort-fp32" if v.startswith("ort") else "fp32"]
            mean = lambda rr, k: float(np.mean([r[k] for r in rr])) if rr and all(k in r for r in rr) else None
            row = {"model": NAMES[arch], "variant": v, "copies": len(rs),
                   "mAP50": mean(rs, "mAP50"), "d_mAP50": mean(rs, "mAP50") - mean(ref, "mAP50"),
                   "mAP50_95": mean(rs, "mAP50_95"), "d_mAP50_95": mean(rs, "mAP50_95") - mean(ref, "mAP50_95"),
                   "F1": mean(rs, "F1"), "copy_spread_mAP50": float(np.ptp([r["mAP50"] for r in rs])),
                   "latency_ms": mean(rs, "latency_ms"), "size_mb": mean(rs, "size_mb")}
            rows.append(row)

    with open(ROOT / "results" / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    fmt = lambda x, p=3, sign=False: "" if x is None else (f"{x:+.{p}f}" if sign else f"{x:.{p}f}")
    lines = ["| Model | Variant | mAP50 | Δ mAP50 | mAP50-95 | Δ mAP50-95 | F1 | CPU ms/img | MB |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['model']} | {r['variant']} | {fmt(r['mAP50'])} | {fmt(r['d_mAP50'], sign=True)} | "
                     f"{fmt(r['mAP50_95'])} | {fmt(r['d_mAP50_95'], sign=True)} | {fmt(r['F1'])} | "
                     f"{fmt(r['latency_ms'], 0)} | {fmt(r['size_mb'], 1)} |")
    (ROOT / "results" / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
