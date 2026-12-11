"""Evaluate distill-init-v1: COCO-init vs from-scratch students at 25/50/100 epochs.

  .venv/bin/python3 scripts/eval_init.py ../../OSPoolTesting/jobs/distill-init-v1/results --out reports/init-v1

Runs are keyed by job tag (ie-<coco|kd|gt>-<arch>-<res>-e<epochs>-c<k>), since run-dir names repeat across epochs
(and COCO runs are named teacher-n-<res> by the teacher-ft path). The first complete copy (c1, else c2) is used.
best.pt is re-validated exactly like eval_students.py (300 val images, own resolution, CPU). Also keeps each run's
per-epoch val mAP50-95 curve from results.csv. Writes runs.csv and curves.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    import torch
    from ultralytics import YOLO

    torch.set_num_threads(4)
    a.out.mkdir(parents=True, exist_ok=True)
    chosen = {}
    for d in sorted(p for p in a.results.glob("outputs_ie-*") if p.is_dir()):
        tag = d.name[len("outputs_"):]
        base, copy = tag.rsplit("-c", 1)
        if base in chosen:
            continue
        sums = list(d.glob("*/summary.json"))
        if not sums:
            continue
        s = json.loads(sums[0].read_text())
        if s.get("error") or s.get("epochs_done") != s.get("epochs_requested"):
            continue
        chosen[base] = (d, sums[0].parent, s, copy)
    rows, curves = [], []
    for base, (d, run, s, copy) in sorted(chosen.items()):
        _, mode, *arch_parts = base.split("-")
        arch, res, ep = "-".join(arch_parts[:-2]), int(arch_parts[-2]), int(arch_parts[-1][1:])
        init = "coco" if mode == "coco" else "scratch"
        r = YOLO(str(run / "weights" / "best.pt")).val(
            data=str(ROOT / "data" / f"wide2-{res}-v1" / "data.yaml"), imgsz=res, batch=16, device="cpu",
            plots=False, verbose=False)
        row = {"run": base, "init": init, "mode": "gt" if mode == "coco" else mode, "arch": arch, "res": res,
               "epochs": ep, "map50": round(float(r.box.map50), 4), "map50_95": round(float(r.box.map), 4),
               "gpu": s.get("env", {}).get("gpu"), "torch": s.get("env", {}).get("torch"),
               "median_epoch_s": s.get("median_epoch_seconds"), "copy": copy, "source": f"{d.name}/{run.name}"}
        rows.append(row)
        print(row, flush=True)
        rc = list(csv.DictReader(open(run / "results.csv")))
        k = next(c for c in rc[0] if "mAP50-95" in c)
        for i, x in enumerate(rc, 1):
            curves.append({"run": base, "epoch": i, "val_map50_95": float(x[k])})
    for name, data in (("runs.csv", rows), ("curves.csv", curves)):
        with open(a.out / name, "w", newline="") as f:
            w = csv.DictWriter(f, list(data[0]))
            w.writeheader()
            w.writerows(data)
    print(f"wrote {a.out}/runs.csv ({len(rows)} runs), curves.csv")


if __name__ == "__main__":
    main()
