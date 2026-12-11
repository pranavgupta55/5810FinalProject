"""Evaluate returned students locally: val mAP at their own resolution, size, and M4 latency (CPU and MPS).

  J=../../OSPoolTesting/jobs
  python3 scripts/eval_students.py $J/distill-sweep-v1/results $J/distill-sweep-v2/results $J/distill-sweep-v3/results \
      --out reports/sweep
  python3 scripts/eval_students.py <results dir> ... --no-latency        # mAP + size only

Finds every <run>/weights/best.pt under the results dirs (tarballs are unpacked first if needed), takes the run's own
summary.json (arch, res, mode, epochs, training throughput, host), and writes <out>/students.csv (one row per run)
plus <out>/kd_gain.csv (KD minus GT twin, per arch x res). A run name (e.g. 260k-p2-480-kd) can come back several
times (-c1/-c2/-c3 copies, re-runs in later sweeps); the first complete copy in argument order is used. Incomplete
copies (no summary.json, an "error" in it, fewer epochs than requested) are skipped and listed in <out>/skipped.csv.
Latency: batch 1, M4 CPU (4 torch threads) and MPS; median of 5 blocks x 20 forward passes after 10 warm-up passes.
--latency-only re-measures it in an existing students.csv (KD and GT twins back to back).
"""
from __future__ import annotations

import argparse
import csv
import json
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def unpack_all(results: Path) -> None:
    for t in results.glob("*.tar.gz"):
        d = t.with_suffix("").with_suffix("")
        if not d.exists():
            d.mkdir()
            with tarfile.open(t) as tf:
                tf.extractall(d, filter="data")


def latency_ms(model, res: int, device: str, n: int = 20, blocks: int = 5) -> float:
    """Median over `blocks` blocks of the mean of n forward passes (after warm-up). A single 50-pass mean varied
    0.7-2.45x between identical architectures in the first sweep eval (background load, clock changes)."""
    import statistics

    import torch

    m = model.model.to(device).eval()
    x = torch.zeros(1, 3, res, res, device=device)
    sync = torch.mps.synchronize if device == "mps" else (lambda: None)
    out = []
    with torch.no_grad():
        for _ in range(10):
            m(x)
        sync()
        for _ in range(blocks):
            t = time.perf_counter()
            for _ in range(n):
                m(x)
            sync()
            out.append((time.perf_counter() - t) / n * 1000)
    return statistics.median(out)


def relatency(out: Path, results: list[Path]) -> None:
    """Re-measure cpu_ms / mps_ms for every row of an existing students.csv (twins measured back to back)."""
    import torch
    from ultralytics import YOLO

    rows = list(csv.DictReader(open(out / "students.csv")))
    roots = {r.parent.name: r for r in results}
    for r in sorted(rows, key=lambda r: (r["arch"], int(r["res"]), r["mode"])):
        sweep, rel = r["source"].split("/", 1)
        model = YOLO(str(roots[sweep] / rel / "weights" / "best.pt"))
        r["cpu_ms"] = round(latency_ms(model, int(r["res"]), "cpu"), 2)
        if torch.backends.mps.is_available():
            r["mps_ms"] = round(latency_ms(model, int(r["res"]), "mps"), 2)
        print(r["run"], r["cpu_ms"], r.get("mps_ms"), flush=True)
    with open(out / "students.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", type=Path, nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--no-latency", action="store_true")
    ap.add_argument("--latency-only", action="store_true", help="re-measure latency in an existing students.csv")
    a = ap.parse_args()
    if a.latency_only:
        import torch

        torch.set_num_threads(4)
        return relatency(a.out, a.results)

    import torch
    from ultralytics import YOLO
    from ultralytics.utils.torch_utils import get_flops

    torch.set_num_threads(4)
    a.out.mkdir(parents=True, exist_ok=True)
    rows, seen, skipped = [], set(), []
    bests = []
    for d in a.results:
        unpack_all(d)
        bests += [(d, b) for b in sorted(d.rglob("weights/best.pt"))]
    for results, best in bests:
        run = best.parent.parent
        key = run.name  # e.g. 260k-p2-480-kd (identical across -cN copies and sweeps)
        if key in seen:
            continue
        summ = json.loads((run / "summary.json").read_text()) if (run / "summary.json").exists() else {}
        why = ("no summary.json" if not summ else f"error: {summ['error']}" if summ.get("error") else
               f"epochs {summ.get('epochs_done')}/{summ.get('epochs_requested')}"
               if summ.get("epochs_done") != summ.get("epochs_requested") else None)
        if why:
            skipped.append({"run": key, "source": str(run), "why": why})
            continue
        seen.add(key)
        res = int(summ.get("res", run.name.split("-")[-2]))
        model = YOLO(str(best))
        r = model.val(data=str(ROOT / "data" / f"wide2-{res}-v1" / "data.yaml"), imgsz=res, batch=16, device="cpu",
                      plots=False, verbose=False)
        row = {"run": key, "arch": summ.get("arch"), "mode": summ.get("mode"), "res": res,
               "params": sum(p.numel() for p in model.model.parameters()),
               "gflops": round(get_flops(model.model, res), 3),
               "map50": round(float(r.box.map50), 4), "map50_95": round(float(r.box.map), 4),
               "precision": round(float(r.box.mp), 4), "recall": round(float(r.box.mr), 4),
               "epochs": summ.get("epochs_done"), "train_img_s": summ.get("train_images_per_s"),
               "host": summ.get("env", {}).get("host"), "gpu": summ.get("env", {}).get("gpu"),
               "cpu_model": summ.get("env", {}).get("cpu_model"), "torch": summ.get("env", {}).get("torch"),
               "source": f"{results.parent.name}/{run.relative_to(results)}"}
        if not a.no_latency:
            row["cpu_ms"] = round(latency_ms(model, res, "cpu"), 2)
            if torch.backends.mps.is_available():
                row["mps_ms"] = round(latency_ms(model, res, "mps"), 2)
        rows.append(row)
        print({k: row[k] for k in ("run", "params", "map50", "map50_95") if k in row}, flush=True)
    if not rows:
        raise SystemExit(f"no complete run under {a.results}")
    with open(a.out / "skipped.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["run", "source", "why"])
        w.writeheader()
        w.writerows(skipped)
    print(f"skipped {len(skipped)} incomplete copies; {len(rows)} runs")
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(a.out / "students.csv", "w", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerows(rows)
    by = {(r["arch"], r["res"], r["mode"]): r for r in rows}
    gains = []
    for (arch, res, mode), r in sorted(by.items()):
        if mode == "kd" and (arch, res, "gt") in by:
            g = by[(arch, res, "gt")]
            gains.append({"arch": arch, "res": res, "kd_map50_95": r["map50_95"], "gt_map50_95": g["map50_95"],
                          "gain_map50_95": round(r["map50_95"] - g["map50_95"], 4),
                          "gain_map50": round(r["map50"] - g["map50"], 4)})
    if gains:
        with open(a.out / "kd_gain.csv", "w", newline="") as f:
            w = csv.DictWriter(f, list(gains[0]))
            w.writeheader()
            w.writerows(gains)
    print(f"wrote {a.out / 'students.csv'} ({len(rows)} runs)" + (f", kd_gain.csv ({len(gains)})" if gains else ""))


if __name__ == "__main__":
    main()
