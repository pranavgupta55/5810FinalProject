# Distillation sweep: 100 students (2026-11-15)

10 student architectures × 5 input resolutions × {KD, GT-only twin}, 25 epochs each, trained on the OSPool
(`distill-sweep-v1/v2/v3`; findings in `OSPoolTesting/runFindings/2026-11-15_distill-sweep-v*.md`). KD = Ultralytics
8.4.183 built-in `distill_model` (feature L2 at the neck, `dis=6`) from the YOLO11n teacher fine-tuned to each
resolution (`weights/teacher-n-<res>.pt`; 960 is the original). GT twin = same network, seed and settings, no teacher.

Made by:
```
J=../../OSPoolTesting/jobs
.venv/bin/python3 scripts/eval_students.py $J/distill-sweep-v{1,2,3}/results --out reports/sweep
.venv/bin/python3 scripts/eval_students.py $J/distill-sweep-v{1,2,3}/results --out reports/sweep --latency-only
.venv/bin/python3 scripts/eval_teachers.py --out reports/sweep        # teachers.csv, drawn as a reference
.venv/bin/python3 scripts/plot_sweep.py reports/sweep
.venv/bin/python3 scripts/plot_fronts.py reports/sweep
```
Files: `students.csv` (one row per run: mAP, size, GFLOPs, latency, where it trained), `kd_gain.csv` (KD minus GT per
arch × res), `skipped.csv` (incomplete copies: none), `sweep.png`, `eval.log`, `latency.log`.

![sweep](sweep.png)

Per-group fronts (one Pareto line per resolution, and per parameter tier; x = GFLOPs and x = M4 CPU latency),
from `scripts/plot_fronts.py reports/sweep`:

![fronts](fronts.png)

## Metrics
- mAP50 / mAP50-95: Ultralytics val on the 300 val images of `v2_3000_wide2`, at the run's own resolution, M4 CPU.
  Teachers on the same val set: 320 0.559 / 0.331, 480 0.709 / 0.468, 640 0.780 / 0.546, 960 0.839 / 0.608.
- Latency: batch 1, M4 laptop, CPU (4 torch threads) and MPS, median of 5 × 20 forward passes. **Noisy**: the same
  network (a KD/GT twin pair) timed 0.65–1.45× apart on CPU and 0.83–1.28× on MPS, so the plot uses the twin mean.
  GFLOPs (in `students.csv`) is the noise-free cost measure; neither is the drone's hardware.

## Results
**Best students (ranked by the better of the twins' mAP50-95):**

| arch | res | KD mAP50 / 50-95 | GT mAP50 / 50-95 | GFLOPs | CPU ms | MPS ms |
|---|---|---|---|---|---|---|
| stock-n | 960 | 0.655 / 0.432 | 0.571 / 0.370 | 14.80 | 130 | 17.0 |
| 2p6M-default | 960 | 0.651 / 0.406 | 0.587 / 0.358 | 13.45 | 93 | 20.9 |
| 2p6M-deep | 960 | 0.614 / 0.385 | 0.561 / 0.337 | 13.58 | 99 | 17.3 |
| 2p6M-p2 | 640 | 0.460 / 0.261 | 0.550 / 0.336 | 8.93 | 101 | 13.8 |
| 2p6M-p2 | 960 | 0.615 / 0.334 | 0.597 / 0.314 | 20.31 | 169 | 34.0 |
| 2p6M-default | 640 | 0.424 / 0.239 | 0.526 / 0.312 | 5.90 | 42 | 9.7 |
| 2p6M-p2 | 480 | 0.509 / 0.299 | 0.512 / 0.308 | 5.00 | 52 | 8.9 |
| stock-n | 640 | 0.406 / 0.235 | 0.487 / 0.269 | 6.50 | 56 | 7.7 |
| 2p6M-deep | 640 | 0.354 / 0.188 | 0.464 / 0.263 | 5.89 | 46 | 9.9 |
| 2p6M-default | 480 | 0.455 / 0.258 | 0.437 / 0.236 | 3.30 | 22 | 6.5 |

**KD gain (KD minus GT, mAP50-95), 50 pairs:** mean −0.006, median −0.001, 24 of 50 positive.
- By resolution: 160 +0.006 (7/10 positive), 320 +0.011 (7/10), 480 +0.002 (5/10), **640 −0.053 (0/10)**,
  960 +0.004 (5/10).
- By size: stock-n +0.019 (4/5), 2p6M −0.003 (9/15), 260k −0.010 (7/15), 26k −0.014 (4/15).
- At 960, KD clearly helps the 2.6M-parameter students (+0.047 to +0.062) and hurts 260k-default/deep and all 26k (−0.018 to −0.045; 260k-p2 +0.006).

**Takeaways**
- At 25 epochs only the ~2.6M-parameter students are useful (best mAP50 0.655 vs the teacher's 0.839). 260k peaks at
  mAP50-95 0.19 and 26k at 0.08: too small for this task at this training length (or undertrained; see caveats).
- Accuracy rises steeply with resolution; for a fixed latency, a 2p6M at higher resolution beats a smaller network.
- KD's benefit is small and size-dependent, except the 640 anomaly below.

## The fine-tuned teachers beat every student
The YOLO11n teacher fine-tuned to each resolution (`weights/teacher-n-<res>.pt`, same architecture as stock-n) is
more accurate than every student at the same or lower GFLOPs: 160 0.279 / 0.118 (0.40 GF), 320 0.559 / 0.331 (1.61),
480 0.709 / 0.468 (3.64), 640 0.780 / 0.546 (6.50), 960 0.839 / 0.608 (14.8). E.g. at ~1.5 GFLOPs the best student
is 0.178 mAP50-95, the 320 teacher 0.331. The students were trained from scratch for 25 epochs; the teachers started
from a 30-epoch 960 model. So for deployment today, pick `teacher-n-<res>` for the compute budget; students only pay
off below ~0.4 GFLOPs (260k at 480-640, 0.12-0.14, ~ the 160 teacher's 0.118 at similar cost). Worth testing next:
students initialised from the teacher's weights, or trained longer.

## Open questions / caveats
- **640 KD anomaly.** Every 640 KD run lost to its twin (−0.029 to −0.078), and 640 KD students even score below
  the same arch's 480 KD (2p6M-default 0.239 vs 0.258), while the 640 GT twins rise as expected. Checked: the jobs
  used `teacher-n-640.pt` (`distill_model` in `args.yaml`), its SHA matches the probe's fine-tune, and it validates
  at 0.780 / 0.546. Not yet explained. A cheap test: re-run 2–3 KD@640 students with the 960 teacher and with a
  second seed (one GPU pack, ~20 min).
- **One seed per run.** Differences under ~0.02 mAP50-95 are within plausible seed noise; not measured.
- **torch versions:** CPU GT runs used torch 2.15 (+cpu), sweep-v2/v3 GPU runs 2.11 (+cu128), v1 pack 3 2.15 (cu132).
  The `torch` column in `students.csv` records it per run.
- **25 epochs** is short for the small students (e.g. 26k-default@160 GT mAP50 0.029); their ranking may change with
  longer training.
