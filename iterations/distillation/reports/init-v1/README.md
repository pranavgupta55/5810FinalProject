# distill-init-v1: COCO pretraining and training length (2026-11-16)

Two questions from the 100-student sweep (`reports/sweep/README.md`), where the teacher beat every student:
1. Does starting from COCO weights beat training only on our data?
2. Were 25 epochs too few for the from-scratch students?

63 runs on the OSPool (`OSPoolTesting/runFindings/2026-11-16_distill-init-v1.md`), all on NVIDIA A40, torch 2.11:
stock-n (= YOLO11n) from the official COCO `yolo11n.pt` (GT only), and stock-n / 2p6M-default / 260k-default from
random weights (KD and GT), at 320 / 480 / 960 px, each trained as separate runs of 25, 50 and 100 epochs on
`v2_3000_wide2`. One seed each. KD uses the teacher at the same resolution (`weights/teacher-n-<res>.pt`).

```
.venv/bin/python3 scripts/eval_init.py ../../OSPoolTesting/jobs/distill-init-v1/results --out reports/init-v1
.venv/bin/python3 scripts/plot_init.py reports/init-v1
```
Files: `runs.csv` (one row per run, best.pt re-validated on the 300 val images at its resolution), `curves.csv`
(per-epoch val mAP50-95 from training), `init.png`.

![init](init.png)

## Results: val mAP50-95 (mAP50 in brackets)

| 320 px (teacher 0.331) | 25 ep | 50 ep | 100 ep |
|---|---|---|---|
| stock-n from COCO | **0.342** (0.577) | **0.380** (0.618) | **0.402** (0.641) |
| stock-n scratch GT / KD | 0.140 / 0.129 | 0.201 / 0.220 | 0.288 / 0.305 |
| 2p6M-default scratch GT / KD | 0.167 / 0.178 | 0.231 / 0.257 | 0.297 / 0.326 |
| 260k-default scratch GT / KD | 0.069 / 0.070 | 0.096 / 0.108 | 0.121 / 0.168 |

| 480 px (teacher 0.468) | 25 ep | 50 ep | 100 ep |
|---|---|---|---|
| stock-n from COCO | **0.464** (0.709) | **0.493** (0.737) | **0.517** (0.764) |
| stock-n scratch GT / KD | 0.227 / 0.251 | 0.314 / 0.348 | 0.399 / 0.433 |
| 2p6M-default scratch GT / KD | 0.236 / 0.258 | 0.326 / 0.355 | 0.419 / 0.445 |
| 260k-default scratch GT / KD | 0.115 / 0.115 | 0.149 / 0.166 | 0.207 / 0.237 |

| 960 px (teacher 0.608) | 25 ep | 50 ep | 100 ep |
|---|---|---|---|
| stock-n from COCO | **0.606** (0.841) | **0.631** (0.864) | **0.638** (0.869) |
| stock-n scratch GT / KD | 0.370 / 0.402 | 0.476 / 0.532 | 0.568 / 0.596 |
| 2p6M-default scratch GT / KD | 0.383 / 0.406 | 0.498 / 0.532 | 0.576 / 0.611 |
| 260k-default scratch GT / KD | 0.186 / 0.179 | 0.268 / 0.279 | 0.376 / 0.381 |

## Answers
1. **COCO pretraining is the main reason the teacher won.** At equal epochs, COCO-init stock-n beats the same network
   from scratch by +0.20 to +0.24 mAP50-95 at 25 epochs, and still by +0.07 to +0.12 at 100. COCO + 25 epochs
   already equals the teacher (0.342 / 0.464 / 0.606 vs 0.331 / 0.468 / 0.608), and a from-scratch stock-n trained
   4× longer (100 epochs) is still below COCO at 25. COCO + 100 epochs beats the current teachers
   (0.402 / 0.517 / 0.638).
2. **Yes, 25 epochs was far too short for from-scratch students.** 25 → 100 epochs added +0.13 to +0.21 mAP50-95
   for stock-n and 2p6M-default, and their curves were still rising at epoch 100 (panel d). The COCO runs were
   nearly flat after 50 epochs (+0.007 to +0.024 from 50 to 100).
3. **KD helps once training is long enough.** At 100 epochs KD beat GT in all 9 pairs (+0.005 to +0.047, mean
   +0.028); at 25 epochs it was mixed (as in the 100-student sweep). Best from-scratch student: 2p6M-default KD at
   100 epochs, 0.611 at 960 (≈ the teacher's 0.608), 0.445 at 480, 0.326 at 320.
4. **260k stays far behind** (0.168 / 0.237 / 0.381 at 100 epochs) but is still climbing.

## Updated plots (`scripts/plot_v2.py`)
`reports/sweep-100ep.png` (accuracy vs GFLOPs with the 100-epoch students, teachers and COCO YOLO11n; KD gain by
training length), `reports/fronts-100ep.png` (per-resolution / per-tier student fronts, best recipe of each) and
`reports/recommendations.png` (top 3 per compute budget with estimated Pi 4 / Pi 5 FPS). The 25-epoch plots in
`reports/sweep/` are kept as they were.

## Recommendation
- For deployment now: **stock-n (YOLO11n) from COCO**, trained 50–100 epochs at the target resolution. It is the most
  accurate model at its cost at every resolution tested.
- Smaller-than-nano students (2p6M, 260k) can't load COCO weights (different layer widths). If a smaller model is
  needed, train it ≥ 100 epochs with KD from a COCO-based teacher (and a COCO+100-epoch teacher is now available
  to train: it beats the current ones).

## Caveats
- One seed per run. Two of these runs repeat a sweep-v3 run on the same GPU type and match to 3 decimals
  (2p6M-default KD @480 and @960, 25 ep); stock-n KD @960 differs by 0.030 between an L40S (sweep) and an A40 (here),
  so treat gaps under ~0.03 as noise.
- The teachers (`weights/teacher-n-<res>.pt`) are COCO → 30 epochs at 960 → 10 at each resolution, so "COCO 25 ≈
  teacher" compares a different recipe, not a re-run.
