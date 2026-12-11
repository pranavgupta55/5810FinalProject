"""Bundle the analysis graphs, table and notes into one self-contained page: analysis/analysis.html
   python3 analysis/make_html.py     (after make_analysis.py)"""
import base64, csv, html
from pathlib import Path

H = Path(__file__).resolve().parent
img = lambda n: "data:image/png;base64," + base64.b64encode((H / n).read_bytes()).decode()
rows = list(csv.DictReader(open(H / "models.csv")))
f = lambda v, d: "" if v in ("", "nan") else f"{float(v):.{d}f}"
cols = [("Model", lambda r: html.escape(r["model"])), ("Params (M)", lambda r: f(r["params_M"], 2)), ("GFLOPs", lambda r: f(r["gflops"], 1)),
        ("CPU ms", lambda r: f(r["cpu_ms"], 0)), ("GPU ms", lambda r: f(r["mps_ms"], 1)), ("Pi 5 est. (s)", lambda r: f(r["pi5_s"], 1)),
        ("Pi 4B est. (s)", lambda r: f(r["pi4_s"], 1)), ("mAP50", lambda r: f(r["mAP50"], 3)), ("mAP50-95", lambda r: f(r["mAP50_95"], 3)),
        ("Precision", lambda r: f(r["P"], 3)), ("Recall", lambda r: f(r["R"], 3)), ("F1", lambda r: f(r["F1"], 3))]
table = "<table><tr>" + "".join(f"<th>{c}</th>" for c, _ in cols) + "</tr>" + "".join(
    "<tr>" + "".join(f"<td>{fn(r)}</td>" for _, fn in cols) + "</tr>" for r in sorted(rows, key=lambda r: float(r["cpu_ms"]))) + "</table>"
res = sorted(csv.DictReader(open(H / "correlation_residuals.csv")), key=lambda r: -abs(float(r["z"])))[:8]
names = {"mAP50_95": "mAP50-95", "P": "Precision", "R": "Recall", "F1": "F1"}
outl = "<table><tr><th>Metric</th><th>Model</th><th>Value</th><th>Trend predicts</th><th>Difference</th></tr>" + "".join(
    f"<tr><td>{names[r['metric']]}</td><td>{html.escape(r['model'])}</td><td>{float(r['value']):.3f}</td><td>{float(r['trend']):.3f}</td>"
    f"<td>{float(r['residual']):+.3f}</td></tr>" for r in res) + "</table>"
css = """*{box-sizing:border-box}body{font:15px/1.5 -apple-system,Helvetica,Arial,sans-serif;color:#111;background:#fcfcfb;max-width:1100px;margin:32px auto;padding:0 16px}
h1{font-size:24px;margin:0 0 4px}h2{font-size:18px;margin:34px 0 8px}p,li{max-width:820px}.sub{color:#52514e;margin:0 0 18px}
img{display:block;width:100%;height:auto;border:1px solid #e4e3df;border-radius:6px;margin:10px 0}.tw{overflow-x:auto}
table{border-collapse:collapse;font-size:13px;margin:8px 0 14px}th,td{border:1px solid #cfcec9;padding:4px 9px;text-align:right;white-space:nowrap}
th{background:#f1f1ef}td:first-child,th:first-child,td:nth-child(2):not(:only-child){text-align:left}.note{color:#52514e;font-size:13px}"""
body = f"""<h1>Model analysis after the midterm</h1>
<p class="sub">CIS 5810 Group 5 &middot; PFM-1 mine detection, wide2 validation set, 960 px &middot; 2026-11-20</p>
<h2>1. Accuracy against compute</h2>
<p>Parameter count does not predict running cost. PVTv2-b0 has fewer parameters than YOLO11n but takes about 3.5 times as long per image
on a CPU, and our two best models are the two most expensive. YOLO11n is the cheapest on every measure.</p>
<img src="{img('compute_vs_accuracy.png')}" alt="Four scatter plots: mAP50 against operations, CPU time and GPU time, and parameters against CPU time">
<div class="tw">{table}</div>
<p class="note">Measured on an Apple M4 with one 960 x 960 image, model forward pass only (no image decoding or box post-processing), CPU limited to
4 threads. GFLOPs = billions of arithmetic operations per image; the counter may under-count attention layers. Raspberry Pi columns are the
CPU time multiplied by one constant per board (x7 for the Pi 5, from Ultralytics' published nano-YOLO timing; x17.5 for the Pi 4B, an
assumption), so only the proportions between models are meaningful. Sorted by CPU time. YOLO accuracy is re-scored with our metric code.
D-FINE-N has no accuracy value because its training run failed.</p>
<h2>2. Which models are unusual for their mAP50</h2>
<p>Precision, recall and F1 follow mAP50 almost exactly, so the graph shows each model's distance from the trend instead. The one metric with
real outliers is mAP50-95, which rewards tight boxes: every published detector sits above the trend and every model using our dense head sits
at or below it. Our head finds the mines but draws looser boxes.</p>
<img src="{img('metric_correlations.png')}" alt="Bar charts of each model's distance from the mAP50 trend for mAP50-95, precision, recall and F1">
<p>Largest differences from the trend:</p>
<div class="tw">{outl}</div>
<p class="note">Trend = straight-line fit of each metric against mAP50 over 11 models; the Grid CNN baseline (mAP50 0.157) is excluded because a point
that far away would set the line alone. One training seed per model, so differences of 0.01 to 0.02 could change on a rerun.</p>
<h2>3. Graphs worth making next</h2>
<ol>
<li><b>Recall by mine size and by burial fraction, per model</b>: shows which mines each model misses.</li>
<li><b>Box-overlap histogram for matched detections</b>: follows up the loose-box finding above.</li>
<li><b>Validation mAP50 by epoch for all models</b>: shows which were still improving when training stopped (data already exists).</li>
<li><b>Train against validation loss by epoch</b>: shows overfitting directly (data already exists).</li>
<li><b>False positives on decoys against plain background</b>.</li>
<li><b>Precision-recall curves for the top four models</b>: for choosing an operating threshold.</li>
<li><b>Accuracy against input resolution for PVTv2-b0</b>: needs new training runs.</li>
</ol>
<p class="note">Files: compute_vs_accuracy.png, metric_correlations.png, models.csv, correlation_residuals.csv. Rebuild with measure_compute.py,
make_analysis.py, then make_html.py.</p>"""
(H / "analysis.html").write_text(f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
                                 f"<title>Model analysis</title><style>{css}</style></head><body>{body}</body></html>")
print("wrote", H / "analysis.html")
