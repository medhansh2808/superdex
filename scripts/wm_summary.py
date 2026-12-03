"""Summarize wm_study metrics: python scripts/wm_summary.py runs/wm-*"""
import json
import sys
from pathlib import Path

for d in sys.argv[1:]:
    print("==", d)
    for line in (Path(d) / "metrics.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["kind"] != "wm":
            continue
        a, g = r["accuracy"], r["gradients"]
        print(f" u={r['update']:5d} " + " ".join(
            f"h{h}: pos {a[h]['pos_mm']:.2f}/{a[h]['pos_mm_stationary']:.2f}mm yawR2 {a[h]['yaw_r2']:.2f}"
            for h in ("1", "8", "32"))
            + " | " + " ".join(
            f"H{h} corr {g[h]['corr_median']:+.2f} sign {g[h]['sign_agreement_random_dirs']:.2f} "
            f"asc {g[h]['ascent']['0.3']['wm_dir_improved']:.2f}/{g[h]['ascent']['0.3']['random_dir_improved']:.2f}"
            for h in g))
