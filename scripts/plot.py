"""Plot simulator evaluations against cumulative training interactions."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if len(sys.argv) < 3:
    raise SystemExit("Usage: scripts/py scripts/plot.py OUTPUT.png RUN [RUN ...]")
fig, axes = plt.subplots(3, 2, figsize=(11, 8), sharex=True, layout="constrained")
for run in map(Path, sys.argv[2:]):
    with (run / "metrics.jsonl").open() as file:
        rows = [row for row in map(json.loads, file) if row["kind"] == "eval"]
    for ax, metric in zip(axes.flat, ("pos_signed_yaw_deg", "neg_signed_yaw_deg", "success_90",
                                     "lost_rate", "return", "gap"), strict=True):
        ax.plot([r["env_steps"] for r in rows], [r.get(metric) for r in rows], marker=".", label=run.name)
        ax.set_title(metric)
axes[0, 0].legend()
fig.supxlabel("Simulator training transitions")
with Path(sys.argv[1]).open("xb") as output:
    fig.savefig(output, format="png")
