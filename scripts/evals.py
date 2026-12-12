"""Print eval lines from a run's metrics.jsonl or log: python scripts/evals.py runs/x [keys...]"""
import json, sys
from pathlib import Path
p = Path(sys.argv[1]); p = p / "metrics.jsonl" if p.is_dir() else p
keys = sys.argv[2:] or ["signed_yaw_deg", "pos_signed_yaw_deg", "neg_signed_yaw_deg", "success_90", "success_360", "lost_rate", "return"]
for line in p.read_text().splitlines():
    if not line.startswith("{"):
        continue
    d = json.loads(line)
    if d.get("kind") == "eval":
        print(d["iteration"], d.get("env_steps"), " ".join(f"{k}={d[k]:.3f}" for k in keys if d.get(k) is not None))
