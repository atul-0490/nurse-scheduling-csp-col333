"""Summarise runtime distribution and floor attainment. Scratch tooling."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
data = json.loads((ROOT / sys.argv[1]).read_text(encoding="utf-8"))

fast = [k for k, d in data.items() if d["time"] < 0.5]
full = [k for k, d in data.items() if d["time"] > 0.9 * d["T"]]
at_floor = [k for k, d in data.items()
            if d["obj"] is not None and d["stats"].get("floor") == d["obj"]]
budget = sum(d["T"] for d in data.values())
spent = sum(d["time"] for d in data.values())

print(f"cases            : {len(data)}")
print(f"time spent       : {spent:.1f}s of {budget:.1f}s budget "
      f"({100.0 * spent / budget:.0f}%)")
print(f"finished < 0.5s  : {len(fast)} ({100.0 * len(fast) / len(data):.0f}%)")
print(f"used ~full budget: {len(full)} ({100.0 * len(full) / len(data):.0f}%)")
print(f"proven optimal   : {len(at_floor)} "
      f"({100.0 * len(at_floor) / len(data):.0f}%)")
