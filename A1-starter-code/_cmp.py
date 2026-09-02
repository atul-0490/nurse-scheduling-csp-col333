"""Compare benchmark JSON dumps. Scratch tooling."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
runs = [(Path(p).stem, json.loads((ROOT / p).read_text(encoding="utf-8")))
        for p in sys.argv[1:]]
keys = sorted(set().union(*(set(r) for _, r in runs)))

print(f"{'case':22s}" + "".join(f"{n[-14:]:>22s}" for n, _ in runs))
worst = []
for k in keys:
    cells = []
    for _, r in runs:
        d = r.get(k)
        cells.append("  --  " if d is None
                     else f"{str(d['obj']):>7s}/{d['time']:7.2f}s{d['verdict']:>5s}")
    row = f"{k:22s}" + "".join(f"{c:>22s}" for c in cells)
    slow = max((r.get(k, {}).get("time", 0) for _, r in runs))
    diff = len({str(r.get(k, {}).get("obj")) for _, r in runs}) > 1
    if slow > 1.0 or diff:
        print(row)
    worst.append((slow, k))

print()
for name, r in runs:
    times = sorted((d["time"], k) for k, d in r.items())
    objs = [d["obj"] for d in r.values() if d["obj"] is not None]
    print(f"{name:20s} total={sum(t for t, _ in times):8.2f}s "
          f"max={times[-1][0]:7.2f}s ({times[-1][1]}) "
          f"p99={times[int(len(times) * 0.99)][0]:6.2f}s "
          f"obj={sum(objs)} n={len(r)}")
    print("      slowest:", ", ".join(f"{k}:{t:.2f}s"
                                      for t, k in reversed(times[-5:])))
