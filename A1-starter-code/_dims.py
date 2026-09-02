"""Corpus dimension summary. Scratch tooling."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
rows = []
for path in (ROOT / "checker" / "test-cases").rglob("*.csv"):
    r = list(csv.DictReader(path.open(newline="", encoding="utf-8")))[0]
    N, D, K = int(r["N"]), int(r["D"]), int(r["K"])
    m, a, e = int(r["m"]), int(r["a"]), int(r["e"])
    rows.append((N, D, m + a + e, K, float(r["T"]),
                 (m + a + e) * D / max(1, N * K)))

for i, name in enumerate(["N", "D", "m+a+e", "K", "T", "util"]):
    vals = sorted(x[i] for x in rows)
    print(f"{name:6s} min={vals[0]:<8g} p50={vals[len(vals)//2]:<8g} "
          f"p95={vals[int(len(vals) * 0.95)]:<8g} max={vals[-1]:<8g}")
print("cases:", len(rows))
print("max D*(m+a+e):", max(x[1] * x[2] for x in rows))
print("T histogram:", {t: sum(1 for x in rows if x[4] == t)
                       for t in sorted({x[4] for x in rows})})
