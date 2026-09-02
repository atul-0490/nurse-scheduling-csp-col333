"""How often does the number of B shifts per day have real freedom? Scratch."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
free = tot = 0
for path in (ROOT / "checker" / "test-cases").rglob("*.csv"):
    r = list(csv.DictReader(path.open(newline="", encoding="utf-8")))[0]
    m, a = int(r["m"]), int(r["a"])
    has_s = "S" in r["days"]
    tot += 1
    # On an S day b ranges over 1..min(m,a); on a G day b is 0.  Freedom
    # exists when some day admits more than one value.
    if has_s and min(m, a) >= 2 and int(r["N_s"]) >= 2:
        free += 1
print(f"cases with per-day B-count freedom: {free}/{tot} "
      f"({100.0 * free / tot:.0f}%)")
