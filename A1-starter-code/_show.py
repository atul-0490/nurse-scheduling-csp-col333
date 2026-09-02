"""Print an instance and a roster side by side. Scratch tooling."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import verifier

MODELS = ROOT / "checker" / "model-solutions"

case = Path(sys.argv[1])
if not case.is_absolute():
    case = ROOT / sys.argv[1]
inst = verifier.read_input(str(case))
N, D, K = inst["N"], inst["D"], inst["K"]
print(f"N={N} D={D} N_s={inst['N_s']} m={inst['m']} a={inst['a']} "
      f"e={inst['e']} K={K} days={inst['days']}")

rosters = {"model": json.loads(
    (MODELS / case.parent.name / f"{case.stem}.json").read_text())}
for extra in sys.argv[2:]:
    rosters[extra] = json.loads((ROOT / extra).read_text())

for name, sol in rosters.items():
    print(f"\n== {name}")
    print("     " + "".join(f"{d:>3d}" for d in range(D))
          + "   cm ca ce load cost")
    for n in range(N):
        row = [sol[f"N{n}_{d}"] for d in range(D)]
        cmv = sum(1 for s in row if s in ("M", "B"))
        cav = sum(1 for s in row if s in ("A", "B"))
        cev = sum(1 for s in row if s == "E")
        load = sum({"M": 1, "A": 1, "E": 1, "B": 2, "R": 0}[s] for s in row)
        tot = cmv + cav + cev
        cost = 3 * (cmv**2 + cav**2 + cev**2) - tot * tot
        lv = "".join("L" if inst["leaves"][n * D + d] == "L" else "."
                     for d in range(D))
        print(f"N{n:<3d} " + "".join(f"{s:>3s}" for s in row)
              + f"  {cmv:3d}{cav:3d}{cev:3d}{load:5d}{cost:5d}   leave:{lv}")
