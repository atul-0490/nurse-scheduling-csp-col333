"""Print instance parameters. Scratch tooling, not part of the submission."""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

for tok in sys.argv[1:]:
    p = Path(tok)
    if not p.is_absolute():
        p = ROOT / tok
    paths = sorted(p.glob("*.csv")) if p.is_dir() else [p]
    for path in paths:
        r = list(csv.DictReader(path.open(newline="", encoding="utf-8")))[0]
        N, D, K = int(r["N"]), int(r["D"]), int(r["K"])
        m, a, e = int(r["m"]), int(r["a"]), int(r["e"])
        units = D * (m + a + e)
        label = f"{path.parent.name}/{path.stem}"
        print(f"{label:24s} N={N:3d} D={D:3d} Ns={int(r['N_s']):3d} "
              f"m={m:2d} a={a:2d} e={e:2d} K={K:3d} T={r['T']:>5s} "
              f"S={r['days'].count('S'):3d} L={r['leaves'].count('L'):4d} "
              f"units={units:5d} cap={N*K:5d} "
              f"util={100.0 * units / max(1, N * K):5.1f}%")
