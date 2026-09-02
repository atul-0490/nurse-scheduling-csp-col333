"""Generate stress instances larger/tighter than the supplied corpus. Scratch.

The bundled tests top out at N=50, D=30.  These probe what happens if the
hidden tests are bigger or tighter, which is where a combinatorial blow-up
would show up.
"""
import csv
import random
from pathlib import Path

OUT = Path(__file__).resolve().parent / "_stress"
OUT.mkdir(exist_ok=True)

SPECS = [
    # name,            N,   D,  N_s,  m,  a,  e,   K, S_frac, leave_frac, T
    ("big_loose",      80,  60,  30,  4,  4,  4,  20, 0.30, 0.10, 10),
    ("big_tight",      80,  60,  30,  6,  6,  6,  15, 0.40, 0.05, 10),
    ("wide",          120,  30,  40, 10, 10, 10,  12, 0.50, 0.10, 10),
    ("long",           60, 120,  20,  3,  3,  3,  30, 0.30, 0.10, 10),
    ("surg_heavy",     70,  45,  10,  8,  8,  4,  22, 1.00, 0.08, 10),
    ("near_capacity",  60,  40,  50,  6,  6,  6,  13, 0.50, 0.02, 10),
    ("huge",          150, 100,  50, 12, 12, 12,  26, 0.35, 0.10, 10),
    ("no_evening",     50,  40,  20,  5,  5,  0,  18, 0.60, 0.10, 10),
    ("tiny_k",         90,  30,  40,  4,  4,  4,   3, 0.40, 0.10, 10),
]

for (name, N, D, N_s, m, a, e, K, s_frac, lv_frac, T) in SPECS:
    rng = random.Random(hash(name) & 0xFFFF)
    days = "".join("S" if rng.random() < s_frac else "G" for _ in range(D))
    leaves = "".join("L" if rng.random() < lv_frac else "-"
                     for _ in range(N * D))
    path = OUT / f"{name}.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["N", "D", "N_s", "N_g", "m", "a", "e", "T", "days", "K",
                    "leaves"])
        w.writerow([N, D, N_s, N - N_s, m, a, e, T, days, K, leaves])
    print(f"{name:16s} N={N:4d} D={D:4d} units={D * (m + a + e):6d} "
          f"cap={N * K:6d} util={100.0 * D * (m + a + e) / (N * K):5.1f}%")
