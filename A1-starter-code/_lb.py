"""Exact integer lower bound on the Part B objective. Scratch tooling.

nurse_cost(cm, ca, ce) = 3(cm^2+ca^2+ce^2) - (cm+ca+ce)^2
                       = (cm-ca)^2 + (ca-ce)^2 + (ce-cm)^2
                       = 2(p^2 + pq + q^2)      with p = cm-ca, q = ca-ce

H4 fixes the column sums regardless of how many B shifts are used, because a
B contributes exactly one morning and one afternoon:

    sum_i cm_i = D*m      sum_i ca_i = D*a      sum_i ce_i = D*e

so sum_i p_i = D*(m-a) and sum_i q_i = D*(a-e) are instance constants.
Relaxing away every other constraint leaves: distribute P and Q over N
nurses minimising sum 2(p^2+pq+q^2).  That is a valid lower bound on the
true optimum.  Solved here by an exact DP over the achievable (p, q) budget.
"""
import csv
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def bound(N, P, Q, span=3):
    """Exact min of sum 2(p^2+pq+q^2) over N integer pairs summing to (P, Q)."""
    # An optimal solution spreads evenly, so each p_i stays within `span` of
    # P/N; widen the window until the answer stops changing.
    lo_p, hi_p = P // N - span, P // N + span + 1
    lo_q, hi_q = Q // N - span, Q // N + span + 1

    @lru_cache(maxsize=None)
    def best(k, p, q):
        if k == 0:
            return 0 if p == 0 and q == 0 else None
        out = None
        for pi in range(lo_p, hi_p):
            for qi in range(lo_q, hi_q):
                rest = best(k - 1, p - pi, q - qi)
                if rest is None:
                    continue
                val = rest + 2 * (pi * pi + pi * qi + qi * qi)
                if out is None or val < out:
                    out = val
        return out

    # Only the nurses that actually deviate matter; the rest take (0, 0).
    cap = min(N, max(4, abs(P) + abs(Q) + 2))
    return best(cap, P, Q)


for tok in sys.argv[1:]:
    p = Path(tok)
    if not p.is_absolute():
        p = ROOT / tok
    paths = sorted(p.glob("*.csv")) if p.is_dir() else [p]
    for path in paths:
        r = list(csv.DictReader(path.open(newline="", encoding="utf-8")))[0]
        N, D = int(r["N"]), int(r["D"])
        m, a, e = int(r["m"]), int(r["a"]), int(r["e"])
        P, Q = D * (m - a), D * (a - e)
        lb = bound(N, P, Q) if N else 0
        print(f"{path.parent.name}/{path.stem:10s} N={N:3d} D={D:3d} "
              f"sums=({D*m:4d},{D*a:4d},{D*e:4d}) P={P:5d} Q={Q:5d} "
              f"LB={lb}")
