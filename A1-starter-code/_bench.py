"""Local benchmark harness. Scratch tooling, not part of the submission.

Runs a solver in-process so per-run counters (nodes, restarts, local-search
moves) can be read out of the solver's STATS dict, and verifies every roster
with the untouched verifier.
"""
import argparse
import contextlib
import gc
import importlib
import io
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import verifier

MODELS = ROOT / "checker" / "model-solutions"


def resolve(tokens):
    out = []
    for tok in tokens:
        p = Path(tok)
        if not p.is_absolute():
            p = ROOT / tok
        if p.is_dir():
            out.extend(sorted(p.glob("*.csv"),
                              key=lambda q: int("".join(c for c in q.stem
                                                        if c.isdigit()) or 0)))
        else:
            out.append(p)
    return out


def model_info(case):
    """(feasible, objective) from the bundled model solution, if any."""
    for parent in (case.parent.name, "sample_test_cases"):
        path = MODELS / parent / f"{case.stem}.json"
        if path.is_file():
            sol = json.loads(path.read_text(encoding="utf-8"))
            if sol == {}:
                return False, None
            with contextlib.redirect_stdout(io.StringIO()):
                inst = verifier.read_input(str(case))
            return True, verifier.calculate_objective(inst, sol)
    return None, None


def check(case, sol):
    with contextlib.redirect_stdout(io.StringIO()):
        inst = verifier.read_input(str(case))
        if sol == {} and inst["N"] * inst["D"] > 0:
            return "EMPTY", None
        ok = verifier.verify_solution(inst, sol)
        obj = verifier.calculate_objective(inst, sol) if ok else None
    return ("VALID" if ok else "INVALID"), obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="a")
    ap.add_argument("--module", default=None)
    ap.add_argument("--cases", nargs="+", required=True)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--tscale", type=float, default=1.0)
    args = ap.parse_args()

    mod = importlib.import_module(args.module or f"part_{args.part}")
    cases = resolve(args.cases)[::args.stride]

    records = {}
    tot_t = tot_obj = 0
    counts = {}
    bad = []
    for case in cases:
        N, D, Ns, Ng, m, a, e, T, days, K, leaves = mod.parse_input(str(case))
        T *= args.tscale
        if hasattr(mod, "STATS"):
            mod.STATS.clear()
        gc.collect()
        t0 = time.perf_counter()
        sol = mod.solve(N, D, Ns, m, a, e, T, days, K, leaves)
        elapsed = time.perf_counter() - t0
        status, obj = check(case, sol)
        feasible, mobj = model_info(case)
        if feasible is True:
            verdict = "OK" if status == "VALID" else "MISS"
        elif feasible is False:
            verdict = "OK" if status == "EMPTY" else "BAD"
        else:
            verdict = "OK" if status == "VALID" else "?"
        counts[verdict] = counts.get(verdict, 0) + 1
        if verdict not in ("OK",):
            bad.append((case.parent.name + "/" + case.name, status))
        stats = dict(getattr(mod, "STATS", {}))
        tot_t += elapsed
        if obj is not None:
            tot_obj += obj
        records[f"{case.parent.name}/{case.stem}"] = {
            "status": status, "obj": obj, "model": mobj,
            "time": round(elapsed, 3), "verdict": verdict, "T": T,
            "stats": stats}
        if not args.quiet:
            extra = " ".join(f"{k}={v}" for k, v in stats.items())
            print(f"{case.parent.name}/{case.stem:12s} {status:8s}{verdict:5s}"
                  f" obj={str(obj):>6s} model={str(mobj):>6s}"
                  f" t={elapsed:7.3f}/{T:<5.0f} {extra}")

    print(f"\n{args.module or 'part_' + args.part} cases={len(cases)} "
          f"time={tot_t:.2f}s obj={tot_obj} {counts}")
    for b in bad[:30]:
        print("   non-OK:", b)
    if args.out:
        (ROOT / args.out).write_text(json.dumps(records, indent=1),
                                     encoding="utf-8")


if __name__ == "__main__":
    main()
