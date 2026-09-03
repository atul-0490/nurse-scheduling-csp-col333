# Nurse Rostering as a Constraint Satisfaction Problem

A day-by-day backtracking CSP solver for hospital nurse rosters with nine hard constraints, extended with local search (hill climbing, iterated local search, simulated annealing) to minimise a shift-balance cost.

![Python](https://img.shields.io/badge/Python-3.10-3776AB) ![Course](https://img.shields.io/badge/IIT%20Delhi-COL333-8A2BE2)

## Overview

The solver builds a roster for N nurses over D days. Each nurse gets a morning (M), afternoon (A), evening (E), surgical (B = morning + afternoon, surgical nurses only) or rest (R) slot on every day. Hard constraints include exact daily coverage, rest after at most five consecutive working days, no morning after an evening or after a surgical shift, at least one surgery on each surgical day, a per-nurse shift cap K, and pre-approved leave. If no roster exists, the solver must prove it and return `{}`.

- **Part A** finds any valid roster within a time budget.
- **Part B** also minimises a cost that penalises nurses whose M/A/E counts are uneven.

The difficulty is that the constraints interact across days (streaks, adjacency, the global K budget). A naive cell-by-cell search therefore commits to doomed early days and only discovers it much later.

## Highlights

- **Day-level CSP with coverage built in.** For each day the solver first chooses how many surgical shifts to run (fewest first, since each B costs two units of K), then turns the exact staffing quota into role groups B/M/A/E and fills them. Coverage and the surgical-day rule hold by construction and never need repair.
- **Bitmask domains.** Leave days and surgical eligibility are precomputed into per-day free lists and masks. Each search node only rechecks the dynamic state: streak, remaining K and adjacency after B/M/E.
- **Forward checking + MRV inside a day.** Nurses are placed one at a time. After each placement, every unfinished role's candidate count is compared with its remaining need. A shortfall prunes the branch; otherwise the tightest role is filled next. Candidates within a role are tried in strictly increasing order, so each set of nurses is explored once.
- **Safe capacity bounds across days.** Before descending into the next day, the solver checks remaining demand against the supply still achievable. Supply is limited by spare K, non-leave days, forced rests, morning spacing, and how many B shifts surgical nurses can still afford.
- **Randomised restarts with a growing node budget.** Each attempt gets a budget that triples on every restart, with a reshuffled tie-break. An attempt that finishes without hitting its budget has exhausted the space, which proves infeasibility. An explicit stack avoids recursion limits on long horizons.
- **Part B optimisation.**
  - The constructor is reused with the exact marginal soft cost in its value ordering.
  - The solution is then refined by hill climbing over three coverage-preserving moves: swap, hand-off to a resting nurse, and merge/split M+A ↔ B. Merge/split is the only move that changes the number of surgeries on a day.
  - Each move is scored with an O(1) cost delta from cached per-nurse counts.
  - Iterated local search and short simulated-annealing bursts help the search escape local optima.
  - An admissible lower bound on the cost lets it stop early when the roster is provably optimal.

## How it works

```
parse CSV ──► precompute free lists, surgical masks, suffix counts
          ──► for each restart (node budget ×3 each time):
                for day d: choose #B (fewest first) ─► role groups {B, M, A, E}
                  place nurses one at a time  (forward check + MRV, value order: low load, low streak)
                  capacity bound for days d+1..D-1 ─► prune or descend
          ──► Part A: write roster / {}       Part B: local search until lower bound or time limit
```

- [`submission/part_a.py`](submission/part_a.py): the Part A solver (~460 lines).
- [`submission/part_b.py`](submission/part_b.py): the Part B solver (~1,190 lines). It reuses the Part A constructor and adds the local search.
- [`submission/report.txt`](submission/report.txt): the 2-page design report.

[`A1-starter-code/part_a.py`](A1-starter-code/part_a.py) and [`part_b.py`](A1-starter-code/part_b.py) contain the same code with longer comments. The checker runs those copies.

## Getting started

Python 3.10+ and the standard library only.

Solve a sample instance, verify it, and print the roster:

```bash
python submission/part_a.py A1-starter-code/sample_test_cases/test1.csv out_a.json
python A1-starter-code/verifier.py A1-starter-code/sample_test_cases/test1.csv out_a.json   # constraint checks + cost

python submission/part_b.py A1-starter-code/sample_test_cases/test1.csv out_b.json
python A1-starter-code/verifier.py A1-starter-code/sample_test_cases/test1.csv out_b.json
python A1-starter-code/visualizer.py A1-starter-code/sample_test_cases/test1.csv out_b.json 9
```

The input is a one-row CSV (`N,D,N_s,N_g,m,a,e,T,days,K,leaves`), where `T` is the time budget in seconds. The output is a JSON map from `"N<i>_<d>"` to a shift.

Run the test suites (1,034 instances in four suites). Part B results are compared against reference objectives:

```bash
cd A1-starter-code
python checker/check.py --list
python checker/check.py --tests suite_003 --part both -j 4
python checker/check.py --part a          # all suites
```

## Project structure

```
submission/            the submitted solvers and report
A1-starter-code/
  part_a.py, part_b.py same solvers with fuller comments (used by the checker)
  verifier.py          hard-constraint verifier and cost (course-provided)
  visualizer.py        roster pretty-printer (course-provided)
  sample_test_cases/   three sample instances (course-provided)
  checker/             test suites, reference solutions and batch checker (third-party)
```

## Team & acknowledgements

Built by Atul Kumar with Parth Rathi.

Course project for COL333: Principles of Artificial Intelligence, IIT Delhi (2026).

The verifier, visualizer and sample test cases were provided by the course staff. `A1-starter-code/checker/` (test suites, reference solutions and `check.py`) comes from a separate community checker repository (`COL333-A1-CHECKER`).
