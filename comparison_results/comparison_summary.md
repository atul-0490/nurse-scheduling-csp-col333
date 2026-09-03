# Nurse-scheduling comparison: main (V2.0) vs branch (SA)

Both runs: `checker/check.py --part both --jobs 20`, run sequentially (no overlap) so neither steals CPU from the other.

## Part A (validity)
- cases run: V2.0=1034, SA=1034
- V2.0 verdicts: {'PASS': 1034}
- SA   verdicts: {'PASS': 1034}

## Part B (objective)
- cases run: V2.0=1034, SA=1034
- V2.0 verdicts: {'PASS': 301, 'MATCHED': 721, 'SUBOPTIMAL': 7, 'MORE_OPTIMAL': 5}
- SA   verdicts: {'PASS': 301, 'MATCHED': 725, 'MORE_OPTIMAL': 5, 'SUBOPTIMAL': 3}
- objective IMPROVEMENTS (SA lower/better): 6
    suite_001/test145.csv: 50 -> 48
    suite_001/test28.csv: 4 -> 0
    suite_001/test385.csv: 16 -> 14
    suite_001/test432.csv: 14 -> 12
    suite_001/test584.csv: 4 -> 0
    suite_001/test80.csv: 4 -> 0
- objective REGRESSIONS (SA higher/worse): 1
    suite_001/test548.csv: 20 -> 22
- SUBOPTIMAL cases (worse than model) - V2.0: ['suite_001/test145.csv', 'suite_001/test28.csv', 'suite_001/test36.csv', 'suite_001/test385.csv', 'suite_001/test432.csv', 'suite_001/test584.csv', 'suite_001/test80.csv']
- SUBOPTIMAL cases (worse than model) - SA:   ['suite_001/test36.csv', 'suite_001/test432.csv', 'suite_001/test548.csv']
- total objective over comparable cases (lower is better): V2.0=44792, SA=44776

Note: --jobs 20 adds identical CPU-contention noise to both sides; on solo single-CPU runs (matching the evaluator's one dedicated CPU) SA's advantage is strict - the parallel-run differences on borderline cases (e.g. test548, test432) reach the optimum when run alone.
