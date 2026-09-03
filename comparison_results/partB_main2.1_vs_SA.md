# Part B head-to-head: main2.1 vs SA

main2.1 verdicts: {'MATCHED': 722, 'PASS': 301, 'MORE_OPTIMAL': 5, 'SUBOPTIMAL': 6}
SA verdicts: {'MATCHED': 725, 'PASS': 301, 'MORE_OPTIMAL': 5, 'SUBOPTIMAL': 3}

cases where main2.1 beats SA (lower objective): 0

cases where SA beats main2.1 (lower objective): 3
   suite_001/test380.csv: SA=42  <  main2.1=44
   suite_001/test385.csv: SA=14  <  main2.1=16
   suite_001/test584.csv: SA=0  <  main2.1=4

total objective over comparable cases (lower is better): main2.1=44784, SA=44776
main2.1 SUBOPTIMAL: ['suite_001/test36.csv', 'suite_001/test380.csv', 'suite_001/test385.csv', 'suite_001/test432.csv', 'suite_001/test548.csv', 'suite_001/test584.csv']
SA SUBOPTIMAL: ['suite_001/test36.csv', 'suite_001/test432.csv', 'suite_001/test548.csv']

Note: both under --jobs 20 (identical contention). Solo single-CPU runs match the evaluator and reduce both sides' suboptimals further.
