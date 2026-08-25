import sys
import csv
import json
import time


def parse_input(input_csv):
    with open(input_csv, "r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        row = next(reader)

    N = int(row["N"])
    D = int(row["D"])
    N_s = int(row["N_s"])
    N_g = int(row["N_g"])
    m = int(row["m"])
    a = int(row["a"])
    e = int(row["e"])
    T = float(row["T"])
    days = row["days"]
    max_shifts = int(row["K"])
    leaves = row["leaves"]
    return N, D, N_s, N_g, m, a, e, T, days, max_shifts, leaves


def build_leave_matrix(N, D, leaves):
    on_leave = [[False] * D for _ in range(N)]
    for i, ch in enumerate(leaves):
        if ch == "L":
            on_leave[i // D][i % D] = True
    return on_leave


def shift_cost(s):
    if s == "B":
        return 2
    if s in ("M", "A", "E"):
        return 1
    return 0


def is_morning(s):
    return s in ("M", "B")


def solve(N, D, N_s, m, a, e, T, days, K, leaves):
    on_leave = build_leave_matrix(N, D, leaves)
    A = [[None] * D for _ in range(N)]
    used = [0] * N
    streak = [0] * N
    prev = [None] * N

    best = None
    deadline = time.time() + max(0.05, T * 0.98)

    def timed_out():
        return time.time() >= deadline

    def can_take(nurse, day, shift):
        if on_leave[nurse][day]:
            return shift == "R"
        if shift == "B" and (nurse >= N_s or days[day] != "S"):
            return False
        cost = shift_cost(shift)
        if used[nurse] + cost > K:
            return False
        if shift != "R" and streak[nurse] + 1 >= 6:
            return False
        p = prev[nurse]
        if p is not None and is_morning(p) and is_morning(shift):
            return False
        if p == "E" and is_morning(shift):
            return False
        if p == "B" and shift not in ("R", "E"):
            return False
        if D >= 6 and day >= 5 and shift != "R":
            for d in range(day - 5, day):
                if A[nurse][d] == "R":
                    break
            else:
                return False
        return True

    def apply(nurse, day, shift):
        A[nurse][day] = shift
        cost = shift_cost(shift)
        used[nurse] += cost
        old_p, old_st = prev[nurse], streak[nurse]
        streak[nurse] = 0 if shift == "R" else old_st + 1
        prev[nurse] = shift
        return old_p, old_st, cost

    def undo(nurse, day, shift, old_p, old_st, cost):
        A[nurse][day] = None
        used[nurse] -= cost
        streak[nurse] = old_st
        prev[nurse] = old_p

    def snapshot():
        return {f"N{n}_{d}": A[n][d] for n in range(N) for d in range(D)}

    def candidates(day, shift, taken):
        out = []
        for n in range(N):
            if n in taken:
                continue
            if can_take(n, day, shift):
                out.append(n)
        # Prefer nurses with fewer shifts used so far (helps H8 later)
        out.sort(key=lambda n: (used[n], n))
        return out

    def place_roles(day, roles, idx, taken):
        nonlocal best
        if timed_out():
            return False
        if idx == len(roles):
            rest_undo = []
            for n in range(N):
                if n in taken:
                    continue
                if not can_take(n, day, "R"):
                    for rn, rs, old in rest_undo:
                        undo(rn, day, rs, *old)
                    return False
                old = apply(n, day, "R")
                rest_undo.append((n, "R", old))
            ok = search(day + 1)
            if ok:
                return True
            for rn, rs, old in rest_undo:
                undo(rn, day, rs, *old)
            return False

        shift = roles[idx]
        for n in candidates(day, shift, taken):
            old = apply(n, day, shift)
            taken.add(n)
            if place_roles(day, roles, idx + 1, taken):
                return True
            taken.remove(n)
            undo(n, day, shift, *old)
            if timed_out():
                return False
        return False

    def search(day):
        nonlocal best
        if timed_out():
            return False
        if day == D:
            best = snapshot()
            return True

        for n in range(N):
            if on_leave[n][day] and not can_take(n, day, "R"):
                return False

        surgical = days[day] == "S"
        max_b = min(m, a, N_s) if surgical else 0
        min_b = 1 if surgical else 0
        b_order = list(range(min_b, max_b + 1))
        if surgical:
            b_order.sort(reverse=True)

        for b in b_order:
            roles = ["B"] * b + ["M"] * (m - b) + ["A"] * (a - b) + ["E"] * e
            if place_roles(day, roles, 0, set()):
                return True
            if timed_out():
                break
        return False

    search(0)
    return best if best is not None else {}


def write_solution(path, solution):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(solution, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(1)
    N, D, Ns, Ng, m, a, e, T, days, max_shifts, leaves = parse_input(sys.argv[1])
    solution = solve(N, D, Ns, m, a, e, T, days, max_shifts, leaves)
    write_solution(sys.argv[2], solution)
