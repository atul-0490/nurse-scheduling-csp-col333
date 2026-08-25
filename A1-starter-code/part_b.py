import sys
import csv
import json
import time
import random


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


def objective(M, N, D):
    total = 0
    for i in range(N):
        cm = ca = ce = 0
        for d in range(D):
            s = M[i][d]
            cm += s in ("M", "B")
            ca += s in ("A", "B")
            ce += s == "E"
        sm = cm + ca + ce
        total += 3 * (cm * cm + ca * ca + ce * ce) - sm * sm
    return total


def solve(N, D, N_s, m, a, e, T, days, K, leaves):
    on_leave = build_leave_matrix(N, D, leaves)
    A = [[None] * D for _ in range(N)]
    used = [0] * N
    streak = [0] * N
    prev = [None] * N
    cm = [0] * N
    ca = [0] * N
    ce = [0] * N

    best = None
    best_cost = None
    deadline = time.time() + max(0.05, T * 0.98)
    rng = random.Random(42)

    def timed_out():
        return time.time() >= deadline

    def soft_cost():
        total = 0
        for i in range(N):
            s = cm[i] + ca[i] + ce[i]
            total += 3 * (cm[i] * cm[i] + ca[i] * ca[i] + ce[i] * ce[i]) - s * s
        return total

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
        if shift in ("M", "B"):
            cm[nurse] += 1
        if shift in ("A", "B"):
            ca[nurse] += 1
        if shift == "E":
            ce[nurse] += 1
        return old_p, old_st, cost

    def undo(nurse, day, shift, old_p, old_st, cost):
        A[nurse][day] = None
        used[nurse] -= cost
        streak[nurse] = old_st
        prev[nurse] = old_p
        if shift in ("M", "B"):
            cm[nurse] -= 1
        if shift in ("A", "B"):
            ca[nurse] -= 1
        if shift == "E":
            ce[nurse] -= 1

    def snapshot():
        return {f"N{n}_{d}": A[n][d] for n in range(N) for d in range(D)}

    def matrix_from_sol(sol):
        M = [[sol[f"N{n}_{d}"] for d in range(D)] for n in range(N)]
        return M

    def reset_state():
        for n in range(N):
            used[n] = streak[n] = 0
            prev[n] = None
            cm[n] = ca[n] = ce[n] = 0
            for d in range(D):
                A[n][d] = None

    def score_nurse_for(shift, nurse):
        s = used[nurse]
        if shift in ("M", "B"):
            return (cm[nurse], ca[nurse], ce[nurse], s, nurse)
        if shift in ("A", "B"):
            return (ca[nurse], cm[nurse], ce[nurse], s, nurse)
        if shift == "E":
            return (ce[nurse], cm[nurse], ca[nurse], s, nurse)
        return (s, nurse)

    def candidates(day, shift, taken, shuffle=False):
        out = [n for n in range(N) if n not in taken and can_take(n, day, shift)]
        if shuffle:
            rng.shuffle(out)
        else:
            out.sort(key=lambda n: score_nurse_for(shift, n))
        return out

    def place_roles(day, roles, idx, taken, shuffle, first_only):
        nonlocal best, best_cost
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
            ok = search(day + 1, shuffle, first_only)
            if ok and first_only:
                return True
            for rn, rs, old in rest_undo:
                undo(rn, day, rs, *old)
            return False

        shift = roles[idx]
        for n in candidates(day, shift, taken, shuffle=shuffle):
            old = apply(n, day, shift)
            taken.add(n)
            if (not first_only) and best_cost is not None and soft_cost() >= best_cost:
                taken.remove(n)
                undo(n, day, shift, *old)
                continue
            ok = place_roles(day, roles, idx + 1, taken, shuffle, first_only)
            if ok and first_only:
                return True
            taken.remove(n)
            undo(n, day, shift, *old)
            if timed_out():
                return False
        return False

    def search(day, shuffle=False, first_only=True):
        nonlocal best, best_cost
        if timed_out():
            return False
        if day == D:
            sol = snapshot()
            cost = soft_cost()
            if best_cost is None or cost < best_cost:
                best_cost = cost
                best = sol
                if first_only or best_cost == 0:
                    return True
            return False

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
            if place_roles(day, roles, 0, set(), shuffle, first_only):
                if first_only:
                    return True
            if timed_out():
                break
        return False

    def nurse_ok_sequence(nurse, seq):
        u = 0
        st = 0
        for d in range(D):
            s = seq[d]
            if on_leave[nurse][d] and s != "R":
                return False
            if s == "B" and (nurse >= N_s or days[d] != "S"):
                return False
            u += shift_cost(s)
            if u > K:
                return False
            if s != "R":
                st += 1
                if st >= 6:
                    return False
            else:
                st = 0
            if d > 0:
                p = seq[d - 1]
                if is_morning(p) and is_morning(s):
                    return False
                if p == "E" and is_morning(s):
                    return False
                if p == "B" and s not in ("R", "E"):
                    return False
        if D >= 6:
            for start in range(D - 5):
                if all(seq[d] != "R" for d in range(start, start + 6)):
                    return False
        return True

    def day_cover_ok(M, day):
        bm = ba = be = bb = 0
        for n in range(N):
            s = M[n][day]
            if s == "M":
                bm += 1
            elif s == "A":
                ba += 1
            elif s == "E":
                be += 1
            elif s == "B":
                bb += 1
        if days[day] == "G" and bb != 0:
            return False
        if days[day] == "S" and bb < 1:
            return False
        return bm + bb == m and ba + bb == a and be == e

    def local_improve():
        nonlocal best, best_cost
        M = matrix_from_sol(best)
        cur = best_cost
        improved = True
        while improved and not timed_out() and cur > 0:
            improved = False
            for day in range(D):
                if timed_out() or cur == 0:
                    break
                workers = [n for n in range(N) if M[n][day] != "R"]
                resters = [n for n in range(N) if M[n][day] == "R"]

                for i in range(len(workers)):
                    for j in range(i + 1, len(workers)):
                        n1, n2 = workers[i], workers[j]
                        s1, s2 = M[n1][day], M[n2][day]
                        if s1 == s2:
                            continue
                        M[n1][day], M[n2][day] = s2, s1
                        ok = (
                            nurse_ok_sequence(n1, M[n1])
                            and nurse_ok_sequence(n2, M[n2])
                            and day_cover_ok(M, day)
                        )
                        if ok:
                            new_cost = objective(M, N, D)
                            if new_cost < cur:
                                cur = new_cost
                                best = {
                                    f"N{n}_{d}": M[n][d]
                                    for n in range(N)
                                    for d in range(D)
                                }
                                best_cost = cur
                                improved = True
                                if cur == 0:
                                    return
                                continue
                        M[n1][day], M[n2][day] = s1, s2

                for n1 in list(workers):
                    s1 = M[n1][day]
                    moved = False
                    for n2 in list(resters):
                        M[n1][day], M[n2][day] = "R", s1
                        ok = (
                            nurse_ok_sequence(n1, M[n1])
                            and nurse_ok_sequence(n2, M[n2])
                            and day_cover_ok(M, day)
                        )
                        if ok:
                            new_cost = objective(M, N, D)
                            if new_cost < cur:
                                cur = new_cost
                                best = {
                                    f"N{n}_{d}": M[n][d]
                                    for n in range(N)
                                    for d in range(D)
                                }
                                best_cost = cur
                                improved = True
                                workers = [n for n in range(N) if M[n][day] != "R"]
                                resters = [n for n in range(N) if M[n][day] == "R"]
                                moved = True
                                if cur == 0:
                                    return
                                break
                        M[n1][day], M[n2][day] = s1, "R"
                    if moved:
                        break

    # Phase 1: any feasible roster, then local search
    search(0, shuffle=False, first_only=True)
    if best is None:
        return {}
    local_improve()
    if best_cost == 0 or timed_out():
        return best

    # Phase 2: randomized restarts — each finds one roster, then local-improves
    global_best = best
    global_cost = best_cost
    while not timed_out() and global_cost > 0:
        reset_state()
        best = None
        best_cost = None
        search(0, shuffle=True, first_only=True)
        if best is None:
            continue
        local_improve()
        if best_cost is not None and best_cost < global_cost:
            global_best = best
            global_cost = best_cost
            best = global_best
            best_cost = global_cost
            if global_cost == 0:
                break
        else:
            best = global_best
            best_cost = global_cost

    return global_best if global_best is not None else {}


def write_solution(path, solution):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(solution, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(1)
    N, D, Ns, Ng, m, a, e, T, days, max_shifts, leaves = parse_input(sys.argv[1])
    solution = solve(N, D, Ns, m, a, e, T, days, max_shifts, leaves)
    write_solution(sys.argv[2], solution)
