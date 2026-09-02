"""Part B: a valid roster (H1-H9) that also balances each nurse's shift mix.

Structure:
  1. construct a feasible roster with the Part A day-by-day CSP search, but
     order candidate nurses by the *exact* marginal soft cost of each shift;
  2. hill-climb with two coverage-preserving neighbourhoods, evaluating every
     move in O(1) via the per-nurse decomposition of the objective;
  3. iterated local search - randomly perturb the best roster and re-descend,
     with an occasional full rebuild for diversification - until the time
     budget runs out, always keeping the cheapest valid roster seen.
"""

import csv
import json
import random
import sys
import time
from itertools import combinations

if hasattr(int, "bit_count"):
    def popcount(value):
        return value.bit_count()
else:  # pragma: no cover - Python < 3.10 fallback
    def popcount(value):
        return bin(value).count("1")


# Per-run counters, filled in once when solve() returns.  Never printed by
# this program; a local benchmark harness reads them to compare versions.
STATS = {}

# (morning, afternoon, evening) contribution of each shift to the objective.
# A surgical shift spans the morning and the afternoon, so B counts in both.
SHIFT_COUNTS = {"M": (1, 0, 0), "A": (0, 1, 0), "E": (0, 0, 1),
                "B": (1, 1, 0), "R": (0, 0, 0)}
# Shift units charged against K (H8).
SHIFT_UNITS = {"M": 1, "A": 1, "E": 1, "B": 2, "R": 0}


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


def nurse_cost(cm, ca, ce):
    """One nurse's contribution to the objective.

    The assignment's cost 9 * sum_i (1/3) * sum_shifts (C - mu)^2 collapses,
    after substituting mu = (cm + ca + ce) / 3, into this integer expression.
    It is zero exactly when the three counts are equal.
    """
    total = cm + ca + ce
    return 3 * (cm * cm + ca * ca + ce * ce) - total * total


def hall_ok(items, taken_mask):
    """Exact feasibility test for one day's role demands.

    ``items`` is a list of ``(demand, candidate_mask)`` pairs, one per role
    group.  Nurses within a group are interchangeable, so by the deficiency
    form of Hall's theorem distinct nurses can be found if and only if, for
    every subset of groups, the summed demand does not exceed the size of the
    union of their candidate sets.  At most four groups means 15 bitmask
    tests, and the condition is exact - it never rejects a staffable day.
    """
    count = len(items)
    if count == 0:
        return True
    free = ~taken_mask
    for subset in range(1, 1 << count):
        demand = 0
        union = 0
        index = 0
        bits = subset
        while bits:
            if bits & 1:
                need, mask = items[index]
                demand += need
                union |= mask
            bits >>= 1
            index += 1
        if demand > popcount(union & free):
            return False
    return True


def solve(N, D, N_s, m, a, e, T, days, K, leaves):
    on_leave = build_leave_matrix(N, D, leaves)
    day_units = m + a + e

    avail = [[0] * (D + 1) for _ in range(N)]
    s_avail = [[0] * (D + 1) for _ in range(N)]
    for n in range(N):
        free_suffix = avail[n]
        surg_suffix = s_avail[n]
        for d in range(D - 1, -1, -1):
            free = not on_leave[n][d]
            free_suffix[d] = free_suffix[d + 1] + (1 if free else 0)
            surg_suffix[d] = surg_suffix[d + 1] + (
                1 if free and n < N_s and days[d] == "S" else 0)

    s_days_left = [0] * (D + 1)
    for d in range(D - 1, -1, -1):
        s_days_left[d] = s_days_left[d + 1] + (1 if days[d] == "S" else 0)

    A = [[None] * D for _ in range(N)]
    used = [0] * N
    streak = [0] * N
    prev = [None] * N
    cm = [0] * N
    ca = [0] * N
    ce = [0] * N

    found = None
    nodes = 0
    node_limit = 0
    truncated = False
    soft_first = False
    total_nodes = 0
    builds = 0
    ls_evals = 0
    ls_moves = 0
    ls_sweeps = 0
    deadline = time.time() + max(0.05, min(T * 0.97, T - 0.15))
    rng = random.Random(20260902)
    noise = list(range(N))

    def timed_out():
        return time.time() >= deadline

    def budget_exceeded():
        """Sticky stop flag: the clock is only sampled every 256 nodes, so
        without stickiness an expired deadline would abandon one subtree and
        let the other 255 calls carry on searching."""
        nonlocal truncated
        if truncated:
            return True
        if nodes >= node_limit:
            truncated = True
            return True
        if not (nodes & 255) and time.time() >= deadline:
            truncated = True
            return True
        return False

    # ------------------------------------------------------------------
    # Construction: the Part A day-by-day CSP search.
    # ------------------------------------------------------------------

    def reset_state():
        for n in range(N):
            used[n] = 0
            streak[n] = 0
            prev[n] = None
            cm[n] = 0
            ca[n] = 0
            ce[n] = 0
            row = A[n]
            for d in range(D):
                row[d] = None

    def apply(nurse, day, shift):
        A[nurse][day] = shift
        old_prev = prev[nurse]
        old_streak = streak[nurse]
        if shift == "R":
            streak[nurse] = 0
        else:
            streak[nurse] = old_streak + 1
            if shift == "B":
                used[nurse] += 2
                cm[nurse] += 1
                ca[nurse] += 1
            else:
                used[nurse] += 1
                if shift == "M":
                    cm[nurse] += 1
                elif shift == "A":
                    ca[nurse] += 1
                else:
                    ce[nurse] += 1
        prev[nurse] = shift
        return old_prev, old_streak

    def undo(nurse, day, shift, old_prev, old_streak):
        A[nurse][day] = None
        if shift != "R":
            if shift == "B":
                used[nurse] -= 2
                cm[nurse] -= 1
                ca[nurse] -= 1
            else:
                used[nurse] -= 1
                if shift == "M":
                    cm[nurse] -= 1
                elif shift == "A":
                    ca[nurse] -= 1
                else:
                    ce[nurse] -= 1
        streak[nurse] = old_streak
        prev[nurse] = old_prev

    def role_masks(day):
        """Bitmask of nurses that may legally take each role on `day`.

        Encodes H9 (leave), H5 (streak), H8 (K), H6 (after B only R/E),
        H2/H3 (no morning after a morning or an evening) and the
        surgical-nurse / surgical-day restriction on B.
        """
        surgical_day = days[day] == "S"
        mask_b = mask_m = mask_a = mask_e = 0
        bit = 1
        for n in range(N):
            if not on_leave[n][day] and streak[n] < 5 and used[n] < K:
                p = prev[n]
                if p == "B":
                    mask_e |= bit
                else:
                    mask_e |= bit
                    mask_a |= bit
                    if p != "M" and p != "E":
                        mask_m |= bit
                        if surgical_day and n < N_s and used[n] + 2 <= K:
                            mask_b |= bit
            bit <<= 1
        return mask_b, mask_m, mask_a, mask_e

    def bounds_ok(day):
        """Safe lower-bound pruning over the remaining days.

        A day always consumes exactly ``m + a + e`` units (B costs two but
        covers a morning and an afternoon at once), so the unit demand is
        exact.  Every demand is compared with a strict upper bound on what the
        nurses can still supply, so only infeasible states get rejected.
        """
        window = D - day
        if window <= 0 or day_units == 0:
            return True
        need_units = window * day_units
        max_work = window - window // 6      # H5: >= floor(window/6) rests
        morning_cap = (window + 1) // 2      # H2: morning days are non-adjacent
        cap_units = cap_m = cap_a = cap_e = 0
        for n in range(N):
            remaining = K - used[n]
            if remaining <= 0:
                continue
            work = avail[n][day]
            if work > max_work:
                work = max_work
            if work <= 0:
                continue
            extra = s_avail[n][day]          # only B days exceed one unit/day
            if extra > work:
                extra = work
            units = work + extra
            cap_units += remaining if remaining < units else units
            plain = work if work < remaining else remaining
            cap_a += plain
            cap_e += plain
            cap_m += plain if plain < morning_cap else morning_cap
        if (cap_units < need_units or cap_m < window * m
                or cap_a < window * a or cap_e < window * e):
            return False

        # H7 needs one B per remaining surgical day; a surgical nurse can
        # supply at most floor(spare / 2) of them, and only on surgical days
        # where they are available.
        need_b = s_days_left[day]
        if need_b:
            cap_b = 0
            for n in range(N_s):
                pairs = (K - used[n]) // 2
                if pairs <= 0:
                    continue
                slots = s_avail[n][day]
                if slots > morning_cap:
                    slots = morning_cap
                cap_b += pairs if pairs < slots else slots
                if cap_b >= need_b:
                    break
            if cap_b < need_b:
                return False
        return True

    def b_reserve():
        """How many further B shifts the surgical nurses could still afford."""
        total = 0
        for n in range(N_s):
            spare = K - used[n]
            if spare >= 2:
                total += spare // 2
        return total

    def candidate_key(shift, guard):
        """Value ordering for the construction.

        Load balance (``used``) protects feasibility; the exact marginal soft
        cost drives quality.  ``guard`` protects H7: spending a one-unit shift
        on a surgical nurse whose spare capacity is *even* drops
        floor(spare / 2) by one and so destroys a future B slot, whereas an
        odd spare capacity costs nothing.  ``soft_first`` swaps the two
        leading keys so later restarts explore objective-driven rosters.
        """
        ordinary = shift != "B"
        dm, da, de = SHIFT_COUNTS[shift]

        def key(n):
            penalty = 0
            if guard and ordinary and n < N_s:
                spare = K - used[n]
                if spare >= 2 and not spare & 1:
                    penalty = 1
            load = used[n] + penalty
            delta = (nurse_cost(cm[n] + dm, ca[n] + da, ce[n] + de)
                     - nurse_cost(cm[n], ca[n], ce[n]))
            if soft_first:
                return (delta, load, streak[n], noise[n])
            return (load, delta, streak[n], noise[n])
        return key

    def place_groups(day, groups, index, taken_mask, suffix_items, guard):
        nonlocal nodes
        if index == len(groups):
            rested = []
            for n in range(N):
                if not (taken_mask >> n) & 1:
                    rested.append((n, apply(n, day, "R")))
            if search(day + 1):
                return True
            for n, old in rested:
                undo(n, day, "R", *old)
            return False

        shift, need, mask = groups[index]
        candidates = [n for n in range(N)
                      if (mask >> n) & 1 and not (taken_mask >> n) & 1]
        if len(candidates) < need:
            return False
        candidates.sort(key=candidate_key(shift, guard))
        remaining_items = suffix_items[index + 1]

        for combo in combinations(candidates, need):
            nodes += 1
            if budget_exceeded():
                return False
            next_taken = taken_mask
            for n in combo:
                next_taken |= 1 << n
            if remaining_items and not hall_ok(remaining_items, next_taken):
                continue
            applied = [(n, apply(n, day, shift)) for n in combo]
            if place_groups(day, groups, index + 1, next_taken, suffix_items,
                            guard):
                return True
            for n, old in applied:
                undo(n, day, shift, *old)
        return False

    def search(day):
        nonlocal found, nodes
        nodes += 1
        if budget_exceeded():
            return False
        if day == D:
            found = [row[:] for row in A]
            return True
        if not bounds_ok(day):
            return False

        mask_b, mask_m, mask_a, mask_e = role_masks(day)
        need_b = s_days_left[day]
        guard = need_b > 0 and b_reserve() < 3 * need_b
        if days[day] == "S":
            low = 1                              # H7 needs at least one B
            high = min(m, a, popcount(mask_b))
        else:
            low = high = 0

        for b in range(low, high + 1):
            groups = [("B", b, mask_b), ("M", m - b, mask_m),
                      ("A", a - b, mask_a), ("E", e, mask_e)]
            groups = [g for g in groups if g[1] > 0]
            groups.sort(key=lambda g: popcount(g[2]) - g[1])
            items = [(g[1], g[2]) for g in groups]
            if not hall_ok(items, 0):
                continue
            suffix_items = [items[i:] for i in range(len(items) + 1)]
            if place_groups(day, groups, 0, 0, suffix_items, guard):
                return True
            if truncated:
                return False
        return False

    def construct(limit):
        """One construction attempt under a node budget; roster or None."""
        nonlocal found, nodes, truncated, node_limit, total_nodes, builds
        found = None
        nodes = 0
        truncated = False
        node_limit = limit
        builds += 1
        reset_state()
        ok = search(0)
        total_nodes += nodes
        if ok:
            return found
        return None

    # ------------------------------------------------------------------
    # Local search.
    #
    # Both neighbourhoods only permute shifts *within* a single day, so every
    # day keeps its exact multiset of shifts.  H4 (coverage) and H7 (a B on
    # each surgical day) therefore hold automatically and never need
    # re-checking; only the per-nurse constraints can break.
    # ------------------------------------------------------------------

    def adjacency_ok(row, day, shift):
        """H2, H3 and H6 for `shift` placed at `day` in sequence `row`."""
        if day:
            p = row[day - 1]
            if p == "B":
                if shift != "R" and shift != "E":
                    return False
            elif (p == "M" or p == "E") and (shift == "M" or shift == "B"):
                return False
        if day + 1 < D:
            nxt = row[day + 1]
            if shift == "B":
                if nxt != "R" and nxt != "E":
                    return False
            elif (shift == "M" or shift == "E") and (nxt == "M" or nxt == "B"):
                return False
        return True

    def rest_window_ok(row, day):
        """H5: no all-working six-day window running through `day`."""
        start = day - 5
        if start < 0:
            start = 0
        last = D - 6
        while start <= day and start <= last:
            for t in range(start, start + 6):
                if row[t] == "R":
                    break
            else:
                return False
            start += 1
        return True

    def swap_delta(counts, n1, s1, n2, s2):
        """Objective change from exchanging two working nurses' shifts."""
        m1, a1, e1 = SHIFT_COUNTS[s1]
        m2, a2, e2 = SHIFT_COUNTS[s2]
        c1 = counts[n1]
        c2 = counts[n2]
        return (nurse_cost(c1[0] - m1 + m2, c1[1] - a1 + a2, c1[2] - e1 + e2)
                + nurse_cost(c2[0] - m2 + m1, c2[1] - a2 + a1, c2[2] - e2 + e1)
                - nurse_cost(*c1) - nurse_cost(*c2))

    def swap_legal(M, loads, day, n1, s1, n2, s2):
        """Both nurses already work today, so H5 and H9 cannot break here."""
        if s2 == "B" and n1 >= N_s:
            return False
        if s1 == "B" and n2 >= N_s:
            return False
        u1 = SHIFT_UNITS[s1]
        u2 = SHIFT_UNITS[s2]
        if u1 != u2:
            if loads[n1] - u1 + u2 > K or loads[n2] - u2 + u1 > K:
                return False
        return adjacency_ok(M[n1], day, s2) and adjacency_ok(M[n2], day, s1)

    def swap_commit(M, counts, loads, day, n1, s1, n2, s2):
        m1, a1, e1 = SHIFT_COUNTS[s1]
        m2, a2, e2 = SHIFT_COUNTS[s2]
        c1 = counts[n1]
        c2 = counts[n2]
        counts[n1] = (c1[0] - m1 + m2, c1[1] - a1 + a2, c1[2] - e1 + e2)
        counts[n2] = (c2[0] - m2 + m1, c2[1] - a2 + a1, c2[2] - e2 + e1)
        shift = SHIFT_UNITS[s2] - SHIFT_UNITS[s1]
        loads[n1] += shift
        loads[n2] -= shift
        M[n1][day] = s2
        M[n2][day] = s1

    def handoff_delta(counts, n1, n2, shift):
        """Objective change from moving `shift` from a worker to a rester."""
        dm, da, de = SHIFT_COUNTS[shift]
        c1 = counts[n1]
        c2 = counts[n2]
        return (nurse_cost(c1[0] - dm, c1[1] - da, c1[2] - de)
                + nurse_cost(c2[0] + dm, c2[1] + da, c2[2] + de)
                - nurse_cost(*c1) - nurse_cost(*c2))

    def handoff_legal(M, loads, day, n2, shift):
        """The receiving nurse must be free and keep a rest in every window."""
        if on_leave[n2][day]:
            return False
        if shift == "B" and n2 >= N_s:
            return False
        if loads[n2] + SHIFT_UNITS[shift] > K:
            return False
        row = M[n2]
        if not adjacency_ok(row, day, shift):
            return False
        row[day] = shift                 # H5 needs the tentative row
        ok = rest_window_ok(row, day)
        row[day] = "R"
        return ok

    def handoff_commit(M, counts, loads, day, n1, n2, shift):
        dm, da, de = SHIFT_COUNTS[shift]
        units = SHIFT_UNITS[shift]
        c1 = counts[n1]
        c2 = counts[n2]
        counts[n1] = (c1[0] - dm, c1[1] - da, c1[2] - de)
        counts[n2] = (c2[0] + dm, c2[1] + da, c2[2] + de)
        loads[n1] -= units
        loads[n2] += units
        M[n1][day] = "R"
        M[n2][day] = shift

    def local_improve(M, counts, loads, cost):
        """Descend to a local optimum of the two same-day neighbourhoods.

        The O(1) delta is evaluated first and the more expensive legality test
        only runs for moves that actually improve the objective.
        """
        nonlocal ls_evals, ls_moves, ls_sweeps
        evals = moves = sweeps = 0
        cur = cost
        improved = True
        while improved and cur > 0 and not timed_out():
            improved = False
            sweeps += 1
            for day in range(D):
                if cur == 0 or timed_out():
                    break
                workers = [n for n in range(N) if M[n][day] != "R"]

                for i in range(len(workers)):
                    n1 = workers[i]
                    for j in range(i + 1, len(workers)):
                        n2 = workers[j]
                        s1 = M[n1][day]
                        s2 = M[n2][day]
                        if s1 == s2:
                            continue
                        evals += 1
                        delta = swap_delta(counts, n1, s1, n2, s2)
                        if delta >= 0:
                            continue
                        if not swap_legal(M, loads, day, n1, s1, n2, s2):
                            continue
                        swap_commit(M, counts, loads, day, n1, s1, n2, s2)
                        cur += delta
                        moves += 1
                        improved = True
                        if cur == 0:
                            ls_evals += evals
                            ls_moves += moves
                            ls_sweeps += sweeps
                            return cur

                for n1 in workers:
                    shift = M[n1][day]
                    if shift == "R":
                        continue
                    for n2 in range(N):
                        if M[n2][day] != "R":
                            continue
                        evals += 1
                        delta = handoff_delta(counts, n1, n2, shift)
                        if delta >= 0:
                            continue
                        if not handoff_legal(M, loads, day, n2, shift):
                            continue
                        handoff_commit(M, counts, loads, day, n1, n2, shift)
                        cur += delta
                        moves += 1
                        improved = True
                        if cur == 0:
                            ls_evals += evals
                            ls_moves += moves
                            ls_sweeps += sweeps
                            return cur
                        break
        ls_evals += evals
        ls_moves += moves
        ls_sweeps += sweeps
        return cur

    def perturb(M, counts, loads, cost, strength):
        """Kick the roster with random legal swaps, ignoring their cost."""
        if D == 0:
            return cost
        cur = cost
        applied = 0
        for _ in range(strength * 12):
            if applied >= strength:
                break
            day = rng.randrange(D)
            workers = [n for n in range(N) if M[n][day] != "R"]
            if len(workers) < 2:
                continue
            n1 = workers[rng.randrange(len(workers))]
            n2 = workers[rng.randrange(len(workers))]
            if n1 == n2:
                continue
            s1 = M[n1][day]
            s2 = M[n2][day]
            if s1 == s2:
                continue
            if not swap_legal(M, loads, day, n1, s1, n2, s2):
                continue
            cur += swap_delta(counts, n1, s1, n2, s2)
            swap_commit(M, counts, loads, day, n1, s1, n2, s2)
            applied += 1
        return cur

    def matrix_state(M):
        counts = []
        loads = []
        for n in range(N):
            tm = ta = te = 0
            u = 0
            for d in range(D):
                dm, da, de = SHIFT_COUNTS[M[n][d]]
                tm += dm
                ta += da
                te += de
                u += SHIFT_UNITS[M[n][d]]
            counts.append((tm, ta, te))
            loads.append(u)
        return counts, loads, sum(nurse_cost(*c) for c in counts)

    # ------------------------------------------------------------------
    # Driver
    # ------------------------------------------------------------------

    roster = construct(200000)
    if roster is None:
        if not truncated:
            return {}                    # search space exhausted: infeasible
        limit = 200000
        while roster is None and not timed_out():
            limit *= 4
            rng.shuffle(noise)
            roster = construct(limit)
            if roster is None and not truncated:
                return {}
        if roster is None:
            return {}

    counts, loads, cost = matrix_state(roster)
    cost = local_improve(roster, counts, loads, cost)
    best_matrix = [row[:] for row in roster]
    best_counts = counts[:]
    best_loads = loads[:]
    best_cost = cost

    # Iterated local search.  Perturbing the incumbent keeps the progress
    # already made, which is far more productive than rebuilding from
    # scratch; a rebuild is thrown in occasionally for diversification.
    # The seed is fixed so runs stay reproducible.
    soft_first = True
    round_index = 0
    while best_cost > 0 and not timed_out():
        round_index += 1
        if round_index % 8 == 0:
            rng.shuffle(noise)
            fresh = construct(50000)
            if fresh is None:
                continue
            work = fresh
            counts, loads, cost = matrix_state(work)
        else:
            work = [row[:] for row in best_matrix]
            counts = best_counts[:]
            loads = best_loads[:]
            cost = perturb(work, counts, loads, best_cost,
                           2 + rng.randrange(6))
        cost = local_improve(work, counts, loads, cost)
        if cost < best_cost:
            best_cost = cost
            best_matrix = [row[:] for row in work]
            best_counts = counts[:]
            best_loads = loads[:]

    STATS.update(nodes=total_nodes, builds=builds, rounds=round_index,
                 sweeps=ls_sweeps, evals=ls_evals, moves=ls_moves,
                 cost=best_cost)
    return {f"N{n}_{d}": best_matrix[n][d] for n in range(N) for d in range(D)}


def write_solution(path, solution):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(solution, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(1)
    N, D, Ns, Ng, m, a, e, T, days, max_shifts, leaves = parse_input(sys.argv[1])
    solution = solve(N, D, Ns, m, a, e, T, days, max_shifts, leaves)
    write_solution(sys.argv[2], solution)
