"""Part B: a valid roster (H1 to H9) that also balances each nurse's shift mix.

First build a feasible roster with the Part A day by day search, ranking
candidates by the exact soft cost of each shift. Then hill climb with
coverage preserving moves. Keep perturbing the best roster and redescending
until time runs out, with occasional full rebuilds for diversity.
"""

import csv
import json
import math
import random
import sys
import time

if hasattr(int, "bit_count"):
    def popcount(value):
        return value.bit_count()
else:  # pragma: no cover  Python before 3.10
    def popcount(value):
        return bin(value).count("1")


# Filled when solve() returns. Not printed here; a local harness reads them.
STATS = {}

# How each shift contributes (morning, afternoon, evening). B covers M and A.
SHIFT_COUNTS = {"M": (1, 0, 0), "A": (0, 1, 0), "E": (0, 0, 1),
                "B": (1, 1, 0), "R": (0, 0, 0)}
# Units charged against K (H8).
SHIFT_UNITS = {"M": 1, "A": 1, "E": 1, "B": 2, "R": 0}

# Unordered pairs of working shift types for same day swaps.
TYPE_PAIRS = (("M", "A"), ("M", "E"), ("M", "B"),
              ("A", "E"), ("A", "B"), ("E", "B"))

# How many candidates each local search ranking keeps. Tuned: 6 is worse, 12
# gains nothing over 8.
POOL = 8

# Perturbation rounds without improvement before we rebuild. Tuned against
# 25, 40, 80, 120; 60 unlocked two instances the longer ones never escaped.
REBUILD_AFTER = 60

# Cap on consecutive fruitless rebuilds. Backs up the objective floor stop for
# instances where that bound is not reachable. Tuned against 6, 12 and 50.
MAX_BARREN_RESTARTS = 25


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
    """One nurse's share of the objective.

    After plugging mu = (cm+ca+ce)/3 into the variance form, this is what is
    left. Zero exactly when the three counts match.
    """
    total = cm + ca + ce
    return 3 * (cm * cm + ca * ca + ce * ce) - total * total


def objective_floor(N, D, m, a, e, K):
    """Lower bound on any valid roster's objective.

    Drop leave, adjacency and integrality; keep only daily coverage and K.
    With p = cm minus ca and q = ca minus ce, cost becomes 2*(p^2 + p*q + q^2).
    Column sums fix P = D*(m minus a) and Q = D*(a minus e), so three bounds
    follow:

    * the norm bound: cost >= 2*max(|P|, |Q|, |P+Q|)
    * Jensen: cost >= 2*(P^2 + P*Q + Q^2)/N
    * load over 3*(K//3) forces at least cost 2 per overloaded nurse

    Take the max of those (still admissible). Costs are even, so round up to
    even. Hitting this value means we can stop early.
    """
    if N <= 0 or D <= 0:
        return 0
    P = D * (m - a)
    Q = D * (a - e)
    steps = max(abs(P), abs(Q), abs(P + Q))
    spread = -(-(P * P + P * Q + Q * Q) // N)      # ceil division
    floor = max(steps, spread)

    balanced_load = 3 * (K // 3)
    if K > balanced_load:
        excess = D * (m + a + e) - N * balanced_load
        if excess > 0:
            # Anyone over the balanced ceiling costs at least 2.
            floor = max(floor, -(-excess // (K - balanced_load)))
    return 2 * floor


def best_ranked_pair(left, right, legal, limit):
    """Best improving legal pair from two ranked candidate lists.

    Same day moves touch two nurses and the objective splits per nurse, so
    delta is just the sum of the two terms. Both lists are sorted ascending,
    so we can stop once the sum cannot beat limit. The first legal partner on
    the right is also the best one for that left candidate.

    Returns ((delta, l, r) or None, how many legality tests ran).
    """
    if not left or not right:
        return None, 0
    found = None
    tests = 0
    smallest = right[0][0]
    for g1, l in left:
        if g1 + smallest >= limit:
            break            # sorted: later left entries cannot help
        for g2, r in right:
            delta = g1 + g2
            if delta >= limit:
                break
            tests += 1
            if legal(l, r):
                found = (delta, l, r)
                limit = delta
                break
    return found, tests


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

    # Who is free each day, and which surgical nurses can take B that day.
    bit_of = [1 << n for n in range(N)]
    free_list = []
    surg_mask = []
    for d in range(D):
        surgical_day = days[d] == "S"
        free = []
        smask = 0
        for n in range(N):
            if not on_leave[n][d]:
                free.append(n)
                if surgical_day and n < N_s:
                    smask |= bit_of[n]
        free_list.append(free)
        surg_mask.append(smask)

    A = [[None] * D for _ in range(N)]
    used = [0] * N
    streak = [0] * N
    prev = [None] * N
    cm = [0] * N
    ca = [0] * N
    ce = [0] * N
    used_total = 0
    total_capacity = N * K

    found = None
    nodes = 0
    node_limit = 0
    truncated = False
    soft_first = False
    # Stop once we hit this bound; nothing valid can beat it.
    target = objective_floor(N, D, m, a, e, K)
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
        """Sticky stop: clock is only sampled every 256 nodes."""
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

    # Construction (same day by day CSP as Part A).

    def reset_state():
        nonlocal used_total
        used_total = 0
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
        nonlocal used_total
        A[nurse][day] = shift
        old_prev = prev[nurse]
        old_streak = streak[nurse]
        if shift == "R":
            streak[nurse] = 0
        else:
            streak[nurse] = old_streak + 1
            if shift == "B":
                used[nurse] += 2
                used_total += 2
                cm[nurse] += 1
                ca[nurse] += 1
            else:
                used[nurse] += 1
                used_total += 1
                if shift == "M":
                    cm[nurse] += 1
                elif shift == "A":
                    ca[nurse] += 1
                else:
                    ce[nurse] += 1
        prev[nurse] = shift
        return old_prev, old_streak

    def undo(nurse, day, shift, old_prev, old_streak):
        nonlocal used_total
        A[nurse][day] = None
        if shift != "R":
            if shift == "B":
                used[nurse] -= 2
                used_total -= 2
                cm[nurse] -= 1
                ca[nurse] -= 1
            else:
                used[nurse] -= 1
                used_total -= 1
                if shift == "M":
                    cm[nurse] -= 1
                elif shift == "A":
                    ca[nurse] -= 1
                else:
                    ce[nurse] -= 1
        streak[nurse] = old_streak
        prev[nurse] = old_prev

    def role_masks(day):
        """Who can legally take each role on this day.

        Leave and B eligibility are already in free_list and surg_mask. Here we
        only check streak, K, and the adjacency rules.
        """
        mask_b = mask_m = mask_a = mask_e = 0
        smask = surg_mask[day]
        k_for_b = K - 2
        for n in free_list[day]:
            if streak[n] < 5 and used[n] < K:
                bit = bit_of[n]
                p = prev[n]
                if p == "B":
                    mask_e |= bit
                else:
                    mask_e |= bit
                    mask_a |= bit
                    if p != "M" and p != "E":
                        mask_m |= bit
                        if (smask & bit) and used[n] <= k_for_b:
                            mask_b |= bit
        return mask_b, mask_m, mask_a, mask_e

    def bounds_ok(day):
        """Cheap prune if the remaining days cannot possibly be covered.

        Each day needs exactly m+a+e units. We only reject truly impossible states.
        """
        window = D - day
        if window <= 0 or day_units == 0:
            return True
        need_units = window * day_units
        # Total spare K first: free and catches hopeless states early.
        if total_capacity - used_total < need_units:
            return False
        max_work = window - window // 6      # H5: at least floor(window/6) rests
        morning_cap = (window + 1) // 2      # H2: mornings are not adjacent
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
            extra = s_avail[n][day]          # only B days give more than one unit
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

        # H7: one B per remaining surgical day.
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
        """How many more B shifts surgical nurses could still afford."""
        total = 0
        for n in range(N_s):
            spare = K - used[n]
            if spare >= 2:
                total += spare // 2
        return total

    def candidate_key(shift, guard):
        """Order candidates for construction.

        Load protects feasibility; soft cost drives quality. When B is scarce,
        avoid burning even spare K on ordinary shifts. soft_first flips the
        two leading keys on later restarts.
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

    def pick_group(pend, taken_mask):
        """Pick the tightest unfilled group, or fail if one cannot be staffed.

        Returns the group index, negative one if the day is done, or None if
        staffing is already impossible.
        """
        free = ~taken_mask
        target = -1
        best_slack = 0
        for i, rec in enumerate(pend):
            need = rec[1]
            if not need:
                continue
            mask = rec[4][rec[2]] & free
            slack = popcount(mask) - need
            if slack < 0:
                return None
            if target < 0 or slack < best_slack:
                target = i
                best_slack = slack
        if target < 0:
            return -1
        return target

    def place_day(day, pend):
        """Fill one day, then recurse to the next.

        Each pend record is [shift, need, cursor, candidates, suffix_masks].
        Assign one nurse at a time so forward checking can kill bad partials
        early. Candidates stay in increasing order so each set is tried once.

        Explicit stack for within day search so deep horizons do not blow the
        recursion limit.
        """
        nonlocal nodes
        frames = []
        taken = 0
        target = pick_group(pend, taken)
        # Always resume from the group's cursor so we do not reshuffle the same set.
        scan = pend[target][2] if target is not None and target >= 0 else 0

        while True:
            if target is None:
                advanced = False
            elif target < 0:
                rested = []
                for n in range(N):
                    if not (taken >> n) & 1:
                        rested.append((n, apply(n, day, "R")))
                if search(day + 1):
                    return True
                for n, old in rested:
                    undo(n, day, "R", *old)
                advanced = False
            else:
                rec = pend[target]
                need = rec[1]
                cands = rec[3]
                stop = len(cands) - need + 1
                advanced = False
                p = scan
                while p < stop:
                    n = cands[p]
                    if not (taken >> n) & 1:
                        nodes += 1
                        if budget_exceeded():
                            for g, nd, cur, _, nn, old in reversed(frames):
                                undo(nn, day, pend[g][0], *old)
                                pend[g][1] = nd
                                pend[g][2] = cur
                            return False
                        old = apply(n, day, rec[0])
                        frames.append((target, need, rec[2], p, n, old))
                        rec[1] = need - 1
                        rec[2] = p + 1
                        taken |= bit_of[n]
                        advanced = True
                        break
                    p += 1

            if advanced:
                target = pick_group(pend, taken)
                scan = (pend[target][2]
                        if target is not None and target >= 0 else 0)
                continue

            if not frames:
                return False
            # Undo last pick and resume scanning just past it.
            target, need, cursor, p, n, old = frames.pop()
            rec = pend[target]
            undo(n, day, rec[0], *old)
            rec[1] = need
            rec[2] = cursor
            taken &= ~bit_of[n]
            scan = p + 1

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

        # Feasibility first: try the smallest B count. Extra B often helps the
        # objective later via merge/split, without risking H7 or K here.
        for b in range(low, high + 1):
            pend = []
            for shift, need, mask in (("B", b, mask_b), ("M", m - b, mask_m),
                                      ("A", a - b, mask_a), ("E", e, mask_e)):
                if need <= 0:
                    continue
                if popcount(mask) < need:
                    pend = None
                    break
                cands = [n for n in range(N) if (mask >> n) & 1]
                cands.sort(key=candidate_key(shift, guard))
                suffix = [0] * (len(cands) + 1)
                acc = 0
                for i in range(len(cands) - 1, -1, -1):
                    acc |= bit_of[cands[i]]
                    suffix[i] = acc
                pend.append([shift, need, 0, cands, suffix])
            if pend is None:
                continue
            if place_day(day, pend):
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

    # Local search. All neighbourhoods keep daily coverage, so H4 stays ok.
    # Swap and handoff keep the same shift multiset (H7 automatic). Merge and
    # split change the B count, so they check H7 themselves.

    def adjacency_ok(row, day, shift):
        """H2, H3 and H6 for placing shift at day in this row."""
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
        """H5: no six day all work window through this day."""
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
        """Objective change from swapping two working nurses' shifts."""
        m1, a1, e1 = SHIFT_COUNTS[s1]
        m2, a2, e2 = SHIFT_COUNTS[s2]
        c1 = counts[n1]
        c2 = counts[n2]
        return (nurse_cost(c1[0] - m1 + m2, c1[1] - a1 + a2, c1[2] - e1 + e2)
                + nurse_cost(c2[0] - m2 + m1, c2[1] - a2 + a1, c2[2] - e2 + e1)
                - nurse_cost(*c1) - nurse_cost(*c2))

    def swap_legal(M, loads, day, n1, s1, n2, s2):
        """Both already work today, so H5 and H9 cannot break here."""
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
        """Objective change from moving shift from a worker to a rester."""
        dm, da, de = SHIFT_COUNTS[shift]
        c1 = counts[n1]
        c2 = counts[n2]
        return (nurse_cost(c1[0] - dm, c1[1] - da, c1[2] - de)
                + nurse_cost(c2[0] + dm, c2[1] + da, c2[2] + de)
                - nurse_cost(*c1) - nurse_cost(*c2))

    def handoff_legal(M, loads, day, n2, shift):
        """Receiver must be free and keep a rest in every window."""
        if on_leave[n2][day]:
            return False
        if shift == "B" and n2 >= N_s:
            return False
        if loads[n2] + SHIFT_UNITS[shift] > K:
            return False
        row = M[n2]
        if not adjacency_ok(row, day, shift):
            return False
        row[day] = shift                 # try it for the H5 check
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

    # Merge / split: only moves that change a day's B count.
    # An (M, A) pair and a single B cover the same H4 slots. Merge frees a
    # nurse (usually a big soft win); split is the inverse. Plain swaps cannot
    # reach these.

    def merge_delta(counts, n1, s1, n2, s2):
        """Cost change when n1 takes B alone and n2 rests."""
        c1 = counts[n1]
        c2 = counts[n2]
        m1, a1, e1 = SHIFT_COUNTS[s1]
        m2, a2, e2 = SHIFT_COUNTS[s2]
        return (nurse_cost(c1[0] - m1 + 1, c1[1] - a1 + 1, c1[2] - e1)
                + nurse_cost(c2[0] - m2, c2[1] - a2, c2[2] - e2)
                - nurse_cost(*c1) - nurse_cost(*c2))

    def merge_legal(M, loads, day, n1, n2):
        """n1 must be able to run surgery today and afford one extra unit.

        n2 only loses work. n1 goes from one unit to B, so H8 and H6 matter.
        """
        if not surg_mask[day] & bit_of[n1]:
            return False
        if loads[n1] >= K:
            return False
        return adjacency_ok(M[n1], day, "B")

    def merge_commit(M, counts, loads, day, n1, s1, n2, s2):
        m1, a1, e1 = SHIFT_COUNTS[s1]
        m2, a2, e2 = SHIFT_COUNTS[s2]
        c1 = counts[n1]
        c2 = counts[n2]
        counts[n1] = (c1[0] - m1 + 1, c1[1] - a1 + 1, c1[2] - e1)
        counts[n2] = (c2[0] - m2, c2[1] - a2, c2[2] - e2)
        loads[n1] += 1
        loads[n2] -= SHIFT_UNITS[s2]
        M[n1][day] = "B"
        M[n2][day] = "R"

    def split_delta(counts, n1, s1, n2, s2):
        """Cost change when n1's B becomes s1 and resting n2 takes s2."""
        c1 = counts[n1]
        c2 = counts[n2]
        m1, a1, e1 = SHIFT_COUNTS[s1]
        m2, a2, e2 = SHIFT_COUNTS[s2]
        return (nurse_cost(c1[0] - 1 + m1, c1[1] - 1 + a1, c1[2] + e1)
                + nurse_cost(c2[0] + m2, c2[1] + a2, c2[2] + e2)
                - nurse_cost(*c1) - nurse_cost(*c2))

    def split_legal(M, loads, day, n1, s1, n2, s2):
        """n1 drops to a one unit shift; n2 picks up the other half."""
        if not adjacency_ok(M[n1], day, s1):
            return False
        if on_leave[n2][day] or loads[n2] + 1 > K:
            return False
        row = M[n2]
        if not adjacency_ok(row, day, s2):
            return False
        row[day] = s2                    # try it for the H5 check
        ok = rest_window_ok(row, day)
        row[day] = "R"
        return ok

    def split_commit(M, counts, loads, day, n1, s1, n2, s2):
        m1, a1, e1 = SHIFT_COUNTS[s1]
        m2, a2, e2 = SHIFT_COUNTS[s2]
        c1 = counts[n1]
        c2 = counts[n2]
        counts[n1] = (c1[0] - 1 + m1, c1[1] - 1 + a1, c1[2] + e1)
        counts[n2] = (c2[0] + m2, c2[1] + a2, c2[2] + e2)
        loads[n1] -= 1
        loads[n2] += 1
        M[n1][day] = s1
        M[n2][day] = s2

    def local_improve(M, counts, loads, cost):
        """Descend with same day neighbourhoods until stuck.

        Check the O(1) delta first; only legality test improving moves. All
        three neighbourhoods use ranked pools rather than full pair scans.
        """
        nonlocal ls_evals, ls_moves, ls_sweeps
        evals = moves = sweeps = 0

        def rank_move(group, s_from, s_to):
            """Rank nurses by the exact cost of trading s_from for s_to.

            Either side may be R. Keep only the POOL best for the pair scan.
            """
            dm1, da1, de1 = SHIFT_COUNTS[s_from]
            dm2, da2, de2 = SHIFT_COUNTS[s_to]
            dm = dm2 - dm1
            da = da2 - da1
            de = de2 - de1
            out = []
            for n in group:
                c = counts[n]
                out.append((nurse_cost(c[0] + dm, c[1] + da, c[2] + de)
                            - nurse_cost(*c), n))
            out.sort()
            del out[POOL:]
            return out

        cur = cost
        improved = True
        while improved and cur > target and not timed_out():
            improved = False
            sweeps += 1
            for day in range(D):
                if cur <= target or timed_out():
                    break
                workers = [n for n in range(N) if M[n][day] != "R"]

                # Swaps. Delta splits per nurse, so rank each type pair and stop
                # early. On tiny days a full scan is cheaper than building ranks,
                # so we only rank once there are more workers than POOL.
                if len(workers) > POOL:
                    while True:
                        holders = {}
                        for n in workers:
                            s = M[n][day]
                            if s != "R":
                                holders.setdefault(s, []).append(n)
                        ranked = {}
                        for s1 in holders:
                            for s2 in holders:
                                if s1 != s2:
                                    ranked[(s1, s2)] = rank_move(
                                        holders[s1], s1, s2)

                        pick = None
                        limit = 0
                        for s1, s2 in TYPE_PAIRS:
                            left = ranked.get((s1, s2))
                            if not left:
                                continue

                            def legal(n1, n2, s1=s1, s2=s2):
                                return swap_legal(M, loads, day, n1, s1,
                                                  n2, s2)

                            hit, tests = best_ranked_pair(
                                left, ranked[(s2, s1)], legal, limit)
                            evals += tests
                            if hit is not None:
                                limit = hit[0]
                                pick = (hit[0], hit[1], s1, hit[2], s2)
                        if pick is None:
                            break
                        delta, n1, s1, n2, s2 = pick
                        swap_commit(M, counts, loads, day, n1, s1, n2, s2)
                        cur += delta
                        moves += 1
                        improved = True
                        if cur <= target or timed_out():
                            break    # rankings are stale
                else:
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
                            swap_commit(M, counts, loads, day, n1, s1,
                                        n2, s2)
                            cur += delta
                            moves += 1
                            improved = True
                if cur <= target:
                    ls_evals += evals
                    ls_moves += moves
                    ls_sweeps += sweeps
                    return cur

                # Handoffs. Rank resters once per shift type so each giver can
                # stop at the first receiver that cannot cover the loss.
                while True:
                    ranked = {}
                    for n2 in range(N):
                        if M[n2][day] != "R":
                            continue
                        c2 = counts[n2]
                        base2 = nurse_cost(*c2)
                        for s, (dm, da, de) in SHIFT_COUNTS.items():
                            if s == "R":
                                continue
                            bucket = ranked.get(s)
                            if bucket is None:
                                bucket = ranked[s] = []
                            bucket.append(
                                (nurse_cost(c2[0] + dm, c2[1] + da,
                                            c2[2] + de) - base2, n2))
                    for bucket in ranked.values():
                        bucket.sort()
                        del bucket[POOL:]

                    applied = False
                    for n1 in workers:
                        shift = M[n1][day]
                        if shift == "R":
                            continue
                        c1 = counts[n1]
                        dm, da, de = SHIFT_COUNTS[shift]
                        lose = (nurse_cost(c1[0] - dm, c1[1] - da,
                                           c1[2] - de) - nurse_cost(*c1))
                        for gain, n2 in ranked.get(shift, ()):
                            delta = lose + gain
                            if delta >= 0:
                                break        # sorted: later ones cannot help
                            evals += 1
                            if not handoff_legal(M, loads, day, n2, shift):
                                continue
                            handoff_commit(M, counts, loads, day, n1, n2,
                                           shift)
                            cur += delta
                            moves += 1
                            improved = True
                            applied = True
                            break
                        if applied:
                            break            # rankings are stale
                    if not applied or cur <= target or timed_out():
                        break
                if cur <= target:
                    ls_evals += evals
                    ls_moves += moves
                    ls_sweeps += sweeps
                    return cur

                if not surg_mask[day]:
                    continue                 # no B possible
                # Merge and split. Keep the best improvement; rebuild holder
                # lists after each commit. Merge is a small m*a scan. Split
                # ranks the rester side so it stays cheap.
                while True:
                    delta = 0
                    kind = None
                    hold_m = []
                    hold_a = []
                    hold_b = []
                    resters = []
                    for n in range(N):
                        s = M[n][day]
                        if s == "M":
                            hold_m.append(n)
                        elif s == "A":
                            hold_a.append(n)
                        elif s == "B":
                            hold_b.append(n)
                        elif s == "R":
                            resters.append(n)

                    # Merge: one of the pair runs surgery, the other rests.
                    for n1 in hold_m:
                        for n2 in hold_a:
                            for x, sx, y, sy in ((n1, "M", n2, "A"),
                                                 (n2, "A", n1, "M")):
                                evals += 1
                                d = merge_delta(counts, x, sx, y, sy)
                                if d >= delta:
                                    continue
                                if not merge_legal(M, loads, day, x, y):
                                    continue
                                delta, kind = d, (x, sx, y, sy, True)

                    # Split only while a second B still keeps H7.
                    if len(hold_b) > 1:
                        for sx, sy in (("M", "A"), ("A", "M")):
                            def split_ok(x, y, sx=sx, sy=sy):
                                return split_legal(M, loads, day, x, sx,
                                                   y, sy)

                            hit, tests = best_ranked_pair(
                                rank_move(hold_b, "B", sx),
                                rank_move(resters, "R", sy),
                                split_ok, delta)
                            evals += tests
                            if hit is not None:
                                delta = hit[0]
                                kind = (hit[1], sx, hit[2], sy, False)
                    if kind is None:
                        break
                    x, sx, y, sy, is_merge = kind
                    if is_merge:
                        merge_commit(M, counts, loads, day, x, sx, y, sy)
                    else:
                        split_commit(M, counts, loads, day, x, sx, y, sy)
                    cur += delta
                    moves += 1
                    improved = True
                    if cur <= target or timed_out():
                        break
                if cur <= target:
                    ls_evals += evals
                    ls_moves += moves
                    ls_sweeps += sweeps
                    return cur

        ls_evals += evals
        ls_moves += moves
        ls_sweeps += sweeps
        return cur

    def perturb(M, counts, loads, cost, strength):
        """Kick the roster with random legal swaps.

        Prefer flat moves over uphill ones. Plateaus are huge, so sideways
        drift lands in a different basin; a random kick usually gets undone
        on the next descent. Occasional uphill swaps escape a closed plateau.
        """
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
            delta = swap_delta(counts, n1, s1, n2, s2)
            if delta > 0 and rng.randrange(4):
                continue
            if not swap_legal(M, loads, day, n1, s1, n2, s2):
                continue
            cur += delta
            swap_commit(M, counts, loads, day, n1, s1, n2, s2)
            applied += 1
        return cur

    def anneal_kick(M, counts, loads, cost, temp, steps):
        """Short simulated annealing burst on the incumbent (AIMA 4.1).

        Perturb alone cannot climb a rim taller than one move. Accept uphill
        swaps or handoffs with Metropolis, cool across the burst, then let
        the caller descend again.
        """
        if D == 0:
            return cost
        # Cache who works each day; only handoffs change that.
        day_workers = []
        day_resters = []
        for day in range(D):
            working = []
            resting = []
            for n in range(N):
                if M[n][day] == "R":
                    resting.append(n)
                else:
                    working.append(n)
            day_workers.append(working)
            day_resters.append(resting)

        cur = cost
        cooling = 0.997
        for step in range(steps):
            if cur <= target:
                break
            if not (step & 255) and timed_out():
                break
            day = rng.randrange(D)
            working = day_workers[day]
            count = len(working)
            if not count:
                temp *= cooling
                continue
            if count >= 2 and rng.randrange(3):
                n1 = working[rng.randrange(count)]
                n2 = working[rng.randrange(count)]
                s1 = M[n1][day]
                s2 = M[n2][day]
                if n1 != n2 and s1 != s2:
                    delta = swap_delta(counts, n1, s1, n2, s2)
                    if ((delta <= 0 or rng.random() < math.exp(-delta / temp))
                            and swap_legal(M, loads, day, n1, s1, n2, s2)):
                        swap_commit(M, counts, loads, day, n1, s1, n2, s2)
                        cur += delta
            else:
                resting = day_resters[day]
                if resting:
                    n1 = working[rng.randrange(count)]
                    shift = M[n1][day]
                    slot = rng.randrange(len(resting))
                    n2 = resting[slot]
                    delta = handoff_delta(counts, n1, n2, shift)
                    if ((delta <= 0 or rng.random() < math.exp(-delta / temp))
                            and handoff_legal(M, loads, day, n2, shift)):
                        handoff_commit(M, counts, loads, day, n1, n2, shift)
                        cur += delta
                        resting[slot] = n1
                        working[working.index(n1)] = n2
            temp *= cooling
            if temp < 0.05:
                temp = 0.05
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

    # Driver

    # Restarts with a growing node budget. If an attempt finishes inside the
    # limit, the instance is infeasible.
    pass_cost = (D + 1) * (day_units + 2) + 8
    build_limit = max(500, 40 * pass_cost)
    roster = construct(build_limit)
    if roster is None:
        if not truncated:
            return {}                    # search space exhausted: infeasible
        limit = build_limit
        while roster is None and not timed_out():
            limit *= 3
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

    # Iterated local search. Prefer perturbing the incumbent; rebuild only
    # once perturbation stops helping. Fixed seed for reproducibility.
    soft_first = True
    round_index = 0
    stagnation = 0
    barren = 0
    rebuild_after = REBUILD_AFTER
    while best_cost > target and barren < MAX_BARREN_RESTARTS and not timed_out():
        round_index += 1
        if stagnation >= rebuild_after:
            # Fresh roster with flipped construction priority.
            rng.shuffle(noise)
            soft_first = not soft_first
            stagnation = 0
            barren += 1
            fresh = construct(build_limit)
            if fresh is None:
                continue
            work = fresh
            counts, loads, cost = matrix_state(work)
        else:
            work = [row[:] for row in best_matrix]
            counts = best_counts[:]
            loads = best_loads[:]
            if stagnation < 10:
                # Still making progress: light random kick, then descend.
                cost = perturb(work, counts, loads, best_cost,
                               2 + rng.randrange(3))
            else:
                # Stuck: anneal so we can climb out of the basin.
                temp = 1.5 if stagnation < 40 else 3.0
                cost = anneal_kick(work, counts, loads, best_cost, temp,
                                   max(40, 6 * (N + D)))
        cost = local_improve(work, counts, loads, cost)
        if cost < best_cost:
            best_cost = cost
            best_matrix = [row[:] for row in work]
            best_counts = counts[:]
            best_loads = loads[:]
            stagnation = 0
            barren = 0          # progress again
        else:
            stagnation += 1

    STATS.update(nodes=total_nodes, builds=builds, rounds=round_index,
                 sweeps=ls_sweeps, evals=ls_evals, moves=ls_moves,
                 cost=best_cost, floor=target)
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
