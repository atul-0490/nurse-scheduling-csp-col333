"""Part A: build a nurse roster that satisfies the hard constraints H1-H9.

The search is a day-by-day CSP: for each day we decide how many surgical (B)
shifts to run, turn the exact coverage requirement into a list of role groups
(B, M, A, E with multiplicities), choose a set of nurses for each group, rest
everybody else, and recurse into the next day.  Building H4 into the day
construction means coverage is never violated and never has to be repaired.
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


def hall_ok(items, taken_mask):
    """Exact feasibility test for one day's role demands.

    ``items`` is a list of ``(demand, candidate_mask)`` pairs, one per role
    group.  Nurses inside a group are interchangeable, so by the deficiency
    form of Hall's theorem an assignment of distinct nurses exists if and only
    if, for *every* subset of groups, the summed demand does not exceed the
    size of the union of their candidate sets.  With at most four groups this
    is 15 cheap bitmask checks, and it is exact - it never rejects a day that
    could actually be staffed.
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

    # Suffix counts for the capacity bounds: days from `day` onwards on which a
    # nurse is not on leave, and how many of those are surgical days (the only
    # days where the 2-unit B shift is possible).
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

    best = None
    nodes = 0
    node_limit = 0
    truncated = False
    deadline = time.time() + max(0.05, min(T * 0.97, T - 0.15))
    rng = random.Random(20260902)
    noise = list(range(N))

    def budget_exceeded():
        """True once this attempt must stop; records that it was cut short.

        The flag is sticky: the clock is only sampled every 256 nodes, so
        without stickiness an expired deadline would abandon a single subtree
        and let the other 255 calls carry on searching.
        """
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

    def reset_state():
        for n in range(N):
            used[n] = 0
            streak[n] = 0
            prev[n] = None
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
            used[nurse] += 2 if shift == "B" else 1
        prev[nurse] = shift
        return old_prev, old_streak

    def undo(nurse, day, shift, old_prev, old_streak):
        A[nurse][day] = None
        if shift != "R":
            used[nurse] -= 2 if shift == "B" else 1
        streak[nurse] = old_streak
        prev[nurse] = old_prev

    def snapshot():
        return {f"N{n}_{d}": A[n][d] for n in range(N) for d in range(D)}

    def role_masks(day):
        """Bitmask of nurses that may legally take each role on `day`.

        One pass, no per-cell function calls, because this runs at every node.
        Encodes H9 (leave), H5 (streak), H8 (K), H6 (after B only R/E),
        H2 (no morning after morning), H3 (no morning after evening) and the
        surgical-nurse/surgical-day restriction on B.
        """
        surgical_day = days[day] == "S"
        mask_b = mask_m = mask_a = mask_e = 0
        bit = 1
        for n in range(N):
            if not on_leave[n][day] and streak[n] < 5 and used[n] < K:
                p = prev[n]
                if p == "B":
                    mask_e |= bit          # H6: a B day may only be followed by R or E
                else:
                    mask_e |= bit
                    mask_a |= bit
                    if p != "M" and p != "E":   # H2 and H3 block morning-type work
                        mask_m |= bit
                        if surgical_day and n < N_s and used[n] + 2 <= K:
                            mask_b |= bit
            bit <<= 1
        return mask_b, mask_m, mask_a, mask_e

    def bounds_ok(day):
        """Safe global lower-bound pruning on the remaining days.

        A day always consumes exactly ``m + a + e`` shift units: B costs two
        units but simultaneously covers one morning and one afternoon, so the
        remaining unit demand is exact rather than an estimate.  Each per-shift
        demand is compared against a strict upper bound on what the nurses can
        still supply, so this can only reject genuinely infeasible states.
        """
        window = D - day
        if window <= 0 or day_units == 0:
            return True
        need_units = window * day_units
        need_m = window * m
        need_a = window * a
        need_e = window * e
        # H5 forces at least floor(window / 6) rest days inside the window.
        max_work = window - window // 6
        # H2 keeps morning-type days non-adjacent, so at most ceil(window / 2).
        morning_cap = (window + 1) // 2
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
            # Extra units beyond one per worked day can only come from B days.
            extra = s_avail[n][day]
            if extra > work:
                extra = work
            units = work + extra
            cap_units += remaining if remaining < units else units
            plain = work if work < remaining else remaining
            cap_a += plain
            cap_e += plain
            cap_m += plain if plain < morning_cap else morning_cap
        if not (cap_units >= need_units and cap_m >= need_m
                and cap_a >= need_a and cap_e >= need_e):
            return False

        # H7 needs one B per remaining surgical day.  A surgical nurse can
        # supply at most floor(remaining / 2) of them (B costs two units), and
        # only on surgical days where they are not on leave.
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

    def b_reserve(day):
        """How many further B shifts the surgical nurses could still afford."""
        total = 0
        for n in range(N_s):
            spare = K - used[n]
            if spare >= 2:
                total += spare // 2
        return total

    def candidate_key(shift, day, guard):
        """Value ordering: balance load first, protect future B shifts second.

        ``used`` comes first because K is almost always the binding resource.
        The handicap protects H7: every remaining surgical day still needs a
        nurse holding two spare units.  Giving an ordinary (one-unit) shift to
        a surgical nurse whose spare capacity is *even* drops
        ``floor(spare / 2)`` by one and therefore destroys one future B slot,
        while an odd spare capacity costs nothing.  So once the reserve gets
        tight we prefer to spend odd-capacity nurses on M/A/E and leave the
        even-capacity ones free to run surgeries.
        """
        ordinary = shift != "B"
        def key(n):
            penalty = 0
            if guard and ordinary and n < N_s:
                spare = K - used[n]
                if spare >= 2 and not spare & 1:
                    penalty = 1
            return (used[n] + penalty, streak[n], noise[n])
        return key

    def place_groups(day, groups, index, taken_mask, suffix_items, guard):
        """Assign nurses to the day's role groups, then recurse to the next day."""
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
        candidates.sort(key=candidate_key(shift, day, guard))
        remaining_items = suffix_items[index + 1]

        for combo in combinations(candidates, need):
            nodes += 1
            if budget_exceeded():
                return False
            next_taken = taken_mask
            for n in combo:
                next_taken |= 1 << n
            # Forward check: can the still-unfilled groups still be staffed?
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
        nonlocal best, nodes
        nodes += 1
        if budget_exceeded():
            return False
        if day == D:
            best = snapshot()
            return True
        if not bounds_ok(day):
            return False

        mask_b, mask_m, mask_a, mask_e = role_masks(day)
        # Only protect the B reserve once it is actually scarce; while it is
        # plentiful the handicap would just distort load balancing.
        need_b = s_days_left[day]
        guard = need_b > 0 and b_reserve(day) < 3 * need_b
        if days[day] == "S":
            # H7: a surgical day needs at least one B.  Smallest count first -
            # B burns two units of K and forces R/E the next day, so extra B
            # shifts only make later days harder.
            low = 1
            high = min(m, a, popcount(mask_b))
        else:
            low = high = 0

        for b in range(low, high + 1):
            groups = [("B", b, mask_b), ("M", m - b, mask_m),
                      ("A", a - b, mask_a), ("E", e, mask_e)]
            groups = [g for g in groups if g[1] > 0]
            # Most-constrained group first (MRV over the four role classes).
            groups.sort(key=lambda g: popcount(g[2]) - g[1])
            items = [(g[1], g[2]) for g in groups]
            if not hall_ok(items, 0):
                continue
            # suffix_items[i] = groups still unfilled after group i-1 is placed.
            suffix_items = [items[i:] for i in range(len(items) + 1)]
            if place_groups(day, groups, 0, 0, suffix_items, guard):
                return True
            if truncated:
                return False
        return False

    # Randomized restarts with a growing node budget.  A single depth-first
    # pass can sink into one hopeless subtree; restarting with different
    # tie-breaking escapes that.  If an attempt finishes without hitting the
    # budget, the instance is provably infeasible and we can stop immediately.
    import os
    node_limit = int(os.environ.get('NL', '200000'))
    growth = int(os.environ.get('GR', '4'))
    attempt = 0
    total_nodes = 0
    while True:
        truncated = False
        nodes = 0
        reset_state()
        solved = search(0)
        total_nodes += nodes
        STATS.update(nodes=total_nodes, attempts=attempt + 1,
                     solved=bool(solved))
        if solved:
            return best if best is not None else {}
        if not truncated:
            return {}
        if time.time() >= deadline:
            return {}
        attempt += 1
        rng.shuffle(noise)
        node_limit *= growth


def write_solution(path, solution):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(solution, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(1)
    N, D, Ns, Ng, m, a, e, T, days, max_shifts, leaves = parse_input(sys.argv[1])
    solution = solve(N, D, Ns, m, a, e, T, days, max_shifts, leaves)
    write_solution(sys.argv[2], solution)
