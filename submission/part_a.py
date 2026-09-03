"""Part A: build a nurse roster that meets hard constraints H1 to H9.

We fill the roster one day at a time. For each day we pick how many surgical
B shifts to run, turn the coverage need into role groups, assign nurses to
those groups, rest everyone else, then move on. Coverage is enforced while
building the day, so it never has to be patched later.
"""

import csv
import json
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


def solve(N, D, N_s, m, a, e, T, days, K, leaves):
    on_leave = build_leave_matrix(N, D, leaves)
    day_units = m + a + e

    # From each day onward: free days left, and how many of those are surgical.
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
    used_total = 0
    total_capacity = N * K

    best = None
    nodes = 0
    node_limit = 0
    truncated = False
    deadline = time.time() + max(0.05, min(T * 0.97, T - 0.15))
    rng = random.Random(20260902)
    noise = list(range(N))

    def budget_exceeded():
        """True when this attempt should stop.

        Sticky on purpose: we only check the clock every 256 nodes, so without
        that a timed out subtree could quit while siblings keep searching.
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
        nonlocal used_total
        used_total = 0
        for n in range(N):
            used[n] = 0
            streak[n] = 0
            prev[n] = None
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
            cost = 2 if shift == "B" else 1
            used[nurse] += cost
            used_total += cost
        prev[nurse] = shift
        return old_prev, old_streak

    def undo(nurse, day, shift, old_prev, old_streak):
        nonlocal used_total
        A[nurse][day] = None
        if shift != "R":
            used_total -= 2 if shift == "B" else 1
            used[nurse] -= 2 if shift == "B" else 1
        streak[nurse] = old_streak
        prev[nurse] = old_prev

    def snapshot():
        return {f"N{n}_{d}": A[n][d] for n in range(N) for d in range(D)}

    def role_masks(day):
        """Who can legally take each role on this day.

        Leave and B eligibility are already baked into free_list and surg_mask.
        Here we only check streak, K, and the adjacency rules.
        """
        mask_b = mask_m = mask_a = mask_e = 0
        smask = surg_mask[day]
        k_for_b = K - 2
        for n in free_list[day]:
            if streak[n] < 5 and used[n] < K:
                bit = bit_of[n]
                p = prev[n]
                if p == "B":
                    mask_e |= bit          # H6: after B only R or E
                else:
                    mask_e |= bit
                    mask_a |= bit
                    if p != "M" and p != "E":   # H2/H3: no morning after M or E
                        mask_m |= bit
                        if (smask & bit) and used[n] <= k_for_b:
                            mask_b |= bit
        return mask_b, mask_m, mask_a, mask_e

    def bounds_ok(day):
        """Cheap prune if the remaining days cannot possibly be covered.

        Each day needs exactly m+a+e units. We compare that against what nurses
        can still supply, so we only reject states that are truly impossible.
        """
        window = D - day
        if window <= 0 or day_units == 0:
            return True
        need_units = window * day_units
        # Total spare K first: free and catches hopeless states early.
        if total_capacity - used_total < need_units:
            return False
        need_m = window * m
        need_a = window * a
        need_e = window * e
        # H5 forces at least floor(window/6) rests in the window.
        max_work = window - window // 6
        # H2: mornings cannot be adjacent, so at most ceil(window/2).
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
            # Extra units beyond one per day only come from B.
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

        # H7: one B per remaining surgical day. Each surgical nurse can supply
        # at most floor(remaining/2) of them, and only on free surgical days.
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
        """Prefer lighter load; when B is scarce, protect future surgeries.

        Giving a one unit shift to a surgical nurse with even spare K burns a
        future B slot. Prefer odd spare nurses for ordinary shifts when the
        reserve is tight.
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

    def pick_group(pend, taken_mask):
        """Pick the tightest unfilled group, or fail if one cannot be staffed.

        Returns the group index, negative one if the day is done, or None if
        staffing is already impossible. Slack is recomputed after each pick so
        MRV stays up to date.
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
        We assign nurses one by one so forward checking can kill a bad partial
        choice early. Candidates are taken in increasing order so each set is
        tried once.

        Within day search uses an explicit stack so deep horizons do not blow
        the interpreter recursion limit.
        """
        nonlocal nodes
        frames = []
        taken = 0
        target = pick_group(pend, taken)
        # Always resume from the group's cursor so we do not reshuffle the same set.
        scan = pend[target][2] if target is not None and target >= 0 else 0

        while True:
            if target is None:
                advanced = False             # forward check failed
            elif target < 0:
                # Day is full: rest the rest, recurse, then undo.
                # Rest is inlined; it only clears streak and updates prev.
                rested = []
                for n in range(N):
                    if not (taken >> n) & 1:
                        rested.append((n, prev[n], streak[n]))
                        A[n][day] = "R"
                        prev[n] = "R"
                        streak[n] = 0
                if search(day + 1):
                    return True
                for n, old_prev, old_streak in rested:
                    A[n][day] = None
                    prev[n] = old_prev
                    streak[n] = old_streak
                advanced = False
            else:
                rec = pend[target]
                need = rec[1]
                cands = rec[3]
                # Need this many more slots from here on.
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
        # Only guard the B reserve when it is actually scarce.
        need_b = s_days_left[day]
        guard = need_b > 0 and b_reserve() < 3 * need_b
        if days[day] == "S":
            # H7 needs at least one B. Try small counts first; B is expensive.
            low = 1
            high = min(m, a, popcount(mask_b))
        else:
            low = high = 0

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
                # suffix[p]: candidates from position p onward for O(1) checks.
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

    # Restarts with a growing node budget. One deep dive can get stuck; reshuffling
    # noise escapes cheaper. If an attempt finishes without hitting the limit, the
    # instance is infeasible and we stop.
    pass_cost = (D + 1) * (day_units + 2) + 8
    node_limit = max(500, 40 * pass_cost)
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
        node_limit *= 3


def write_solution(path, solution):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(solution, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(1)
    N, D, Ns, Ng, m, a, e, T, days, max_shifts, leaves = parse_input(sys.argv[1])
    solution = solve(N, D, Ns, m, a, e, T, days, max_shifts, leaves)
    write_solution(sys.argv[2], solution)
