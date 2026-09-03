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


def groups_ok(items):
    """Exact feasibility test for one day's outstanding role demands.

    ``items`` is a list of ``(demand, candidate_mask)`` pairs, one per role
    group, with unavailable nurses already cleared from the masks.  Nurses
    inside a group are interchangeable, so by the deficiency form of Hall's
    theorem distinct nurses can be found for every group if and only if, for
    *every* subset of groups, the summed demand does not exceed the size of
    the union of their candidate sets.  The test is exact: it never rejects a
    day that could actually be staffed.

    A day has at most four groups (B, M, A, E), so the subsets are unrolled -
    this runs after every single nurse assignment and a generic loop over
    ``1 << count`` bitmasks was measurably slower.  Single-group subsets are
    checked by the caller, which needs those counts anyway.
    """
    count = len(items)
    if count < 2:
        return True
    n0, m0 = items[0]
    n1, m1 = items[1]
    if n0 + n1 > popcount(m0 | m1):
        return False
    if count == 2:
        return True
    n2, m2 = items[2]
    if (n0 + n2 > popcount(m0 | m2) or n1 + n2 > popcount(m1 | m2)
            or n0 + n1 + n2 > popcount(m0 | m1 | m2)):
        return False
    if count == 3:
        return True
    n3, m3 = items[3]
    return not (n0 + n3 > popcount(m0 | m3)
                or n1 + n3 > popcount(m1 | m3)
                or n2 + n3 > popcount(m2 | m3)
                or n0 + n1 + n3 > popcount(m0 | m1 | m3)
                or n0 + n2 + n3 > popcount(m0 | m2 | m3)
                or n1 + n2 + n3 > popcount(m1 | m2 | m3)
                or n0 + n1 + n2 + n3 > popcount(m0 | m1 | m2 | m3))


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

    # Static per-day availability, computed once.  ``free_list[d]`` is every
    # nurse not on leave on day d (H9) and ``surg_mask[d]`` the surgical
    # nurses among them when d is a surgical day - the only B candidates.  The
    # hot role-mask pass then only has to test the *dynamic* state (K, streak,
    # previous shift) instead of re-reading leave and nurse-type data at every
    # search node.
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
        """Bitmask of nurses that may legally take each role on `day`.

        One pass, no per-cell function calls, because this runs at every day
        node.  Leave (H9) and the surgical-nurse/surgical-day restriction on B
        are pre-baked into ``free_list``/``surg_mask``; what is left to test is
        H5 (streak), H8 (K), H6 (after B only R/E), H2 (no morning after a
        morning) and H3 (no morning after an evening).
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
                    if p != "M" and p != "E":   # H2 and H3 block morning work
                        mask_m |= bit
                        if (smask & bit) and used[n] <= k_for_b:
                            mask_b |= bit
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
        # Cheapest test first: total spare K over all nurses, maintained
        # incrementally, so hopeless states are rejected without the O(N)
        # pass below.  Weaker than the per-nurse bound but free.
        if total_capacity - used_total < need_units:
            return False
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

    def b_reserve():
        """How many further B shifts the surgical nurses could still afford."""
        total = 0
        for n in range(N_s):
            spare = K - used[n]
            if spare >= 2:
                total += spare // 2
        return total

    def candidate_key(shift, guard):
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

    def pick_group(pend, taken_mask):
        """Forward check the outstanding groups and pick the tightest one.

        Returns the index of the most-constrained unfilled group, ``-1`` when
        the day is fully staffed, or ``None`` when it can no longer be staffed.
        Slack is recomputed here rather than fixed at the start of the day, so
        MRV reacts to every individual assignment: a group whose candidates
        keep getting consumed becomes the bottleneck and is filled next.
        """
        free = ~taken_mask
        items = []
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
            items.append((need, mask))
        if target < 0:
            return -1
        if not groups_ok(items):
            return None
        return target

    def place_day(day, pend):
        """Staff one day, then recurse into the next.

        Each record in ``pend`` is ``[shift, need, cursor, candidates,
        suffix_masks]``.  Nurses are committed one at a time - instead of
        enumerating every ``C(len(candidates), need)`` tuple for a group - so
        the exact Hall check runs after *each* assignment and a partial choice
        that strands another group is rejected immediately rather than after
        the whole group has been filled.

        A group's members are forced to appear at strictly increasing
        positions in its candidate list, so each *set* of nurses is still
        reached exactly once: the search space is identical to the one
        ``combinations`` enumerated.  ``suffix_masks[cursor]`` is the set of
        candidates still open to the group, which keeps the Hall check exact
        under that restriction.

        The within-day backtracking runs on an explicit stack rather than by
        recursion: there are up to ``m + a + e`` nurses to place per day, so
        recursing per nurse made the interpreter stack depth grow with
        ``D * (m + a + e)`` and overflowed it on long horizons.  Iterating
        keeps it at a couple of frames per day.
        """
        nonlocal nodes
        frames = []
        taken = 0
        target = pick_group(pend, taken)
        # Scanning always resumes at the group's own cursor, never at 0, or
        # the strictly-increasing-position invariant would break and the same
        # set of nurses would be re-enumerated in every order.
        scan = pend[target][2] if target is not None and target >= 0 else 0

        while True:
            if target is None:
                advanced = False             # forward check failed
            elif target < 0:
                # Every role is filled: rest all remaining nurses, recurse,
                # then undo.  The R-application is inlined because it runs for
                # every idle nurse at every completed day and the apply/undo
                # call overhead dominated the search.  Resting only clears the
                # streak (H5) and records the previous shift (H2/H3/H6); it
                # never touches used/used_total, so no budget bookkeeping is
                # needed here.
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
                # `need` increasing positions must still fit from here on.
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
            # Undo the most recent choice and resume that group's scan just
            # past the position that was tried.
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
        # Only protect the B reserve once it is actually scarce; while it is
        # plentiful the handicap would just distort load balancing.
        need_b = s_days_left[day]
        guard = need_b > 0 and b_reserve() < 3 * need_b
        if days[day] == "S":
            # H7: a surgical day needs at least one B.  Smallest count first -
            # B burns two units of K and forces R/E the next day, so extra B
            # shifts only make later days harder.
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
                # suffix[p] = candidates from position p onwards, so the group
                # can be forward checked in O(1) once its cursor has advanced.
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

    # Randomized restarts with a geometrically growing node budget.  A single
    # depth-first pass can sink into a subtree that is doomed by a later day,
    # and because the day-level branching is huge it would grind through
    # millions of same-day variants before ever revising the real culprit.
    # Restarting with different tie-breaking escapes that far more cheaply, so
    # the first budget is only a few dozen root-to-leaf constructions.  The
    # budget still grows without bound, so if an attempt finishes without
    # hitting it the instance is provably infeasible and we stop immediately.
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
