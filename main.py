#!/usr/bin/env python3
"""Exact 0/1 knapsack solver for the "0/1 Knapsack Blitz" bounty.

Reads a batch of cases from /input/<id>.in (the only file in /input) and
writes one answer line per case to /output/<id>.out.  Standard input is
closed and standard output is not read, so everything goes through files.

For local testing the paths can be given on the command line:
    python3 main.py [input_file [output_file]]

Every case is guaranteed to meet at least one of four bounds (n counts the
usable items, i.e. weight <= W and value > 0):

  (1) n * W            <= 2,000,000   -> DP over capacities
  (2) n * total value <= 2,000,000   -> DP over values
  (3) n <= 30                        -> meet in the middle
  (4) total weight <= W              -> take everything

The solver picks, per case, whichever applicable method is estimated
cheapest, so a case is never solved with a method that is slow for it.
For the small-n cases (bound 3) it first tries a sparse DP over the
Pareto frontier of (weight, value) pairs: on the usual random data that
frontier stays tiny (a hundred or two pairs for n = 30) and the case is
solved in about a millisecond, far faster than meet in the middle.  If
the frontier ever grows past a cap (data whose values track the weights
closely can make it explode) the attempt is abandoned after a few
milliseconds and meet in the middle takes over, so the worst case is
still the meet-in-the-middle time.

Speed notes (all hot loops are C-level where possible):
  * Input is parsed with map(int, data.split()).
  * Both DPs update a whole slice per item with a list comprehension
        dp[w:] = [a if a >= b + v else b + v for a, b in zip(dp[w:], dp)]
    The slice copy on the right hand side is the array as it was before
    this item, which is exactly what 0/1 (use each item once) needs.
    Measured on this machine: about 21M capacity cells/s and 10M value
    cells/s, roughly 2.5x faster than a map(max, ...) formulation and
    faster than a plain Python loop.
  * Meet in the middle generates subsets with list comprehensions,
    prunes dominated (weight, value) pairs after a C sort, and answers
    the other half with bisect (C).
  * Value-0 items can never help and items heavier than W can never be
    used, so both are dropped up front.
  * When many items share a small capacity, only the best floor(W / w)
    items of each weight w can ever be used together, so the rest are
    dropped before the capacity DP runs.
"""

import os
import sys
from bisect import bisect_right

# ---------------------------------------------------------------------------
# Method cost model (cells / subsets per second, calibrated by benchmarking).
# These only steer the choice between methods; every method is exact.
# ---------------------------------------------------------------------------
_CAP_RATE = 20_000_000.0    # capacity-DP cells per second
_VAL_RATE = 10_000_000.0    # value-DP cells per second

# Hard caps that keep the DP arrays inside the 1024 MB sandbox.
_MAX_DP_LEN = 3_000_000
_MAX_DP_CELLS = 6_000_000
_MAX_MITM_N = 34

# Sparse (Pareto) DP: abort and fall back to meet in the middle once the
# frontier passes this many pairs.  Only tried for small-n cases whose
# cheapest DP would cost more than this many seconds.
_PARETO_CAP = 2048
_PARETO_TRY_S = 0.008


def _prune_weight_classes(items, W):
    """Keep, per weight w, only the best floor(W / w) values.

    At most floor(W / w) items of weight w fit in the knapsack together, so
    in an optimal solution a dropped item can always be swapped for a kept
    one of the same weight with at least its value.
    """
    by_w = {}
    for w, v in items:
        lst = by_w.get(w)
        if lst is None:
            by_w[w] = [v]
        else:
            lst.append(v)
    out = []
    for w, vs in by_w.items():
        k = W // w
        if len(vs) > k:
            vs.sort(reverse=True)
            del vs[k:]
        out.extend((w, v) for v in vs)
    return out


def _dp_capacity(items, W):
    """DP over capacities: dp[c] = best value with total weight at most c.

    dp[c] = max(dp[c], dp[c - w] + v) for every item, applied to the whole
    slice at once.  The right hand side reads the array as it was before
    this item, so each item is used at most once.
    """
    if len(items) > W:
        items = _prune_weight_classes(items, W)
    dp = [0] * (W + 1)
    for w, v in items:
        dp[w:] = [a if a >= b + v else b + v for a, b in zip(dp[w:], dp)]
    return dp[W]


def _dp_value(items, W, total_w):
    """DP over values: dp[v] = least weight achieving total value v.

    dp[v] = min(dp[v], dp[v - val] + w) for every item, again slice-wide.
    The answer is the largest value whose least weight fits in W.
    """
    total_v = 0
    for _, v in items:
        total_v += v
    inf = total_w + 1
    dp = [inf] * (total_v + 1)
    dp[0] = 0
    for w, v in items:
        dp[v:] = [a if a <= b + w else b + w for a, b in zip(dp[v:], dp)]
    ans = total_v
    while dp[ans] > W:
        ans -= 1
    return ans


def _pareto_capped(items, W, cap=_PARETO_CAP):
    """Sparse DP over nondominated (weight, value) pairs.

    Keeps only the pairs no other pair beats (lighter or equal weight and
    at least as much value).  Returns the optimum, or None if the frontier
    grows past `cap` pairs (the caller then falls back to a method whose
    time does not depend on the frontier).  With cap=None it never aborts.
    """
    frontier = [(0, 0)]
    for w, v in items:
        merged = frontier + [(fw + w, fv + v) for fw, fv in frontier
                             if fw + w <= W]
        merged.sort()
        pruned = []
        best = -1
        for fw, fv in merged:
            if fv > best:
                if pruned and pruned[-1][0] == fw:
                    pruned[-1] = (fw, fv)
                else:
                    pruned.append((fw, fv))
                best = fv
        frontier = pruned
        if cap is not None and len(frontier) > cap:
            return None
    return frontier[-1][1] if frontier else 0


def _mitm(items, W):
    """Meet in the middle: split the items, enumerate both halves, prune.

    The left half's subsets are sorted by weight and reduced to the
    Pareto frontier (strictly increasing values); each right-half subset
    then looks up the best compatible left subset with bisect_right, which
    includes a pair that fills W exactly.
    """
    n = len(items)
    half = n // 2
    left = items[:half]
    right = items[half:]

    subs = [(0, 0)]
    for w, v in left:
        subs += [(sw + w, sv + v) for sw, sv in subs if sw + w <= W]
    subs.sort()
    ws = []
    vs = []
    best = -1
    for sw, sv in subs:
        if sv > best:
            if ws and ws[-1] == sw:
                # Same weight as the previous kept pair, higher value:
                # the previous one is dominated, replace it.
                vs[-1] = sv
            else:
                ws.append(sw)
                vs.append(sv)
            best = sv

    ans = 0
    subs_r = [(0, 0)]
    for w, v in right:
        subs_r += [(sw + w, sv + v) for sw, sv in subs_r if sw + w <= W]
    for sw, sv in subs_r:
        i = bisect_right(ws, W - sw) - 1
        if i >= 0:
            tot = sv + vs[i]
            if tot > ans:
                ans = tot
    return ans


def solve_case(items, W):
    """Exact optimum for one case.  items is a list of (weight, value)."""
    if W <= 0:
        return 0
    usable = []
    total_w = 0
    total_v = 0
    for w, v in items:
        if w <= W and v > 0:
            usable.append((w, v))
            total_w += w
            total_v += v
    n = len(usable)
    if n == 0:
        return 0
    if total_w <= W:
        return total_v

    # Estimate the cost of each applicable DP method.
    cap_cost = None
    val_cost = None
    if W <= _MAX_DP_LEN and n * W <= _MAX_DP_CELLS:
        cap_cost = (n * W) / _CAP_RATE
    if total_v <= _MAX_DP_LEN and n * total_v <= _MAX_DP_CELLS:
        val_cost = (n * total_v + total_v) / _VAL_RATE
    if cap_cost is not None and (val_cost is None or cap_cost <= val_cost):
        cheap_cost, cheap_is_cap = cap_cost, True
    elif val_cost is not None:
        cheap_cost, cheap_is_cap = val_cost, False
    else:
        cheap_cost, cheap_is_cap = None, False

    # Small-n cases whose DPs would be slow (or do not apply): try the
    # sparse Pareto DP first -- usually about a millisecond -- and fall
    # back to meet in the middle if its frontier explodes.
    if n <= _MAX_MITM_N and (cheap_cost is None or cheap_cost > _PARETO_TRY_S):
        ans = _pareto_capped(usable, W)
        if ans is not None:
            return ans
        return _mitm(usable, W)

    if cheap_cost is not None:
        if cheap_is_cap:
            return _dp_capacity(usable, W)
        return _dp_value(usable, W, total_w)

    # No DP applies and n > 34: the rules say this cannot happen unless
    # everything fits (handled above).  Fall back to the sparse DP, which
    # is exact whatever the frontier does.
    ans = _pareto_capped(usable, W)
    if ans is not None:
        return ans
    return _pareto_capped(usable, W, cap=None)


def solve_data(data):
    """Solve a whole batch given as raw input bytes; return answer text."""
    nums = list(map(int, data.split()))
    t = nums[0]
    pos = 1
    out = []
    for _ in range(t):
        n = nums[pos]
        W = nums[pos + 1]
        pos += 2
        if n:
            it = iter(nums[pos:pos + 2 * n])
            items = list(zip(it, it))
            pos += 2 * n
        else:
            items = []
        out.append(str(solve_case(items, W)))
    return "\n".join(out) + "\n"


def main(argv):
    if len(argv) >= 3:
        in_path, out_path = argv[1], argv[2]
    elif len(argv) == 2:
        in_path, out_path = argv[1], None
    else:
        in_dir = "/input"
        name = os.listdir(in_dir)[0]
        in_path = os.path.join(in_dir, name)
        out_path = os.path.join(
            "/output", name[:-3] + ".out" if name.endswith(".in") else name + ".out")
    with open(in_path, "rb") as f:
        data = f.read()
    result = solve_data(data)
    if out_path is None:
        sys.stdout.write(result)
        return
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        f.write(result)
    os.chmod(out_path, 0o644)


if __name__ == "__main__":
    main(sys.argv)
