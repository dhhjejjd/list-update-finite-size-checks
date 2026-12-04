"""Compare the finite-word DP to shortest paths with physical free and paid moves."""
from fractions import Fraction
from heapq import heappop, heappush
from itertools import product
from pathlib import Path
import runpy


def physical_opt(r, word):
    # At layer j, j requests have been served. Swaps may be made at every
    # layer. Each service edge explicitly allows all legal free destinations.
    start = tuple(range(r))
    heap = [(0, 0, start)]
    best = {(0, start): 0}
    while heap:
        cost, j, order = heappop(heap)
        if best[j, order] != cost:
            continue
        if j == len(word):
            return cost
        for i in range(r-1):
            swapped = order[:i] + (order[i+1], order[i]) + order[i+2:]
            prior = best.get((j, swapped))
            if prior is None or cost+1 < prior:
                best[j, swapped] = cost+1
                heappush(heap, (cost+1, j, swapped))
        x = word[j]
        at = order.index(x)
        rest = order[:at] + order[at+1:]
        for target in range(at+1):
            moved = rest[:target] + (x,) + rest[target:]
            prior = best.get((j+1, moved))
            if prior is None or cost+at < prior:
                best[j+1, moved] = cost+at
                heappush(heap, (cost+at, j+1, moved))
    raise AssertionError("no terminal vertex")


def main():
    module = runpy.run_path(str(Path(__file__).with_name("finite_interval.py")))
    parameters = module["parameters"]
    for delta in (Fraction(1, 2), Fraction(5, 4)):
        assert parameters(delta) is None
    for delta in (Fraction(1, 25), Fraction(499, 1000), Fraction(7, 20)):
        plan = parameters(delta)
        assert Fraction(7, plan.k) <= delta/2 < Fraction(7, plan.k-1)
        assert plan.time_error <= delta/2 < Fraction(plan.r, 4*(plan.length-1))
        assert plan.time_error + plan.size_error <= delta
        lo, hi = module["enclosure"](Fraction(1, 3), plan)
        assert lo <= Fraction(1, 3) <= hi and hi-lo <= delta
    try:
        parameters(0)
    except ValueError:
        pass
    else:
        raise AssertionError("zero tolerance must fail")
    print("Precision parameters, interval endpoints and static shortcut checked.")
    for r, maximum in [(2, 6), (3, 5), (4, 3)]:
        dp = module["OfflineDP"](r)
        checked = 0
        for length in range(maximum+1):
            total = 0
            for word in product(range(r), repeat=length):
                physical = physical_opt(r, word)
                assert physical == dp.cost(word), (r, word)
                total += physical
                checked += 1
            if length:
                f, q = module["block_average"](r, length)
                assert f == Fraction(total, r**length)
                assert q == f / (length * (r-1))
                if r in (2,3):
                    assert Fraction(1,3) <= q <= Fraction(1,3)+Fraction(r,4*length)
        print(f"r = {r}, {checked} words, maximum L = {maximum}, F = {f}, Q = {q}")


if __name__ == "__main__":
    main()
