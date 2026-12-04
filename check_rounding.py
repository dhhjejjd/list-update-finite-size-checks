"""Independent exact checks of the conditional-input and physical-replay interfaces."""

from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations, permutations, product


def require(condition, failure):
    if not condition:
        raise ValueError(failure)


def test_seed_disclosure():
    # One bin of width ln(2), four independent rate-one Poisson streams.
    # Uniform tie-breaking among all free-entry service optimum permutations.
    orders = tuple(permutations(range(4)))
    observations = defaultdict(Counter)
    for occupancy in product(range(2), repeat=4):
        prices = {order: sum(rank * occupancy[x] for rank, x in enumerate(order))
                  for order in orders}
        best = min(prices.values())
        winners = [order for order in orders if prices[order] == best]
        atom = Fraction(1, 16 * len(winners))
        for order in winners:
            seed = (occupancy[0], order.index(0))
            observations[seed][(occupancy[1], order.index(1))] += atom

    raw_mixture_mean = Fraction(0)
    raw_mixture_pair = Fraction(0)
    fixed_mixture = Counter()
    zeros = []
    for seed, counts in sorted(observations.items()):
        mass = sum(counts.values())
        marginal = [sum(p for (x, _), p in counts.items() if x == value) / mass
                    for value in range(2)]
        q = marginal[1]
        raw_mixture_mean += mass*q
        raw_mixture_pair += mass*q*q
        if seed in ((0, 0), (1, 3)):
            require(mass == Fraction(1, 64) and q == seed[0], "disclosure event")
        repaired = Counter()
        for x, prior in enumerate(marginal):
            if not prior:
                zeros.append((seed, x))
                repaired[x, 0] = Fraction(1, 2)
                continue
            for rank in range(4):
                repaired[x, rank] = counts[x, rank] / (2 * mass * prior)
        input_mass = [sum(p for (x,_),p in repaired.items() if x == value)
                      for value in range(2)]
        require(input_mass == [Fraction(1, 2)] * 2, "single-coordinate repair")
        for pattern in product(range(2), repeat=4):
            prob = mass
            for bit in pattern:
                prob *= input_mass[bit]
            fixed_mixture[pattern] += prob

    require(raw_mixture_mean == Fraction(1,2), "unconditional first moment")
    require(raw_mixture_pair == Fraction(406,1485), "wrong one-seed second moment")
    require(set(fixed_mixture.values()) == {Fraction(1,16)}, "wrong joint input law")
    require(zeros == [((0,0),1), ((1,3),0)], "missing branches")
    print("Given seed length one: each extreme seed mass = 1/64. One-bit marginal =", raw_mixture_mean)
    print("Naive two-bit joint averaged over seeds of length one =",raw_mixture_pair,
          "; fresh-iid repair = 1/4")
    print("Repaired four-bit atoms:",len(fixed_mixture),"all with mass 1/16")


def adjacent_route(order, target):
    current = list(order)
    swaps = 0
    for i, x in enumerate(target):
        j = current.index(x)
        while j > i:
            current[j],current[j-1] = current[j-1],current[j]
            j -= 1
            swaps += 1
    require(tuple(current) == target, "unreached paid endpoint")
    return swaps


def test_physical_replay():
    # All two-bin words with at most two requests in EACH bin, including
    # repeated items and empty bins. Start fixed, move only by paid swaps.
    n = 3
    start = tuple(range(n))
    words = [w for size in range(3) for w in product(start, repeat=size)]
    checked = 0
    for first, second in product(product(range(2), repeat=n), repeat=2):
        orders = [tuple(sorted(start,key=lambda x: keys[x])) for keys in (first, second)]
        entry = adjacent_route(start,orders[0])
        boundary = adjacent_route(*orders)
        for w0, w1 in product(words,repeat=2):
            raw = entry + boundary
            bill = entry
            for w, order in zip((w0,w1), orders):
                raw += sum(order.index(x) for x in w)
                bill += (n-1) * (len(w)-len(set(w)))
            for i, j in combinations(start, 2):
                for w, keys in ((w0,first),(w1,second)):
                    if keys[i] == keys[j]:
                        bill += i in w or j in w
                    else:
                        later = i if keys[i] > keys[j] else j
                        bill += later in w
                bill += (first[i]-first[j]) * (second[i]-second[j]) <= 0
            require(raw <= bill, "unfunded physical access or swap")
            checked += 1
    print("Ordered two-bin words, full paid routes and repeats checked:", checked)


if __name__ == "__main__":
    test_seed_disclosure()
    test_physical_replay()
