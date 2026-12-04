"""Independent finite checks for the scope of the iid_v26 statements."""

from fractions import Fraction
from heapq import heappop, heappush
from itertools import combinations, permutations
from math import comb


def check_seed():
    # Conditional on the number m of occupied items, the focal label's rank
    # is uniform on 1..4 and the occupied labels have ranks 1..m.
    rows = []
    for occupied in (0, 1):
        for rank in range(1, 5):
            weights = {m: Fraction(comb(4, m), 64) for m in range(5)
                       if int(rank <= m) == occupied}
            mass = sum(weights.values())
            other_bit = sum(weight * (m - occupied) for m, weight in weights.items()) / (3 * mass)
            rows.append((occupied, rank, mass, other_bit))

    assert sum(mass for _, _, mass, _ in rows) == 1
    assert rows[0] == (0, 1, Fraction(1, 64), 0)
    first = sum(mass * bit for _, _, mass, bit in rows)
    second = sum(mass * bit**2 for _, _, mass, bit in rows)
    mixed_second = (first**2 + second) / 2  # ell=2, J uniform on {0,1}
    assert first == Fraction(1, 2)
    assert second == Fraction(406, 1485)
    assert second - first**2 == Fraction(139, 5940)
    assert mixed_second == Fraction(3109, 11880)
    for occupied, rank, mass, bit in rows:
        print(f"J=1 bit={occupied} rank={rank} mass={mass} next_bit_probability={bit}")
    print(f"J=1 naive second moment={second}; repaired={first**2}; ell=2 naive={mixed_second}")


def optimum(initial, word, terminal=None):
    """Shortest path in the original model, including every free advance."""
    start = (0, initial)
    best = {start: 0}
    queue = [(0, start)]
    while queue:
        cost, state = heappop(queue)
        if cost != best[state]:
            continue
        index, order = state
        if index == len(word) and (terminal is None or order == terminal):
            return cost
        edges = []
        for i in range(len(order) - 1):
            swapped = order[:i] + (order[i+1], order[i]) + order[i+2:]
            edges.append((1, (index, swapped)))
        if index < len(word):
            item = word[index]
            pos = order.index(item)
            rest = order[:pos] + order[pos+1:]
            for target in range(pos + 1):
                moved = rest[:target] + (item,) + rest[target:]
                edges.append((pos, (index + 1, moved)))
        for weight, dest in edges:
            candidate = cost + weight
            if dest not in best or candidate < best[dest]:
                best[dest] = candidate
                heappush(queue, (candidate, dest))
    raise AssertionError("unreachable terminal")


def check_projection():
    initial, word = (1, 2, 3), (2,)
    full = Fraction(optimum(initial, word), 3 * 2)  # T=1
    parts = {}
    for subset in combinations(initial, 2):
        projected = tuple(x for x in word if x in subset)
        parts[subset] = Fraction(optimum(subset, projected), 2 * 1)
    assert full == Fraction(1, 6)
    assert parts == {(1, 2): Fraction(1, 2), (1, 3): 0, (2, 3): 0}
    assert parts[(1, 2)] > full and sum(parts.values()) / len(parts) == full
    print(f"projection: full={full}; normalized subsets={parts}")


def distance(left, right):
    return sum(right.index(x) > right.index(y) for x, y in combinations(left, 2))


def check_unthinned():
    initial = (1, 2)
    word = (1,) * 7 + (2,) * 7
    dynamic = optimum(initial, word, terminal=initial)
    static = min(distance(initial, p) + sum(p.index(x) for x in word) + distance(p, initial)
                 for p in permutations(initial))
    active = len(set(word))
    allowance = 2 * active * (active - 1)  # no silent labels, hence D=0
    assert (dynamic, static, allowance) == (2, 7, 4)
    assert static > dynamic + allowance
    print(f"without thinning: fixed endpoints, dynamic={dynamic}; single order={static}; allowance={allowance}")


if __name__ == "__main__":
    check_seed()
    check_projection()
    check_unthinned()
