"""Independently check snapshot replacement and clone recovery on finite instances."""
from itertools import permutations
from math import isqrt


def require(test, message):
    if not test:
        raise ValueError(message)


def distance(p, q):
    index = {x: j for j, x in enumerate(q)}
    return sum(index[x] > index[y] for j, x in enumerate(p) for y in p[j+1:])


def exact_rows(orders, initial, word):
    """Fixed entry, all exits. Allow every free forward insertion and every paid swap."""
    index = {p: i for i, p in enumerate(orders)}
    d = [[distance(p, q) for q in orders] for p in orders]
    row = d[index[initial]]
    for x in word:
        # Staying put in each service permutation gives this uniform ceiling.
        free = [max(row) + len(initial)] * len(orders)
        for i, p in enumerate(orders):
            rank = p.index(x)
            rest = p[:rank] + p[rank+1:]
            for after in range(rank+1):
                q = rest[:after] + (x,) + rest[after:]
                j = index[q]
                free[j] = min(free[j], row[i] + rank)
        row = [min(a+b for a, b in zip(free, col)) for col in zip(*d)]
    return row


def check_snapshot(n):
    p = tuple(range(n))
    orders = list(permutations(p))
    count = 0
    for k in range(n+1):
        for word in permutations(p, k):
            optimum = exact_rows(orders, p, word)
            silent = tuple(x for x in p if x not in word)
            for q, cost in zip(orders, optimum):
                quiet = tuple(x for x in q if x not in word)
                inactive_swaps = distance(silent, quiet)
                target = {}
                mixed_floor = 0
                weak_floor = 0
                for x in word:
                    ahead_p = {y for y in silent if p.index(y) < p.index(x)}
                    ahead_q = {y for y in quiet if q.index(y) < q.index(x)}
                    target[x] = min(len(ahead_p), len(ahead_q))
                    # For a once-requested vs silent pair, opposite endpoints cost
                    # at least one; two adverse endpoints cost at least one as well.
                    mixed_floor += len(ahead_p | ahead_q)
                    weak_floor += max(len(ahead_p),len(ahead_q))
                meet = []
                for depth in range(len(silent)+1):
                    meet.extend(x for x in p if x in target and target[x] == depth)
                    if depth < len(silent):
                        meet.append(silent[depth])
                charges = distance(p,meet) + sum(meet.index(x) for x in word) + distance(meet,q)
                error = 2*k*isqrt(inactive_swaps) + 2*k*(k-1)
                require(cost >= inactive_swaps+mixed_floor, "endpoint floor")
                require(cost <= charges, "snapshot legality")
                require(charges <= inactive_swaps + weak_floor + error, "snapshot ceiling")
                count += 1
    print(f"n={n}: {count} bin checks, all distinct within-bin words, all exit orders")


def rearrange(order, target):
    """Bubble to target using physically adjacent paid exchanges."""
    cost = 0
    for i,x in enumerate(target):
        rank = order.index(x)
        while rank > i:
            order[rank-1],order[rank] = order[rank],order[rank-1]
            rank -= 1
            cost += 1
    require(tuple(order)==tuple(target), "wrong boundary")
    return cost


def check_clones():
    initial = ('a','b','c')
    final = ('c','b','a')
    bins = [(('c','a','b'),('a','c')),(('b','a','c'),('b','a'))]
    for multiplicity in (1,2,5):
        def lift(items):
            return tuple((x,j) for x in items for j in range(multiplicity))
        small = list(initial)
        large = list(lift(initial))
        small_cost = large_cost = occurrences = 0
        for snapshot,word in bins:
            small_cost += rearrange(small,snapshot)
            large_cost += rearrange(large,lift(snapshot))
            small_cost += sum(small.index(x) for x in word)
            # Interleave requests of different prototype groups.
            physical = [(x,j) for j in reversed(range(multiplicity)) for x in reversed(word)]
            large_cost += sum(large.index(x) for x in physical)
            occurrences += len(word)
        small_cost += rearrange(small,final)
        large_cost += rearrange(large,lift(final))
        extra = occurrences*multiplicity*(multiplicity-1)//2
        require(large_cost==multiplicity**2*small_cost+extra, "cloned trajectory")
        print(f"clone factor {multiplicity}: physical cost {large_cost}, "
              f"prototype {small_cost}, within-group charge {extra}")


if __name__ == "__main__":
    for size in (2,3,4):
        check_snapshot(size)
    check_clones()
