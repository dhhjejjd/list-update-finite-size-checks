"""Finite-horizon deterministic approximation of the uniform offline limit.

plan prints exact precision parameters. solve returns the static interval for
tolerances at least 1/2. Smaller tolerances require full enumeration, whose
minimum list size exceeds a 64-bit CPython container index. On such inputs
solve reports the limit before enumeration. The paper's bit bound is for an
abstract machine with growing storage.
block computes a freely terminating word average at a user-selected size.
All expenses, sums, endpoints and tolerance tests use integer/rational arithmetic.
"""
from argparse import ArgumentParser
from dataclasses import dataclass
from fractions import Fraction
from itertools import permutations, product
from sys import maxsize


def ceiling(x):
    return -(-x.numerator // x.denominator)


@dataclass(frozen=True)
class Plan:
    k: int
    r: int
    length: int

    @property
    def time_error(self):
        return Fraction(self.r, 4 * self.length)

    @property
    def size_error(self):
        return Fraction(7, self.k)


def parameters(delta):
    delta = Fraction(delta)
    if delta <= 0:
        raise ValueError("the tolerance must be positive")
    if delta >= Fraction(1, 2):
        return None
    k = max(2, ceiling(14 / delta))
    # (z-1).bit_length() is ceil(log2(z)) for positive integers z.
    alphabet_bits = (2 * k**3 - 1).bit_length()
    r = 81 * k**18 * alphabet_bits**2
    return Plan(k, r, max(1, ceiling(r / (2 * delta))))


class OfflineDP:
    """Endpoint rows closed under all paid exchanges before the next access."""

    def __init__(self, r):
        if r < 2:
            raise ValueError("need at least two items")
        if r > maxsize:
            raise OverflowError("The list size exceeds sys.maxsize on this interpreter.")
        order_count = 1
        for i in range(2, r + 1):
            order_count *= i
            if order_count > maxsize:
                raise OverflowError("The permutation table length r! exceeds sys.maxsize on this interpreter.")
        self.r = r
        orders = list(permutations(range(r)))
        self.positions = []
        for order in orders:
            positions = [0] * r
            for i, item in enumerate(order):
                positions[item] = i
            self.positions.append(positions)
        # One column of movement costs at a time, indexed by its destination.
        self.distances = []
        for ranks in self.positions:
            column = []
            for order in orders:
                inversions = sum(ranks[order[i]] > ranks[order[j]]
                                 for i in range(r) for j in range(i+1, r))
                column.append(inversions)
            self.distances.append(column)
        # Each column is symmetric with its corresponding row.
        self.start = self.distances[0]

    def cost(self, word):
        row = self.start
        for letter in word:
            post_access = [value + rank[letter]
                           for value, rank in zip(row, self.positions)]
            row = [min(value + movement for value, movement in zip(post_access, column))
                   for column in self.distances]
        return min(row)


def block_average(r, length):
    if length < 1:
        raise ValueError("block length must be positive")
    if length > maxsize:
        raise OverflowError("The word length exceeds sys.maxsize on this interpreter.")
    dp = OfflineDP(r)
    total = sum(dp.cost(word) for word in product(range(r), repeat=length))
    count = r**length
    return Fraction(total, count), Fraction(total, count * length * (r-1))


def enclosure(q, plan):
    return (max(Fraction(0), q - plan.time_error),
            min(Fraction(1, 2), q + plan.size_error))


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    for name in ("plan", "solve"):
        commands.add_parser(name).add_argument("tolerance", type=Fraction)
    block = commands.add_parser("block")
    block.add_argument("r", type=int)
    block.add_argument("length", type=int)
    args = parser.parse_args()
    if args.mode == "block":
        f, q = block_average(args.r, args.length)
        print(f"F({args.r},{args.length}) = {f}, Q = {q}")
        return
    configuration = parameters(args.tolerance)
    if configuration is None:
        print("[0, 1/2]")
        return
    print(f"k = {configuration.k}, r = {configuration.r}, L = {configuration.length}", flush=True)
    print(f"time error = {configuration.time_error}, size error = {configuration.size_error}", flush=True)
    if args.mode == "solve":
        _, q = block_average(configuration.r, configuration.length)
        lo, hi = enclosure(q, configuration)
        print(f"[{lo}, {hi}]")


if __name__ == "__main__":
    try:
        main()
    except OverflowError as error:
        raise SystemExit(f"Enumeration unavailable. {error}") from None
