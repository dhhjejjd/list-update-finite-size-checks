# Finite-size approximation for offline list update

Companion checks for Zhenchao Guo's *Finite-size approximation of the offline list-update optimum under uniform requests*. The list begins in a fixed order and may finish in any order. Access at position j costs j−1. A requested item may advance for free immediately after service, and each paid adjacent swap costs one.

## Reproduction

From the repository root, use Python 3.11 or later. The checks use only the standard library.

```sh
python -I check_finite.py
python -I check_recovery.py
python -I check_rounding.py
python -I check_scope.py
python -I finite_interval.py block 4 4
python -I finite_interval.py plan 1/25
```

The finite-word check compares the dynamic program with shortest paths that explicitly allow free and paid moves. The recovery check fixes both endpoints of small bins. The rounding and scope checks exhibit the conditional-input bias and test the fresh-input correction. For seed length one, the naive joint probability is 406/1485 and the repaired probability is 1/4. For the four-item, four-request block, the exact expected cost is 597/128.

The plan command computes integer parameters and an error budget. It does not evaluate the offline cost at that scale. The bounds for arbitrary list sizes are proved in the manuscript. These scripts check finite instances and arithmetic and are not a Lean formalization. OpenAI Codex assisted in developing and checking the scripts.

## License

MIT. See LICENSE.
