# Nonogram Solver

![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/onichan179/nonogram-solver/rank.svg)

A solver for the make.fun "Build the best nonogram solver, 2 December 2026"
bounty. One self-contained TypeScript program (`main.ts`, Node 22, stdlib
only, no dependencies, no network, fully deterministic) that answers all 10
instances of a set in one run.

## Approach

1. **Exact line solving** — each row/column is solved exactly with a
   forward/backward DP over block placements; cells every consistent
   placement agrees on are forced. Applied to a fixed point with dirty-line
   tracking.
2. **Probing** — at each search node, every unknown cell is tried both ways;
   a value that contradicts is ruled out and cells both trials agree on are
   set.
3. **Backtracking search** — branches on the first unknown cell of the most
   constrained undecided line (filled first), with work budgets counted in
   line solves (never wall-clock time), so two runs are byte-identical.
4. **Simulated annealing fallback** — large puzzles that resist exact search
   (line solving settles almost nothing on dense 60–70 grids) fall back to
   deterministic annealing over row placements, scored by column run-length
   mismatch.

## Local run (practice set)

```sh
MAKEFUN_INPUT_DIR=<kit>/practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

Practice score: **600,000 / 1,000,000** (6 of 10 puzzles solved: i001–i006),
about 16 s for the whole set. House baseline (line-guess 1.0.0) scores
200,000 on the same set.
