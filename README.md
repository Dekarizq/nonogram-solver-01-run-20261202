# Nonogram solver — make.fun bounty `nonogram-solver-01-run-20261202`

One program (`main.ts`, plain JavaScript in a `.ts` file, Node built-ins only)
that solves all 10 nonograms of a set in a single run, well inside the 60 s
wall budget. Practice-set score: **600,000 / 1,000,000** (6 of 10 puzzles
solved; the four 60–70 puzzles are answered in the required format but
unsolved — the search budget is spent on them first-come, first-served).

## How the solver works

1. **Exact line solving.** For every row/column, a forward/backward DP over
   the block clues computes the intersection of *all* placements consistent
   with the known cells, and propagates to a fixed point (dirty-line
   tracking, so only changed lines are re-solved).
2. **Cell probing.** Every unknown cell is tried both ways with propagation;
   a value that contradicts is ruled out, the surviving trial's propagated
   grid is adopted, and cells both trials agree on are set. Up to 3 passes,
   to a fixed point.
3. **Depth-first search.** When probing stalls, it branches on the whole
   placements of the most constrained line (fewest placements, enumerated
   exactly), or — when every line still has very many placements — on the
   single cell whose combined row/column marginal (exact placement counts,
   naive-Bayes combination) is most extreme, trying its likely value first.
4. **Deterministic budgets.** All limits are counted in units of work (line
   solves): a global budget of 600,000 for the whole set and 200,000 per
   puzzle. No wall clock, no randomness — two runs write byte-identical
   outputs. An unsolved puzzle is still answered with a validly formatted
   grid (unknowns as `.`), so every instance counts as answered.

## Test locally

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=<kit>/practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

Verify with the kit checker (`program/scorer/checker/check.mjs`) against
`practice/input` and `practice/reference/manifest.json`. Two consecutive runs
must produce byte-identical `out/` trees.

## License

MIT — see `LICENSE`.
