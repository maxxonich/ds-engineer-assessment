# Task 1: counting islands

Counts connected groups of `1` cells in an M x N grid.

```bash
printf '3 4\n0 0 0 1\n0 0 1 1\n0 1 0 1\n' | python islands.py   # 2
pytest -q
```

## Approach

Walk the grid; each unvisited land cell starts a new island, which gets
flooded with an iterative DFS. Every cell is pushed at most once, so it's
O(M*N). The DFS uses an explicit stack because a recursive one blows Python's
recursion limit on e.g. a 1000x1000 snake-shaped island (there's a test for it).

## Reading the sample cases

Sample 2 gives 3 for a diagonal line of ones, so cells only connect through a
shared side (4-connectivity), not corners. Sample 3 agrees: the `1` at row 3,
column 2 touches the bigger island only diagonally and is counted on its own.

## Input checks

Both scripts read input with the same `read_rows`, so they reject the same files with `ValueError`: a bad header, a row with the wrong number of cells, missing or extra rows, values other than 0 and 1. The file must have one matrix row per line; blank lines at the end are ignored. `count_islands` and `count_islands_streaming` also reject jagged grids when called directly. They don't check cell values, any truthy cell counts as land.

## Maps that don't fit in memory

`streaming.py` solves the same problem reading one row at a time. It keeps only the previous row and merges island labels with union-find, so memory is O(N) instead of O(M*N). A shape like a `U` looks like two islands until its bottom row arrives; the merge takes care of that. It is tested against the DFS version on 3000 random grids.

```bash
printf '3 4\n0 0 0 1\n0 0 1 1\n0 1 0 1\n' | python streaming.py   # 2
```

## Which one is faster

Every cell has to be read at least once, so no solution beats O(M*N) time. What is left to compare is the constant factor and memory. `python benchmark.py` measures both from the input file to the answer, including parsing:

| grid | land | islands | DFS time | streaming time | DFS peak | streaming peak |
|---|---|---|---|---|---|---|
| 1000 x 1000 | 60% | 25346 | 0.31 s | 0.21 s | 10.8 MB | 0.22 MB |
| 2000 x 2000 | 60% | 102398 | 1.24 s | 1.02 s | 39.8 MB | 0.43 MB |
| 20000 x 200 | 60% | 105139 | 1.31 s | 0.94 s | 39.1 MB | 0.05 MB |
| 2000 x 2000 | 100% | 1 | 2.01 s | 1.02 s | 277.0 MB | 0.39 MB |

Python 3.12, Apple M3 Max, best of three runs. Other jobs were running on the machine (load average around 8), so treat small time differences as noise. Memory is the peak of Python allocations from `tracemalloc`.

The streaming version was faster in all four cases and its memory depends only on the row length, so I would use it for large maps. In the last row most of the DFS memory is the stack: on solid land it holds a large part of the grid. I keep the DFS as the main solution because it is easier to read, and because it serves as an independent check for the streaming one.
