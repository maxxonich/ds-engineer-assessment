"""Compare the two solutions from input file to answer.

    python benchmark.py

Time is the best of three runs. Peak memory comes from a separate run under
tracemalloc, because tracing slows the code down.
"""
from __future__ import annotations

import random
import tempfile
import time
import tracemalloc
from collections.abc import Callable
from pathlib import Path

from islands import count_islands, read_rows
from streaming import count_islands_streaming

REPEATS = 3
# rows, cols, share of land. At 0.6 land forms large winding islands, which
# gives both the DFS stack and the union-find merges some work.
CASES = [(1000, 1000, 0.6), (2000, 2000, 0.6), (20000, 200, 0.6), (2000, 2000, 1.0)]


def in_memory(path: Path) -> int:
    with path.open() as f:
        return count_islands(list(read_rows(f)))


def streaming(path: Path) -> int:
    with path.open() as f:
        return count_islands_streaming(read_rows(f))


def write_grid(path: Path, rows: int, cols: int, land: float) -> None:
    rng = random.Random(0)
    with path.open("w") as f:
        f.write(f"{rows} {cols}\n")
        for _ in range(rows):
            f.write(" ".join("1" if rng.random() < land else "0" for _ in range(cols)) + "\n")


def measure(solve: Callable[[Path], int], path: Path) -> tuple[int, float, float]:
    """Return the answer, seconds and peak MB."""
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        answer = solve(path)
        times.append(time.perf_counter() - start)

    tracemalloc.start()
    solve(path)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return answer, min(times), peak / 1e6


def main() -> None:
    print("| grid | land | islands | DFS time | streaming time | DFS peak | streaming peak |")
    print("|---|---|---|---|---|---|---|")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "grid.txt"
        for rows, cols, land in CASES:
            write_grid(path, rows, cols, land)
            answer, dfs_s, dfs_mb = measure(in_memory, path)
            other, stream_s, stream_mb = measure(streaming, path)
            if answer != other:
                raise RuntimeError(f"solutions disagree: {answer} and {other}")
            print(f"| {rows} x {cols} | {land:.0%} | {answer} | {dfs_s:.2f} s | {stream_s:.2f} s "
                  f"| {dfs_mb:.1f} MB | {stream_mb:.2f} MB |", flush=True)


if __name__ == "__main__":
    main()
