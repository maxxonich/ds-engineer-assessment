"""Count islands in a binary grid.

1 is land, 0 is water. Land cells are in the same island only if they share
a side (4-connectivity); diagonals don't count, see samples 2 and 3.

Usage:
    python islands.py < input.txt

Input format:
    M N
    <M rows of N values>
"""
from __future__ import annotations

import sys
from collections.abc import Iterator, Sequence
from io import StringIO
from typing import TextIO


def count_islands(grid: Sequence[Sequence[int]]) -> int:
    """O(M*N) time and memory. Uses an explicit stack instead of recursion
    so big islands don't hit Python's recursion limit.

    Raises ValueError if the rows have different lengths."""
    rows = len(grid)
    if rows == 0:
        return 0
    cols = len(grid[0])
    if any(len(row) != cols for row in grid):
        raise ValueError("all rows must have the same length")

    seen = [bytearray(cols) for _ in range(rows)]
    islands = 0

    for r in range(rows):
        for c in range(cols):
            if not grid[r][c] or seen[r][c]:
                continue
            islands += 1
            seen[r][c] = 1
            stack = [(r, c)]
            while stack:
                y, x = stack.pop()
                for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                    if 0 <= ny < rows and 0 <= nx < cols and grid[ny][nx] and not seen[ny][nx]:
                        seen[ny][nx] = 1
                        stack.append((ny, nx))
    return islands


def read_rows(stream: TextIO) -> Iterator[list[int]]:
    """Yield the matrix one row at a time, checking it against the 'M N' header.

    Both solutions read their input through this function, so they accept and
    reject the same files. The check for extra rows runs after the last row is
    consumed, which means a caller has to exhaust the iterator to get it.
    """
    header = stream.readline().split()
    if len(header) != 2 or not all(v.isdecimal() for v in header):
        raise ValueError("expected 'M N' on the first line")
    m, n = map(int, header)

    for i in range(1, m + 1):
        cells = stream.readline().split()
        if len(cells) != n:
            raise ValueError(f"row {i}: expected {n} cells, got {len(cells)}")
        if not set(cells) <= {"0", "1"}:
            raise ValueError(f"row {i}: cells must be 0 or 1")
        yield [int(v) for v in cells]

    if any(line.strip() for line in stream):
        raise ValueError(f"unexpected data after row {m}")


def parse(text: str) -> list[list[int]]:
    return list(read_rows(StringIO(text)))


def main() -> None:
    print(count_islands(list(read_rows(sys.stdin))))


if __name__ == "__main__":
    main()
