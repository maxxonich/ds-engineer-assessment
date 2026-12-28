"""Both solutions must accept and reject the same input."""
import io
import subprocess
import sys
from pathlib import Path

import pytest

from islands import count_islands, read_rows
from streaming import count_islands_streaming


def solve_in_memory(text):
    return count_islands(list(read_rows(io.StringIO(text))))


def solve_streaming(text):
    return count_islands_streaming(read_rows(io.StringIO(text)))


@pytest.mark.parametrize("solve", [solve_in_memory, solve_streaming])
@pytest.mark.parametrize(
    "text",
    [
        "",
        "3",
        "a b\n",
        "-1 -1\n0",
        "1 2 3\n0 0",
        "2 2\n0 1",  # missing row
        "2 2\n0 1\n1 0\n1 1",  # extra row
        "2 2\n0 1 0\n1",  # right number of cells, wrong shape
        "1 3\n1 0",
        "1 2\n0 2",
        "1 2\n0 x",
    ],
)
def test_bad_text_is_rejected(solve, text):
    with pytest.raises(ValueError):
        solve(text)


@pytest.mark.parametrize("solve", [solve_in_memory, solve_streaming])
@pytest.mark.parametrize("text, expected", [("0 0\n", 0), ("1 2\r\n1 0\r\n\r\n", 1)])
def test_empty_map_and_trailing_blank_lines_are_fine(solve, text, expected):
    assert solve(text) == expected


@pytest.mark.parametrize("count", [count_islands, count_islands_streaming])
@pytest.mark.parametrize("grid", [[[1, 0], [1]], [[1], [1, 0]], [[], [1]], [[1], []]])
def test_jagged_grid_is_rejected(count, grid):
    with pytest.raises(ValueError, match="same length"):
        count(grid)


@pytest.mark.parametrize("script", ["islands.py", "streaming.py"])
def test_command_line(script):
    result = subprocess.run(
        [sys.executable, Path(__file__).with_name(script)],
        input="3 4\n0 0 0 1\n0 0 1 1\n0 1 0 1\n", capture_output=True, text=True, check=True,
    )
    assert result.stdout.strip() == "2"
