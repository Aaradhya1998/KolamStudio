"""Read and check the Kaggle pulli kolam CSV files and extract cross/turn choices."""
import csv
from collections import Counter
from pathlib import Path


def load_csv_kolams(csv_path):
    """Yield (kolam_index, [(x, y), ...]) for each kolam in a CSV file."""
    path = Path(csv_path)
    with path.open("r", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        n_kolams = len(header) // 2
        cols = [[] for _ in range(len(header))]
        for row in reader:
            for i, val in enumerate(row):
                cols[i].append(float(val))
    for k in range(n_kolams):
        yield k + 1, list(zip(cols[2 * k], cols[2 * k + 1]))


def row_to_visit(x, y):
    """Map one CSV row (x, y) to ((mx, my), choice) where choice is 0=cross, 1=vertical, 2=horizontal."""
    if x.is_integer() and y.is_integer():
        mp = (int(x), int(y))
        if (mp[0] + mp[1]) % 2 != 1:
            raise ValueError(f"Integer point {mp} does not have odd coordinate sum")
        return mp, 0
    if not x.is_integer() and y.is_integer():
        iy = int(y)
        c1, c2 = int(x - 0.5), int(x + 0.5)
        if abs(x - c1 - 0.5) > 1e-9:
            raise ValueError(f"Expected half-integer x, got {(x, y)}")
        mp = (c1, iy) if (c1 + iy) % 2 == 1 else (c2, iy)
        return mp, 1
    if x.is_integer() and not y.is_integer():
        ix = int(x)
        c1, c2 = int(y - 0.5), int(y + 0.5)
        if abs(y - c1 - 0.5) > 1e-9:
            raise ValueError(f"Expected half-integer y, got {(x, y)}")
        mp = (ix, c1) if (ix + c1) % 2 == 1 else (ix, c2)
        return mp, 2
    raise ValueError(f"Both coordinates non-integer: {(x, y)}")


def extract_visits(pts):
    """Convert CSV path (excluding closing row) to a list of ((mx, my), choice) visits."""
    if pts[0] != pts[-1]:
        raise ValueError("Path does not close")
    return [row_to_visit(x, y) for x, y in pts[:-1]]


def classify_walls(n, visits):
    """Validate visits and return {interior_meeting_point: wall_choice (1 or 2)}."""
    m = len(visits)
    counts = Counter(mp for mp, _ in visits)
    choices = {}
    for i, (mp, ch) in enumerate(visits):
        nxt = visits[(i + 1) % m][0]
        if abs(nxt[0] - mp[0]) != 1 or abs(nxt[1] - mp[1]) != 1:
            raise ValueError(f"Step {mp} -> {nxt} is not (+-1, +-1)")
        if mp in choices and choices[mp] != ch:
            raise ValueError(f"Inconsistent choice at {mp}: {choices[mp]} vs {ch}")
        choices[mp] = ch

    for mp, cnt in counts.items():
        expected = 1 if abs(mp[0]) + abs(mp[1]) == n else 2
        if cnt != expected:
            raise ValueError(f"Point {mp} visited {cnt} times, expected {expected}")

    return {mp: ch for mp, ch in choices.items() if abs(mp[0]) + abs(mp[1]) < n and ch != 0}
