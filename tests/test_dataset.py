import pytest
from backend.dataset import load_csv_kolams, extract_visits, classify_walls
from backend.engine import diamond_trace


@pytest.mark.parametrize(
    "fname,n",
    [
        ("data/raw/kolam19.csv", 19),
        ("data/raw/kolam29.csv", 29),
    ],
)
def test_dataset_roundtrip_19_and_29(fname, n):
    for idx, pts in load_csv_kolams(fname):
        visits = extract_visits(pts)
        walls = classify_walls(n, visits)
        m = len(visits)
        orig_segs = {frozenset((visits[i][0], visits[(i + 1) % m][0])) for i in range(m)}
        assert len(orig_segs) == m

        loops = diamond_trace(n, walls)
        assert len(loops) == 1
        rebuilt_segs = {
            frozenset((loops[0][i], loops[0][(i + 1) % len(loops[0])]))
            for i in range(len(loops[0]))
        }
        assert rebuilt_segs == orig_segs
