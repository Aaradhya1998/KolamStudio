from backend.engine import diamond_dots, diamond_orbits, diamond_trace, diamond_to_svg


def test_diamond_dot_counts():
    assert len(diamond_dots(1)) == 1
    assert len(diamond_dots(3)) == 5
    assert len(diamond_dots(5)) == 13
    assert len(diamond_dots(19)) == 181
    assert len(diamond_dots(29)) == 421


def _point_in_poly(x, y, poly):
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if ((y1 > y) != (y2 > y)) and (x < (x2 - x1) * (y - y1) / (y2 - y1) + x1):
            inside = not inside
    return inside


def test_every_dot_enclosed_by_itself():
    # When every interior meeting point has a separating wall (1 for odd-x/even-y,
    # 2 for even-x/odd-y), each dot is enclosed in its own 4-step loop.
    for n in (1, 3, 5, 7):
        dots = diamond_dots(n)
        walls = {
            group[0][0]: (1 if group[0][0][0] % 2 != 0 else 2)
            for group in diamond_orbits(n, "none")
        }
        loops = diamond_trace(n, walls)
        assert len(loops) == len(dots)
        for loop in loops:
            assert len(loop) == 4
            enclosed = [d for d in dots if _point_in_poly(d[0], d[1], loop)]
            assert len(enclosed) == 1
        for d in dots:
            containing = [l for l in loops if _point_in_poly(d[0], d[1], l)]
            assert len(containing) == 1


def test_diamond_multi_stroke_and_single_stroke():
    # N=3 with no walls: 5 dots, should trace 1 or more closed loops covering all 20 edges
    loops_empty = diamond_trace(3, {})
    assert sum(len(l) for l in loops_empty) == 5 * 4
    assert len(loops_empty) >= 1

    # N=3 with horizontal walls at (0, 1) and (0, -1): splits into multiple strokes
    loops_split = diamond_trace(3, {(0, 1): 2, (0, -1): 2})
    assert len(loops_split) > 1
    assert sum(len(l) for l in loops_split) == 5 * 4
    svg = diamond_to_svg(3, loops_split)
    assert svg.startswith("<svg")
