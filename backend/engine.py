"""Pulli kolam generator: one line system looping around an n x n dot grid.

Doubled coordinates: dots at (odd, odd); meeting points have x+y odd.
Each interior meeting point is 0 = lines cross, 1 = vertical wall, 2 = horizontal wall.
"""
import random
from typing import List, Optional
from fastapi import APIRouter
from pydantic import BaseModel, Field


def orbits(n, symmetry):
    """Group meeting points that must match. Each item is (point, swaps_orientation)."""
    size, seen, result = 2 * n, set(), []
    for x in range(1, size):
        for y in range(1, size):
            if (x + y) % 2 == 0 or (x, y) in seen:
                continue
            group = {(x, y): False}
            todo = [(x, y)]
            while todo:
                a, b = todo.pop()
                images = []
                if symmetry in ("rotational", "full"):
                    images.append(((size - b, a), True))
                if symmetry in ("mirror", "full"):
                    images.append(((size - a, b), False))
                for point, swap in images:
                    if point not in group:
                        group[point] = group[(a, b)] ^ swap
                        todo.append(point)
            seen.update(group)
            result.append(list(group.items()))
    return result


def zone(point, n):
    """0 = centre, 1 = middle, 2 = edge. Works for any grid size."""
    d = max(abs(point[0] - n), abs(point[1] - n)) / n
    return min(2, int(d * 3))


def learn(examples):
    """Learn how often walls appear in each zone of the liked designs."""
    walls, total = [1, 1, 1], [3, 3, 3]  # smoothing
    for ex in examples:
        n = ex["grid"]
        chosen = {(x, y) for x, y, _ in ex["walls"]}
        for group in orbits(n, "none"):
            p = group[0][0]
            total[zone(p, n)] += 1
            walls[zone(p, n)] += p in chosen
    return [w / t for w, t in zip(walls, total)]


def trace(n, walls):
    """Follow the lines and return a list of closed loops."""
    size, used, loops = 2 * n, set(), []
    for a in range(1, size, 2):
        for b in range(1, size, 2):
            ring = [(a - 1, b), (a, b - 1), (a + 1, b), (a, b + 1)]
            for i in range(4):
                p, q = ring[i], ring[(i + 1) % 4]
                if frozenset((p, q)) in used:
                    continue
                dx, dy, loop = q[0] - p[0], q[1] - p[1], []
                while frozenset((p, q)) not in used:
                    used.add(frozenset((p, q)))
                    loop.append(p)
                    wall = walls.get(q, 0)
                    if q[0] in (0, size) or wall == 1:
                        dx = -dx
                    if q[1] in (0, size) or wall == 2:
                        dy = -dy
                    p, q = q, (q[0] + dx, q[1] + dy)
                loops.append(loop)
    return loops


def to_svg(n, loops):
    def mid(p, q):
        return f"{(p[0] + q[0]) / 2},{(p[1] + q[1]) / 2}"
    parts = []
    for loop in loops:
        k = len(loop)
        d = "M" + mid(loop[0], loop[1])
        for i in range(1, k + 1):
            c, nxt = loop[i % k], loop[(i + 1) % k]
            d += f" Q{c[0]},{c[1]} {mid(c, nxt)}"
        parts.append(f'<path d="{d}Z"/>')
    dots = "".join(f'<circle cx="{x}" cy="{y}" r=".16"/>'
                   for x in range(1, 2 * n, 2) for y in range(1, 2 * n, 2))
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="-.5 -.5 {2*n+1} {2*n+1}">'
            f'<rect x="-.5" y="-.5" width="100%" height="100%" fill="#7a2e1d"/>'
            f'<g fill="none" stroke="#fff" stroke-width=".13">{"".join(parts)}</g>'
            f'<g fill="#fff">{dots}</g></svg>')


def generate(n, count, symmetry, single_line, examples=(), seed=None):
    rng = random.Random(seed)
    probs = learn(examples) if examples else [0.3, 0.3, 0.3]
    groups, found, seen = orbits(n, symmetry), [], set()
    for _ in range(count * 500):
        walls = {}
        for group in groups:
            if rng.random() < probs[zone(group[0][0], n)]:
                kind = rng.choice((1, 2))
                for point, swap in group:
                    walls[point] = 3 - kind if swap else kind
        key = frozenset(walls.items())
        if key in seen:
            continue
        seen.add(key)
        loops = trace(n, walls)
        if single_line and len(loops) != 1:
            continue
        found.append({"grid": n, "lines": len(loops), "svg": to_svg(n, loops),
                      "walls": [[x, y, k] for (x, y), k in walls.items()]})
        if len(found) == count:
            break
    return found


class Example(BaseModel):
    grid: int = Field(ge=2, le=15)
    walls: List[List[int]]


class KolamRequest(BaseModel):
    grid: int = Field(5, ge=2, le=15)
    count: int = Field(12, ge=1, le=48)
    symmetry: str = "full"
    single_line: bool = False
    examples: List[Example] = []
    seed: Optional[int] = None


router = APIRouter()


@router.post("/api/v1/kolams/generate")
def generate_route(r: KolamRequest):
    examples = [{"grid": e.grid, "walls": e.walls} for e in r.examples]
    return {"kolams": generate(r.grid, r.count, r.symmetry, r.single_line, examples, r.seed)}


def diamond_dots(n):
    """Return list of (x, y) dot coordinates for a 1-N-1 diamond grid (N odd)."""
    if n < 1 or n % 2 == 0:
        raise ValueError("Diamond grid size N must be a positive odd integer.")
    return [(x, y) for x in range(-(n - 1), n, 2) for y in range(-(n - 1), n, 2) if abs(x) + abs(y) <= n - 1]


def diamond_orbits(n, symmetry):
    """Group interior meeting points of a 1-N-1 diamond grid by symmetry."""
    seen, result = set(), []
    for x in range(-(n - 1), n):
        for y in range(-(n - 1), n):
            if (x + y) % 2 == 0 or abs(x) + abs(y) >= n or (x, y) in seen:
                continue
            group = {(x, y): False}
            todo = [(x, y)]
            while todo:
                a, b = todo.pop()
                images = []
                if symmetry in ("rotational", "full"):
                    images.append(((-b, a), True))
                if symmetry in ("mirror", "full"):
                    images.append(((-a, b), False))
                if symmetry == "d2":
                    images.append(((-a, b), False))
                    images.append(((a, -b), False))
                for point, swap in images:
                    if point not in group and abs(point[0]) + abs(point[1]) < n:
                        group[point] = group[(a, b)] ^ swap
                        todo.append(point)
            seen.update(group)
            result.append(list(group.items()))
    return result


def diamond_trace(n, walls):
    """Follow the lines on a 1-N-1 diamond grid and return a list of closed loops."""
    used, loops = set(), []
    for a, b in diamond_dots(n):
        ring = [(a - 1, b), (a, b - 1), (a + 1, b), (a, b + 1)]
        for i in range(4):
            p, q = ring[i], ring[(i + 1) % 4]
            if frozenset((p, q)) in used:
                continue
            dx, dy, loop = q[0] - p[0], q[1] - p[1], []
            while frozenset((p, q)) not in used:
                used.add(frozenset((p, q)))
                loop.append(p)
                if abs(q[0]) + abs(q[1]) == n:
                    if q[0] % 2 == 0:
                        dy = -dy
                    else:
                        dx = -dx
                else:
                    wall = walls.get(q, 0)
                    if wall == 1:
                        dx = -dx
                    elif wall == 2:
                        dy = -dy
                p, q = q, (q[0] + dx, q[1] + dy)
            loops.append(loop)
    return loops


def diamond_to_svg(n, loops):
    def mid(p, q):
        return f"{(p[0] + q[0]) / 2},{(p[1] + q[1]) / 2}"
    parts = []
    for loop in loops:
        k = len(loop)
        d = "M" + mid(loop[0], loop[1])
        for i in range(1, k + 1):
            c, nxt = loop[i % k], loop[(i + 1) % k]
            d += f" Q{c[0]},{c[1]} {mid(c, nxt)}"
        parts.append(f'<path d="{d}Z"/>')
    dots = "".join(f'<circle cx="{x}" cy="{y}" r=".16"/>' for x, y in diamond_dots(n))
    half = n + 0.5
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{-half} {-half} {2*half} {2*half}">'
            f'<rect x="{-half}" y="{-half}" width="100%" height="100%" fill="#7a2e1d"/>'
            f'<g fill="none" stroke="#fff" stroke-width=".13">{"".join(parts)}</g>'
            f'<g fill="#fff">{dots}</g></svg>')

