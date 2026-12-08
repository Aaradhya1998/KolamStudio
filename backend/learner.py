"""Learn cross/wall statistics from diamond-grid kolams and generate 1-stroke designs."""
import json
import random
import time
from pathlib import Path
from backend.dataset import load_csv_kolams, extract_visits, classify_walls
from backend.engine import diamond_orbits, diamond_trace


def diamond_zone(point, n):
    """0 = centre, 1 = middle, 2 = edge."""
    d = (abs(point[0]) + abs(point[1])) / n
    return min(2, int(d * 3))


def split_dataset(csv_files, holdout_frac=0.2, seed=42):
    """Split each CSV's kolams into train and held-out lists by kolam index."""
    rng = random.Random(seed)
    train, test = [], []
    for fname, n in csv_files:
        kolams = []
        for idx, pts in load_csv_kolams(fname):
            visits = extract_visits(pts)
            walls = classify_walls(n, visits)
            kolams.append({"n": n, "idx": idx, "walls": walls, "visits": visits})
        indices = list(range(len(kolams)))
        rng.shuffle(indices)
        k_test = max(1, int(len(kolams) * holdout_frac))
        test_set = set(indices[:k_test])
        for i, item in enumerate(kolams):
            (test if i in test_set else train).append(item)
    return train, test


def train_model(train_kolams, out_path="models/diamond_model.json"):
    """Learn P(choice | zone, parity) with Laplace smoothing and save to JSON."""
    counts = [[[1, 1, 1], [1, 1, 1]] for _ in range(3)]
    for item in train_kolams:
        n, walls = item["n"], item["walls"]
        for group in diamond_orbits(n, "none"):
            p = group[0][0]
            z = diamond_zone(p, n)
            parity = 0 if p[0] % 2 != 0 else 1
            ch = walls.get(p, 0)
            counts[z][parity][ch] += 1

    probs = []
    for z in range(3):
        z_probs = []
        for parity in range(2):
            tot = sum(counts[z][parity])
            z_probs.append([c / tot for c in counts[z][parity]])
        probs.append(z_probs)

    model = {"probs": probs, "counts": counts}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(model, indent=2))
    return model


def load_model(path="models/diamond_model.json"):
    return json.loads(Path(path).read_text())


def _sample_choice(rng, p_vec):
    r = rng.random()
    if r < p_vec[0]:
        return 0
    if r < p_vec[0] + p_vec[1]:
        return 1
    return 2


def generate_one_stroke(n, model=None, time_limit=1.0, seed=None, symmetry="d2"):
    """Generate a symmetric 1-stroke diamond kolam using local search."""
    rng = random.Random(seed)
    sym_key = "rotational" if symmetry == "rot" else symmetry
    groups = diamond_orbits(n, sym_key)
    uniform = [1 / 3, 1 / 3, 1 / 3]

    def orbit_probs(group):
        if model is None:
            return uniform
        p = group[0][0]
        return model["probs"][diamond_zone(p, n)][0 if p[0] % 2 != 0 else 1]

    group_choices = [_sample_choice(rng, orbit_probs(g)) for g in groups]
    walls = {}
    for g, ch in zip(groups, group_choices):
        if ch != 0:
            for pt, _ in g:
                walls[pt] = ch

    loops = diamond_trace(n, walls)
    best_k = len(loops)
    t0 = time.perf_counter()
    steps = 0
    accepted = 0
    target = (0.62, 0.19, 0.19) if model is not None else None
    counts = [group_choices.count(0), group_choices.count(1), group_choices.count(2)]
    n_groups = len(groups)
    tol = max(0.03, 1.5 / max(1, n_groups))

    while best_k != 1 and (time.perf_counter() - t0) < time_limit:
        steps += 1
        gi = rng.randrange(n_groups)
        old_ch = group_choices[gi]
        pv = orbit_probs(groups[gi])
        new_ch = rng.choice([c for c in (0, 1, 2) if c != old_ch])

        if target is not None:
            new_p = (counts[new_ch] + 1) / n_groups
            old_p = (counts[old_ch] - 1) / n_groups
            if abs(new_p - target[new_ch]) > tol and abs(new_p - target[new_ch]) > abs(counts[new_ch] / n_groups - target[new_ch]):
                continue
            if abs(old_p - target[old_ch]) > tol and abs(old_p - target[old_ch]) > abs(counts[old_ch] / n_groups - target[old_ch]):
                continue

        for pt, _ in groups[gi]:
            if new_ch == 0:
                walls.pop(pt, None)
            else:
                walls[pt] = new_ch

        new_loops = diamond_trace(n, walls)
        new_k = len(new_loops)
        ratio = pv[new_ch] / max(pv[old_ch], 1e-12)
        accept = (new_k <= best_k or rng.random() < 0.01) and (rng.random() < min(1.0, ratio))

        if accept:
            group_choices[gi] = new_ch
            counts[old_ch] -= 1
            counts[new_ch] += 1
            best_k = new_k
            loops = new_loops
            accepted += 1
        else:
            for pt, _ in groups[gi]:
                if old_ch == 0:
                    walls.pop(pt, None)
                else:
                    walls[pt] = old_ch

    elapsed = time.perf_counter() - t0
    return {
        "n": n,
        "lines": len(loops),
        "walls": walls,
        "loops": loops,
        "elapsed": elapsed,
        "steps": steps,
        "accepted": accepted,
    }
