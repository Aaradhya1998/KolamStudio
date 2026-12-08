import json
import random
import time
from pathlib import Path
from backend.learner import split_dataset, load_model, diamond_zone, _sample_choice, generate_one_stroke
from backend.engine import diamond_orbits, diamond_trace

train, test = split_dataset([('data/raw/kolam19.csv', 19), ('data/raw/kolam29.csv', 29)], holdout_frac=0.2, seed=42)
saved_model = load_model('models/diamond_model.json')

# 4. Check saved models/diamond_model.json against training counts
counts_4d = [[[[1, 1, 1] for _ in range(3)] for _ in range(2)] for _ in range(3)]
for item in train:
    n, visits = item['n'], item['visits']
    m = len(visits)
    for i, (p, ch) in enumerate(visits):
        if abs(p[0]) + abs(p[1]) >= n:
            continue
        prev_ch = visits[(i - 1) % m][1]
        z = diamond_zone(p, n)
        parity = 0 if p[0] % 2 != 0 else 1
        counts_4d[z][parity][prev_ch][ch] += 1

print("4. Saved model schema shape:", len(saved_model['counts']), len(saved_model['counts'][0]), len(saved_model['counts'][0][0]), len(saved_model['counts'][0][0][0]))
print("   Matches training counts exactly:", saved_model['counts'] == counts_4d)

# 3. Worked example of neighbour definition
ex = train[0]
print(f"\n3. Worked example (training, N={ex['n']}):")
print(f"   visits[0]={ex['visits'][0]}, visits[1]={ex['visits'][1]} -> prev_choice for visits[1] is visits[0][1]={ex['visits'][0][1]}")
g19 = diamond_orbits(19, 'd2')
print(f"   Generation orbit[0][0]={g19[0][0][0]}, orbit[1][0]={g19[1][0][0]} (spatially adjacent along x/y scan, NOT path-connected)")
print("   Same definition? NO.")

# 2. Raw-sample 1000 designs with NO prev_choice context (zone + parity marginal)
marg_counts = [[[1, 1, 1], [1, 1, 1]] for _ in range(3)]
zone_counts = [[1, 1, 1] for _ in range(3)]
for item in train:
    n, walls = item['n'], item['walls']
    for g in diamond_orbits(n, 'none'):
        p = g[0][0]
        z = diamond_zone(p, n)
        par = 0 if p[0] % 2 != 0 else 1
        ch = walls.get(p, 0)
        marg_counts[z][par][ch] += 1
        zone_counts[z][ch] += 1

marg_probs = [[[c / sum(marg_counts[z][par]) for c in marg_counts[z][par]] for par in range(2)] for z in range(3)]
zone_probs = [[c / sum(zone_counts[z]) for c in zone_counts[z]] for z in range(3)]

def wall_props(n, walls):
    pts = [g[0][0] for g in diamond_orbits(n, 'none')]
    t = len(pts)
    return (
        sum(1 for p in pts if walls.get(p, 0) == 0) / t,
        sum(1 for p in pts if walls.get(p, 0) == 1) / t,
        sum(1 for p in pts if walls.get(p, 0) == 2) / t,
    )

def avg_props(items, n):
    ps = [wall_props(n, w) for w in items]
    return tuple(round(sum(p[i] for p in ps) / len(ps), 3) for i in range(3))

print("\n2. Raw sampling (1000 designs, D2, NO prev_choice, zone+parity marginal):")
for n in (19, 29):
    rng = random.Random(42)
    groups = diamond_orbits(n, 'd2')
    raw_w = []
    for _ in range(1000):
        w = {}
        for g in groups:
            p = g[0][0]
            ch = _sample_choice(rng, marg_probs[diamond_zone(p, n)][0 if p[0] % 2 != 0 else 1])
            if ch != 0:
                for pt, _ in g:
                    w[pt] = ch
        raw_w.append(w)
    print(f"   N={n}: props={avg_props(raw_w, n)}")

# 5 & 6. Accepted/rejected flips + marginal-frequency baseline (N=19, 50 trials, tlim=1.0s)
print("\n5 & 6. Search flips & marginal-frequency baseline (N=19, 50 trials, tlim=1.0s):")
test19 = [x['walls'] for x in test if x['n'] == 19]
pts19 = [g[0][0] for g in diamond_orbits(19, 'none')]
groups19 = diamond_orbits(19, 'd2')
accepted_total, rejected_total = 0, 0
marg_res = []
for i in range(50):
    rng = random.Random(100 + i)
    gc = [_sample_choice(rng, zone_probs[diamond_zone(g[0][0], 19)]) for g in groups19]
    w = {}
    for g, ch in zip(groups19, gc):
        if ch != 0:
            for pt, _ in g:
                w[pt] = ch
    loops = diamond_trace(19, w)
    best_k = len(loops)
    t0 = time.perf_counter()
    acc, rej = 0, 0
    while best_k != 1 and (time.perf_counter() - t0) < 1.0:
        gi = rng.randrange(len(groups19))
        old_ch = gc[gi]
        new_ch = rng.choice([c for c in (0, 1, 2) if c != old_ch])
        for pt, _ in groups19[gi]:
            if new_ch == 0: w.pop(pt, None)
            else: w[pt] = new_ch
        new_k = len(diamond_trace(19, w))
        if new_k <= best_k or rng.random() < 0.05:
            gc[gi] = new_ch
            best_k = new_k
            acc += 1
        else:
            for pt, _ in groups19[gi]:
                if old_ch == 0: w.pop(pt, None)
                else: w[pt] = old_ch
            rej += 1
    accepted_total += acc
    rejected_total += rej
    marg_res.append((best_k, w))

succ = sum(1 for k, _ in marg_res if k == 1)
sims = [max(sum(1 for p in pts19 if w.get(p, 0) == tw.get(p, 0)) / len(pts19) for tw in test19) for _, w in marg_res]
print(f"   Marginal-freq baseline N=19: 1-stroke={succ}/50, props={avg_props([w for _, w in marg_res], 19)}, avg_acc={accepted_total/50:.1f}, avg_rej={rejected_total/50:.1f}, max_sim_to_test={sum(sims)/50:.3f}")
