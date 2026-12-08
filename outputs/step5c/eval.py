import math
import random
from backend.learner import split_dataset, train_model, generate_one_stroke
from backend.engine import diamond_orbits

train, test = split_dataset([('data/raw/kolam19.csv', 19), ('data/raw/kolam29.csv', 29)], holdout_frac=0.2, seed=42)
model = train_model(train, 'models/diamond_model.json')
train_sets = {n: {frozenset(x['walls'].items()) for x in train if x['n'] == n} for n in (19, 29)}
test_list = {n: [x['walls'] for x in test if x['n'] == n] for n in (19, 29)}

def wilson_ci(k, n, z=1.96):
    p = k / n
    denom = 1 + z*z/n
    centre = (p + z*z/(2*n)) / denom
    half = z * math.sqrt((p*(1-p) + z*z/(4*n)) / n) / denom
    return max(0.0, centre - half), min(1.0, centre + half)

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

for n, tlim in [(19, 1.0), (29, 3.0)]:
    pts = [g[0][0] for g in diamond_orbits(n, 'none')]
    groups = diamond_orbits(n, 'd2')
    tr_p = avg_props([x['walls'] for x in train if x['n'] == n], n)
    te_p = avg_props(test_list[n], n)
    print(f"=== N={n} (train_props={tr_p}, held_props={te_p}) ===")

    # Shuffled-design null: shuffle held-out designs' choices within each orbit set
    rng_shuf = random.Random(42)
    shuf_sims = []
    for tw in test_list[n]:
        vals = [tw.get(g[0][0], 0) for g in groups]
        rng_shuf.shuffle(vals)
        sw = {}
        for g, ch in zip(groups, vals):
            if ch != 0:
                for pt, _ in g:
                    sw[pt] = ch
        best = max(sum(1 for p in pts if sw.get(p, 0) == tw2.get(p, 0)) / len(pts) for tw2 in test_list[n])
        shuf_sims.append(best)
    shuf_null = sum(shuf_sims) / len(shuf_sims)
    print(f"Shuffled-design null (max_sim_to_test): {shuf_null:.3f}")

    for label, mod, lim in [('learned', model, tlim), ('uniform', None, tlim), ('marginal_raw', model, 0.0)]:
        res = [generate_one_stroke(n, model=mod, time_limit=lim, seed=100+i) for i in range(200)]
        succ = sum(1 for r in res if r['lines'] == 1)
        lo, hi = wilson_ci(succ, 200)
        avg_t = sum(r['elapsed'] for r in res) / 200
        gen_p = avg_props([r['walls'] for r in res], n)
        chance = sum(gp * hp for gp, hp in zip(gen_p, te_p))
        sims = [max(sum(1 for p in pts if r['walls'].get(p, 0) == tw.get(p, 0)) / len(pts) for tw in test_list[n]) for r in res]
        obs_sim = sum(sims) / 200
        beats = obs_sim > shuf_null
        print(f"  [{label:12s}] (tlim={lim}s): 1-stroke={succ}/200 ({succ/2:.1f}%, 95%CI [{lo*100:.1f}%, {hi*100:.1f}%]), avg_t={avg_t:.3f}s, props={gen_p}, chance={chance:.3f}, max_sim={obs_sim:.3f}, beats_null={beats}")
