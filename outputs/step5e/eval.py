import math
import os
import random
from PIL import Image, ImageDraw
from backend.learner import split_dataset, load_model, generate_one_stroke
from backend.engine import diamond_orbits, diamond_dots

os.makedirs('outputs/step5e', exist_ok=True)
train, test = split_dataset([('data/raw/kolam19.csv', 19), ('data/raw/kolam29.csv', 29)], holdout_frac=0.2, seed=42)
model = load_model('models/diamond_model.json')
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

def pct(vals, q):
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[idx]

def top5_mean(w, tws, pts):
    sims = sorted((sum(1 for p in pts if w.get(p, 0) == tw.get(p, 0)) / len(pts) for tw in tws), reverse=True)
    return sum(sims[:5]) / 5

def save_png(n, loops, out_path):
    size = 400
    img = Image.new('RGB', (size, size), 'white')
    draw = ImageDraw.Draw(img)
    scale = (size - 32) / (2 * n)
    def to_px(x, y): return (size/2 + x*scale, size/2 - y*scale)
    for loop in loops:
        k = len(loop)
        pts = []
        for i in range(k):
            p0 = loop[i]
            c = loop[(i + 1) % k]
            p2 = loop[(i + 2) % k]
            m1x, m1y = (p0[0] + c[0]) / 2, (p0[1] + c[1]) / 2
            m2x, m2y = (c[0] + p2[0]) / 2, (c[1] + p2[1]) / 2
            for s in range(6):
                t = s / 6
                u = 1 - t
                qx = u*u*m1x + 2*u*t*c[0] + t*t*m2x
                qy = u*u*m1y + 2*u*t*c[1] + t*t*m2y
                pts.append(to_px(qx, qy))
        pts.append(pts[0])
        draw.line(pts, fill='black', width=2)
    for dx, dy in diamond_dots(n):
        px, py = to_px(dx, dy)
        draw.ellipse([px-2, py-2, px+2, py+2], fill='#c0392b')
    img.save(out_path)

for n, tlims in [(19, [1.0, 5.0, 30.0]), (29, [3.0])]:
    pts = [g[0][0] for g in diamond_orbits(n, 'none')]
    groups = diamond_orbits(n, 'd2')
    for tlim in tlims:
        for label, mod in [('learned', model), ('uniform', None)]:
            res = []
            for i in range(200):
                seed = 100 + i
                r = generate_one_stroke(n, model=mod, time_limit=tlim, seed=seed)
                res.append((seed, r))
                print(f"trial {i+1}/200 N={n} tlim={tlim} {label} {r['lines']==1} {r['elapsed']:.3f}s", flush=True)
                if n == 19 and tlim == 1.0 and i < 6 and r['lines'] == 1:
                    save_png(n, r['loops'], f"outputs/step5e/{label}_n19_seed{seed}.png")

            succ_res = [r for _, r in res if r['lines'] == 1]
            succ = len(succ_res)
            lo, hi = wilson_ci(succ, 200)
            avg_t = sum(r['elapsed'] for _, r in res) / 200
            gen_p = avg_props([r['walls'] for _, r in res], n)

            # Duplicates, exact training copies, near-duplicates (>95%) among single-stroke designs
            seen, dups, copies, near_dups = set(), 0, 0, 0
            gw_list = []
            for r in succ_res:
                k = frozenset(r['walls'].items())
                if k in seen: dups += 1
                seen.add(k)
                if k in train_sets[n]: copies += 1
                for gw in gw_list:
                    if sum(1 for p in pts if r['walls'].get(p, 0) == gw.get(p, 0)) / len(pts) > 0.95:
                        near_dups += 1
                        break
                gw_list.append(r['walls'])

            # Top-5 held-out matches + proportion-matched null
            t5_vals = [top5_mean(r['walls'], test_list[n], pts) for _, r in res]
            rng_shuf = random.Random(42)
            null_vals = []
            for _, r in res:
                vals = [r['walls'].get(g[0][0], 0) for g in groups]
                rng_shuf.shuffle(vals)
                sw = {}
                for g, ch in zip(groups, vals):
                    if ch != 0:
                        for pt, _ in g:
                            sw[pt] = ch
                null_vals.append(top5_mean(sw, test_list[n], pts))

            print(f"SUMMARY N={n} tlim={tlim}s [{label:7s}]: 1-stroke={succ}/200 ({succ/2:.1f}%, 95%CI [{lo*100:.1f}%, {hi*100:.1f}%]), avg_t={avg_t:.3f}s, props={gen_p}, 1s_dups={dups}, 1s_near_dups={near_dups}, 1s_train_copies={copies}, top5_med={pct(t5_vals,0.5):.3f} (p10={pct(t5_vals,0.1):.3f}, p90={pct(t5_vals,0.9):.3f}), null_med={pct(null_vals,0.5):.3f}", flush=True)

    # Structural control: zone+parity with NO stroke constraint
    ctrl_res = [generate_one_stroke(n, model=model, time_limit=0.0, seed=100+i) for i in range(200)]
    t5_ctrl = [top5_mean(r['walls'], test_list[n], pts) for r in ctrl_res]
    print(f"SUMMARY N={n} [not valid kolams - no stroke constraint]: props={avg_props([r['walls'] for r in ctrl_res], n)}, top5_med={pct(t5_ctrl,0.5):.3f} (p10={pct(t5_ctrl,0.1):.3f}, p90={pct(t5_ctrl,0.9):.3f})", flush=True)
