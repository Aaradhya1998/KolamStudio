# Kolam Studio (prototype)

A prototype that learns the structure of one-stroke pulli kolams from a dataset and generates new symmetric designs on a diamond dot grid.

**Status:** working prototype. The generator produces valid symmetric single-stroke designs. The learned model reproduces the dataset's proportions when sampled directly, but the single-stroke search does not keep those proportions, so generated designs do not yet match the dataset's overall style.

## Quick start

```
python -m venv .venv
.venv\Scripts\activate            # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
uvicorn backend.main:app --reload
```

Open http://localhost:8000 (generator page) and http://localhost:8000/docs (API).

Tests: `python -m pytest -v`

## Data flow

See `docs/dfd.mmd` (Mermaid; renders on GitHub or with a Mermaid viewer extension).

```mermaid
flowchart LR
    U([User]) -->|N, count, symmetry, single-stroke| UI[Web page]
    UI -->|POST /api/v1/generate| API[FastAPI backend]
    API -->|choices, SVG| UI
    CSV[(data/raw CSV)] --> P[Parser: dataset.py]
    P -->|visits| L[Learner: learner.py]
    L --> M[(models/diamond_model.json)]
    M --> G[Generator + search: learner.py]
    API --> G
    G -->|choices 0/1/2| E[Trace + render: engine.py]
    E --> API
    CSV -->|held-out 20%| EV[Evaluation scripts]
    M --> EV
    EV --> R[(outputs/)]
```

## Results

### Dataset parsing (verified)
- Source: "One-Stroke Dotted (Pulli) Kolam" by Seshadri Sivakumar (Kaggle). Synthetic, algorithm-generated kolams. Check the Kaggle licence before reuse.
- Files: `kolam19.csv` (400 kolams, N=19), `kolam29.csv` (100, N=29), `kolam109.csv` (100, N=109).
- All 600 kolams close, with no repeated edges or duplicates.
- Dot counts match the hypothesis: 181, 421 and 5,941 dots (even integer (x, y) with |x| + |y| ≤ N−1).
- All kolams have left-right, top-bottom and 180° symmetry.
- **All 600 kolams rebuild exactly** from their cross/wall choices using `diamond_trace` (step 4 check: segment sets match the CSV).

### Learned statistics (sampled directly, no search)
Zone + parity model, 1,000 samples per size, proportions `(cross, vertical, horizontal)`:

| Size | Training | Held-out | Raw learned sample |
|---|---|---|---|
| N=19 | (0.621, 0.185, 0.194) | (0.624, 0.189, 0.188) | (0.616, 0.191, 0.193) |
| N=29 | (0.611, 0.192, 0.197) | (0.605, 0.196, 0.199) | (0.615, 0.190, 0.195) |

The model reproduces the marginal proportions within about 0.005.

### Single-stroke search (what goes wrong)
- Uniform random flips push the output toward (1/3, 1/3, 1/3). Learned output drifts to about 0.38 cross.
- Accepting every loop-merging move (`new_k < best_k`) overshoots to about 0.69 cross.
- Adding a proportion constraint (within 0.03 of training) keeps the statistics, but lowers success.

### Final evaluation (200 trials per method, seeds 100–299, N=19 and N=29)

| Size | Method | Time limit | Single-stroke rate | Proportions | Similarity vs proportion-matched null |
|---|---|---|---|---|---|
| 19 | Learned (constrained) | 1.0 s | 80/200 (40.0%, CI 33.5–46.9%) | (0.604, 0.198, 0.198) | 0.694 vs 0.573 (+0.121) |
| 19 | Uniform | 1.0 s | 199/200 (99.5%) | (0.382, 0.310, 0.308) | 0.466 vs 0.460 (+0.006) |
| 29 | Learned (constrained) | 3.0 s | 20/200 (10.0%, CI 6.6–14.9%) | (0.621, 0.188, 0.191) | 0.611 vs 0.512 (+0.099) |
| 29 | Uniform | 3.0 s | 165/200 (82.5%) | (0.370, 0.314, 0.315) | 0.408 vs 0.404 (+0.004) |

Reading: the constrained learned designs are closer to held-out kolams than a proportion-matched shuffle, but they are valid single strokes far less often. Uniform designs are valid far more often, and they sit on their null, so their similarity is no better than shuffling.

### Rendering check
- Straight-segment rendering looked boxy. Quadratic curves through edge midpoints, with the meeting point as control, give rounded loops like the dataset.
- A 3-design check at N=19 (seeds 100–107, 1.0 s limit) found 3 valid single-stroke designs in 8 attempts.
- Visual comparison with `kolam19-0.jpg`: the rendering style matches. The overall arrangement does not: the dataset has a stronger central cross and more open space.

## What the project shows
1. Parsing and rebuilding the dataset is exact.
2. Valid symmetric single-stroke generation works, with success depending strongly on grid size and time limit.
3. The learned marginal statistics match the dataset when sampled directly.
4. Keeping single-stroke validity pulls the output away from those statistics. This is the main open problem.

## Limitations
- Single-stroke success falls sharply with grid size under the constrained search (10% at N=29).
- Sizes 5 and 9 have no held-out data, so their results are not evaluated.
- Similarity is measured as agreement of interior choices, which is a weak measure of visual style.
- Only 3 rendered designs have been checked by eye.
- The time-limit sweep (step 5e) was stopped before it finished, so the effect of the time limit is only partly measured.
- Early evaluation outputs (`step5e_old`, uncurved PNGs) are superseded and should not be used.

## Technical details

### Encoding
- Dots sit at even integer (x, y) with |x| + |y| ≤ N−1. Meeting points are the points with x + y odd.
- Each interior meeting point has a choice: `0` cross, `1` vertical wall, `2` horizontal wall.
- Orbits: under D2 symmetry (left-right and top-bottom mirrors), choices on mirrored meeting points are tied together, with orientation flipped for the swapped axis.
- `diamond_trace(N, walls)` follows the strands from the choices and returns closed loops. A single-stroke design has exactly one loop.
- Zones: centre, middle, edge, by Chebyshev-style distance from the centre divided into three bands.
- Parity: whether the meeting point's x coordinate is odd (0) or even (1).

### CSV conversion (`backend/dataset.py`)
- Each CSV row is one visit to a meeting point. Whole-number coordinates mean a cross. A half-integer coordinate means a wall, drawn half a unit short of the meeting point. `classify_walls` chooses the meeting point by odd coordinate sum.
- Rows are never skipped, collapsed or inserted.

### Learner and search (`backend/learner.py`)
- `train_model`: counts choices by (zone, parity) over training kolams, with add-one smoothing. Saved to `models/diamond_model.json`.
- Split: 80/20 per file, seed 42.
- `generate_one_stroke`: samples orbits from the model, then repeatedly flips one orbit's choice. Accepts by Metropolis on the model probability, with a loop-count rule and a 1% chance of accepting a worse loop count, and a proportion bound of 0.03.
- Stops at a time limit, returning the design only if it is a single stroke.

### Rendering (`backend/engine.py`)
- `diamond_to_svg` and the PNG renderer draw each loop as quadratic curves through edge midpoints, with the meeting point as the control point.
- The PNG renderer is used only for saved designs, and only single-stroke designs are saved.

### API
- `GET /` health check, `GET /docs` interactive docs, `GET /` page.
- `POST /api/v1/generate` with dot size, count, symmetry and single-stroke options. Returns SVG and choices.

### Files
```
kolam-studio/
├── README.md
├── requirements.txt
├── backend/
│   ├── main.py        API routes
│   ├── engine.py      grid, tracing, rendering
│   ├── dataset.py     CSV parsing and conversion
│   └── learner.py     training, search, sampling
├── frontend/index.html
├── models/diamond_model.json
├── data/raw/          Kaggle data (not committed)
├── tests/             pytest suite
├── docs/dfd.mmd       data flow diagram
└── outputs/           evaluation scripts and results
```

## Dataset and licence
Seshadri Sivakumar, "One-Stroke Dotted (Pulli) Kolam", Kaggle. Check the licence on the dataset page before sharing or publishing. The related paper is in npj Heritage Science (2026). The dataset is algorithm-generated, not hand-drawn, so describe it as synthetic.
