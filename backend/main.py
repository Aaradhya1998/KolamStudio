from pathlib import Path
from typing import List, Optional
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from backend.engine import diamond_orbits, diamond_to_svg, router as engine_router
from backend.learner import diamond_zone, generate_one_stroke, load_model

app = FastAPI(title="Kolam Studio")
app.include_router(engine_router)

FRONTEND_INDEX = Path(__file__).resolve().parent.parent / "frontend" / "index.html"
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "diamond_model.json"


class LikedDesign(BaseModel):
    n: int = Field(ge=3, le=29)
    choices: List[List[int]]


class GenerateRequest(BaseModel):
    n: int = Field(19, ge=3, le=29)
    count: int = Field(6, ge=1, le=24)
    symmetry: str = "d2"
    method: str = "learned"
    single_stroke: bool = True
    liked: List[LikedDesign] = []


@app.get("/")
def index():
    return FileResponse(FRONTEND_INDEX)


def _blend_liked_model(base_model, liked: List[LikedDesign]):
    if not liked:
        return base_model
    counts = [[c[:] for c in z] for z in base_model["counts"]]
    weight = 20
    for item in liked:
        walls = {(x, y): ch for x, y, ch in item.choices}
        for group in diamond_orbits(item.n, "none"):
            p = group[0][0]
            z = diamond_zone(p, item.n)
            par = 0 if p[0] % 2 != 0 else 1
            ch = walls.get(p, 0)
            counts[z][par][ch] += weight
    probs = [[[c / sum(counts[z][par]) for c in counts[z][par]] for par in range(2)] for z in range(3)]
    return {"probs": probs, "counts": counts}


@app.post("/api/v1/generate")
def generate_diamond(req: GenerateRequest):
    if req.n % 2 == 0:
        raise HTTPException(status_code=422, detail="n must be odd")
    model = None
    if req.method == "learned":
        if not MODEL_PATH.exists():
            raise HTTPException(status_code=500, detail="Learned model not found")
        model = _blend_liked_model(load_model(MODEL_PATH), req.liked)

    tlim = (1.5 if req.n <= 19 else 3.0) if req.single_stroke else 0.0
    designs, seen = [], set()
    max_attempts = req.count * 5 if req.single_stroke else req.count
    for _ in range(max_attempts):
        res = generate_one_stroke(req.n, model=model, time_limit=tlim, symmetry=req.symmetry)
        if req.single_stroke and res["lines"] != 1:
            continue
        key = frozenset(res["walls"].items())
        if key in seen:
            continue
        seen.add(key)
        designs.append({
            "svg": diamond_to_svg(req.n, res["loops"]),
            "lines": res["lines"],
            "choices": [[x, y, ch] for (x, y), ch in res["walls"].items()],
        })
        if len(designs) >= req.count:
            break
    return {"designs": designs}
