from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes_datasets import router as datasets_router
from app.api.routes_prediction import router as prediction_router
from app.api.routes_simulation import router as simulation_router
from app.api.routes_agents import router as agents_router
from app.api.routes_optimization import router as optimization_router
from app.api.routes_demo import router as demo_router
from app.api.routes_sentinel import router as sentinel_router
from app.api.routes_adaption import router as adaption_router

app = FastAPI(
    title="FIREGUARD AI",
    description="Autonomous Wildfire Digital Twin, Prediction and Containment Intelligence",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(datasets_router)
app.include_router(prediction_router)
app.include_router(simulation_router)
app.include_router(agents_router)
app.include_router(optimization_router)
app.include_router(demo_router)
app.include_router(sentinel_router)
app.include_router(adaption_router)


@app.get("/health")
def health_check() -> dict:
    return {"status": "ok", "service": "fireguard-ai-backend"}


_DIST_DIR = Path(__file__).resolve().parent.parent.parent / "frontend" / "dist"
if _DIST_DIR.exists():
    _ASSETS_DIR = _DIST_DIR / "assets"
    if _ASSETS_DIR.exists():
        app.mount("/assets", StaticFiles(directory=str(_ASSETS_DIR)), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        candidate = _DIST_DIR / full_path
        if full_path and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(_DIST_DIR / "index.html")
