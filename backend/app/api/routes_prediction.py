from __future__ import annotations
from typing import Any, Optional
import json
import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.config import config
from app.core.fire_engine import run_fire_spread_simulation
from app.core.geospatial import compute_projected_grid
from app.core.ignition_risk import train_and_predict_ignition_ml
from app.core.uncertainty import run_ensemble_uncertainty
from app.core.vulnerability import compute_vulnerability_score

router = APIRouter(prefix="/api/predict", tags=["prediction"])


class PredictionRequest(BaseModel):
    ignition_cells: list[tuple[int, int]] = Field(default_factory=lambda: [(31, 29)])
    random_seed: int = 42
    n_ensemble_runs: int = 10
    total_steps: int = 12
    temp_c: Optional[float] = None
    rh_pct: Optional[float] = None
    wind_speed_ms: Optional[float] = None
    wind_dir_deg: Optional[float] = None
    assets_geojson: Optional[dict[str, Any]] = None


def _load_processed_layers() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict], dict]:
    out_dir = config.processed_dir / "latest"
    if not (out_dir / "elevation_64x64.npy").exists():
        raise HTTPException(
            status_code=404,
            detail="Processed 64x64 layers not found. Run /api/datasets/process first.",
        )
    elev = np.load(out_dir / "elevation_64x64.npy")
    slope = np.load(out_dir / "slope_64x64.npy")
    veg = np.load(out_dir / "vegetation_64x64.npy")
    fm = np.load(out_dir / "fuel_moisture_64x64.npy")
    hist_fire = (
        np.load(out_dir / "historical_fire_64x64.npy")
        if (out_dir / "historical_fire_64x64.npy").exists()
        else np.zeros((64, 64), dtype=np.float32)
    )
    wdf = pd.read_csv(out_dir / "weather_timeseries.csv")
    weather_steps = wdf.to_dict(orient="records")
    meta = json.loads((out_dir / "metadata.json").read_text(encoding="utf-8"))
    return elev, slope, veg, fm, hist_fire, weather_steps, meta


@router.post("/ignition-risk")
def predict_ignition_risk(req: PredictionRequest) -> dict:
    elev, slope, veg, fm, hist_fire, weather_steps, _ = _load_processed_layers()
    w0 = weather_steps[0] if weather_steps else {}
    res = train_and_predict_ignition_ml(
        elevation=elev,
        slope=slope,
        vegetation=veg,
        fuel_moisture=fm,
        historical_fire=hist_fire,
        temp_c=req.temp_c if req.temp_c is not None else float(w0.get("temp_c", 25.0)),
        rh_pct=req.rh_pct if req.rh_pct is not None else float(w0.get("rh_pct", 40.0)),
        wind_speed_ms=req.wind_speed_ms if req.wind_speed_ms is not None else float(w0.get("wind_speed_ms", 5.0)),
        random_seed=req.random_seed,
    )
    res["risk_grid"] = res["risk_grid"].tolist()
    return res


@router.post("/spread-forecast")
def forecast_fire_spread(req: PredictionRequest) -> dict:
    elev, slope, veg, fm, _, weather_steps, _ = _load_processed_layers()
    sim = run_fire_spread_simulation(
        elevation=elev,
        slope=slope,
        vegetation=veg,
        fuel_moisture=fm,
        ignition_cells=req.ignition_cells,
        weather_steps=weather_steps,
        total_steps=req.total_steps,
        random_seed=req.random_seed,
    )
    sim.pop("final_state_grid", None)
    return sim


@router.post("/uncertainty")
def estimate_uncertainty(req: PredictionRequest) -> dict:
    elev, slope, veg, fm, _, weather_steps, _ = _load_processed_layers()
    return run_ensemble_uncertainty(
        elevation=elev,
        slope=slope,
        vegetation=veg,
        fuel_moisture=fm,
        ignition_cells=req.ignition_cells,
        weather_steps=weather_steps,
        total_steps=req.total_steps,
        n_runs=req.n_ensemble_runs,
        base_seed=req.random_seed,
    )


@router.post("/vulnerability")
def assess_vulnerability(req: PredictionRequest) -> dict:
    elev, slope, veg, fm, _, weather_steps, meta = _load_processed_layers()
    ens = run_ensemble_uncertainty(
        elevation=elev,
        slope=slope,
        vegetation=veg,
        fuel_moisture=fm,
        ignition_cells=req.ignition_cells,
        weather_steps=weather_steps,
        total_steps=req.total_steps,
        n_runs=req.n_ensemble_runs,
        base_seed=req.random_seed,
    )
    prob_burn = np.asarray(ens["probability_of_burn"], dtype=np.float32)
    transform, _, _ = compute_projected_grid(tuple(meta["bounds_wgs84"]), meta["crs"])
    return compute_vulnerability_score(
        probability_of_burn=prob_burn,
        target_crs=meta["crs"],
        target_transform=transform,
        assets_geojson=req.assets_geojson,
        ignition_cells=req.ignition_cells,
    )
