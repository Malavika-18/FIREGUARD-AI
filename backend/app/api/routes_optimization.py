from __future__ import annotations
from typing import Optional
import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.config import config
from app.core.strategy_optimizer import ObjectiveWeights, evaluate_containment_corridors, run_strategy

router = APIRouter(prefix="/api/optimize", tags=["optimization"])


class OptimizeRequest(BaseModel):
    ignition_cells: list[tuple[int, int]] = Field(default_factory=lambda: [(31, 29), (24, 38)])  # Multi-incident default
    random_seed: int = 42
    total_steps: int = 12
    w1_burned_area: float = 1.0
    w2_containment_time: float = 0.25
    w3_resource_consumption: float = 0.10
    w4_travel_distance: float = 0.005
    w5_asset_exposure: float = 2.0
    units: list[dict] = Field(
        default_factory=lambda: [
            {"unit_id": "CREW-ALPHA", "start_position": [20, 20], "speed_m_per_min": 45.0, "capacity": 100.0, "suppression_rate": 30.0},
            {"unit_id": "CREW-BRAVO", "start_position": [42, 22], "speed_m_per_min": 40.0, "capacity": 100.0, "suppression_rate": 30.0},
            {"unit_id": "DOZER-01", "start_position": [25, 42], "speed_m_per_min": 35.0, "capacity": 150.0, "suppression_rate": 45.0},
        ]
    )


@router.post("/compare-strategies")
def compare_strategies(req: OptimizeRequest) -> dict:
    out_dir = config.processed_dir / "latest"
    if not (out_dir / "elevation_64x64.npy").exists():
        raise HTTPException(status_code=404, detail="Processed 64x64 layers not found. Run /api/datasets/process first.")

    elev = np.load(out_dir / "elevation_64x64.npy")
    slope = np.load(out_dir / "slope_64x64.npy")
    veg = np.load(out_dir / "vegetation_64x64.npy")
    fm = np.load(out_dir / "fuel_moisture_64x64.npy")
    wdf = pd.read_csv(out_dir / "weather_timeseries.csv")
    weather_steps = wdf.to_dict(orient="records")

    weights = ObjectiveWeights(
        w1_burned_area=req.w1_burned_area,
        w2_containment_time=req.w2_containment_time,
        w3_resource_consumption=req.w3_resource_consumption,
        w4_travel_distance=req.w4_travel_distance,
        w5_asset_exposure=req.w5_asset_exposure,
    )

    res_a = run_strategy("NO_INTERVENTION", elev, slope, veg, fm, req.ignition_cells, weather_steps, req.units, req.total_steps, req.random_seed, weights)
    res_b = run_strategy("BASELINE_DISPATCH", elev, slope, veg, fm, req.ignition_cells, weather_steps, req.units, req.total_steps, req.random_seed, weights)
    res_c = run_strategy("FIREGUARD_OPTIMISED", elev, slope, veg, fm, req.ignition_cells, weather_steps, req.units, req.total_steps, req.random_seed, weights)
    corridors = evaluate_containment_corridors(elev, slope, veg, fm, req.ignition_cells, weather_steps, req.random_seed)

    return {
        "random_seed": req.random_seed,
        "weights": req.model_dump(include={"w1_burned_area", "w2_containment_time", "w3_resource_consumption", "w4_travel_distance", "w5_asset_exposure"}),
        "strategy_a_no_intervention": res_a,
        "strategy_b_baseline": res_b,
        "strategy_c_optimised": res_c,
        "corridor_intelligence": corridors,
    }
