from __future__ import annotations
from typing import Optional
import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.config import config
from app.core.containment_agents import AgentCoordinator, FirefightingUnit
from app.core.fire_engine import WildfireSimulator

router = APIRouter(prefix="/api/agents", tags=["agents"])


class UnitSpec(BaseModel):
    unit_id: str
    start_position: tuple[int, int]
    speed_m_per_min: float = 40.0
    capacity: float = 100.0
    suppression_rate: float = 30.0


class AgentSimRequest(BaseModel):
    ignition_cells: list[tuple[int, int]] = Field(default_factory=lambda: [(31, 29)])
    random_seed: int = 42
    total_steps: int = 12
    units: list[UnitSpec] = Field(
        default_factory=lambda: [
            UnitSpec(unit_id="CREW-ALPHA", start_position=(20, 20), speed_m_per_min=45.0),
            UnitSpec(unit_id="CREW-BRAVO", start_position=(42, 22), speed_m_per_min=40.0),
            UnitSpec(unit_id="DOZER-01", start_position=(25, 42), speed_m_per_min=35.0, capacity=150.0, suppression_rate=45.0),
        ]
    )


@router.post("/simulate")
def simulate_coordinated_containment(req: AgentSimRequest) -> dict:
    out_dir = config.processed_dir / "latest"
    if not (out_dir / "elevation_64x64.npy").exists():
        raise HTTPException(status_code=404, detail="Processed 64x64 layers not found. Run /api/datasets/process first.")

    elev = np.load(out_dir / "elevation_64x64.npy")
    slope = np.load(out_dir / "slope_64x64.npy")
    veg = np.load(out_dir / "vegetation_64x64.npy")
    fm = np.load(out_dir / "fuel_moisture_64x64.npy")
    wdf = pd.read_csv(out_dir / "weather_timeseries.csv")

    sim = WildfireSimulator(
        elevation=elev,
        slope=slope,
        vegetation=veg,
        fuel_moisture=fm,
        ignition_cells=req.ignition_cells,
        weather_steps=wdf.to_dict(orient="records"),
        random_seed=req.random_seed,
    )
    units = [
        FirefightingUnit(
            unit_id=u.unit_id,
            position=u.start_position,
            speed_m_per_min=u.speed_m_per_min,
            capacity=u.capacity,
            remaining_resource=u.capacity,
            suppression_rate=u.suppression_rate,
        )
        for u in req.units
    ]
    coordinator = AgentCoordinator(units=units)

    timeline = []
    for _ in range(req.total_steps):
        fire_metrics = sim.step()
        unit_states = coordinator.step(sim)
        timeline.append({
            "step": fire_metrics["step"],
            "timestamp_min": fire_metrics["timestamp_min"],
            "fire_metrics": fire_metrics,
            "units": unit_states,
        })

    return {
        "note": "Virtual simulation units only — not actual dispatched emergency services.",
        "routing_mode": coordinator.routing_mode,
        "random_seed": req.random_seed,
        "timeline": timeline,
        "final_units": [u.to_dict() for u in units],
    }
