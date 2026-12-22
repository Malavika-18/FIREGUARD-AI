from __future__ import annotations
from typing import Optional
import uuid
import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.config import config
from app.core.fire_engine import SimulationParams, WildfireSimulator

router = APIRouter(prefix="/api/sim", tags=["simulation"])

# In-memory active simulation sessions
SIM_SESSIONS: dict[str, WildfireSimulator] = {}


class CreateSimRequest(BaseModel):
    ignition_cells: list[tuple[int, int]] = Field(default_factory=lambda: [(31, 29)])
    random_seed: int = 42
    base_spread_prob: float = 0.32
    wind_coeff: float = 0.12
    slope_coeff: float = 2.2


class IgniteRequest(BaseModel):
    cells: list[tuple[int, int]]


@router.post("/create")
def create_simulation(req: CreateSimRequest) -> dict:
    out_dir = config.processed_dir / "latest"
    if not (out_dir / "elevation_64x64.npy").exists():
        raise HTTPException(status_code=404, detail="Processed 64x64 layers not found. Run /api/datasets/process first.")

    elev = np.load(out_dir / "elevation_64x64.npy")
    slope = np.load(out_dir / "slope_64x64.npy")
    veg = np.load(out_dir / "vegetation_64x64.npy")
    fm = np.load(out_dir / "fuel_moisture_64x64.npy")
    wdf = pd.read_csv(out_dir / "weather_timeseries.csv")

    params = SimulationParams(
        base_spread_prob=req.base_spread_prob,
        wind_coeff=req.wind_coeff,
        slope_coeff=req.slope_coeff,
    )
    sim_id = str(uuid.uuid4())[:8]
    SIM_SESSIONS[sim_id] = WildfireSimulator(
        elevation=elev,
        slope=slope,
        vegetation=veg,
        fuel_moisture=fm,
        ignition_cells=req.ignition_cells,
        weather_steps=wdf.to_dict(orient="records"),
        random_seed=req.random_seed,
        params=params,
    )
    return {"sim_id": sim_id, "random_seed": req.random_seed, "status": "created"}


@router.post("/{sim_id}/step")
def step_simulation(sim_id: str) -> dict:
    sim = SIM_SESSIONS.get(sim_id)
    if not sim:
        raise HTTPException(status_code=404, detail="Simulation not found.")
    if sim.is_paused:
        return {"status": "paused", "clock_min": sim.clock_min}
    metrics = sim.step()
    return {"status": "stepped", "metrics": metrics, "state_grid": sim.state.tolist()}


@router.post("/{sim_id}/run")
def run_steps(sim_id: str, steps: int = 12) -> dict:
    sim = SIM_SESSIONS.get(sim_id)
    if not sim:
        raise HTTPException(status_code=404, detail="Simulation not found.")
    for _ in range(steps):
        if sim.is_paused:
            break
        sim.step()
    return {
        "status": "completed",
        "step_count": sim.step_count,
        "clock_min": sim.clock_min,
        "metrics_history": sim.metrics_history,
        "wind_shift_events": sim.wind_shift_events,
    }


@router.post("/{sim_id}/pause")
def pause_simulation(sim_id: str) -> dict:
    sim = SIM_SESSIONS.get(sim_id)
    if not sim:
        raise HTTPException(status_code=404, detail="Simulation not found.")
    sim.is_paused = True
    return {"status": "paused", "clock_min": sim.clock_min}


@router.post("/{sim_id}/resume")
def resume_simulation(sim_id: str) -> dict:
    sim = SIM_SESSIONS.get(sim_id)
    if not sim:
        raise HTTPException(status_code=404, detail="Simulation not found.")
    sim.is_paused = False
    return {"status": "resumed", "clock_min": sim.clock_min}


@router.post("/{sim_id}/reset")
def reset_simulation(sim_id: str) -> dict:
    sim = SIM_SESSIONS.get(sim_id)
    if not sim:
        raise HTTPException(status_code=404, detail="Simulation not found.")
    sim.reset()
    return {"status": "reset", "clock_min": sim.clock_min}


@router.post("/{sim_id}/ignite")
def add_ignition_points(sim_id: str, req: IgniteRequest) -> dict:
    sim = SIM_SESSIONS.get(sim_id)
    if not sim:
        raise HTTPException(status_code=404, detail="Simulation not found.")
    added = sum(1 for r, c in req.cells if sim.add_ignition(r, c))
    return {"status": "ignited", "added_cells": added}


@router.get("/{sim_id}/history")
def get_simulation_history(sim_id: str) -> dict:
    sim = SIM_SESSIONS.get(sim_id)
    if not sim:
        raise HTTPException(status_code=404, detail="Simulation not found.")
    return {
        "sim_id": sim_id,
        "random_seed": sim.random_seed,
        "metrics_history": sim.metrics_history,
        "state_history": sim.state_history,
        "wind_shift_events": sim.wind_shift_events,
    }
