from __future__ import annotations
import os
from pathlib import Path
from typing import Any, Literal, Optional
import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.core.bayesian_sentinel import (
    BayesianSentinelEngine,
    evaluate_cal01_temporal,
    fit_thermal_likelihoods_cal01,
    forecast_monotonic_mc,
)
from app.core.blackout_ingestion import (
    _cell_id_to_rc,
    clean_terrain_table,
    filter_packets_by_cutoff,
    load_blackout_bundle,
    normalize_thermal_packets,
)

router = APIRouter(prefix="/api/sentinel", tags=["sentinel-blackout"])

DEFAULT_ZIP = Path(
    os.getenv(
        "BLACKOUT_ZIP_PATH",
        r"C:\Users\Malavika T\.gemini\antigravity\brain\f8e38fa7-a901-45e0-951b-17f9d0351b0a\.user_uploaded\media_1798090295390_4ceef018.zip",
    )
)

_CACHE: dict[str, Any] = {}


def _get_bundle() -> dict[str, Any]:
    if "tables" not in _CACHE:
        if not DEFAULT_ZIP.exists():
            raise HTTPException(status_code=404, detail=f"BLACKOUT dataset zip not found at {DEFAULT_ZIP}")
        tables = load_blackout_bundle(DEFAULT_ZIP)
        cleaned_ter, audit = clean_terrain_table(tables["core_reference/terrain.csv"])
        fuel_grid = cleaned_ter["fuel_density"].to_numpy(dtype=np.float64).reshape(64, 64)
        tp_all = normalize_thermal_packets(tables["thermal_packets.csv"])

        # Fit likelihoods strictly on CAL01 checkpoints [18, 30, 42]
        tp_cal = tp_all[tp_all["scenario_id"] == "CAL01"]
        truth_cal = tables["calibration_truth.csv"][tables["calibration_truth.csv"]["scenario_id"] == "CAL01"]
        fit_truth = truth_cal[truth_cal["cutoff_step"].isin([18, 30, 42])]
        lik = fit_thermal_likelihoods_cal01(tp_cal[tp_cal["event_step"] <= 42], fit_truth)

        _CACHE["tables"] = tables
        _CACHE["fuel_grid"] = fuel_grid
        _CACHE["terrain_audit"] = audit
        _CACHE["tp_all"] = tp_all
        _CACHE["lik"] = lik
        _CACHE["engines"] = {}
        _CACHE["forecasts"] = {}
    return _CACHE


def _run_scenario(scenario_id: str) -> BayesianSentinelEngine:
    cache = _get_bundle()
    if scenario_id not in ("CAL01", "BLIND01", "BLIND02"):
        raise HTTPException(status_code=400, detail=f"Invalid scenario_id: {scenario_id}")
    if scenario_id not in cache["engines"]:
        tp_sc = cache["tp_all"][cache["tp_all"]["scenario_id"] == scenario_id]
        sources = sorted(cache["tables"]["sensor_sources.csv"]["source_id"].astype(str).unique().tolist())
        eng = BayesianSentinelEngine(cache["fuel_grid"], sources, cache["lik"], initial_ignition_cell="C2015")
        eng.run_until(tp_sc, max_step=66, checkpoints=[18, 30, 42, 54, 66])
        cache["engines"][scenario_id] = eng
    return cache["engines"][scenario_id]


class EvaluateCal01Request(BaseModel):
    n_rollouts: int = Field(default=250, ge=20, le=500)
    seed: int = 42


class PredictBlindRequest(BaseModel):
    scenario_id: Literal["BLIND01", "BLIND02"] = "BLIND01"
    cutoff_step: Literal[18, 30, 42, 54, 66] = 18
    n_rollouts: int = Field(default=100, ge=20, le=500)
    seed: int = 42


@router.get("/status")
def sentinel_status() -> dict[str, Any]:
    return {
        "status": "ok",
        "mission": "THE BLACKOUT — SENTINEL",
        "dataset_available": DEFAULT_ZIP.exists(),
        "grid": "64x64 @ 100m (10-min step)",
    }


@router.get("/scenarios")
def list_scenarios() -> list[dict[str, Any]]:
    cache = _get_bundle()
    return cache["tables"]["scenario_catalog.csv"].to_dict(orient="records")


@router.get("/checkpoints/{scenario_id}")
def list_checkpoints(scenario_id: str) -> list[dict[str, Any]]:
    if scenario_id not in ("CAL01", "BLIND01", "BLIND02"):
        raise HTTPException(status_code=400, detail=f"Invalid scenario_id: {scenario_id}")
    cache = _get_bundle()
    cp = cache["tables"]["checkpoints.csv"]
    return cp[cp["scenario_id"] == scenario_id].to_dict(orient="records")


@router.get("/checkpoint/{scenario_id}/{step}")
def get_checkpoint_state(scenario_id: str, step: int, n_rollouts: int = 100, seed: int = 42) -> dict[str, Any]:
    if step not in (18, 30, 42, 54, 66):
        raise HTTPException(status_code=400, detail=f"Invalid checkpoint step: {step}. Allowed: [18, 30, 42, 54, 66]")
    cache = _get_bundle()
    eng = _run_scenario(scenario_id)
    snap = eng.checkpoint_snapshots[step]

    fc_key = (scenario_id, step, n_rollouts, seed)
    if fc_key not in cache["forecasts"]:
        cache["forecasts"][fc_key] = forecast_monotonic_mc(snap, cache["fuel_grid"], n_rollouts=n_rollouts, seed=seed)
    fc = cache["forecasts"][fc_key]

    p_burn = fc["burning_now"]
    uncertainty = p_burn * (1.0 - p_burn)

    return {
        "scenario_id": scenario_id,
        "cutoff_step": step,
        "cutoff_minute": step * 10,
        "n_rollouts": n_rollouts,
        "seed": seed,
        "expected_new_area_30m_ha": round(float(fc["new_affected_3"].sum()), 2),
        "expected_new_area_60m_ha": round(float(fc["new_affected_6"].sum()), 2),
        "layers": {
            "burning_now": np.round(p_burn, 4).tolist(),
            "affected_now": np.round(fc["affected_now"], 4).tolist(),
            "new_affected_3": np.round(fc["new_affected_3"], 4).tolist(),
            "new_affected_6": np.round(fc["new_affected_6"], 4).tolist(),
            "uncertainty": np.round(uncertainty, 4).tolist(),
            "fuel_density": np.round(cache["fuel_grid"], 4).tolist(),
        },
        "trust_weights": eng.trust_history.get(step, eng.w_trust),
    }


@router.post("/evaluate-cal01")
def evaluate_cal01(req: EvaluateCal01Request) -> dict[str, Any]:
    cache = _get_bundle()
    res = evaluate_cal01_temporal(cache["tables"], n_rollouts=req.n_rollouts, seed=req.seed)
    return {"scenario_id": "CAL01", **res}


@router.post("/predict-blind")
def predict_blind(req: PredictBlindRequest) -> dict[str, Any]:
    return get_checkpoint_state(req.scenario_id, req.cutoff_step, n_rollouts=req.n_rollouts, seed=req.seed)


@router.get("/metrics/{scenario_id}")
def get_metrics(scenario_id: str) -> dict[str, Any]:
    if scenario_id not in ("CAL01", "BLIND01", "BLIND02"):
        raise HTTPException(status_code=400, detail=f"Invalid scenario_id: {scenario_id}")
    if scenario_id == "CAL01":
        cache = _get_bundle()
        return {"scenario_id": "CAL01", "type": "labelled_evaluation", **evaluate_cal01_temporal(cache["tables"], n_rollouts=100, seed=42)}
    eng = _run_scenario(scenario_id)
    return {
        "scenario_id": scenario_id,
        "type": "blind_inference_diagnostics_only",
        "note": "Ground truth is hidden for blind scenarios; no accuracy metrics are fabricated.",
        "trust_weights_final": eng.w_trust,
    }


@router.get("/sensors/{scenario_id}")
def get_sensor_diagnostics(scenario_id: str, cutoff_step: int = 66) -> dict[str, Any]:
    if scenario_id not in ("CAL01", "BLIND01", "BLIND02"):
        raise HTTPException(status_code=400, detail=f"Invalid scenario_id: {scenario_id}")
    cache = _get_bundle()
    eng = _run_scenario(scenario_id)
    tp_avail = filter_packets_by_cutoff(cache["tp_all"], cutoff_step=cutoff_step, scenario_id=scenario_id)
    sources = sorted(cache["tables"]["sensor_sources.csv"]["source_id"].astype(str).unique().tolist())

    diag = []
    for src in sources:
        sub = tp_avail[tp_avail["source_id"] == src]
        delayed = int((sub["available_step"] > sub["event_step"]).sum())
        missing = int(sub["thermal_norm"].isna().sum())
        latest_ev = int(sub["event_step"].max()) if len(sub) > 0 else None
        diag.append({
            "source_id": src,
            "trust_score": round(float(eng.trust_history.get(cutoff_step, eng.w_trust).get(src, 0.5)), 4),
            "observation_count": len(sub),
            "delayed_packet_count": delayed,
            "missing_packet_count": missing,
            "latest_event_step": latest_ev,
        })
    return {"scenario_id": scenario_id, "cutoff_step": cutoff_step, "sensors": diag}


@router.get("/resources/{scenario_id}")
def get_resource_allocations(scenario_id: str, cutoff_step: int = 66) -> dict[str, Any]:
    if scenario_id not in ("CAL01", "BLIND01", "BLIND02"):
        raise HTTPException(status_code=400, detail=f"Invalid scenario_id: {scenario_id}")
    cache = _get_bundle()
    eng = _run_scenario(scenario_id)
    snap = eng.checkpoint_snapshots.get(cutoff_step, eng.live_states[cutoff_step])
    p_burn = snap[:, :, 1]
    top_cells = np.dstack(np.unravel_index(np.argsort(p_burn.ravel())[::-1][:6], (64, 64)))[0]

    res_df = cache["tables"]["core_reference/resources.csv"]
    allocations = []
    for idx, row in res_df.iterrows():
        sr, sc = _cell_id_to_rc(str(row["start_cell"]))
        tr, tc = int(top_cells[idx % len(top_cells)][0]), int(top_cells[idx % len(top_cells)][1])
        dist_m = round(100.0 * float(np.hypot(sr - tr, sc - tc)), 1)
        eta_min = round(dist_m / max(1.0, float(row["speed_m_per_min"])), 1)
        allocations.append({
            "unit_id": str(row["unit_id"]),
            "start_cell": str(row["start_cell"]),
            "position": [sr, sc],
            "target_cell": [tr, tc],
            "target_burning_prob": round(float(p_burn[tr, tc]), 4),
            "travel_distance_m": dist_m,
            "eta_min": eta_min,
            "capacity_cells": int(row["capacity_cells"]),
            "cooldown_min": int(row["cooldown_min"]),
            "reason": f"High burning probability ({p_burn[tr, tc]:.2f}) within {eta_min} min travel.",
        })
    return {"scenario_id": scenario_id, "cutoff_step": cutoff_step, "units": allocations}
