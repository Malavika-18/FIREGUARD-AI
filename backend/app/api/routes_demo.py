from __future__ import annotations
from datetime import datetime, timezone
import json
import numpy as np
import pandas as pd
from fastapi import APIRouter

from app.config import config
from app.core.demo_bundle import generate_illustrative_demo_bundle
from app.core.geospatial import compute_projected_grid
from app.core.strategy_optimizer import ObjectiveWeights, run_strategy
from app.core.vulnerability import compute_vulnerability_score

router = APIRouter(prefix="/api/demo", tags=["demo"])

DEMO_CRITICAL_ASSETS_GEOJSON = {
    "type": "FeatureCollection",
    "features": [
        {
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [76.6950, 11.4120]},
            "properties": {"name": "DEMO_DATA: Nilgiris Hill Clinic", "asset_type": "hospital"},
        },
        {
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [76.6820, 11.4020]},
            "properties": {"name": "DEMO_DATA: Valley View School", "asset_type": "school"},
        },
        {
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [76.7050, 11.3950]},
            "properties": {"name": "DEMO_DATA: 33kV Substation", "asset_type": "power"},
        },
    ],
}

DEMO_UNITS = [
    {"unit_id": "DEMO-CREW-ALPHA", "start_position": [22, 22], "speed_m_per_min": 45.0, "capacity": 100.0, "suppression_rate": 35.0},
    {"unit_id": "DEMO-CREW-BRAVO", "start_position": [40, 24], "speed_m_per_min": 40.0, "capacity": 100.0, "suppression_rate": 35.0},
    {"unit_id": "DEMO-DOZER-01", "start_position": [26, 42], "speed_m_per_min": 35.0, "capacity": 150.0, "suppression_rate": 45.0},
]


@router.post("/reset")
def reset_demo_scenario(seed: int = 42) -> dict:
    """
    Reset the offline illustrative demonstration bundle.
    NEVER overwrites user-uploaded real datasets in raw_uploads/.
    """
    out_dir = config.processed_dir / "latest"
    meta = generate_illustrative_demo_bundle(
        output_dir=out_dir,
        region_name="DEMO DATA: Nilgiris-Inspired Terrain (Illustrative)",
        seed=seed,
    )
    # Inject a wind-shift event at step 5 (T+50 min) into weather_timeseries.csv
    wdf = pd.read_csv(out_dir / "weather_timeseries.csv")
    wdf.loc[wdf["step"] >= 5, "wind_dir_deg"] = (wdf.loc[wdf["step"] >= 5, "wind_dir_deg"] + 55.0) % 360.0
    wdf.loc[wdf["step"] >= 5, "wind_speed_ms"] = wdf.loc[wdf["step"] >= 5, "wind_speed_ms"] + 3.0
    wdf.to_csv(out_dir / "weather_timeseries.csv", index=False)

    (out_dir / "demo_assets.geojson").write_text(json.dumps(DEMO_CRITICAL_ASSETS_GEOJSON, indent=2), encoding="utf-8")

    return {
        "status": "demo_reset",
        "label": "DEMO DATA",
        "note": "Illustrative Nilgiris-inspired scenario ready. Uploaded real datasets were not modified.",
        "seed": seed,
        "metadata": meta,
        "critical_assets": DEMO_CRITICAL_ASSETS_GEOJSON,
    }


@router.post("/run-comparison")
def run_demo_comparison(seed: int = 42, total_steps: int = 12) -> dict:
    """
    Run Strategy A (No Intervention), Strategy B (Baseline), and Strategy C (FIREGUARD Optimised)
    using identical initial conditions and paired random seeds.
    """
    out_dir = config.processed_dir / "latest"
    if not (out_dir / "elevation_64x64.npy").exists():
        reset_demo_scenario(seed=seed)

    elev = np.load(out_dir / "elevation_64x64.npy")
    slope = np.load(out_dir / "slope_64x64.npy")
    veg = np.load(out_dir / "vegetation_64x64.npy")
    fm = np.load(out_dir / "fuel_moisture_64x64.npy")
    wdf = pd.read_csv(out_dir / "weather_timeseries.csv")
    weather_steps = wdf.to_dict(orient="records")
    meta = json.loads((out_dir / "metadata.json").read_text(encoding="utf-8"))

    transform, _, _ = compute_projected_grid(tuple(meta["bounds_wgs84"]), meta["crs"])
    vuln_res = compute_vulnerability_score(
        probability_of_burn=np.zeros((64, 64), dtype=np.float32),
        target_crs=meta["crs"],
        target_transform=transform,
        assets_geojson=DEMO_CRITICAL_ASSETS_GEOJSON,
        ignition_cells=[(31, 29)],
    )
    vuln_grid = np.asarray(vuln_res["vulnerability_grid"], dtype=np.float32)
    weights = ObjectiveWeights()

    res_a = run_strategy("NO_INTERVENTION", elev, slope, veg, fm, [(31, 29)], weather_steps, DEMO_UNITS, total_steps, seed, weights, vuln_grid)
    res_b = run_strategy("BASELINE_DISPATCH", elev, slope, veg, fm, [(31, 29)], weather_steps, DEMO_UNITS, total_steps, seed, weights, vuln_grid)
    res_c = run_strategy("FIREGUARD_OPTIMISED", elev, slope, veg, fm, [(31, 29)], weather_steps, DEMO_UNITS, total_steps, seed, weights, vuln_grid)

    return {
        "label": "DEMO DATA — Illustrative Simulation Results",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "random_seed": seed,
        "region": meta["region_name"],
        "strategy_a_no_intervention": res_a,
        "strategy_b_baseline": res_b,
        "strategy_c_optimised": res_c,
    }
