from __future__ import annotations
from typing import Any
import numpy as np

from app.core.fire_engine import run_fire_spread_simulation


def run_ensemble_uncertainty(
    elevation: np.ndarray,
    slope: np.ndarray,
    vegetation: np.ndarray,
    fuel_moisture: np.ndarray,
    ignition_cells: list[tuple[int, int]],
    weather_steps: list[dict],
    total_steps: int = 12,
    n_runs: int = 10,
    base_seed: int = 42,
    wind_perturbation_std: float = 1.0,
) -> dict[str, Any]:
    """
    Reproducible ensemble of fire spread simulations with varied random seeds
    and configurable weather perturbations.
    Computes probability_of_burn = runs_burned / total_runs.
    """
    rows, cols = vegetation.shape
    burn_counts = np.zeros((rows, cols), dtype=np.float32)
    burned_areas_ha: list[float] = []
    rng = np.random.default_rng(base_seed)

    for i in range(n_runs):
        run_seed = base_seed + i * 101
        perturbed_weather = []
        for w in weather_steps:
            perturbed_weather.append({
                **w,
                "wind_speed_ms": max(0.0, float(w.get("wind_speed_ms", 5.0)) + float(rng.normal(0.0, wind_perturbation_std))),
                "wind_dir_deg": (float(w.get("wind_dir_deg", 240.0)) + float(rng.normal(0.0, 10.0))) % 360.0,
            })

        sim = run_fire_spread_simulation(
            elevation=elevation,
            slope=slope,
            vegetation=vegetation,
            fuel_moisture=fuel_moisture,
            ignition_cells=ignition_cells,
            weather_steps=perturbed_weather,
            total_steps=total_steps,
            random_seed=run_seed,
        )
        final_grid = sim["final_state_grid"]
        burned_mask = (final_grid == 1) | (final_grid == 2)
        burn_counts += burned_mask.astype(np.float32)
        burned_areas_ha.append(float(np.sum(burned_mask)))

    prob_burn = (burn_counts / float(n_runs)).astype(np.float32)
    # Bernoulli variance p*(1-p) as spatial uncertainty map (max 0.25 at p=0.5)
    uncertainty_map = (prob_burn * (1.0 - prob_burn)).astype(np.float32)
    high_risk_mask = (prob_burn >= 0.5).astype(np.uint8)

    return {
        "n_runs": n_runs,
        "base_seed": base_seed,
        "forecast_horizon_min": total_steps * 10,
        "mean_burned_area_ha": round(float(np.mean(burned_areas_ha)), 2),
        "std_burned_area_ha": round(float(np.std(burned_areas_ha)), 2),
        "high_risk_cell_count": int(np.sum(high_risk_mask)),
        "probability_of_burn": prob_burn.tolist(),
        "uncertainty_map": uncertainty_map.tolist(),
        "high_risk_mask": high_risk_mask.tolist(),
    }
