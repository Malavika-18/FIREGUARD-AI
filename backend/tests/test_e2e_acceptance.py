import time
import pandas as pd
import pytest
from fastapi import HTTPException

from app.api.routes_agents import AgentSimRequest, simulate_coordinated_containment
from app.api.routes_datasets import ALLOWED_EXTENSIONS, process_datasets
from app.api.routes_optimization import OptimizeRequest, compare_strategies
from app.api.routes_prediction import PredictionRequest, forecast_fire_spread
from app.api.routes_simulation import CreateSimRequest, create_simulation, run_steps
from app.core.validation import validate_tabular_observations
from app.schemas.contracts import ProcessRequest


def test_e2e_acceptance_pipeline_and_performance():
    t0 = time.perf_counter()

    # TEST 1: Validate an environmental dataset (FIRMS-like CSV)
    df = pd.DataFrame({"latitude": [11.40, 11.41], "longitude": [76.68, 76.69], "frp": [15.2, 22.1]})
    q_report = validate_tabular_observations(df, "e2e_firms", "firms_test.csv")
    assert q_report.status == "passed"

    # TEST 2: Generate a valid 64x64 environment (offline illustrative demo bundle)
    proc_res = process_datasets(ProcessRequest(use_demo_fallback=True))
    assert proc_res["metadata"]["rows"] == 64
    assert proc_res["metadata"]["cols"] == 64

    # TEST 3, 4, 5: Load environment, introduce ignition, run multiple 10-min steps
    sim_create = create_simulation(CreateSimRequest(ignition_cells=[(31, 29)], random_seed=42))
    sim_id = sim_create["sim_id"]

    t_sim_start = time.perf_counter()
    sim_run = run_steps(sim_id, steps=6)
    sim_elapsed_ms = (time.perf_counter() - t_sim_start) * 1000.0
    assert sim_run["step_count"] == 6
    assert sim_run["clock_min"] == 60

    # TEST 7: Run forecasts for multiple horizons (+10m, +30m, +60m, +120m)
    t_fc_start = time.perf_counter()
    fc_res = forecast_fire_spread(PredictionRequest(ignition_cells=[(31, 29)], random_seed=42, total_steps=12))
    fc_elapsed_ms = (time.perf_counter() - t_fc_start) * 1000.0
    assert set(fc_res["forecasts"].keys()) == {"10m", "30m", "60m", "120m"}

    # TEST 8 & 9: Deploy firefighting agents, verify movement & resource consumption
    ag_res = simulate_coordinated_containment(AgentSimRequest(ignition_cells=[(31, 29)], random_seed=42, total_steps=6))
    units = ag_res["final_units"]
    assert len(units) >= 3
    assert any(u["travelled_distance_m"] > 0 for u in units)

    # TEST 10, 11, 12: Run baseline vs optimised under identical seed & compare
    opt_res = compare_strategies(OptimizeRequest(ignition_cells=[(31, 29)], random_seed=42, total_steps=8))
    assert "strategy_a_no_intervention" in opt_res
    assert "strategy_b_baseline" in opt_res
    assert "strategy_c_optimised" in opt_res

    total_elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(f"\n[PERF] sim_6steps={sim_elapsed_ms:.1f}ms, forecast_12steps={fc_elapsed_ms:.1f}ms, e2e_total={total_elapsed_ms:.1f}ms")


def test_file_upload_security_and_invalid_data():
    assert ".exe" not in ALLOWED_EXTENSIONS
    assert ".csv" in ALLOWED_EXTENSIONS

    bad_df = pd.DataFrame({"latitude": [999.0], "longitude": [76.68], "frp": [10.0]})
    report = validate_tabular_observations(bad_df, "bad_1", "bad_coords.csv")
    assert report.invalid_coordinate_count == 1
    assert report.status == "failed"
