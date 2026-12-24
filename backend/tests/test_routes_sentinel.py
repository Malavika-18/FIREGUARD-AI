from pathlib import Path
import pytest
from fastapi import HTTPException

from app.api.routes_sentinel import (
    DEFAULT_ZIP,
    EvaluateCal01Request,
    PredictBlindRequest,
    evaluate_cal01,
    get_checkpoint_state,
    get_metrics,
    get_resource_allocations,
    get_sensor_diagnostics,
    list_checkpoints,
    list_scenarios,
    predict_blind,
    sentinel_status,
)


def test_sentinel_status_and_invalid_inputs():
    st = sentinel_status()
    assert st["status"] == "ok"
    assert st["mission"] == "THE BLACKOUT — SENTINEL"

    with pytest.raises(HTTPException) as exc1:
        list_checkpoints("INVALID_SCENARIO")
    assert exc1.value.status_code == 400

    with pytest.raises(HTTPException) as exc2:
        get_checkpoint_state("CAL01", 99)
    assert exc2.value.status_code == 400


@pytest.mark.skipif(not DEFAULT_ZIP.exists(), reason="BLACKOUT zip not present")
def test_sentinel_endpoints_cal01_and_blind01():
    scenarios = list_scenarios()
    assert len(scenarios) == 3

    cp_cal = get_checkpoint_state("CAL01", 18, n_rollouts=20, seed=42)
    assert cp_cal["cutoff_step"] == 18
    assert cp_cal["cutoff_minute"] == 180
    assert "burning_now" in cp_cal["layers"]
    assert "new_affected_3" in cp_cal["layers"]
    assert "new_affected_6" in cp_cal["layers"]

    blind_res = predict_blind(PredictBlindRequest(scenario_id="BLIND01", cutoff_step=18, n_rollouts=20, seed=42))
    assert blind_res["scenario_id"] == "BLIND01"

    blind_met = get_metrics("BLIND01")
    assert blind_met["type"] == "blind_inference_diagnostics_only"

    sensors = get_sensor_diagnostics("CAL01", cutoff_step=18)
    assert len(sensors["sensors"]) == 4

    resources = get_resource_allocations("CAL01", cutoff_step=18)
    assert len(resources["units"]) == 6
    assert {u["unit_id"] for u in resources["units"]} == {"U1", "U2", "U3", "U4", "U5", "U6"}
