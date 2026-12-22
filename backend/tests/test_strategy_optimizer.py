import numpy as np
from app.core.strategy_optimizer import ObjectiveWeights, evaluate_containment_corridors, run_strategy


def _env():
    elev = np.full((64, 64), 2000.0, dtype=np.float32)
    slope = np.full((64, 64), 5.0, dtype=np.float32)
    veg = np.full((64, 64), 4, dtype=np.int32)
    fm = np.full((64, 64), 10.0, dtype=np.float32)
    weather = [{"wind_speed_ms": 5.5, "wind_dir_deg": 240.0} for _ in range(10)]
    units = [
        {"unit_id": "U1", "start_position": [28, 28], "speed_m_per_min": 45.0, "capacity": 100.0, "suppression_rate": 35.0},
        {"unit_id": "U2", "start_position": [36, 36], "speed_m_per_min": 40.0, "capacity": 100.0, "suppression_rate": 35.0},
    ]
    return elev, slope, veg, fm, weather, units


def test_three_strategies_and_replay_determinism():
    elev, slope, veg, fm, weather, units = _env()
    w = ObjectiveWeights()
    res_a = run_strategy("NO_INTERVENTION", elev, slope, veg, fm, [(31, 31)], weather, units, total_steps=8, random_seed=42, weights=w)
    res_b = run_strategy("BASELINE_DISPATCH", elev, slope, veg, fm, [(31, 31)], weather, units, total_steps=8, random_seed=42, weights=w)
    res_c1 = run_strategy("FIREGUARD_OPTIMISED", elev, slope, veg, fm, [(31, 31)], weather, units, total_steps=8, random_seed=42, weights=w)
    res_c2 = run_strategy("FIREGUARD_OPTIMISED", elev, slope, veg, fm, [(31, 31)], weather, units, total_steps=8, random_seed=42, weights=w)

    assert res_c1["objective_J"] == res_c2["objective_J"]
    assert res_c1["summary"] == res_c2["summary"]
    assert res_b["summary"]["final_burned_ha"] <= res_a["summary"]["final_burned_ha"]
    assert len(res_c1["explanations"]) > 0


def test_containment_corridor_intelligence():
    elev, slope, veg, fm, weather, _ = _env()
    res = evaluate_containment_corridors(elev, slope, veg, fm, [(31, 31)], weather, random_seed=42)
    assert res["recommended_corridor"] in ("east_corridor", "north_corridor")
    assert "not an instruction" in res["note"].lower()
