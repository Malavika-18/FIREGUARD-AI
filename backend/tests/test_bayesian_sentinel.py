from pathlib import Path
import time
import numpy as np
import pandas as pd
import pytest

from app.core.bayesian_sentinel import (
    BayesianSentinelEngine,
    evaluate_cal01_temporal,
    forecast_monotonic_mc,
    propagate_dbn_step,
)
from app.core.blackout_ingestion import load_blackout_bundle

ZIP_PATH = Path(
    r"C:\Users\Malavika T\.gemini\antigravity\brain\f8e38fa7-a901-45e0-951b-17f9d0351b0a\.user_uploaded\media_1798090295390_4ceef018.zip"
)


def _dummy_lik():
    return {
        "p_burn": np.linspace(0.02, 0.25, 10),
        "p_non": np.linspace(0.25, 0.02, 10),
        "bins": np.linspace(0.0, 1.0 + 1e-9, 11),
    }


def test_dbn_probability_normalization():
    probs = np.zeros((64, 64, 3), dtype=np.float64)
    probs[:, :, 0] = 1.0
    probs[32, 32] = [0.0, 1.0, 0.0]
    fuel = np.full((64, 64), 0.6, dtype=np.float64)
    nxt = propagate_dbn_step(probs, fuel)
    assert np.allclose(nxt.sum(axis=-1), 1.0)
    assert np.all((nxt >= 0.0) & (nxt <= 1.0))


def test_checkpoint_immutability_and_no_future_leakage():
    fuel = np.full((64, 64), 0.6, dtype=np.float64)
    pkts_base = pd.DataFrame([
        {"source_id": "DRONE_A", "cell_id": "C2016", "event_step": 2, "available_step": 2, "thermal_norm": 0.9},
        {"source_id": "DRONE_A", "cell_id": "C2017", "event_step": 3, "available_step": 6, "thermal_norm": 0.9},
    ])
    pkts_future = pd.concat([
        pkts_base,
        pd.DataFrame([{"source_id": "DRONE_B", "cell_id": "C2018", "event_step": 2, "available_step": 99, "thermal_norm": 0.95}]),
    ], ignore_index=True)

    eng1 = BayesianSentinelEngine(fuel, ["DRONE_A", "DRONE_B"], _dummy_lik())
    snaps1 = eng1.run_until(pkts_base, max_step=6, checkpoints=[4, 6])
    snap4_at_4 = snaps1[4].copy()

    eng2 = BayesianSentinelEngine(fuel, ["DRONE_A", "DRONE_B"], _dummy_lik())
    snaps2 = eng2.run_until(pkts_future, max_step=6, checkpoints=[4, 6])

    assert np.array_equal(snap4_at_4, snaps2[4])
    assert np.array_equal(snaps1[6], snaps2[6])


def test_loso_complete_source_exclusion():
    fuel = np.full((64, 64), 0.6, dtype=np.float64)
    pkts1 = pd.DataFrame([
        {"source_id": "DRONE_A", "cell_id": "C2016", "event_step": 2, "available_step": 2, "thermal_norm": 0.95},
        {"source_id": "DRONE_B", "cell_id": "C2016", "event_step": 2, "available_step": 2, "thermal_norm": 0.10},
    ])
    pkts2 = pd.DataFrame([
        {"source_id": "DRONE_A", "cell_id": "C2016", "event_step": 2, "available_step": 2, "thermal_norm": 0.05},
        {"source_id": "DRONE_B", "cell_id": "C2016", "event_step": 2, "available_step": 2, "thermal_norm": 0.10},
    ])

    eng1 = BayesianSentinelEngine(fuel, ["DRONE_A", "DRONE_B"], _dummy_lik())
    eng1.run_until(pkts1, max_step=4, checkpoints=[4])

    eng2 = BayesianSentinelEngine(fuel, ["DRONE_A", "DRONE_B"], _dummy_lik())
    eng2.run_until(pkts2, max_step=4, checkpoints=[4])

    # DRONE_A's shadow state must be bit-identical regardless of DRONE_A's observations
    assert np.array_equal(eng1.shadow_states["DRONE_A"][4], eng2.shadow_states["DRONE_A"][4])


def test_monotonic_mc_forecast_and_convergence():
    snap = np.zeros((64, 64, 3), dtype=np.float64)
    snap[:, :, 0] = 1.0
    snap[31, 31] = [0.0, 1.0, 0.0]
    fuel = np.full((64, 64), 0.6, dtype=np.float64)

    fc_100a = forecast_monotonic_mc(snap, fuel, n_rollouts=100, seed=42)
    fc_100b = forecast_monotonic_mc(snap, fuel, n_rollouts=100, seed=42)
    assert np.array_equal(fc_100a["new_affected_3"], fc_100b["new_affected_3"])
    assert np.all(fc_100a["new_affected_6"] >= fc_100a["new_affected_3"] - 1e-9)
    assert fc_100a["new_affected_3"][31, 31] == 0.0

    # Convergence benchmark M in {20, 50, 100, 250, 500, 1000} over non-zero cells
    fc_1000 = forecast_monotonic_mc(snap, fuel, n_rollouts=1000, seed=42)["new_affected_6"]
    nz = fc_1000 > 0
    for m in (20, 50, 100, 250, 500):
        t0 = time.perf_counter()
        fc_m = forecast_monotonic_mc(snap, fuel, n_rollouts=m, seed=42)["new_affected_6"]
        dt_ms = (time.perf_counter() - t0) * 1000.0
        mae_nz = float(np.mean(np.abs(fc_m[nz] - fc_1000[nz])))
        print(f"[MC M={m}] nonzero_mae_vs_1000={mae_nz:.5f}, area_ha={fc_m.sum():.2f}, runtime={dt_ms:.1f}ms")


def test_oosm_12_step_delay_and_trust_replay():
    fuel = np.full((64, 64), 0.6, dtype=np.float64)
    # Packet delayed by maximum 12 steps (event_step=3, available_step=15)
    pkts_delayed = pd.DataFrame([
        {"source_id": "DRONE_A", "cell_id": "C2016", "event_step": 3, "available_step": 15, "thermal_norm": 0.95},
    ])
    pkts_ontime = pd.DataFrame([
        {"source_id": "DRONE_A", "cell_id": "C2016", "event_step": 3, "available_step": 3, "thermal_norm": 0.95},
    ])
    eng_del = BayesianSentinelEngine(fuel, ["DRONE_A"], _dummy_lik(), max_lag=12)
    snaps_del = eng_del.run_until(pkts_delayed, max_step=15, checkpoints=[10, 15])

    eng_on = BayesianSentinelEngine(fuel, ["DRONE_A"], _dummy_lik(), max_lag=12)
    snaps_on = eng_on.run_until(pkts_ontime, max_step=15, checkpoints=[10, 15])

    # At checkpoint 10, delayed packet hasn't arrived yet; at 15, OOSM replay matches chronological truth
    assert not np.array_equal(snaps_del[10], snaps_on[10])
    assert np.allclose(snaps_del[15], snaps_on[15], atol=1e-6)


@pytest.mark.skipif(not ZIP_PATH.exists(), reason="BLACKOUT zip not present")
def test_cal01_temporal_evaluation():
    tables = load_blackout_bundle(ZIP_PATH)
    res = evaluate_cal01_temporal(tables, n_rollouts=50, seed=42)
    assert res["fit_checkpoints"] == [18, 30, 42]
    assert res["eval_checkpoints"] == [54, 66]
    print("\n[CAL01 EVAL]", res["metrics"])
