import numpy as np
from app.core.fire_engine import run_fire_spread_simulation
from app.core.geospatial import compute_projected_grid
from app.core.ignition_risk import train_and_predict_ignition_ml
from app.core.uncertainty import run_ensemble_uncertainty
from app.core.vulnerability import compute_vulnerability_score


def _synthetic_env():
    elev = np.full((64, 64), 2000.0, dtype=np.float32)
    slope = np.full((64, 64), 10.0, dtype=np.float32)
    veg = np.full((64, 64), 4, dtype=np.int32)
    fm = np.full((64, 64), 10.0, dtype=np.float32)
    hist = np.zeros((64, 64), dtype=np.float32)
    weather = [{"wind_speed_ms": 6.0, "wind_dir_deg": 240.0} for _ in range(12)]
    return elev, slope, veg, fm, hist, weather


def test_heuristic_risk_index_fallback():
    elev, slope, veg, fm, hist, _ = _synthetic_env()
    res = train_and_predict_ignition_ml(elev, slope, veg, fm, hist, 28.0, 35.0, 6.0, ignition_labels=None)
    assert res["model_type"] == "HEURISTIC_RISK_INDEX"
    assert res["is_ml_prediction"] is False
    assert res["evaluation"]["validated"] is False
    assert res["risk_grid"].shape == (64, 64)


def test_xgboost_spatial_split_evaluation():
    elev, slope, veg, fm, hist, _ = _synthetic_env()
    rng = np.random.default_rng(7)
    labels = np.zeros((64, 64), dtype=np.int32)
    # Put positive labels in both train (rows 0..47) and test (rows 48..63)
    labels[10:18, 10:18] = 1
    labels[50:55, 20:26] = 1
    hist[labels == 1] = rng.uniform(10.0, 50.0, size=int(np.sum(labels == 1)))

    res = train_and_predict_ignition_ml(elev, slope, veg, fm, hist, 30.0, 30.0, 7.0, ignition_labels=labels)
    assert res["model_type"] == "XGBOOST_IGNITION_CLASSIFIER"
    assert res["is_ml_prediction"] is True
    assert res["evaluation"]["validated"] is True
    assert "pr_auc" in res["evaluation"]
    assert "confusion_matrix" in res["evaluation"]
    assert "false_negative_rate" in res["evaluation"]
    assert len(res["feature_importance"]) == 8


def test_fire_spread_forecast_horizons_and_determinism():
    elev, slope, veg, fm, _, weather = _synthetic_env()
    sim1 = run_fire_spread_simulation(elev, slope, veg, fm, [(32, 32)], weather, total_steps=12, random_seed=123)
    sim2 = run_fire_spread_simulation(elev, slope, veg, fm, [(32, 32)], weather, total_steps=12, random_seed=123)
    assert set(sim1["forecasts"].keys()) == {"10m", "30m", "60m", "120m"}
    assert np.array_equal(sim1["final_state_grid"], sim2["final_state_grid"])
    assert sim1["forecasts"]["120m"]["burned_ha"] >= sim1["forecasts"]["10m"]["burned_ha"]


def test_ensemble_uncertainty_probabilities():
    elev, slope, veg, fm, _, weather = _synthetic_env()
    ens = run_ensemble_uncertainty(elev, slope, veg, fm, [(32, 32)], weather, total_steps=6, n_runs=5, base_seed=42)
    prob = np.asarray(ens["probability_of_burn"])
    unc = np.asarray(ens["uncertainty_map"])
    assert prob.shape == (64, 64)
    assert np.all((prob >= 0.0) & (prob <= 1.0))
    assert np.all((unc >= 0.0) & (unc <= 0.2501))
    assert ens["mean_burned_area_ha"] > 0


def test_vulnerability_missing_layers_and_geojson():
    prob = np.zeros((64, 64), dtype=np.float32)
    prob[30:34, 30:34] = 0.8
    transform, _, _ = compute_projected_grid((76.6600, 11.3800, 76.7185, 11.4378), "EPSG:32643")

    res_no_assets = compute_vulnerability_score(prob, "EPSG:32643", transform, assets_geojson=None)
    assert res_no_assets["assets_mapped_in_grid"] == 0
    assert "critical_infrastructure" in res_no_assets["missing_layers"]

    geojson = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "geometry": {"type": "Point", "coordinates": [76.69, 11.41]}, "properties": {"name": "Hospital"}}
        ],
    }
    res_with_assets = compute_vulnerability_score(prob, "EPSG:32643", transform, assets_geojson=geojson)
    assert res_with_assets["assets_mapped_in_grid"] == 1
    assert res_with_assets["missing_layers"] == []
