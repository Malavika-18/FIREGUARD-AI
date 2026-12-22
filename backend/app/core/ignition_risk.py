from __future__ import annotations
from typing import Any, Optional
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


HEURISTIC_WEIGHTS = {
    "temp_norm": 0.18,
    "dryness_norm": 0.22,
    "wind_speed_norm": 0.15,
    "fuel_flammability": 0.22,
    "slope_norm": 0.13,
    "historical_fire_norm": 0.10,
}


def compute_heuristic_risk_index(
    elevation: np.ndarray,
    slope: np.ndarray,
    vegetation: np.ndarray,
    fuel_moisture: np.ndarray,
    historical_fire: np.ndarray,
    temp_c: float,
    rh_pct: float,
    wind_speed_ms: float,
) -> dict[str, Any]:
    """
    Transparent weighted environmental risk index.
    Explicitly labelled HEURISTIC_RISK_INDEX (NOT an AI/ML prediction).
    """
    temp_norm = float(np.clip((temp_c - 10.0) / 35.0, 0.0, 1.0))
    dryness_norm = float(np.clip(1.0 - (rh_pct / 100.0), 0.0, 1.0))
    wind_norm = float(np.clip(wind_speed_ms / 20.0, 0.0, 1.0))

    fuel_map = {0: 0.0, 1: 0.8, 2: 0.95, 3: 0.5, 4: 0.75}
    fuel_flamm = np.zeros_like(vegetation, dtype=np.float32)
    for k, v in fuel_map.items():
        fuel_flamm[vegetation == k] = v

    slope_clean = np.nan_to_num(slope, nan=0.0)
    slope_norm = np.clip(slope_clean / 45.0, 0.0, 1.0)

    hist_clean = np.nan_to_num(historical_fire, nan=0.0)
    hist_max = float(np.max(hist_clean)) if np.max(hist_clean) > 0 else 1.0
    hist_norm = np.clip(hist_clean / hist_max, 0.0, 1.0)

    # Fuel moisture damping
    fm_clean = np.nan_to_num(fuel_moisture, nan=15.0)
    fm_dryness = np.clip(1.0 - (fm_clean / 35.0), 0.0, 1.0)
    combined_dryness = 0.5 * dryness_norm + 0.5 * fm_dryness

    risk = (
        HEURISTIC_WEIGHTS["temp_norm"] * temp_norm
        + HEURISTIC_WEIGHTS["dryness_norm"] * combined_dryness
        + HEURISTIC_WEIGHTS["wind_speed_norm"] * wind_norm
        + HEURISTIC_WEIGHTS["fuel_flammability"] * fuel_flamm
        + HEURISTIC_WEIGHTS["slope_norm"] * slope_norm
        + HEURISTIC_WEIGHTS["historical_fire_norm"] * hist_norm
    )
    risk = np.clip(risk, 0.0, 1.0).astype(np.float32)
    risk[vegetation <= 0] = 0.0

    return {
        "model_type": "HEURISTIC_RISK_INDEX",
        "is_ml_prediction": False,
        "risk_grid": risk,
        "feature_importance": HEURISTIC_WEIGHTS,
        "evaluation": {
            "validated": False,
            "message": "Ground-truth ignition labels unavailable; model cannot yet be independently validated.",
        },
    }


def train_and_predict_ignition_ml(
    elevation: np.ndarray,
    slope: np.ndarray,
    vegetation: np.ndarray,
    fuel_moisture: np.ndarray,
    historical_fire: np.ndarray,
    temp_c: float,
    rh_pct: float,
    wind_speed_ms: float,
    ignition_labels: Optional[np.ndarray] = None,
    min_positive_labels: int = 20,
    random_seed: int = 42,
) -> dict[str, Any]:
    """
    Train XGBoost classifier ONLY when sufficient reliable ignition labels exist.
    Uses spatially separated validation (top 48 rows train, bottom 16 rows test)
    to prevent spatial data leakage between neighbouring pixels.
    Falls back to HEURISTIC_RISK_INDEX otherwise.
    """
    if ignition_labels is None:
        return compute_heuristic_risk_index(
            elevation, slope, vegetation, fuel_moisture, historical_fire, temp_c, rh_pct, wind_speed_ms
        )

    pos_count = int(np.sum(ignition_labels == 1))
    neg_count = int(np.sum(ignition_labels == 0))
    if pos_count < min_positive_labels or neg_count < min_positive_labels:
        res = compute_heuristic_risk_index(
            elevation, slope, vegetation, fuel_moisture, historical_fire, temp_c, rh_pct, wind_speed_ms
        )
        res["evaluation"]["message"] = (
            f"Insufficient labels ({pos_count} positive, {neg_count} negative; need >={min_positive_labels}). "
            "Using HEURISTIC_RISK_INDEX."
        )
        return res

    from xgboost import XGBClassifier

    rows, cols = vegetation.shape
    features = np.stack(
        [
            np.nan_to_num(elevation, nan=0.0),
            np.nan_to_num(slope, nan=0.0),
            vegetation.astype(np.float32),
            np.nan_to_num(fuel_moisture, nan=15.0),
            np.nan_to_num(historical_fire, nan=0.0),
            np.full((rows, cols), temp_c, dtype=np.float32),
            np.full((rows, cols), rh_pct, dtype=np.float32),
            np.full((rows, cols), wind_speed_ms, dtype=np.float32),
        ],
        axis=-1,
    )
    feature_names = [
        "elevation",
        "slope",
        "vegetation_class",
        "fuel_moisture",
        "historical_fire",
        "temp_c",
        "rh_pct",
        "wind_speed_ms",
    ]

    # Spatially separated split: rows 0..47 train, rows 48..63 test
    X_train = features[:48, :, :].reshape(-1, len(feature_names))
    y_train = ignition_labels[:48, :].reshape(-1)
    X_test = features[48:, :, :].reshape(-1, len(feature_names))
    y_test = ignition_labels[48:, :].reshape(-1)

    if len(np.unique(y_train)) < 2 or len(np.unique(y_test)) < 2:
        res = compute_heuristic_risk_index(
            elevation, slope, vegetation, fuel_moisture, historical_fire, temp_c, rh_pct, wind_speed_ms
        )
        res["evaluation"]["message"] = "Spatial split lacked both classes in train/test; fell back to HEURISTIC_RISK_INDEX."
        return res

    clf = XGBClassifier(
        n_estimators=60,
        max_depth=4,
        learning_rate=0.08,
        random_state=random_seed,
        eval_metric="logloss",
    )
    clf.fit(X_train, y_train)

    y_prob = clf.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(x) for x in cm.ravel()]
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

    full_probs = clf.predict_proba(features.reshape(-1, len(feature_names)))[:, 1].reshape(rows, cols).astype(np.float32)
    importances = {name: round(float(imp), 4) for name, imp in zip(feature_names, clf.feature_importances_)}

    return {
        "model_type": "XGBOOST_IGNITION_CLASSIFIER",
        "is_ml_prediction": True,
        "validation_strategy": "spatial_block_split_rows_0_47_vs_48_63",
        "risk_grid": full_probs,
        "feature_importance": importances,
        "evaluation": {
            "validated": True,
            "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "pr_auc": round(float(average_precision_score(y_test, y_prob)), 4),
            "brier_calibration": round(float(brier_score_loss(y_test, y_prob)), 4),
            "false_negative_rate": round(fnr, 4),
            "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        },
    }
