from pathlib import Path
import json
import numpy as np
import pandas as pd
import pytest

from app.core.blackout_ingestion import (
    clean_terrain_table,
    filter_packets_by_cutoff,
    load_blackout_bundle,
    normalize_thermal_packets,
    normalize_weather_packets,
)

ZIP_PATH = Path(
    r"C:\Users\Malavika T\.gemini\antigravity\brain\f8e38fa7-a901-45e0-951b-17f9d0351b0a\.user_uploaded\media_1798090295390_4ceef018.zip"
)


def test_terrain_cleaning_dedup_and_imputation():
    rows = []
    for idx in range(4096):
        r, c = divmod(idx, 64)
        rows.append({
            "cell_id": f"C{idx:04d}",
            "x_m": c * 100,
            "y_m": r * 100,
            "elevation": 2000.0,
            "elevation_unit": "m",
            "fuel_density": -999.0 if idx == 0 else 0.5,
            "fuel_moisture": np.nan if idx == 1 else 0.2,
            "land_cover": "forest",
        })
    # Add 1 exact duplicate
    rows.append(dict(rows[0]))
    df = pd.DataFrame(rows)

    cleaned, audit = clean_terrain_table(df)
    assert len(cleaned) == 4096
    assert audit["exact_duplicates_removed"] == 1
    assert audit["fuel_density_sentinels_converted"] == 1
    assert audit["total_imputed_values"] == 2
    assert np.isclose(cleaned.loc[cleaned["cell_id"] == "C0000", "fuel_density"].iloc[0], 0.5)
    assert np.isclose(cleaned.loc[cleaned["cell_id"] == "C0001", "fuel_moisture"].iloc[0], 0.2)


def test_unit_normalisation_and_invalid_rejection():
    tp = pd.DataFrame({
        "packet_id": ["P1", "P2"],
        "cell_id": ["C0000", "C0001"],
        "thermal_value": [75.0, 0.25],
        "thermal_unit": ["pct", "fraction"],
    })
    norm_tp = normalize_thermal_packets(tp)
    assert np.allclose(norm_tp["thermal_norm"].to_numpy(), [0.75, 0.25])

    wp = pd.DataFrame({
        "packet_id": ["W1", "W2"],
        "wind_speed": [36.0, 5.0],
        "speed_unit": ["km/h", "m/s"],
    })
    norm_wp = normalize_weather_packets(wp)
    assert np.allclose(norm_wp["wind_speed_ms"].to_numpy(), [10.0, 5.0])

    bad_tp = tp.copy()
    bad_tp["thermal_value"] = [150.0, 0.25]
    with pytest.raises(ValueError):
        normalize_thermal_packets(bad_tp, strict=True)


def test_strict_available_step_cutoff():
    df = pd.DataFrame({
        "scenario_id": ["CAL01", "CAL01", "BLIND01"],
        "event_step": [10, 10, 10],
        "available_step": [12, 20, 12],
    })
    res = filter_packets_by_cutoff(df, cutoff_step=18, scenario_id="CAL01")
    assert len(res) == 1
    assert res["available_step"].iloc[0] == 12


@pytest.mark.skipif(not ZIP_PATH.exists(), reason="BLACKOUT zip not present")
def test_real_blackout_bundle_integrity():
    tables = load_blackout_bundle(ZIP_PATH)
    cleaned_ter, audit = clean_terrain_table(tables["core_reference/terrain.csv"])
    assert len(cleaned_ter) == 4096
    assert audit["exact_duplicates_removed"] == 90
    assert audit["fuel_density_sentinels_converted"] == 70

    norm_tp = normalize_thermal_packets(tables["thermal_packets.csv"])
    valid_tp = norm_tp["thermal_norm"].dropna()
    assert valid_tp.between(0.0, 1.0).all()

    norm_wp = normalize_weather_packets(tables["weather_packets.csv"])
    assert (norm_wp["wind_speed_ms"].dropna() >= 0.0).all()
