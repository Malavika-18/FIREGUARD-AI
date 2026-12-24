from __future__ import annotations
from pathlib import Path
from typing import Any, Union
import json
import zipfile

import numpy as np
import pandas as pd

REQUIRED_FILES = [
    "calibration_truth.csv",
    "checkpoints.csv",
    "core_reference/historical_transitions.csv",
    "core_reference/resources.csv",
    "core_reference/terrain.csv",
    "core_reference/weather.csv",
    "scenario_catalog.csv",
    "sensor_sources.csv",
    "thermal_packets.csv",
    "weather_packets.csv",
]


def _cell_id_to_rc(cell_id: str) -> tuple[int, int]:
    """Convert 'C0000'..'C4095' to (row, col) on a 64x64 grid."""
    if not isinstance(cell_id, str) or not cell_id.startswith("C") or len(cell_id) != 5:
        raise ValueError(f"Invalid cell_id format: {cell_id!r}")
    idx = int(cell_id[1:])
    if not (0 <= idx < 4096):
        raise ValueError(f"cell_id out of 64x64 bounds: {cell_id!r}")
    return divmod(idx, 64)


def load_blackout_bundle(source: Union[Path, str]) -> dict[str, pd.DataFrame]:
    """
    Load all 10 BLACKOUT CSV files from a directory or .zip archive
    without modifying the original files.
    """
    src = Path(source)
    if not src.exists():
        raise FileNotFoundError(f"BLACKOUT source not found: {src}")

    tables: dict[str, pd.DataFrame] = {}
    if src.is_file() and src.suffix.lower() == ".zip":
        with zipfile.ZipFile(src, "r") as zf:
            names = set(zf.namelist())
            for req in REQUIRED_FILES:
                if req not in names:
                    raise ValueError(f"Missing required BLACKOUT file in zip: {req}")
                with zf.open(req) as f:
                    tables[req] = pd.read_csv(f)
    else:
        for req in REQUIRED_FILES:
            fpath = src / req
            if not fpath.exists():
                raise ValueError(f"Missing required BLACKOUT file: {fpath}")
            tables[req] = pd.read_csv(fpath)

    # Validate scenarios, resources (U1-U6), and checkpoints
    sc_ids = set(tables["scenario_catalog.csv"]["scenario_id"].astype(str))
    for expected in ("CAL01", "BLIND01", "BLIND02"):
        if expected not in sc_ids:
            raise ValueError(f"Missing expected scenario_id {expected!r} in scenario_catalog.csv")

    res_ids = set(tables["core_reference/resources.csv"]["unit_id"].astype(str))
    if res_ids != {"U1", "U2", "U3", "U4", "U5", "U6"}:
        raise ValueError(f"Expected firefighting units U1-U6, found: {sorted(res_ids)}")

    return tables


def clean_terrain_table(terrain_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Deterministically clean terrain.csv:
    1. Remove exact full-row duplicates (keep='first').
    2. Convert fuel_density == -999.0 to NaN.
    3. Impute NaN fuel_density and fuel_moisture via 4-neighbour spatial median
       within the same land_cover class (fallback: land_cover class median, then global median).
    4. Return (cleaned_df_sorted_4096, audit_log_dict).
    """
    df = terrain_df.copy()
    initial_rows = len(df)
    df = df.drop_duplicates(keep="first").reset_index(drop=True)
    exact_dups_removed = initial_rows - len(df)

    if df["cell_id"].duplicated().any():
        raise ValueError("Non-exact duplicate cell_ids remain after exact-row deduplication.")
    if len(df) != 4096:
        raise ValueError(f"Expected 4,096 unique terrain cells, found {len(df)}.")

    # Map to 64x64 grid for 4-neighbour spatial lookup
    rc = df["cell_id"].map(_cell_id_to_rc)
    df["grid_r"] = [x[0] for x in rc]
    df["grid_c"] = [x[1] for x in rc]
    df = df.sort_values(["grid_r", "grid_c"]).reset_index(drop=True)

    sentinel_mask = df["fuel_density"] == -999.0
    sentinel_count = int(sentinel_mask.sum())
    df.loc[sentinel_mask, "fuel_density"] = np.nan

    audit_records: list[dict[str, Any]] = []
    for col in ("fuel_density", "fuel_moisture"):
        grid_vals = np.full((64, 64), np.nan, dtype=np.float64)
        grid_lc = np.full((64, 64), "", dtype=object)
        for row in df.itertuples():
            grid_vals[row.grid_r, row.grid_c] = getattr(row, col)
            grid_lc[row.grid_r, row.grid_c] = row.land_cover

        class_medians = df.groupby("land_cover")[col].median().to_dict()
        global_median = float(df[col].median())

        missing_indices = df.index[df[col].isna()].tolist()
        for idx in missing_indices:
            r = int(df.at[idx, "grid_r"])
            c = int(df.at[idx, "grid_c"])
            lc = str(df.at[idx, "land_cover"])
            cid = str(df.at[idx, "cell_id"])

            nbr_vals = []
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < 64 and 0 <= nc < 64 and grid_lc[nr, nc] == lc:
                    v = grid_vals[nr, nc]
                    if not np.isnan(v):
                        nbr_vals.append(float(v))

            if nbr_vals:
                imputed = float(np.median(nbr_vals))
                method = "4_neighbor_same_land_cover_median"
            elif not np.isnan(class_medians.get(lc, np.nan)):
                imputed = float(class_medians[lc])
                method = "land_cover_class_median_fallback"
            else:
                imputed = global_median
                method = "global_median_fallback"

            df.at[idx, col] = round(imputed, 4)
            audit_records.append({
                "cell_id": cid,
                "column": col,
                "original_value": -999.0 if (col == "fuel_density" and sentinel_mask.iloc[idx]) else None,
                "imputed_value": round(imputed, 4),
                "method": method,
            })

    df = df.drop(columns=["grid_r", "grid_c"])
    audit = {
        "initial_rows": initial_rows,
        "exact_duplicates_removed": exact_dups_removed,
        "final_unique_cells": len(df),
        "fuel_density_sentinels_converted": sentinel_count,
        "total_imputed_values": len(audit_records),
        "imputations": audit_records,
    }
    return df, audit


def normalize_thermal_packets(df: pd.DataFrame, strict: bool = False) -> pd.DataFrame:
    """Normalize thermal_value to [0, 1] fraction (pct / 100.0), deduplicate packet_id, and validate."""
    dup_count = int(df["packet_id"].duplicated().sum())
    out = df.drop_duplicates(subset=["packet_id"], keep="first").copy()
    out.attrs["duplicate_packet_ids_removed"] = dup_count
    out["cell_id"].map(_cell_id_to_rc)

    units = set(out["thermal_unit"].astype(str).unique())
    unknown = units - {"pct", "fraction"}
    if unknown:
        raise ValueError(f"Unsupported thermal_unit(s): {unknown}")

    vals = out["thermal_value"].astype(float).copy()
    pct_mask = out["thermal_unit"] == "pct"
    vals.loc[pct_mask] = vals.loc[pct_mask] / 100.0
    if strict and ((vals < 0.0).any() or (vals > 1.0).any() or vals.isna().any()):
        raise ValueError("Normalized thermal_norm out of [0, 1] range.")
    vals = vals.where(vals >= 0.0, np.nan)
    out.attrs["invalid_or_missing_thermal"] = int(vals.isna().sum())
    out["thermal_norm"] = vals.clip(0.0, 1.0)
    return out


def normalize_weather_packets(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize wind_speed to m/s (km/h / 3.6), deduplicate packet_id, and validate ranges."""
    dup_count = int(df["packet_id"].duplicated().sum()) if "packet_id" in df.columns else 0
    out = df.drop_duplicates(subset=["packet_id"], keep="first").copy() if "packet_id" in df.columns else df.copy()
    out.attrs["duplicate_packet_ids_removed"] = dup_count

    units = set(out["speed_unit"].astype(str).unique())
    unknown = units - {"m/s", "km/h"}
    if unknown:
        raise ValueError(f"Unsupported speed_unit(s): {unknown}")

    spd = out["wind_speed"].astype(float).copy()
    kmh_mask = out["speed_unit"] == "km/h"
    spd.loc[kmh_mask] = spd.loc[kmh_mask] / 3.6
    spd = spd.where(spd >= 0.0, np.nan)
    out.attrs["invalid_or_missing_wind"] = int(spd.isna().sum())
    out["wind_speed_ms"] = spd
    return out


def filter_packets_by_cutoff(df: pd.DataFrame, cutoff_step: int, scenario_id: str | None = None) -> pd.DataFrame:
    """
    Strictly causal packet filter: returns ONLY packets with available_step <= cutoff_step.
    Preserves event_step and available_step separately.
    """
    mask = df["available_step"] <= cutoff_step
    if scenario_id is not None:
        mask = mask & (df["scenario_id"] == scenario_id)
    return df.loc[mask].copy()
