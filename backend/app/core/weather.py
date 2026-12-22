from __future__ import annotations
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd


def uv_to_wind_speed_direction(u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert meteorological wind U (eastward, m/s) and V (northward, m/s) components
    to wind speed (m/s) and meteorological wind direction (degrees, direction wind blows FROM:
    0° = North, 90° = East, 180° = South, 270° = West).
    Convention: dir_from = (270 - atan2(v, u) * 180 / pi) % 360.
    """
    u_arr = np.asarray(u, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)
    speed = np.hypot(u_arr, v_arr).astype(np.float32)
    dir_from = ((270.0 - np.degrees(np.arctan2(v_arr, u_arr))) % 360.0).astype(np.float32)
    return speed, dir_from


def parse_weather_csv(csv_path: Path) -> pd.DataFrame:
    """
    Parse weather CSV (NASA POWER export or custom station CSV).
    Normalizes columns to: timestamp, temp_c, rh_pct, wind_speed_ms, wind_dir_deg, precip_mm.
    If u10/v10 are present instead of wind_speed_ms/wind_dir_deg, converts them.
    """
    df = pd.read_csv(csv_path)
    df.columns = [c.strip().lower() for c in df.columns]

    # Map common NASA POWER / ERA5 column names
    rename_map = {
        "t2m": "temp_c",
        "temperature_c": "temp_c",
        "rh2m": "rh_pct",
        "relative_humidity": "rh_pct",
        "ws10m": "wind_speed_ms",
        "wd10m": "wind_dir_deg",
        "prectotcorr": "precip_mm",
        "date": "timestamp",
        "time": "timestamp",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

    if "u10" in df.columns and "v10" in df.columns and "wind_speed_ms" not in df.columns:
        spd, wdir = uv_to_wind_speed_direction(df["u10"].to_numpy(), df["v10"].to_numpy())
        df["wind_speed_ms"] = spd
        df["wind_dir_deg"] = wdir

    return df


def parse_era5_netcdf(nc_path: Path) -> pd.DataFrame:
    """
    Parse ERA5 NetCDF file (u10, v10, t2m, d2m/rh, tp) into a spatially averaged
    time-series DataFrame with documented unit conversions (K -> °C, m -> mm).
    """
    import netCDF4

    with netCDF4.Dataset(nc_path, mode="r") as ds:
        vars_available = set(ds.variables.keys())
        time_var = ds.variables["time"] if "time" in vars_available else ds.variables.get("valid_time")
        n_steps = len(time_var) if time_var is not None else 1

        def _spatial_mean(name: str, default: float = 0.0) -> np.ndarray:
            if name not in vars_available:
                return np.full(n_steps, default, dtype=np.float64)
            arr = np.asarray(ds.variables[name][:], dtype=np.float64)
            while arr.ndim > 1:
                arr = np.nanmean(arr, axis=-1)
            return arr

        t2m_k = _spatial_mean("t2m", 293.15)
        temp_c = t2m_k - 273.15 if np.nanmean(t2m_k) > 150.0 else t2m_k

        u10 = _spatial_mean("u10", 0.0)
        v10 = _spatial_mean("v10", 0.0)
        wind_speed_ms, wind_dir_deg = uv_to_wind_speed_direction(u10, v10)

        tp_m = _spatial_mean("tp", 0.0)
        precip_mm = tp_m * 1000.0

        # Estimate RH from t2m & d2m if available, else default 50%
        if "d2m" in vars_available:
            d2m_k = _spatial_mean("d2m", 283.15)
            d2m_c = d2m_k - 273.15 if np.nanmean(d2m_k) > 150.0 else d2m_k
            rh_pct = np.clip(
                100.0 * np.exp((17.625 * d2m_c) / (243.04 + d2m_c)) / np.exp((17.625 * temp_c) / (243.04 + temp_c)),
                0.0,
                100.0,
            )
        else:
            rh_pct = np.full(n_steps, 50.0, dtype=np.float64)

        return pd.DataFrame({
            "step": np.arange(n_steps),
            "temp_c": np.round(temp_c, 2),
            "rh_pct": np.round(rh_pct, 2),
            "wind_speed_ms": np.round(wind_speed_ms, 2),
            "wind_dir_deg": np.round(wind_dir_deg, 1),
            "precip_mm": np.round(precip_mm, 3),
        })


def estimate_dead_fuel_moisture_grid(
    temp_c: float,
    rh_pct: float,
    vegetation_grid: np.ndarray,
) -> np.ndarray:
    """
    Estimate 10-hour dead fuel moisture content (%) across the 64x64 grid using
    a simplified Nelson / equilibrium moisture content (EMC) approximation.
    Explicitly labelled as 'estimated' in metadata.
    """
    # Simplified EMC (%) from temperature (°C) and relative humidity (%)
    emc = 0.03229 + 0.281073 * rh_pct - 0.000578 * rh_pct * temp_c
    emc = float(np.clip(emc, 2.0, 35.0))
    grid = np.full(vegetation_grid.shape, emc, dtype=np.float32)
    # Non-burnable cells (0 or -9999) get NaN fuel moisture
    grid[(vegetation_grid == 0) | (vegetation_grid == -9999)] = np.nan
    return grid
