from __future__ import annotations
import os
from pathlib import Path
from typing import Optional
import httpx
import pandas as pd


def fetch_nasa_firms_viirs(
    bounds_wgs84: tuple[float, float, float, float],
    days: int = 5,
    map_key: Optional[str] = None,
    source: str = "VIIRS_SNPP_NRT",
) -> tuple[Optional[pd.DataFrame], str]:
    """
    Fetch active fire detections from NASA FIRMS API.
    Requires a free FIRMS MAP_KEY (set via FIRMS_MAP_KEY env var or passed in).
    Returns (DataFrame or None, status_message).
    """
    key = map_key or os.getenv("FIRMS_MAP_KEY")
    if not key:
        return None, (
            "FIRMS_MAP_KEY not configured. Download VIIRS 375m CSV manually from "
            "https://firms.modaps.eosdis.nasa.gov/active_fire/ and upload it."
        )

    min_lon, min_lat, max_lon, max_lat = bounds_wgs84
    area = f"{min_lon},{min_lat},{max_lon},{max_lat}"
    url = f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/{key}/{source}/{area}/{days}"

    try:
        with httpx.Client(timeout=20.0) as client:
            resp = client.get(url)
            resp.raise_for_status()
        from io import StringIO
        df = pd.read_csv(StringIO(resp.text))
        return df, f"Downloaded {len(df)} FIRMS {source} records."
    except Exception as exc:
        return None, f"FIRMS API request failed: {exc}"


def fetch_nasa_power_weather(
    lat: float,
    lon: float,
    start_yyyymmdd: str,
    end_yyyymmdd: str,
) -> tuple[Optional[pd.DataFrame], str]:
    """
    Fetch daily meteorological data from NASA POWER API (no API key required).
    Parameters: T2M (°C), RH2M (%), WS10M (m/s), WD10M (deg), PRECTOTCORR (mm/day).
    """
    url = "https://power.larc.nasa.gov/api/temporal/daily/point"
    params = {
        "parameters": "T2M,RH2M,WS10M,WD10M,PRECTOTCORR",
        "community": "RE",
        "longitude": lon,
        "latitude": lat,
        "start": start_yyyymmdd,
        "end": end_yyyymmdd,
        "format": "JSON",
    }
    try:
        with httpx.Client(timeout=20.0) as client:
            resp = client.get(url, params=params)
            resp.raise_for_status()
        data = resp.json()
        props = data["properties"]["parameter"]
        dates = sorted(props["T2M"].keys())
        df = pd.DataFrame({
            "timestamp": dates,
            "temp_c": [props["T2M"][d] for d in dates],
            "rh_pct": [props["RH2M"][d] for d in dates],
            "wind_speed_ms": [props["WS10M"][d] for d in dates],
            "wind_dir_deg": [props["WD10M"][d] for d in dates],
            "precip_mm": [props["PRECTOTCORR"][d] for d in dates],
        })
        return df, f"Downloaded {len(df)} daily weather records from NASA POWER."
    except Exception as exc:
        return None, f"NASA POWER request failed: {exc}"
