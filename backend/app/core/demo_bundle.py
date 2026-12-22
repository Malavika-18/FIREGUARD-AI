from __future__ import annotations
from datetime import datetime, timezone
from pathlib import Path
import json
import numpy as np
import pandas as pd

from app.core.geospatial import compute_projected_grid, compute_slope_aspect, normalize_continuous
from app.core.weather import estimate_dead_fuel_moisture_grid
from app.schemas.contracts import GridMetadata


def generate_illustrative_demo_bundle(
    output_dir: Path,
    region_name: str = "Nilgiris District, Tamil Nadu, India (Illustrative Demo)",
    bounds_wgs84: tuple[float, float, float, float] = (76.6600, 11.3800, 76.7185, 11.4378),
    target_crs: str = "EPSG:32643",
    seed: int = 42,
) -> dict:
    """
    Generate a clearly labelled illustrative 64x64 @ 100m offline demonstration bundle.
    NEVER claims to be real-world measured Nilgiris data.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    transform, bounds_proj, snapped_wgs84 = compute_projected_grid(
        bounds_wgs84=bounds_wgs84,
        target_crs=target_crs,
        rows=64,
        cols=64,
        cell_size_m=100.0,
    )

    y, x = np.mgrid[0:64, 0:64]
    # Synthetic undulating terrain (1800m - 2400m)
    elevation = (
        2050.0
        + 180.0 * np.sin(x / 12.0) * np.cos(y / 14.0)
        + 90.0 * np.exp(-((x - 42) ** 2 + (y - 24) ** 2) / 180.0)
        + rng.normal(0.0, 4.0, size=(64, 64))
    ).astype(np.float32)

    slope, aspect = compute_slope_aspect(elevation, cell_size_m=100.0)

    # Synthetic vegetation/fuel classes: 0=non-burnable, 1=grass, 2=shrub, 3=crop, 4=forest
    vegetation = np.full((64, 64), 4, dtype=np.int32)
    vegetation[elevation < 1920] = 1
    vegetation[(elevation >= 1920) & (elevation < 2000)] = 2
    vegetation[56:60, 10:22] = 0  # illustrative road/urban/water break

    # Synthetic weather time series (24 steps x 10 min = 4 hours)
    weather_df = pd.DataFrame({
        "step": np.arange(24),
        "timestamp_min": np.arange(24) * 10,
        "temp_c": np.round(24.0 + 2.5 * np.sin(np.linspace(0, np.pi, 24)), 2),
        "rh_pct": np.round(38.0 - 6.0 * np.sin(np.linspace(0, np.pi, 24)), 2),
        "wind_speed_ms": np.round(5.5 + 1.5 * rng.normal(0, 0.4, 24), 2),
        "wind_dir_deg": np.round((245.0 + rng.normal(0, 8.0, 24)) % 360.0, 1),
        "precip_mm": np.zeros(24),
    })

    fuel_moisture = estimate_dead_fuel_moisture_grid(
        temp_c=float(weather_df["temp_c"].iloc[0]),
        rh_pct=float(weather_df["rh_pct"].iloc[0]),
        vegetation_grid=vegetation,
    )

    historical_fire = np.zeros((64, 64), dtype=np.float32)
    historical_fire[30:33, 28:31] = 18.5  # illustrative FRP hotspot

    # Save required .npy outputs
    np.save(output_dir / "elevation_64x64.npy", elevation)
    np.save(output_dir / "slope_64x64.npy", slope)
    np.save(output_dir / "aspect_64x64.npy", aspect)
    np.save(output_dir / "vegetation_64x64.npy", vegetation)
    np.save(output_dir / "fuel_moisture_64x64.npy", fuel_moisture)
    np.save(output_dir / "historical_fire_64x64.npy", historical_fire)

    elev_norm, elev_stats = normalize_continuous(elevation)
    env_stack = np.stack([elev_norm, slope / 90.0, aspect / 360.0, vegetation.astype(np.float32) / 4.0], axis=0)
    np.save(output_dir / "environment_grid.npy", env_stack.astype(np.float32))
    weather_df.to_csv(output_dir / "weather_timeseries.csv", index=False)

    now_iso = datetime.now(timezone.utc).isoformat()
    metadata = GridMetadata(
        rows=64,
        cols=64,
        cell_size_m=100.0,
        area_km2=40.96,
        crs=target_crs,
        origin_x=float(bounds_proj[0]),
        origin_y=float(bounds_proj[3]),
        bounds_projected=tuple(float(v) for v in bounds_proj),
        bounds_wgs84=tuple(float(v) for v in snapped_wgs84),
        region_name=region_name,
        created_at=now_iso,
        layers={
            "elevation": {"source_type": "illustrative_demo", "units": "meters", "stats": elev_stats},
            "slope": {"source_type": "illustrative_demo", "units": "degrees"},
            "aspect": {"source_type": "illustrative_demo", "units": "degrees_from_north"},
            "vegetation": {"source_type": "illustrative_demo", "units": "fuel_class_0_to_4"},
            "fuel_moisture": {"source_type": "estimated", "units": "percent_emc"},
            "historical_fire": {"source_type": "illustrative_demo", "units": "frp_mw"},
        },
    )

    (output_dir / "metadata.json").write_text(metadata.model_dump_json(indent=2), encoding="utf-8")
    (output_dir / "dataset_sources.json").write_text(
        json.dumps({
            "mode": "illustrative_demo",
            "note": "Synthetic demonstration bundle for offline testing. Replace with real GeoTIFF/CSV uploads for operational analysis.",
            "seed": seed,
            "generated_at": now_iso,
        }, indent=2),
        encoding="utf-8",
    )
    (output_dir / "data_quality_report.json").write_text(
        json.dumps({
            "status": "passed",
            "mode": "illustrative_demo",
            "nodata_pixel_count": 0,
            "issues": [],
        }, indent=2),
        encoding="utf-8",
    )

    return metadata.model_dump()
