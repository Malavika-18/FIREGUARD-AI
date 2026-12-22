from pathlib import Path
import json
import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_bounds

from app.core.demo_bundle import generate_illustrative_demo_bundle
from app.core.geospatial import (
    compute_projected_grid,
    compute_slope_aspect,
    map_worldcover_to_fuel,
    rasterize_points_to_grid,
    reproject_and_resample_raster,
)
from app.core.validation import validate_tabular_observations
from app.core.weather import uv_to_wind_speed_direction


NILGIRIS_BOUNDS = (76.6600, 11.3800, 76.7185, 11.4378)


def test_projected_grid_dimensions_and_area():
    transform, bounds_proj, snapped_wgs84 = compute_projected_grid(NILGIRIS_BOUNDS, "EPSG:32643")
    width_m = bounds_proj[2] - bounds_proj[0]
    height_m = bounds_proj[3] - bounds_proj[1]
    assert np.isclose(width_m, 6400.0)
    assert np.isclose(height_m, 6400.0)
    assert transform.a == 100.0
    assert transform.e == -100.0
    assert snapped_wgs84[0] < snapped_wgs84[2]


def test_categorical_resampling_and_nodata(tmp_path: Path):
    # Create a 128x128 synthetic ESA WorldCover GeoTIFF in EPSG:4326 with nodata=-9999
    tif_path = tmp_path / "worldcover_test.tif"
    arr = np.full((128, 128), 10, dtype=np.int32)  # Tree cover (10 -> fuel 4)
    arr[0:32, 0:32] = 30  # Grassland (30 -> fuel 1)
    arr[100:128, 100:128] = -9999  # NoData

    src_transform = from_bounds(*NILGIRIS_BOUNDS, width=128, height=128)
    with rasterio.open(
        tif_path,
        "w",
        driver="GTiff",
        height=128,
        width=128,
        count=1,
        dtype=np.int32,
        crs="EPSG:4326",
        transform=src_transform,
        nodata=-9999,
    ) as dst:
        dst.write(arr, 1)

    target_transform, _, _ = compute_projected_grid(NILGIRIS_BOUNDS, "EPSG:32643")
    lc_grid, info = reproject_and_resample_raster(
        tif_path, "EPSG:32643", target_transform, is_categorical=True
    )
    assert lc_grid.shape == (64, 64)
    assert info["resampling_method"] == "nearest"
    assert info["nodata_pixel_count"] > 0

    fuel = map_worldcover_to_fuel(lc_grid)
    assert np.any(fuel == 4)
    assert np.any(fuel == 1)
    assert np.any(fuel == -9999)


def test_slope_and_aspect_derivation():
    # Planar ramp sloping up toward East (+x)
    x = np.tile(np.arange(64, dtype=np.float32) * 100.0, (64, 1))
    slope, aspect = compute_slope_aspect(x, cell_size_m=100.0)
    assert slope.shape == (64, 64)
    assert aspect.shape == (64, 64)
    # 100m rise per 100m run -> 45 degrees
    assert np.isclose(np.nanmean(slope[5:-5, 5:-5]), 45.0, atol=0.1)


def test_uv_wind_conversion():
    # Purely eastward wind (u=5, v=0) blows FROM West (270 deg)
    spd, wdir = uv_to_wind_speed_direction(np.array([5.0]), np.array([0.0]))
    assert np.isclose(spd[0], 5.0)
    assert np.isclose(wdir[0], 270.0)


def test_tabular_validation_preserves_invalid_records():
    df = pd.DataFrame({
        "latitude": [11.40, 11.40, 999.0],
        "longitude": [76.68, 76.68, 76.69],
        "frp": [12.5, 12.5, 5.0],
    })
    report = validate_tabular_observations(df, "test1", "firms.csv")
    assert report.total_records == 3
    assert report.duplicate_records == 1
    assert report.invalid_coordinate_count == 1
    assert report.status == "passed_with_warnings"


def test_illustrative_demo_bundle_outputs(tmp_path: Path):
    meta = generate_illustrative_demo_bundle(tmp_path)
    assert meta["rows"] == 64
    assert meta["cols"] == 64
    assert meta["area_km2"] == 40.96
    for fname in [
        "elevation_64x64.npy",
        "slope_64x64.npy",
        "aspect_64x64.npy",
        "vegetation_64x64.npy",
        "fuel_moisture_64x64.npy",
        "historical_fire_64x64.npy",
        "environment_grid.npy",
        "weather_timeseries.csv",
        "metadata.json",
        "data_quality_report.json",
        "dataset_sources.json",
    ]:
        assert (tmp_path / fname).exists(), f"Missing {fname}"
    loaded_meta = json.loads((tmp_path / "metadata.json").read_text(encoding="utf-8"))
    assert loaded_meta["layers"]["elevation"]["source_type"] == "illustrative_demo"
