from __future__ import annotations
from pathlib import Path
from typing import Literal, Optional, Tuple
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.warp import reproject, transform_bounds
from pyproj import Transformer

from app.schemas.contracts import DataQualityIssue, DataQualityReport


# ESA WorldCover 10m class -> Fuel / Vegetation class mapping (configurable)
# 0: Non-burnable / Water / Urban / Bare
# 1: Grassland / Herbaceous
# 2: Shrubland / Scrub
# 3: Cropland
# 4: Tree cover / Forest
WORLDCOVER_TO_FUEL: dict[int, int] = {
    10: 4,  # Tree cover -> Forest
    20: 2,  # Shrubland -> Shrubland
    30: 1,  # Grassland -> Grassland
    40: 3,  # Cropland -> Cropland
    50: 0,  # Built-up -> Non-burnable
    60: 0,  # Bare / sparse vegetation -> Non-burnable
    70: 0,  # Snow and ice -> Non-burnable
    80: 0,  # Permanent water bodies -> Non-burnable
    90: 1,  # Herbaceous wetland -> Grassland
    95: 4,  # Mangroves -> Forest
    100: 1, # Moss and lichen -> Grassland
}


def compute_projected_grid(
    bounds_wgs84: tuple[float, float, float, float],
    target_crs: str = "EPSG:32643",
    rows: int = 64,
    cols: int = 64,
    cell_size_m: float = 100.0,
) -> tuple[rasterio.Affine, tuple[float, float, float, float], tuple[float, float, float, float]]:
    """
    Compute a canonical 64x64 projected grid (100m x 100m) centered on the WGS84 bounding box.
    Returns (affine_transform, bounds_projected, bounds_wgs84_snapped).
    """
    min_lon, min_lat, max_lon, max_lat = bounds_wgs84
    proj_min_x, proj_min_y, proj_max_x, proj_max_y = transform_bounds(
        "EPSG:4326", target_crs, min_lon, min_lat, max_lon, max_lat
    )
    center_x = 0.5 * (proj_min_x + proj_max_x)
    center_y = 0.5 * (proj_min_y + proj_max_y)

    half_w = 0.5 * cols * cell_size_m
    half_h = 0.5 * rows * cell_size_m

    origin_x = center_x - half_w
    origin_y = center_y + half_h  # Top-left Y in north-up raster
    bounds_proj = (center_x - half_w, center_y - half_h, center_x + half_w, center_y + half_h)
    transform = from_bounds(*bounds_proj, width=cols, height=rows)

    snapped_wgs84 = transform_bounds(target_crs, "EPSG:4326", *bounds_proj)
    return transform, bounds_proj, snapped_wgs84


def reproject_and_resample_raster(
    raster_path: Path,
    target_crs: str,
    target_transform: rasterio.Affine,
    rows: int = 64,
    cols: int = 64,
    is_categorical: bool = False,
    nodata_fill: float = np.nan,
) -> tuple[np.ndarray, dict]:
    """
    Reproject and resample an input GeoTIFF onto the canonical 64x64 grid.
    Uses nearest-neighbor/mode for categorical rasters and bilinear for continuous rasters.
    Preserves nodata count and native resolution metadata.
    """
    resampling_method = Resampling.nearest if is_categorical else Resampling.bilinear
    dst_dtype = np.int32 if is_categorical else np.float32
    dst_nodata = -9999 if is_categorical else np.nan

    with rasterio.open(raster_path) as src:
        src_crs = str(src.crs) if src.crs else "EPSG:4326"
        native_res_x, native_res_y = src.res
        src_nodata = src.nodata

        dst_array = np.full((rows, cols), dst_nodata, dtype=dst_dtype)
        reproject(
            source=rasterio.band(src, 1),
            destination=dst_array,
            src_transform=src.transform,
            src_crs=src_crs,
            src_nodata=src_nodata,
            dst_transform=target_transform,
            dst_crs=target_crs,
            dst_nodata=dst_nodata,
            resampling=resampling_method,
        )

    if is_categorical:
        nodata_count = int(np.sum(dst_array == -9999))
        out = dst_array.astype(np.int32)
    else:
        nodata_mask = np.isnan(dst_array)
        nodata_count = int(np.sum(nodata_mask))
        out = dst_array.astype(np.float32)
        if not np.isnan(nodata_fill) and nodata_count > 0:
            out[nodata_mask] = nodata_fill

    info = {
        "src_crs": src_crs,
        "native_resolution_m": float(0.5 * (abs(native_res_x) + abs(native_res_y))),
        "resampling_method": resampling_method.name,
        "nodata_pixel_count": nodata_count,
    }
    return out, info


def map_worldcover_to_fuel(landcover_grid: np.ndarray, mapping: Optional[dict[int, int]] = None) -> np.ndarray:
    """Convert ESA WorldCover 10m categorical codes into fuel/vegetation classes."""
    lut = mapping or WORLDCOVER_TO_FUEL
    out = np.zeros_like(landcover_grid, dtype=np.int32)
    for src_code, fuel_class in lut.items():
        out[landcover_grid == src_code] = fuel_class
    out[landcover_grid == -9999] = -9999
    return out


def compute_slope_aspect(elevation: np.ndarray, cell_size_m: float = 100.0) -> tuple[np.ndarray, np.ndarray]:
    """
    Derive slope (degrees, [0, 90]) and aspect (degrees clockwise from North, [0, 360))
    from a 64x64 elevation raster in meters.
    """
    elev = elevation.astype(np.float64)
    # Handle NaNs by local mean fill for gradient stability, then restore NaNs
    nan_mask = np.isnan(elev)
    if np.all(nan_mask):
        return np.full_like(elev, np.nan, dtype=np.float32), np.full_like(elev, np.nan, dtype=np.float32)

    if np.any(nan_mask):
        fill_val = float(np.nanmean(elev))
        elev = np.where(nan_mask, fill_val, elev)

    dz_dy, dz_dx = np.gradient(elev, cell_size_m, cell_size_m)
    # Note: row 0 is North, so +row is South (-dy)
    dz_dy = -dz_dy

    slope_rad = np.arctan(np.hypot(dz_dx, dz_dy))
    slope_deg = np.degrees(slope_rad).astype(np.float32)

    # Aspect: 0 = North, 90 = East, 180 = South, 270 = West
    aspect_rad = np.arctan2(dz_dx, dz_dy)
    aspect_deg = (np.degrees(aspect_rad) + 360.0) % 360.0
    aspect_deg = aspect_deg.astype(np.float32)

    if np.any(nan_mask):
        slope_deg[nan_mask] = np.nan
        aspect_deg[nan_mask] = np.nan

    return slope_deg, aspect_deg


def rasterize_points_to_grid(
    lons: np.ndarray,
    lats: np.ndarray,
    values: Optional[np.ndarray],
    target_crs: str,
    target_transform: rasterio.Affine,
    rows: int = 64,
    cols: int = 64,
) -> tuple[np.ndarray, int]:
    """
    Project WGS84 point observations (e.g. NASA FIRMS VIIRS 375m) onto the 64x64 grid.
    Returns (grid_counts_or_max, out_of_bounds_count).
    """
    transformer = Transformer.from_crs("EPSG:4326", target_crs, always_xy=True)
    xs, ys = transformer.transform(lons, lats)

    inv_transform = ~target_transform
    grid = np.zeros((rows, cols), dtype=np.float32)
    oob = 0

    for idx, (x, y) in enumerate(zip(xs, ys)):
        col_f, row_f = inv_transform * (x, y)
        r, c = int(np.floor(row_f)), int(np.floor(col_f))
        if 0 <= r < rows and 0 <= c < cols:
            val = float(values[idx]) if values is not None and not np.isnan(values[idx]) else 1.0
            grid[r, c] = max(grid[r, c], val)
        else:
            oob += 1

    return grid, oob


def normalize_continuous(arr: np.ndarray) -> tuple[np.ndarray, dict]:
    """Min-max normalize a continuous array while preserving physical min/max in metadata."""
    valid = arr[~np.isnan(arr)]
    if valid.size == 0:
        return np.zeros_like(arr, dtype=np.float32), {"min": None, "max": None}
    vmin = float(np.min(valid))
    vmax = float(np.max(valid))
    if vmax - vmin < 1e-9:
        norm = np.zeros_like(arr, dtype=np.float32)
    else:
        norm = ((arr - vmin) / (vmax - vmin)).astype(np.float32)
    norm[np.isnan(arr)] = np.nan
    return norm, {"min": vmin, "max": vmax}
