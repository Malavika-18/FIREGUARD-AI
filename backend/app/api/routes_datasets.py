from __future__ import annotations
from datetime import datetime, timezone
from pathlib import Path
import json
import shutil
import uuid
import zipfile

import numpy as np
import pandas as pd
import rasterio
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from app.config import config
from app.core.connectors import fetch_nasa_firms_viirs, fetch_nasa_power_weather
from app.core.demo_bundle import generate_illustrative_demo_bundle
from app.core.geospatial import (
    compute_projected_grid,
    compute_slope_aspect,
    map_worldcover_to_fuel,
    normalize_continuous,
    rasterize_points_to_grid,
    reproject_and_resample_raster,
)
from app.core.validation import validate_tabular_observations
from app.core.weather import estimate_dead_fuel_moisture_grid, parse_era5_netcdf, parse_weather_csv
from app.schemas.contracts import DataQualityReport, DatasetMetadata, GridMetadata, ProcessRequest

router = APIRouter(prefix="/api/datasets", tags=["datasets"])

ALLOWED_EXTENSIONS = {".csv", ".geojson", ".json", ".tif", ".tiff", ".nc", ".zip", ".shp"}
REGISTRY_FILE = config.processed_dir / "dataset_registry.json"


def _load_registry() -> dict[str, dict]:
    if REGISTRY_FILE.exists():
        return json.loads(REGISTRY_FILE.read_text(encoding="utf-8"))
    return {}


def _save_registry(reg: dict[str, dict]) -> None:
    REGISTRY_FILE.write_text(json.dumps(reg, indent=2), encoding="utf-8")


@router.get("")
def list_datasets() -> list[dict]:
    reg = _load_registry()
    return list(reg.values())


@router.post("/upload")
async def upload_dataset(
    file: UploadFile = File(...),
    layer_type: str = Form("other"),
    source: str = Form("user_upload"),
    lat_col: str = Form("latitude"),
    lon_col: str = Form("longitude"),
) -> dict:
    filename = Path(file.filename or "upload.bin").name
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported file type '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}")

    dataset_id = str(uuid.uuid4())[:8]
    raw_dir = config.raw_uploads_dir / dataset_id
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_path = raw_dir / filename

    content = await file.read()
    size_mb = len(content) / (1024 * 1024)
    if size_mb > config.max_upload_mb:
        raise HTTPException(status_code=413, detail=f"File exceeds {config.max_upload_mb} MB limit.")
    raw_path.write_bytes(content)

    crs_str = None
    native_res = None
    extent_wgs84 = None
    record_count = 0
    quality_report = DataQualityReport(dataset_id=dataset_id, dataset_name=filename)

    if ext == ".csv":
        df = pd.read_csv(raw_path)
        record_count = len(df)
        quality_report = validate_tabular_observations(df, dataset_id, filename, lat_col=lat_col, lon_col=lon_col)
        crs_str = "EPSG:4326"
        if lat_col in df.columns and lon_col in df.columns:
            lats = pd.to_numeric(df[lat_col], errors="coerce").dropna()
            lons = pd.to_numeric(df[lon_col], errors="coerce").dropna()
            if len(lats) > 0 and len(lons) > 0:
                extent_wgs84 = (float(lons.min()), float(lats.min()), float(lons.max()), float(lats.max()))
    elif ext in {".tif", ".tiff"}:
        with rasterio.open(raw_path) as src:
            crs_str = str(src.crs) if src.crs else "UNKNOWN"
            native_res = float(0.5 * (abs(src.res[0]) + abs(src.res[1])))
            record_count = int(src.width * src.height)
            b = src.bounds
            extent_wgs84 = (float(b.left), float(b.bottom), float(b.right), float(b.top))
    elif ext == ".nc":
        df = parse_era5_netcdf(raw_path)
        record_count = len(df)
        crs_str = "EPSG:4326"

    meta = DatasetMetadata(
        dataset_id=dataset_id,
        name=filename,
        source=source,
        source_type="measured" if source != "illustrative_demo" else "illustrative_demo",
        layer_type=layer_type,  # type: ignore[arg-type]
        file_format=ext.lstrip("."),
        raw_path=str(raw_path),
        crs=crs_str,
        native_resolution_m=native_res,
        spatial_extent_wgs84=extent_wgs84,
        record_count=record_count,
        processing_status="validated" if quality_report.status != "failed" else "failed",
        created_at=datetime.now(timezone.utc).isoformat(),
    )

    reg = _load_registry()
    entry = {"metadata": meta.model_dump(), "quality_report": quality_report.model_dump()}
    reg[dataset_id] = entry
    _save_registry(reg)
    return entry


@router.post("/fetch-public")
def fetch_public_dataset(
    provider: str = Form(...),
    min_lon: float = Form(76.6600),
    min_lat: float = Form(11.3800),
    max_lon: float = Form(76.7185),
    max_lat: float = Form(11.4378),
    days: int = Form(5),
) -> dict:
    bounds = (min_lon, min_lat, max_lon, max_lat)
    if provider == "nasa_firms":
        df, msg = fetch_nasa_firms_viirs(bounds, days=days)
        if df is None:
            return {"status": "unavailable", "message": msg}
        dataset_id = str(uuid.uuid4())[:8]
        raw_dir = config.raw_uploads_dir / dataset_id
        raw_dir.mkdir(parents=True, exist_ok=True)
        out_csv = raw_dir / "firms_viirs.csv"
        df.to_csv(out_csv, index=False)
        return {"status": "ok", "message": msg, "dataset_id": dataset_id, "records": len(df)}

    if provider == "nasa_power":
        center_lat = 0.5 * (min_lat + max_lat)
        center_lon = 0.5 * (min_lon + max_lon)
        df, msg = fetch_nasa_power_weather(center_lat, center_lon, "20250101", "20250107")
        if df is None:
            return {"status": "unavailable", "message": msg}
        dataset_id = str(uuid.uuid4())[:8]
        raw_dir = config.raw_uploads_dir / dataset_id
        raw_dir.mkdir(parents=True, exist_ok=True)
        out_csv = raw_dir / "nasa_power_weather.csv"
        df.to_csv(out_csv, index=False)
        return {"status": "ok", "message": msg, "dataset_id": dataset_id, "records": len(df)}

    raise HTTPException(status_code=400, detail=f"Unknown provider '{provider}'.")


@router.post("/process")
def process_datasets(req: ProcessRequest) -> dict:
    out_dir = config.processed_dir / "latest"
    out_dir.mkdir(parents=True, exist_ok=True)

    if req.use_demo_fallback or not req.dataset_ids:
        meta = generate_illustrative_demo_bundle(
            output_dir=out_dir,
            region_name=req.region_name,
            bounds_wgs84=req.bounds_wgs84,
            target_crs=req.target_crs,
        )
        return {"status": "processed_demo", "metadata": meta}

    reg = _load_registry()
    transform, bounds_proj, snapped_wgs84 = compute_projected_grid(
        bounds_wgs84=req.bounds_wgs84,
        target_crs=req.target_crs,
    )

    layers_meta: dict = {}
    elevation = np.zeros((64, 64), dtype=np.float32)
    vegetation = np.ones((64, 64), dtype=np.int32)
    historical_fire = np.zeros((64, 64), dtype=np.float32)

    for did in req.dataset_ids:
        if did not in reg:
            raise HTTPException(status_code=404, detail=f"Dataset '{did}' not found.")
        meta = reg[did]["metadata"]
        raw_path = Path(meta["raw_path"])
        ltype = meta["layer_type"]

        if ltype == "elevation" and raw_path.suffix.lower() in {".tif", ".tiff"}:
            elevation, info = reproject_and_resample_raster(raw_path, req.target_crs, transform, is_categorical=False)
            np.save(out_dir / "elevation_64x64.npy", elevation)
            slope, aspect = compute_slope_aspect(elevation, cell_size_m=100.0)
            np.save(out_dir / "slope_64x64.npy", slope)
            np.save(out_dir / "aspect_64x64.npy", aspect)
            layers_meta["elevation"] = {**info, "units": "meters", "source_type": "measured"}
        elif ltype == "landcover" and raw_path.suffix.lower() in {".tif", ".tiff"}:
            lc, info = reproject_and_resample_raster(raw_path, req.target_crs, transform, is_categorical=True)
            vegetation = map_worldcover_to_fuel(lc)
            np.save(out_dir / "vegetation_64x64.npy", vegetation)
            layers_meta["vegetation"] = {**info, "units": "fuel_class_0_to_4", "source_type": "measured"}
        elif ltype == "active_fire" and raw_path.suffix.lower() == ".csv":
            df = pd.read_csv(raw_path)
            vals = df["frp"].to_numpy() if "frp" in df.columns else None
            historical_fire, oob = rasterize_points_to_grid(
                df["longitude"].to_numpy(), df["latitude"].to_numpy(), vals, req.target_crs, transform
            )
            np.save(out_dir / "historical_fire_64x64.npy", historical_fire)
            layers_meta["historical_fire"] = {"out_of_bounds_points": oob, "units": "frp_mw", "source_type": "measured"}
        elif ltype == "weather":
            wdf = parse_era5_netcdf(raw_path) if raw_path.suffix.lower() == ".nc" else parse_weather_csv(raw_path)
            wdf.to_csv(out_dir / "weather_timeseries.csv", index=False)
            fm = estimate_dead_fuel_moisture_grid(float(wdf["temp_c"].iloc[0]), float(wdf["rh_pct"].iloc[0]), vegetation)
            np.save(out_dir / "fuel_moisture_64x64.npy", fm)
            layers_meta["weather"] = {"records": len(wdf), "source_type": "measured"}

    grid_meta = GridMetadata(
        crs=req.target_crs,
        origin_x=float(bounds_proj[0]),
        origin_y=float(bounds_proj[3]),
        bounds_projected=tuple(float(v) for v in bounds_proj),
        bounds_wgs84=tuple(float(v) for v in snapped_wgs84),
        region_name=req.region_name,
        created_at=datetime.now(timezone.utc).isoformat(),
        layers=layers_meta,
    )
    (out_dir / "metadata.json").write_text(grid_meta.model_dump_json(indent=2), encoding="utf-8")
    return {"status": "processed", "metadata": grid_meta.model_dump()}


@router.get("/layers/{layer_name}")
def get_layer_preview(layer_name: str) -> dict:
    out_dir = config.processed_dir / "latest"
    npy_path = out_dir / f"{layer_name}_64x64.npy"
    if not npy_path.exists():
        raise HTTPException(status_code=404, detail=f"Layer '{layer_name}' not processed yet.")
    arr = np.load(npy_path)
    # Replace NaN with None for JSON serialization
    data = [[None if (isinstance(v, float) and np.isnan(v)) else float(v) for v in row] for row in arr]
    return {"layer": layer_name, "shape": list(arr.shape), "data": data}


@router.get("/download-bundle")
def download_processed_bundle():
    out_dir = config.processed_dir / "latest"
    if not out_dir.exists():
        raise HTTPException(status_code=404, detail="No processed bundle available.")
    zip_path = config.processed_dir / "fireguard_processed_bundle.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in out_dir.iterdir():
            if f.is_file():
                zf.write(f, arcname=f.name)
    return FileResponse(zip_path, filename="fireguard_processed_bundle.zip", media_type="application/zip")
