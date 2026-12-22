from __future__ import annotations
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


SourceType = Literal["measured", "simulated", "estimated", "assumption", "illustrative_demo"]


class DataQualityIssue(BaseModel):
    severity: Literal["error", "warning", "info"]
    code: str
    message: str
    affected_records: int = 0


class DataQualityReport(BaseModel):
    dataset_id: str
    dataset_name: str
    total_records: int = 0
    valid_records: int = 0
    duplicate_records: int = 0
    missing_value_count: int = 0
    outlier_count: int = 0
    invalid_coordinate_count: int = 0
    nodata_pixel_count: int = 0
    issues: list[DataQualityIssue] = Field(default_factory=list)
    status: Literal["passed", "passed_with_warnings", "failed"] = "passed"


class DatasetMetadata(BaseModel):
    dataset_id: str
    name: str
    source: str
    source_type: SourceType
    layer_type: Literal[
        "elevation",
        "landcover",
        "active_fire",
        "weather",
        "burned_area",
        "fuel_moisture",
        "other",
    ]
    file_format: str
    raw_path: str
    processed_path: Optional[str] = None
    crs: Optional[str] = None
    native_resolution_m: Optional[float] = None
    target_resolution_m: float = 100.0
    spatial_extent_wgs84: Optional[tuple[float, float, float, float]] = None
    date_range: Optional[tuple[str, str]] = None
    record_count: int = 0
    units: Optional[str] = None
    processing_status: Literal["uploaded", "validated", "processed", "failed"] = "uploaded"
    created_at: str
    notes: Optional[str] = None


class GridMetadata(BaseModel):
    rows: int = 64
    cols: int = 64
    cell_size_m: float = 100.0
    area_km2: float = 40.96
    crs: str
    origin_x: float
    origin_y: float
    bounds_projected: tuple[float, float, float, float]
    bounds_wgs84: tuple[float, float, float, float]
    region_name: str
    created_at: str
    layers: dict[str, dict[str, Any]] = Field(default_factory=dict)


class CsvColumnMapping(BaseModel):
    lat_col: str = "latitude"
    lon_col: str = "longitude"
    time_col: Optional[str] = "acq_date"
    value_col: Optional[str] = "frp"
    confidence_col: Optional[str] = "confidence"


class ProcessRequest(BaseModel):
    region_name: str = "Nilgiris District, Tamil Nadu, India"
    bounds_wgs84: tuple[float, float, float, float] = (76.6600, 11.3800, 76.7185, 11.4378)
    target_crs: str = "EPSG:32643"
    dataset_ids: list[str] = Field(default_factory=list)
    use_demo_fallback: bool = False
