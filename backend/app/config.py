from pathlib import Path
from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv(Path(__file__).resolve().parent.parent.parent / ".env")


class RegionConfig(BaseModel):
    """Configurable study region bounding box and target projected CRS."""
    name: str = "Nilgiris District, Tamil Nadu, India"
    # [min_lon, min_lat, max_lon, max_lat] in WGS84 (EPSG:4326)
    # Default: 6.4km x 6.4km window centered near Ooty / Nilgiris (11.41°N, 76.69°E)
    bounds_wgs84: tuple[float, float, float, float] = (76.6600, 11.3800, 76.7185, 11.4378)
    target_crs: str = "EPSG:32643"  # UTM Zone 43N (covers Nilgiris, Tamil Nadu)
    grid_rows: int = 64
    grid_cols: int = 64
    cell_size_m: float = 100.0


class AppConfig(BaseModel):
    base_dir: Path = Path(__file__).resolve().parent.parent
    data_dir: Path = base_dir / "data"
    raw_uploads_dir: Path = data_dir / "raw_uploads"
    processed_dir: Path = data_dir / "processed"
    demo_bundle_dir: Path = data_dir / "sample_offline_bundle"
    max_upload_mb: int = 250
    default_region: RegionConfig = Field(default_factory=RegionConfig)


config = AppConfig()
config.raw_uploads_dir.mkdir(parents=True, exist_ok=True)
config.processed_dir.mkdir(parents=True, exist_ok=True)
config.demo_bundle_dir.mkdir(parents=True, exist_ok=True)
