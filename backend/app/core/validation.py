from __future__ import annotations
import numpy as np
import pandas as pd
from app.schemas.contracts import DataQualityIssue, DataQualityReport


def validate_tabular_observations(
    df: pd.DataFrame,
    dataset_id: str,
    dataset_name: str,
    lat_col: str = "latitude",
    lon_col: str = "longitude",
) -> DataQualityReport:
    """
    Validate tabular fire/weather CSVs: detect duplicates, missing values,
    invalid coordinates, and outliers without silently discarding records.
    """
    issues: list[DataQualityIssue] = []
    total = len(df)

    dup_count = int(df.duplicated().sum())
    if dup_count > 0:
        issues.append(DataQualityIssue(
            severity="warning",
            code="DUPLICATE_ROWS",
            message=f"Found {dup_count} duplicate rows.",
            affected_records=dup_count,
        ))

    missing_count = int(df.isna().sum().sum())
    if missing_count > 0:
        issues.append(DataQualityIssue(
            severity="warning",
            code="MISSING_VALUES",
            message=f"Found {missing_count} missing cell values across columns.",
            affected_records=missing_count,
        ))

    invalid_coords = 0
    if lat_col in df.columns and lon_col in df.columns:
        lat_vals = pd.to_numeric(df[lat_col], errors="coerce")
        lon_vals = pd.to_numeric(df[lon_col], errors="coerce")
        bad_mask = lat_vals.isna() | lon_vals.isna() | (lat_vals < -90) | (lat_vals > 90) | (lon_vals < -180) | (lon_vals > 180)
        invalid_coords = int(bad_mask.sum())
        if invalid_coords > 0:
            issues.append(DataQualityIssue(
                severity="error",
                code="INVALID_COORDINATES",
                message=f"Found {invalid_coords} records with invalid or out-of-range lat/lon.",
                affected_records=invalid_coords,
            ))

    # Simple IQR outlier check on numeric columns (e.g. FRP, temp)
    outlier_count = 0
    for col in df.select_dtypes(include=[np.number]).columns:
        if col in (lat_col, lon_col):
            continue
        series = df[col].dropna()
        if len(series) >= 8:
            q1, q3 = series.quantile(0.25), series.quantile(0.75)
            iqr = q3 - q1
            if iqr > 0:
                out_mask = (series < q1 - 3.0 * iqr) | (series > q3 + 3.0 * iqr)
                outlier_count += int(out_mask.sum())

    if outlier_count > 0:
        issues.append(DataQualityIssue(
            severity="info",
            code="STATISTICAL_OUTLIERS",
            message=f"Detected {outlier_count} extreme numeric values (>3x IQR); preserved for transparency.",
            affected_records=outlier_count,
        ))

    valid_records = max(0, total - invalid_coords)
    status = "failed" if (total == 0 or invalid_coords == total) else ("passed_with_warnings" if issues else "passed")

    return DataQualityReport(
        dataset_id=dataset_id,
        dataset_name=dataset_name,
        total_records=total,
        valid_records=valid_records,
        duplicate_records=dup_count,
        missing_value_count=missing_count,
        outlier_count=outlier_count,
        invalid_coordinate_count=invalid_coords,
        issues=issues,
        status=status,
    )
