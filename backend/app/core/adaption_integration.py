from __future__ import annotations
import csv
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from app.config import config

ADAPTED_CAL01_PATH = config.processed_dir / "cal01_adapted_4abe1811.jsonl"
ADAPTION_REPORTED_EVAL = {
    "dataset_id": "4abe1811-9c72-4786-bdd4-6cb27b58d26c",
    "run_id": "dataset-4abe1811-9c72-4786-bdd4-6cb27b58d26c-1798130435418",
    "grade_before": "B",
    "grade_after": "A",
    "score_before": 7.0,
    "score_after": 9.3,
    "improvement_percent": 32.9,
    "note": "Adaption-reported operator-explanation quality evaluation (does not alter numerical Bayesian predictions).",
}


def load_adapted_cal01_examples(path: Optional[Path] = None) -> list[dict[str, Any]]:
    """
    Load and validate the Adaption-adapted CAL01 CSV file.
    Returns [] on missing/malformed file; raises ValueError if BLIND01/BLIND02 leakage is detected.
    """
    target = path or ADAPTED_CAL01_PATH
    if not target.exists():
        return []
    try:
        rows: list[dict[str, Any]] = []
        with target.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                sc = str(row.get("scenario_id", "")).strip()
                if sc in ("BLIND01", "BLIND02") or "BLIND01" in str(row) or "BLIND02" in str(row):
                    raise ValueError("Blind scenario leakage detected in adapted dataset.")
                if sc == "CAL01" and row.get("enhanced_completion"):
                    rows.append(dict(row))
        return rows
    except ValueError:
        raise
    except Exception:
        return []


def get_adaption_status() -> dict[str, Any]:
    """
    Check Adaption AI configuration and SDK availability.
    Never exposes API keys. Falls back cleanly to LOCAL AI MODE when unavailable.
    """
    enabled = os.getenv("ADAPTION_ENABLED", "false").lower() in ("1", "true", "yes")
    api_key = os.getenv("ADAPTION_API_KEY", "").strip()
    sdk_installed = False
    try:
        import adaption  # type: ignore  # noqa: F401
        sdk_installed = True
    except ImportError:
        sdk_installed = False

    if not enabled or not api_key or not sdk_installed:
        reason = (
            "ADAPTION_ENABLED is false"
            if not enabled
            else ("ADAPTION_API_KEY not set" if not api_key else "adaption SDK not installed")
        )
        return {
            "mode": "LOCAL AI MODE — ADAPTION UNAVAILABLE",
            "adaption_available": False,
            "enabled": enabled,
            "api_key_configured": bool(api_key),
            "sdk_installed": sdk_installed,
            "reason": reason,
        }

    return {
        "mode": "ADAPTION AI CONNECTED",
        "adaption_available": True,
        "enabled": True,
        "api_key_configured": True,
        "sdk_installed": True,
        "reason": "Ready for Adaptive Data & AutoScientist workflows.",
    }


def prepare_cal01_operator_dataset(
    checkpoint_summaries: list[dict[str, Any]],
    output_path: Optional[Path] = None,
) -> dict[str, Any]:
    """
    Prepare structured instruction/completion JSONL dataset using CAL01 ONLY.
    Never uses BLIND01 or BLIND02 truth or future observations.
    """
    out_file = output_path or (config.processed_dir / "cal01_adaption_operator.jsonl")
    out_file.parent.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    for cp in checkpoint_summaries:
        if cp.get("scenario_id") != "CAL01":
            raise ValueError(f"Training dataset preparation restricted to CAL01; got {cp.get('scenario_id')!r}")

        step = cp["cutoff_step"]
        area_30 = cp.get("expected_new_area_30m_ha", 0.0)
        area_60 = cp.get("expected_new_area_60m_ha", 0.0)
        trust = cp.get("trust_weights", {})

        instruction = (
            f"Analyze CAL01 wildfire state at checkpoint step {step} (T+{step * 10} min). "
            f"Expected new spread: +30m={area_30} ha, +60m={area_60} ha. "
            f"Sensor trust weights: {json.dumps(trust)}. "
            "Provide an operator-facing situational summary and containment priority."
        )
        completion = (
            f"At T+{step * 10} min (CAL01), Bayesian reconstruction indicates {area_30} ha expected "
            f"new spread over 30m and {area_60} ha over 60m. Prioritize U1-U6 dispatch toward highest "
            "burning-probability perimeter cells while discounting lower-trust sensor streams."
        )
        records.append({
            "scenario_id": "CAL01",
            "cutoff_step": step,
            "instruction": instruction,
            "completion": completion,
        })

    with out_file.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    return {
        "dataset_path": str(out_file),
        "scenario_id": "CAL01",
        "record_count": len(records),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }


def generate_operator_explanation(
    scenario_id: str,
    cutoff_step: int,
    expected_30m_ha: float,
    expected_60m_ha: float,
    trust_weights: dict[str, float],
    units: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Generate grounded operator-facing explanations from actual Sentinel numerical outputs.
    Clearly distinguishes AI/local explanation from verified numerical predictions.
    """
    status = get_adaption_status()
    sorted_trust = sorted(trust_weights.items(), key=lambda kv: kv[1])
    lowest_src = sorted_trust[0] if sorted_trust else ("N/A", 0.5)
    highest_src = sorted_trust[-1] if sorted_trust else ("N/A", 0.5)

    adapted_rows = load_adapted_cal01_examples()
    matched_briefing = None
    for row in adapted_rows:
        if str(row.get("cutoff_step", "")).strip() == str(cutoff_step):
            matched_briefing = row.get("enhanced_completion")
            break
    if matched_briefing is None and adapted_rows:
        matched_briefing = adapted_rows[0].get("enhanced_completion")

    explanation_source = "ADAPTED_CAL01_INTELLIGENCE" if matched_briefing else "LOCAL_FALLBACK"

    explanation = {
        "mode": status["mode"],
        "explanation_source": explanation_source,
        "adaption_reported_eval": ADAPTION_REPORTED_EVAL if adapted_rows else None,
        "adapted_briefing": matched_briefing,
        "provenance_label": "LOCAL_OPERATOR_EXPLANATION (grounded in verified Sentinel numbers)",
        "scenario_id": scenario_id,
        "cutoff_step": cutoff_step,
        "spread_explanation": (
            f"Reconstructed state projects {expected_30m_ha} ha newly affected in +30m "
            f"and {expected_60m_ha} ha in +60m from Monte Carlo rollouts."
        ),
        "sensor_conflict_explanation": (
            f"Highest LOSO reliability: {highest_src[0]} ({highest_src[1]:.3f}); "
            f"lowest: {lowest_src[0]} ({lowest_src[1]:.3f})."
        ),
        "resource_reasoning": (
            f"Coordinating {len(units)} units (U1-U6) within speed, capacity, and cooldown constraints."
        ),
        "recommendations": [
            f"Monitor {lowest_src[0]} for delayed/conflicting thermal packets.",
            "Prioritize units with shortest ETA to high-probability burning fronts.",
        ],
    }
    return explanation
