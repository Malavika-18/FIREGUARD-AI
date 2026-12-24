from __future__ import annotations
from typing import Any
from fastapi import APIRouter

from app.api.routes_sentinel import get_checkpoint_state, get_resource_allocations
from app.core.adaption_integration import (
    generate_operator_explanation,
    get_adaption_status,
    prepare_cal01_operator_dataset,
)

router = APIRouter(prefix="/api/adaption", tags=["adaption-ai"])


@router.get("/status")
def adaption_status() -> dict[str, Any]:
    return get_adaption_status()


@router.post("/prepare-cal01")
def prepare_cal01_dataset() -> dict[str, Any]:
    summaries = [get_checkpoint_state("CAL01", cp, n_rollouts=20, seed=42) for cp in (18, 30, 42)]
    return prepare_cal01_operator_dataset(summaries)


@router.post("/explain")
def explain_checkpoint(scenario_id: str = "CAL01", cutoff_step: int = 18) -> dict[str, Any]:
    cp = get_checkpoint_state(scenario_id, cutoff_step, n_rollouts=100, seed=42)
    res = get_resource_allocations(scenario_id, cutoff_step=cutoff_step)
    return generate_operator_explanation(
        scenario_id=scenario_id,
        cutoff_step=cutoff_step,
        expected_30m_ha=cp["expected_new_area_30m_ha"],
        expected_60m_ha=cp["expected_new_area_60m_ha"],
        trust_weights=cp["trust_weights"],
        units=res["units"],
    )
