from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Literal, Optional
import numpy as np

from app.core.containment_agents import AgentCoordinator, FirefightingUnit, astar_path
from app.core.fire_engine import BURNING, WildfireSimulator

StrategyType = Literal["NO_INTERVENTION", "BASELINE_DISPATCH", "FIREGUARD_OPTIMISED"]


@dataclass
class ObjectiveWeights:
    w1_burned_area: float = 1.0
    w2_containment_time: float = 0.25
    w3_resource_consumption: float = 0.10
    w4_travel_distance: float = 0.005
    w5_asset_exposure: float = 2.0


def compute_objective_j(
    burned_ha: float,
    containment_time_min: float,
    resource_used: float,
    travel_distance_m: float,
    asset_exposure: float,
    weights: ObjectiveWeights,
) -> float:
    return round(
        weights.w1_burned_area * burned_ha
        + weights.w2_containment_time * containment_time_min
        + weights.w3_resource_consumption * resource_used
        + weights.w4_travel_distance * travel_distance_m
        + weights.w5_asset_exposure * asset_exposure,
        4,
    )


class BaselineCoordinator(AgentCoordinator):
    """Strategy B: Nearest-available-unit dispatch."""

    def score_target(self, unit: FirefightingUnit, cell: tuple[int, int], sim: WildfireSimulator) -> float:
        dist = float(np.hypot(unit.position[0] - cell[0], unit.position[1] - cell[1]))
        return -dist


class OptimisedCoordinator(AgentCoordinator):
    """
    Strategy C: Risk-aware, vulnerability-aware, uncertainty-aware dynamic assignment
    with Critical Asset Shield and explainable assignment reasons.
    """

    def __init__(
        self,
        units: list[FirefightingUnit],
        vulnerability_grid: Optional[np.ndarray] = None,
        uncertainty_grid: Optional[np.ndarray] = None,
        road_mask: Optional[np.ndarray] = None,
    ) -> None:
        super().__init__(units=units, vulnerability_grid=vulnerability_grid, road_mask=road_mask)
        self.uncertainty_grid = uncertainty_grid

    def score_target(self, unit: FirefightingUnit, cell: tuple[int, int], sim: WildfireSimulator) -> float:
        r, c = cell
        intensity = float(sim.fire_intensity[r, c])
        vuln = float(self.vulnerability_grid[r, c]) if self.vulnerability_grid is not None else 0.5
        unc = float(self.uncertainty_grid[r, c]) if self.uncertainty_grid is not None else 0.0
        dist_m = 100.0 * float(np.hypot(unit.position[0] - r, unit.position[1] - c))
        travel_time_min = dist_m / max(1.0, unit.speed_m_per_min)
        # Critical Asset Shield + Uncertainty-aware priority
        return (2.5 * intensity + 3.0 * vuln + 1.5 * unc) / (1.0 + 0.04 * travel_time_min)

    def explain_assignment(self, unit: FirefightingUnit, cell: tuple[int, int], sim: WildfireSimulator) -> str:
        r, c = cell
        vuln = float(self.vulnerability_grid[r, c]) if self.vulnerability_grid is not None else 0.5
        return (
            f"Assigned {unit.unit_id} to ({r},{c}): intensity={sim.fire_intensity[r, c]:.2f}, "
            f"asset_vulnerability={vuln:.2f}, resource={unit.remaining_resource:.0f}/{unit.capacity:.0f}."
        )


def run_strategy(
    strategy: StrategyType,
    elevation: np.ndarray,
    slope: np.ndarray,
    vegetation: np.ndarray,
    fuel_moisture: np.ndarray,
    ignition_cells: list[tuple[int, int]],
    weather_steps: list[dict],
    unit_specs: list[dict],
    total_steps: int = 12,
    random_seed: int = 42,
    weights: Optional[ObjectiveWeights] = None,
    vulnerability_grid: Optional[np.ndarray] = None,
    uncertainty_grid: Optional[np.ndarray] = None,
) -> dict[str, Any]:
    w = weights or ObjectiveWeights()
    sim = WildfireSimulator(
        elevation=elevation,
        slope=slope,
        vegetation=vegetation,
        fuel_moisture=fuel_moisture,
        ignition_cells=ignition_cells,
        weather_steps=weather_steps,
        random_seed=random_seed,
    )

    units = [
        FirefightingUnit(
            unit_id=u["unit_id"],
            position=tuple(u["start_position"]),
            speed_m_per_min=u.get("speed_m_per_min", 40.0),
            capacity=u.get("capacity", 100.0),
            remaining_resource=u.get("capacity", 100.0),
            suppression_rate=u.get("suppression_rate", 30.0),
        )
        for u in unit_specs
    ]

    coordinator: Optional[AgentCoordinator] = None
    if strategy == "BASELINE_DISPATCH":
        coordinator = BaselineCoordinator(units=units, vulnerability_grid=vulnerability_grid)
    elif strategy == "FIREGUARD_OPTIMISED":
        coordinator = OptimisedCoordinator(
            units=units,
            vulnerability_grid=vulnerability_grid,
            uncertainty_grid=uncertainty_grid,
        )

    explanations: list[str] = []
    timeline: list[dict[str, Any]] = []
    containment_time_min = float(total_steps * 10)

    for _ in range(total_steps):
        fm = sim.step()
        unit_states = []
        if coordinator is not None:
            unit_states = coordinator.step(sim)
            if isinstance(coordinator, OptimisedCoordinator):
                for u in units:
                    if u.current_target is not None and u.status == "EN_ROUTE":
                        explanations.append(coordinator.explain_assignment(u, u.current_target, sim))
        if fm["active_burning_cells"] == 0 and containment_time_min == float(total_steps * 10):
            containment_time_min = float(fm["timestamp_min"])
        timeline.append({"step": fm["step"], "fire_metrics": fm, "units": unit_states})

    final_burned_ha = sim.metrics_history[-1]["total_affected_ha"] if sim.metrics_history else 0.0
    total_resource_used = sum(u.capacity - u.remaining_resource for u in units) if coordinator else 0.0
    total_travel_m = sum(u.travelled_distance_m for u in units) if coordinator else 0.0
    asset_exposure = float(np.sum(vulnerability_grid[sim.state == BURNING])) if vulnerability_grid is not None else 0.0

    j_score = compute_objective_j(
        burned_ha=final_burned_ha,
        containment_time_min=containment_time_min,
        resource_used=total_resource_used,
        travel_distance_m=total_travel_m,
        asset_exposure=asset_exposure,
        weights=w,
    )

    return {
        "strategy": strategy,
        "random_seed": random_seed,
        "objective_J": j_score,
        "summary": {
            "final_burned_ha": final_burned_ha,
            "containment_time_min": containment_time_min,
            "total_resource_used": round(total_resource_used, 2),
            "total_travel_m": round(total_travel_m, 2),
            "asset_exposure": round(asset_exposure, 4),
        },
        "wind_shift_events": sim.wind_shift_events,
        "explanations": explanations[:15],
        "timeline": timeline,
    }


def evaluate_containment_corridors(
    elevation: np.ndarray,
    slope: np.ndarray,
    vegetation: np.ndarray,
    fuel_moisture: np.ndarray,
    ignition_cells: list[tuple[int, int]],
    weather_steps: list[dict],
    random_seed: int = 42,
) -> dict[str, Any]:
    """
    Containment Corridor Intelligence: simulates candidate grid corridors ahead of
    the fire front and recommends the one yielding lowest burned area.
    Explicitly labelled as a simulation recommendation, not an operational instruction.
    """
    r0, c0 = ignition_cells[0]
    candidates = {
        "east_corridor": [(r, min(63, c0 + 4)) for r in range(max(0, r0 - 6), min(64, r0 + 7))],
        "north_corridor": [(max(0, r0 - 4), c) for c in range(max(0, c0 - 6), min(64, c0 + 7))],
    }
    results = {}
    for name, cells in candidates.items():
        sim = WildfireSimulator(elevation, slope, vegetation, fuel_moisture, ignition_cells, weather_steps, random_seed)
        sim.apply_suppression(cells, strength=0.9)
        for _ in range(8):
            sim.step()
        results[name] = sim.metrics_history[-1]["total_affected_ha"]

    best_corridor = min(results, key=lambda k: results[k])
    return {
        "recommended_corridor": best_corridor,
        "simulated_burned_ha_by_corridor": results,
        "note": "Simulation-based corridor comparison only; not an instruction to physically construct a firebreak.",
    }
