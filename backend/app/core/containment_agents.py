from __future__ import annotations
from dataclasses import dataclass, field
from heapq import heappop, heappush
from typing import Any, Literal, Optional
import numpy as np

from app.core.fire_engine import BURNING, NON_FUEL, WildfireSimulator

AgentStatus = Literal[
    "AVAILABLE",
    "DISPATCHED",
    "EN_ROUTE",
    "SUPPRESSING",
    "COOLDOWN",
    "REFILLING",
    "OUT_OF_SERVICE",
]

NEIGHBORS_8 = [
    (-1, -1, 141.421),
    (-1, 0, 100.0),
    (-1, 1, 141.421),
    (0, -1, 100.0),
    (0, 1, 100.0),
    (1, -1, 141.421),
    (1, 0, 100.0),
    (1, 1, 141.421),
]


def astar_path(
    start: tuple[int, int],
    goal: tuple[int, int],
    slope: np.ndarray,
    fire_state: np.ndarray,
    road_mask: Optional[np.ndarray] = None,
) -> Optional[list[tuple[int, int]]]:
    """
    A* pathfinding over the 64x64 grid.
    Uses 100m orthogonal and 141.421m diagonal distance, terrain slope difficulty,
    fire hazard penalty, and optional road accessibility bonus.
    Returns list of (r, c) from start to goal, or None if unreachable.
    """
    rows, cols = slope.shape
    if not (0 <= goal[0] < rows and 0 <= goal[1] < cols):
        return None
    if fire_state[goal[0], goal[1]] == NON_FUEL:
        return None
    if start == goal:
        return [start]

    def heuristic(a: tuple[int, int], b: tuple[int, int]) -> float:
        return 100.0 * float(np.hypot(a[0] - b[0], a[1] - b[1]))

    open_heap: list[tuple[float, tuple[int, int]]] = [(heuristic(start, goal), start)]
    came_from: dict[tuple[int, int], tuple[int, int]] = {}
    g_score: dict[tuple[int, int], float] = {start: 0.0}

    while open_heap:
        _, current = heappop(open_heap)
        if current == goal:
            path = [current]
            while current in came_from:
                current = came_from[current]
                path.append(current)
            path.reverse()
            return path

        cr, cc = current
        for dr, dc, base_dist in NEIGHBORS_8:
            nr, nc = cr + dr, cc + dc
            if not (0 <= nr < rows and 0 <= nc < cols):
                continue
            if fire_state[nr, nc] == NON_FUEL:
                continue

            # Terrain difficulty from slope
            slp = float(slope[nr, nc]) if not np.isnan(slope[nr, nc]) else 0.0
            terrain_mult = 1.0 + (slp / 45.0) * 0.8
            if road_mask is not None and road_mask[nr, nc]:
                terrain_mult = 0.65

            # Fire hazard penalty (allow approaching goal, penalize crossing active fire)
            hazard_mult = 3.0 if (fire_state[nr, nc] == BURNING and (nr, nc) != goal) else 1.0

            tentative_g = g_score[current] + base_dist * terrain_mult * hazard_mult
            nxt = (nr, nc)
            if tentative_g < g_score.get(nxt, float("inf")):
                came_from[nxt] = current
                g_score[nxt] = tentative_g
                heappush(open_heap, (tentative_g + heuristic(nxt, goal), nxt))

    return None


@dataclass
class FirefightingUnit:
    """Virtual firefighting unit with finite resources, movement limits, and state machine."""
    unit_id: str
    position: tuple[int, int]
    speed_m_per_min: float = 40.0  # 400m per 10-min step
    capacity: float = 100.0
    remaining_resource: float = 100.0
    suppression_rate: float = 30.0
    cooldown_steps: int = 1
    cooldown_remaining: int = 0
    status: AgentStatus = "AVAILABLE"
    current_target: Optional[tuple[int, int]] = None
    current_route: list[tuple[int, int]] = field(default_factory=list)
    travelled_distance_m: float = 0.0
    eta_minutes: float = 0.0
    task_history: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "unit_id": self.unit_id,
            "position": list(self.position),
            "status": self.status,
            "remaining_resource": round(self.remaining_resource, 1),
            "capacity": self.capacity,
            "current_target": list(self.current_target) if self.current_target else None,
            "current_route": [list(p) for p in self.current_route],
            "travelled_distance_m": round(self.travelled_distance_m, 1),
            "eta_minutes": round(self.eta_minutes, 1),
            "task_history": self.task_history,
        }


class AgentCoordinator:
    """Coordinates virtual firefighting units with explainable target scoring and dynamic reassignment."""

    def __init__(
        self,
        units: list[FirefightingUnit],
        vulnerability_grid: Optional[np.ndarray] = None,
        road_mask: Optional[np.ndarray] = None,
    ) -> None:
        self.units = units
        self.vulnerability_grid = vulnerability_grid
        self.road_mask = road_mask
        self.routing_mode = "actual_road_network" if road_mask is not None else "terrain_accessibility_estimate"

    def score_target(
        self,
        unit: FirefightingUnit,
        cell: tuple[int, int],
        sim: WildfireSimulator,
    ) -> float:
        r, c = cell
        intensity = float(sim.fire_intensity[r, c])
        vuln = float(self.vulnerability_grid[r, c]) if self.vulnerability_grid is not None else 0.5
        dist_m = 100.0 * float(np.hypot(unit.position[0] - r, unit.position[1] - c))
        travel_time_min = dist_m / max(1.0, unit.speed_m_per_min)
        return (2.5 * intensity + 2.0 * vuln) / (1.0 + 0.05 * travel_time_min)

    def step(self, sim: WildfireSimulator) -> list[dict[str, Any]]:
        burning_cells = [tuple(int(x) for x in pt) for pt in np.argwhere(sim.state == BURNING)]
        assigned_targets = {
            u.current_target for u in self.units if u.current_target is not None and u.status in ("DISPATCHED", "EN_ROUTE", "SUPPRESSING")
        }

        for unit in self.units:
            if unit.status == "OUT_OF_SERVICE":
                continue

            if unit.status == "COOLDOWN":
                unit.cooldown_remaining -= 1
                if unit.cooldown_remaining <= 0:
                    unit.status = "AVAILABLE" if unit.remaining_resource > 0 else "REFILLING"
                continue

            if unit.status == "REFILLING":
                unit.remaining_resource = min(unit.capacity, unit.remaining_resource + 50.0)
                if unit.remaining_resource >= unit.capacity:
                    unit.status = "AVAILABLE"
                continue

            # Dynamic target assignment for AVAILABLE units
            if unit.status == "AVAILABLE" and burning_cells:
                candidates = [c for c in burning_cells if c not in assigned_targets] or burning_cells
                best_cell = max(candidates, key=lambda c: self.score_target(unit, c, sim))
                route = astar_path(unit.position, best_cell, sim.slope, sim.state, self.road_mask)
                if route is not None:
                    unit.current_target = best_cell
                    unit.current_route = route
                    unit.status = "DISPATCHED"
                    assigned_targets.add(best_cell)
                    unit.task_history.append({
                        "clock_min": sim.clock_min,
                        "action": "DISPATCHED",
                        "target": list(best_cell),
                    })

            # Movement along route (bounded by speed_m_per_min * 10 min)
            if unit.status in ("DISPATCHED", "EN_ROUTE") and unit.current_target is not None:
                unit.status = "EN_ROUTE"
                budget_m = unit.speed_m_per_min * 10.0
                while len(unit.current_route) > 1 and budget_m > 0:
                    nxt = unit.current_route[1]
                    step_dist = 141.421 if (nxt[0] != unit.position[0] and nxt[1] != unit.position[1]) else 100.0
                    if step_dist <= budget_m:
                        unit.position = nxt
                        unit.current_route.pop(0)
                        unit.travelled_distance_m += step_dist
                        budget_m -= step_dist
                    else:
                        break

                rem_dist = max(0, len(unit.current_route) - 1) * 100.0
                unit.eta_minutes = rem_dist / max(1.0, unit.speed_m_per_min)

                if unit.position == unit.current_target:
                    unit.status = "SUPPRESSING"

            # Suppression at target
            if unit.status == "SUPPRESSING" and unit.current_target is not None:
                used = min(unit.remaining_resource, unit.suppression_rate)
                if used > 0:
                    strength = float(np.clip(used / unit.suppression_rate, 0.2, 0.9))
                    sim.apply_suppression([unit.current_target], strength=strength)
                    unit.remaining_resource -= used
                    unit.task_history.append({
                        "clock_min": sim.clock_min,
                        "action": "SUPPRESSED",
                        "target": list(unit.current_target),
                        "resource_used": round(used, 1),
                    })
                unit.current_target = None
                unit.current_route = []
                unit.eta_minutes = 0.0
                unit.cooldown_remaining = unit.cooldown_steps
                unit.status = "COOLDOWN"

        return [u.to_dict() for u in self.units]
