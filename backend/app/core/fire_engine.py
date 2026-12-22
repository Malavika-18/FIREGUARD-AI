from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Optional
import numpy as np


# Fire states
UNBURNED = 0
BURNING = 1
BURNED = 2
SUPPRESSED = 3
NON_FUEL = 4

# Fuel class -> base rate-of-spread multiplier
FUEL_ROS_WEIGHTS = np.array([0.0, 0.85, 1.00, 0.55, 0.75], dtype=np.float32)

# 8-neighbour offsets: (dr, dc, distance_m, diag_penalty)
NEIGHBORS_8 = [
    (-1, -1, 141.421, 0.707),
    (-1, 0, 100.0, 1.0),
    (-1, 1, 141.421, 0.707),
    (0, -1, 100.0, 1.0),
    (0, 1, 100.0, 1.0),
    (1, -1, 141.421, 0.707),
    (1, 0, 100.0, 1.0),
    (1, 1, 141.421, 0.707),
]


@dataclass
class SimulationParams:
    """Configurable coefficients for the physics-inspired probabilistic spread model."""
    base_spread_prob: float = 0.32
    wind_coeff: float = 0.12
    slope_coeff: float = 2.2
    moisture_damping_ref: float = 40.0
    fuel_burn_rate_per_step: float = 0.35
    intensity_growth_rate: float = 0.45
    heat_decay_rate: float = 0.25
    reignition_heat_threshold: float = 0.55
    reignition_base_prob: float = 0.08
    wind_shift_deg_threshold: float = 30.0
    wind_shift_speed_threshold: float = 2.5


class WildfireSimulator:
    """
    Physics-inspired, vectorized 64x64 cellular automata wildfire propagation engine.
    - Grid: 64 x 64 cells, 100m x 100m (40.96 km^2), 10-minute time steps.
    - Synchronous state updates: previous state is read-only during spread calculation.
    - Deterministic via stored random_seed.
    """

    def __init__(
        self,
        elevation: np.ndarray,
        slope: np.ndarray,
        vegetation: np.ndarray,
        fuel_moisture: np.ndarray,
        ignition_cells: list[tuple[int, int]],
        weather_steps: list[dict],
        random_seed: int = 42,
        params: Optional[SimulationParams] = None,
    ) -> None:
        self.rows, self.cols = vegetation.shape
        self.elevation = elevation.astype(np.float32)
        self.slope = np.nan_to_num(slope, nan=0.0).astype(np.float32)
        self.fuel_type = vegetation.astype(np.int32)
        self.fuel_moisture = np.nan_to_num(fuel_moisture, nan=12.0).astype(np.float32)
        self.weather_steps = weather_steps or [{"wind_speed_ms": 5.0, "wind_dir_deg": 240.0}]
        self.random_seed = random_seed
        self.params = params or SimulationParams()
        self.initial_ignitions = list(ignition_cells)

        self.rng = np.random.default_rng(self.random_seed)
        self.step_count = 0
        self.clock_min = 0
        self.is_paused = False

        # Cell state arrays
        self.state = np.where(self.fuel_type <= 0, NON_FUEL, UNBURNED).astype(np.uint8)
        self.fuel_availability = np.where(self.fuel_type > 0, 1.0, 0.0).astype(np.float32)
        self.fire_intensity = np.zeros((self.rows, self.cols), dtype=np.float32)
        self.burning_age = np.zeros((self.rows, self.cols), dtype=np.int32)
        self.residual_heat = np.zeros((self.rows, self.cols), dtype=np.float32)
        self.suppression_level = np.zeros((self.rows, self.cols), dtype=np.float32)
        self.time_of_ignition = np.full((self.rows, self.cols), -1, dtype=np.int32)
        self.time_of_burnout = np.full((self.rows, self.cols), -1, dtype=np.int32)

        self.state_history: list[dict[str, Any]] = []
        self.metrics_history: list[dict[str, Any]] = []
        self.wind_shift_events: list[dict[str, Any]] = []

        for r, c in self.initial_ignitions:
            self.add_ignition(r, c)

    def reset(self) -> None:
        """Reset simulation to initial state with the same random_seed."""
        self.__init__(
            elevation=self.elevation,
            slope=self.slope,
            vegetation=self.fuel_type,
            fuel_moisture=self.fuel_moisture,
            ignition_cells=self.initial_ignitions,
            weather_steps=self.weather_steps,
            random_seed=self.random_seed,
            params=self.params,
        )

    def add_ignition(self, r: int, c: int) -> bool:
        if 0 <= r < self.rows and 0 <= c < self.cols and self.state[r, c] == UNBURNED:
            self.state[r, c] = BURNING
            self.fire_intensity[r, c] = 0.7
            self.residual_heat[r, c] = 0.7
            self.time_of_ignition[r, c] = self.clock_min
            return True
        return False

    def apply_suppression(self, cells: list[tuple[int, int]], strength: float = 0.75) -> int:
        """
        Apply firefighting suppression to target cells.
        Reduces local intensity and spread probability without making cells permanently immune.
        """
        applied = 0
        for r, c in cells:
            if 0 <= r < self.rows and 0 <= c < self.cols and self.state[r, c] != NON_FUEL:
                self.suppression_level[r, c] = float(np.clip(self.suppression_level[r, c] + strength, 0.0, 1.0))
                self.fire_intensity[r, c] *= max(0.0, 1.0 - strength)
                if self.state[r, c] == BURNING and self.fire_intensity[r, c] < 0.15:
                    self.state[r, c] = SUPPRESSED
                    self.time_of_burnout[r, c] = self.clock_min
                applied += 1
        return applied

    def _compute_perimeter_mask(self, state: np.ndarray) -> np.ndarray:
        """Identify burning/burned cells adjacent to at least one unburned cell."""
        active_or_burned = (state == BURNING) | (state == BURNED)
        unburned = state == UNBURNED
        adj_unburned = np.zeros_like(unburned)
        for dr, dc, _, _ in NEIGHBORS_8:
            shifted = np.roll(unburned, shift=(-dr, -dc), axis=(0, 1))
            # Zero out wrap-around edges
            if dr == -1:
                shifted[-1, :] = False
            elif dr == 1:
                shifted[0, :] = False
            if dc == -1:
                shifted[:, -1] = False
            elif dc == 1:
                shifted[:, 0] = False
            adj_unburned |= shifted
        return active_or_burned & adj_unburned

    def step(self) -> dict[str, Any]:
        """Execute one synchronous 10-minute simulation step."""
        prev_state = self.state.copy()
        prev_intensity = self.fire_intensity.copy()
        prev_elev = self.elevation

        w_idx = min(self.step_count, len(self.weather_steps) - 1)
        w = self.weather_steps[w_idx]
        wind_spd = float(w.get("wind_speed_ms", 5.0))
        wind_dir = float(w.get("wind_dir_deg", 240.0))

        # Wind-shift event detection
        if self.step_count > 0:
            pw = self.weather_steps[min(self.step_count - 1, len(self.weather_steps) - 1)]
            p_spd = float(pw.get("wind_speed_ms", 5.0))
            p_dir = float(pw.get("wind_dir_deg", 240.0))
            dir_diff = abs((wind_dir - p_dir + 180.0) % 360.0 - 180.0)
            if dir_diff >= self.params.wind_shift_deg_threshold or abs(wind_spd - p_spd) >= self.params.wind_shift_speed_threshold:
                self.wind_shift_events.append({
                    "step": self.step_count + 1,
                    "timestamp_min": self.clock_min + 10,
                    "dir_change_deg": round(dir_diff, 1),
                    "speed_change_ms": round(wind_spd - p_spd, 2),
                })

        # Vectorized spread probability accumulation: P_ignite = 1 - prod(1 - p_neighbor)
        prob_no_ignite = np.ones((self.rows, self.cols), dtype=np.float32)
        unburned_mask = prev_state == UNBURNED
        fuel_w = FUEL_ROS_WEIGHTS[np.clip(self.fuel_type, 0, 4)]
        moisture_factor = np.clip(1.0 - (self.fuel_moisture / self.params.moisture_damping_ref), 0.1, 1.0)
        to_rad = np.radians((wind_dir + 180.0) % 360.0)
        wx, wy = float(np.sin(to_rad)), float(np.cos(to_rad))

        for dr, dc, dist_m, diag_pen in NEIGHBORS_8:
            # Source burning cells shifted into target (r, c)
            src_burning = np.roll(prev_state == BURNING, shift=(dr, dc), axis=(0, 1))
            src_int = np.roll(prev_intensity, shift=(dr, dc), axis=(0, 1))
            src_elev = np.roll(prev_elev, shift=(dr, dc), axis=(0, 1))

            # Mask wrap-around boundaries
            if dr == 1:
                src_burning[0, :] = False
            elif dr == -1:
                src_burning[-1, :] = False
            if dc == 1:
                src_burning[:, 0] = False
            elif dc == -1:
                src_burning[:, -1] = False

            # Wind alignment
            dist_cells = np.hypot(dc, dr)
            sx, sy = dc / dist_cells, -dr / dist_cells
            cos_theta = sx * wx + sy * wy
            wind_factor = float(np.exp(self.params.wind_coeff * wind_spd * cos_theta))

            # Slope factor
            slope_tan = (self.elevation - src_elev) / dist_m
            slope_factor = np.clip(np.exp(self.params.slope_coeff * slope_tan), 0.5, 2.8)

            # Suppression damping at target
            supp_damping = np.clip(1.0 - 0.7 * self.suppression_level, 0.15, 1.0)

            p_edge = (
                self.params.base_spread_prob
                * fuel_w
                * slope_factor
                * moisture_factor
                * wind_factor
                * diag_pen
                * np.clip(0.5 + 0.5 * src_int, 0.3, 1.2)
                * supp_damping
            )
            p_edge = np.where(src_burning & unburned_mask, np.clip(p_edge, 0.0, 0.95), 0.0)
            prob_no_ignite *= (1.0 - p_edge)

        p_ignite = 1.0 - prob_no_ignite
        rand_grid = self.rng.random((self.rows, self.cols))
        new_ignitions = unburned_mask & (rand_grid < p_ignite)

        # Update state synchronously
        new_state = prev_state.copy()
        new_state[new_ignitions] = BURNING
        self.time_of_ignition[new_ignitions] = self.clock_min + 10
        self.fire_intensity[new_ignitions] = 0.65

        # Fuel consumption & intensity evolution for previously burning cells
        burning_mask = prev_state == BURNING
        self.burning_age[burning_mask] += 1
        self.fuel_availability[burning_mask] = np.maximum(
            0.0, self.fuel_availability[burning_mask] - self.params.fuel_burn_rate_per_step
        )
        self.fire_intensity[burning_mask] = np.clip(
            self.fire_intensity[burning_mask] + self.params.intensity_growth_rate * self.fuel_availability[burning_mask] - 0.25,
            0.0,
            1.0,
        )
        self.residual_heat = np.maximum(0.0, self.residual_heat - self.params.heat_decay_rate)
        self.residual_heat[burning_mask] = np.maximum(self.residual_heat[burning_mask], self.fire_intensity[burning_mask])

        # Burnout when fuel exhausted
        exhausted = burning_mask & (self.fuel_availability <= 0.05)
        new_state[exhausted] = BURNED
        self.fire_intensity[exhausted] = 0.0
        self.time_of_burnout[exhausted] = self.clock_min + 10

        # Documented residual-heat re-ignition for suppressed cells
        suppressed_mask = prev_state == SUPPRESSED
        reignite_cand = suppressed_mask & (self.residual_heat >= self.params.reignition_heat_threshold) & (self.fuel_availability > 0.1)
        reignited = reignite_cand & (self.rng.random((self.rows, self.cols)) < self.params.reignition_base_prob)
        new_state[reignited] = BURNING
        self.fire_intensity[reignited] = 0.45

        self.state = new_state
        self.step_count += 1
        self.clock_min += 10

        perimeter_mask = self._compute_perimeter_mask(self.state)
        burned_cells = int(np.sum((self.state == BURNING) | (self.state == BURNED)))
        metrics = {
            "step": self.step_count,
            "timestamp_min": self.clock_min,
            "active_burning_cells": int(np.sum(self.state == BURNING)),
            "burned_cells": int(np.sum(self.state == BURNED)),
            "suppressed_cells": int(np.sum(self.state == SUPPRESSED)),
            "total_affected_ha": round(float(burned_cells), 2),
            "perimeter_cells": int(np.sum(perimeter_mask)),
            "mean_intensity": round(float(np.mean(self.fire_intensity[self.state == BURNING])) if np.any(self.state == BURNING) else 0.0, 4),
        }
        self.metrics_history.append(metrics)
        self.state_history.append({
            "step": self.step_count,
            "timestamp_min": self.clock_min,
            "state_grid": self.state.tolist(),
            "intensity_grid": np.round(self.fire_intensity, 3).tolist(),
        })
        return metrics


def run_fire_spread_simulation(
    elevation: np.ndarray,
    slope: np.ndarray,
    vegetation: np.ndarray,
    fuel_moisture: np.ndarray,
    ignition_cells: list[tuple[int, int]],
    weather_steps: list[dict],
    total_steps: int = 12,
    random_seed: int = 42,
    containment_mask: Optional[np.ndarray] = None,
) -> dict:
    """Compatibility wrapper returning forecasts at +10m, +30m, +60m, +120m."""
    sim = WildfireSimulator(
        elevation=elevation,
        slope=slope,
        vegetation=vegetation,
        fuel_moisture=fuel_moisture,
        ignition_cells=ignition_cells,
        weather_steps=weather_steps,
        random_seed=random_seed,
    )
    if containment_mask is not None:
        coords = np.argwhere(containment_mask)
        sim.apply_suppression([(int(r), int(c)) for r, c in coords], strength=1.0)

    horizons = {1: "10m", 3: "30m", 6: "60m", 12: "120m"}
    forecasts: dict[str, dict] = {}
    for s in range(1, total_steps + 1):
        m = sim.step()
        if s in horizons:
            forecasts[horizons[s]] = {
                "step": m["step"],
                "timestamp_min": m["timestamp_min"],
                "burned_ha": m["total_affected_ha"],
                "active_cells": m["active_burning_cells"],
                "state_grid": sim.state.tolist(),
            }

    return {
        "random_seed": random_seed,
        "total_steps": total_steps,
        "step_minutes": 10,
        "forecasts": forecasts,
        "history": sim.metrics_history,
        "wind_shift_events": sim.wind_shift_events,
        "final_state_grid": sim.state,
    }
