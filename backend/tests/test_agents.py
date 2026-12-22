import numpy as np
from app.core.containment_agents import AgentCoordinator, FirefightingUnit, astar_path
from app.core.fire_engine import NON_FUEL, WildfireSimulator


def _make_sim():
    elev = np.full((64, 64), 2000.0, dtype=np.float32)
    slope = np.full((64, 64), 5.0, dtype=np.float32)
    veg = np.full((64, 64), 4, dtype=np.int32)
    fm = np.full((64, 64), 10.0, dtype=np.float32)
    weather = [{"wind_speed_ms": 5.0, "wind_dir_deg": 240.0} for _ in range(10)]
    return WildfireSimulator(elev, slope, veg, fm, [(32, 32)], weather, random_seed=42)


def test_movement_limit_no_teleportation():
    sim = _make_sim()
    # Speed = 20 m/min -> max 200m per 10-min step (2 orthogonal cells)
    unit = FirefightingUnit(unit_id="U1", position=(20, 32), speed_m_per_min=20.0)
    coord = AgentCoordinator([unit])
    coord.step(sim)
    # Distance from (20,32) to (32,32) is 1200m; after 1 step, unit must have moved <= 200m
    assert unit.travelled_distance_m <= 200.1
    assert unit.position != (32, 32)
    assert unit.status == "EN_ROUTE"


def test_unreachable_target_returns_none():
    slope = np.zeros((64, 64), dtype=np.float32)
    state = np.zeros((64, 64), dtype=np.uint8)
    state[:, 30] = NON_FUEL  # Complete wall
    route = astar_path((32, 20), (32, 40), slope, state)
    assert route is None


def test_resource_consumption_and_cooldown():
    sim = _make_sim()
    unit = FirefightingUnit(
        unit_id="U1",
        position=(32, 32),  # Already at ignition
        speed_m_per_min=50.0,
        capacity=100.0,
        remaining_resource=100.0,
        suppression_rate=40.0,
        cooldown_steps=1,
    )
    coord = AgentCoordinator([unit])
    coord.step(sim)
    assert unit.remaining_resource == 60.0
    assert unit.status == "COOLDOWN"

    # Next step: cooldown finishes -> AVAILABLE
    coord.step(sim)
    assert unit.status == "AVAILABLE"
