import numpy as np
from app.core.fire_engine import BURNED, BURNING, NON_FUEL, SUPPRESSED, UNBURNED, WildfireSimulator


def _make_sim(seed: int = 42, weather_steps=None):
    elev = np.full((64, 64), 2000.0, dtype=np.float32)
    slope = np.full((64, 64), 5.0, dtype=np.float32)
    veg = np.full((64, 64), 4, dtype=np.int32)
    veg[:, 35] = 0  # Non-fuel barrier
    fm = np.full((64, 64), 10.0, dtype=np.float32)
    weather = weather_steps or [{"wind_speed_ms": 6.0, "wind_dir_deg": 240.0} for _ in range(10)]
    return WildfireSimulator(elev, slope, veg, fm, [(32, 30)], weather, random_seed=seed)


def test_simulator_reproducibility_and_reset():
    sim1 = _make_sim(seed=99)
    sim2 = _make_sim(seed=99)
    for _ in range(5):
        m1 = sim1.step()
        m2 = sim2.step()
        assert m1 == m2
    assert np.array_equal(sim1.state, sim2.state)

    sim1.reset()
    assert sim1.step_count == 0
    assert sim1.clock_min == 0
    assert sim1.step() == sim2.metrics_history[0]


def test_non_fuel_barrier_never_ignites():
    sim = _make_sim(seed=42)
    for _ in range(6):
        sim.step()
    assert np.all(sim.state[:, 35] == NON_FUEL)


def test_wind_shift_event_detection():
    weather = [
        {"wind_speed_ms": 5.0, "wind_dir_deg": 240.0},
        {"wind_speed_ms": 9.0, "wind_dir_deg": 300.0},
    ]
    sim = _make_sim(seed=42, weather_steps=weather)
    sim.step()
    sim.step()
    assert len(sim.wind_shift_events) == 1
    assert sim.wind_shift_events[0]["dir_change_deg"] == 60.0


def test_suppression_reduces_intensity_and_updates_state():
    sim = _make_sim(seed=42)
    applied = sim.apply_suppression([(32, 30)], strength=0.9)
    assert applied == 1
    assert sim.state[32, 30] == SUPPRESSED
