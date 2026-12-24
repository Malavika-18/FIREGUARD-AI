from pathlib import Path
import pytest

from app.core.adaption_integration import (
    generate_operator_explanation,
    get_adaption_status,
    prepare_cal01_operator_dataset,
)


def test_adaption_offline_fallback(monkeypatch):
    monkeypatch.setenv("ADAPTION_ENABLED", "false")
    monkeypatch.delenv("ADAPTION_API_KEY", raising=False)
    st = get_adaption_status()
    assert st["adaption_available"] is False
    assert st["mode"] == "LOCAL AI MODE — ADAPTION UNAVAILABLE"


def test_cal01_only_dataset_preparation(tmp_path: Path):
    out_file = tmp_path / "cal01.jsonl"
    res = prepare_cal01_operator_dataset(
        [{"scenario_id": "CAL01", "cutoff_step": 18, "expected_new_area_30m_ha": 10.1, "expected_new_area_60m_ha": 11.2, "trust_weights": {"DRONE_A": 0.5}}],
        output_path=out_file,
    )
    assert res["record_count"] == 1
    assert out_file.exists()

    with pytest.raises(ValueError):
        prepare_cal01_operator_dataset([{"scenario_id": "BLIND01", "cutoff_step": 18}], output_path=out_file)


def test_grounded_operator_explanation():
    exp = generate_operator_explanation(
        scenario_id="CAL01",
        cutoff_step=18,
        expected_30m_ha=10.16,
        expected_60m_ha=11.21,
        trust_weights={"DRONE_A": 0.55, "GROUND_A": 0.48},
        units=[{"unit_id": "U1"}],
    )
    assert "10.16" in exp["spread_explanation"]
    assert "GROUND_A" in exp["sensor_conflict_explanation"]
