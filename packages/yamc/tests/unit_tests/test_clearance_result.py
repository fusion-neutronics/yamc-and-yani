import json

import pytest
import yamc


def test_a_clearance_result_adds_up():
    steel = yamc.Material(
        composition={"Co60": 1e-9, "Fe56": 1.0}, density=7.8, volume=2.0
    )
    results = steel.clearance_indices()
    assert len(results) > 1
    for name, result in results.items():
        assert result.limit_set == name
        assert result.clearable == (result.index <= result.threshold)
        assert result.index == pytest.approx(sum(result.by_nuclide.values()))
        for nuclide, share in result.by_nuclide.items():
            assert share == pytest.approx(
                result.activities[nuclide] / result.limits_used[nuclide]
            )
        if result.by_nuclide:
            assert result.dominant(1)[0][0] == "Co60"
        assert json.loads(result.to_json())["limit_set"] == name
