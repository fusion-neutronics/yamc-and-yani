"""The rich display of ``TransmutationResults``, which notebooks and
yamc-online's ``show()`` draw."""

import re

import pytest
import yamc

DAY = 86400.0


@pytest.fixture(autouse=True)
def _set_cross_sections():
    yamc.neutron_cross_section_data = "tests"
    yield
    yamc.neutron_cross_section_data = None


def _results(volume):
    iron = yamc.Material(
        composition={"Fe56": 1.0},
        density=7.8,
        volume=volume,
        temperature=294,
        name="iron",
    )
    spectrum = yamc.NeutronSource(
        energy=yamc.sources.Histogram([1e-5, 1e5, 2e7], [1e13, 1e14])
    )
    schedule = yamc.PulseSchedule(
        [
            yamc.Pulse(rate=1.1e14, duration=30 * DAY, source=spectrum),
            yamc.Cooldown(duration=DAY),
        ]
    )
    return iron, iron.transmute(schedule=schedule)


def _cells(html):
    rows = re.findall(r"<tr>(.*?)</tr>", html.split("<tbody>", 1)[1])
    return [re.findall(r"<td[^>]*>(.*?)</td>", r) for r in rows]


def test_each_state_shows_its_time_activity_and_decay_heat():
    iron, results = _results(volume=2.0)
    html = results._repr_html_()
    assert "TransmutationResults" in html and "iron" in html
    assert "activity (Bq)" in html and "decay heat (W)" in html
    rows = _cells(html)
    assert [r[1] for r in rows] == ["0 s", "30 d", "31 d"]
    for row, material in zip(rows, results.step_materials(iron.id)):
        assert float(row[3]) == pytest.approx(material.activity(), rel=1e-4)
        assert float(row[4]) == pytest.approx(material.decay_heat(), rel=1e-4)
    by_nuclide = results.get_final_material(iron.id).activity(by_nuclide=True)
    assert rows[-1][5].startswith(max(by_nuclide, key=by_nuclide.get) + " ")


def test_a_material_without_volume_shows_per_cm3():
    _, results = _results(volume=None)
    html = results._repr_html_()
    assert "activity (Bq/cm3)" in html and "decay heat (W/cm3)" in html
