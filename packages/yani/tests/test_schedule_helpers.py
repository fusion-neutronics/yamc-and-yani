"""Schedule helpers: a pulse train ending on a burn, its duration and
fluence, and cooling steps that end at given times. Needs no nuclear data."""

import pytest

yani = pytest.importorskip("yani", reason="standalone yani wheel not installed")


def _pulse():
    source = yani.NeutronSource(energy=yani.sources.Histogram([1e-5, 2e7], [1.0]))
    return yani.Pulse(rate=5e14, duration=(2, "h"), source=source)


def test_a_train_ends_on_a_burn_and_averages_to_its_fluence():
    pulse = _pulse()
    steps = yani.pulse_train(pulse, (10, "min"), 3)
    assert [type(s).__name__ for s in steps] == ["Pulse", "Cooldown"] * 2 + ["Pulse"]
    assert all(s is pulse for s in steps[::2])
    train = yani.PulseSchedule(steps)
    assert train.duration == 3 * 7200 + 2 * 600
    assert train.fluence == pytest.approx(3 * 7200 * 5e14)
    with pytest.raises(ValueError, match="at least 1"):
        yani.pulse_train(pulse, 600, 0)


def test_cooling_steps_end_at_the_times_given():
    steps = yani.cooldown_to([(1, "min"), (1, "h"), (1, "d"), (1, "a")])
    assert [s.duration for s in steps] == [60, 3540, 82800, 365.25 * 86400 - 86400]
    with pytest.raises(ValueError, match="increase"):
        yani.cooldown_to([(1, "h"), (1, "min")])
