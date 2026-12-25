"""Host range checks on widths, wavelengths, places and check residuals."""

import math

import numpy as np
import pytest

from sinchole.admission import (
    index_reasons,
    judge_checks,
    offset_evidence,
    plan_spacing,
    spectral_reasons,
)
from sinchole.evidence import Reason


@pytest.mark.parametrize("width", [0.0, -1e-30, math.nan, math.inf])
def test_support_widths_refuse_nonpositive_and_nonfinite(width):
    """Fails if a zero, negative or nonfinite support width reaches the planner."""
    with pytest.raises(ValueError, match="support widths must"):
        plan_spacing(1000.0, 800.0, (1.0, width))


def test_support_widths_accept_the_smallest_positive():
    """Fails if a tiny positive width is refused as nonpositive."""
    plan_spacing(1000.0, 800.0, (1.0, 5e-324))


def test_check_limits_refuse_nan_and_print_their_digits():
    """Fails if a NaN limit passes every check, or 1.5e-5 is printed as 2e-05."""
    checks = ((1.6e-5,), (0.5,), (0.5, 0.5), (False, False))
    for limits in ((math.nan, 1e-6), (1e-5, math.nan)):
        level, mirror = limits
        with pytest.raises(ValueError, match="check limits must"):
            judge_checks(
                *checks, reflected=True, acceptance_level=level, mirror_tolerance=mirror
            )
    failures = judge_checks(*checks, reflected=False, acceptance_level=1.5e-5)
    assert failures == ("worst interior residual 1.600e-05 exceeds 1.5e-05",)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (dict(interior=()), "no interior"),
        (dict(interior=(1e-9, 0.5, 1e-9)), "worst interior residual 5.000e-01"),
        (dict(interior=(1e-9, math.nan)), "no positive local peak"),
        (dict(mirror=()), "no mirror"),
        (dict(mirror=(1e-9, 0.5, 1e-9)), "mirror residual 5.000e-01"),
        (dict(mirror=(math.nan, 1e-9)), "mirror residual nan"),
        (dict(axis=(0.5, math.nan)), "axis residual 5.000e-01"),
        (dict(exact=(True, False)), "axis residual nan"),
    ],
)
def test_one_bad_check_of_many_fails(change, message):
    """Fails if a good check hides a bad one, or a residual that is unknown passes."""
    good = dict(
        interior=(1e-9, 2e-9),
        mirror=(1e-9, 2e-9),
        axis=(1e-9, math.nan),
        exact=(False, True),
    )
    limits = dict(reflected=True, acceptance_level=1e-3)
    assert judge_checks(**good, **limits) == ()
    (failure,) = judge_checks(**good | change, **limits)
    assert message in failure


@pytest.mark.parametrize(
    ("shortest", "limits", "campaign", "reason"),
    [
        (450.0, (450.0, 550.0), math.nan, 0),
        (450.0, (450.0, 550.0), 440.0, 0),
        (450.0, (450.0, 550.0), 460.0, Reason.METADATA_CONFLICT),
        (450.0, (450.0, 490.0), math.nan, Reason.METADATA_CONFLICT),
        (450.0, (510.0, 550.0), math.nan, Reason.METADATA_CONFLICT),
        (510.0, (450.0, 550.0), math.nan, Reason.METADATA_CONFLICT),
        (0.0, (450.0, 550.0), math.nan, Reason.METADATA_MISSING),
    ],
)
def test_wavelengths_that_contradict_each_other(shortest, limits, campaign, reason):
    """Fails if a band misses its center, or its shortest wave is not the shortest."""
    found = spectral_reasons("band_mean", 500.0, limits, shortest, campaign)
    assert found == reason


def test_places_beside_a_lattice():
    """Fails if an index past the end, or a step that is lost in rounding, passes.

    At 1000 a number in 32 bits is known to 6e-5, which is more than a ten-thousandth
    of a step of 0.01.
    """
    square = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
    assert index_reasons(square, (2, 2)) == 0
    square[3, 0] = 2
    assert index_reasons(square, (2, 2)) == Reason.GRID_INCOMPLETE
    square[3, 0] = 1
    for origin, step, fine in ((0.0, 0.25, True), (1000.0, 0.01, False)):
        places = (origin + step * square).astype(np.float32)
        assert offset_evidence(places, [origin] * 2, [step] * 2, square)[0] is fine
