"""Host range checks on the design band and the support widths."""

import math

import pytest

from sinchole.admission import judge_checks, plan_spacing
from sinchole.prefilter import design_axis


@pytest.mark.parametrize("band", [0.0, 0.5, -0.1, 0.6, math.nan, math.inf])
def test_design_band_refuses_the_closed_ends_and_nonfinite(band):
    """Fails if the open interval (0, 0.5) admits an end or a nonfinite band."""
    with pytest.raises(ValueError, match="design band must"):
        design_axis(8, 3.0, band, 16, False, None)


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
