"""Host range checks on the design band and the support widths."""

import math

import pytest

from sinchole.admission import plan_spacing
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
