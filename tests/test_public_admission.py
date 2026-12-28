"""Host planning and selection share literal sampling thresholds."""

import math
from fractions import Fraction

import numpy as np
import pytest

import sinchole as sc
from sinchole.admission import plan_spacing, sampling_reasons, select_profile
from sinchole.evidence import Reason
from sinchole.kernel import PrefilteredKernelProfile


def test_plan_spacing_and_reader_selection():
    """Exact-algebra basis: 2*(lambda0/lambda_min)*L*h <= margin, no slack."""
    for minimum, support in (
        (1000.0, (0.982, 0.946)),
        (800.0, (1.0, 1.0)),
        (600.0, (1.0, 1.0)),
    ):
        h = plan_spacing(1000.0, minimum, support)
        scale = 2 * (1000.0 / minimum) * max(support)
        assert scale * h <= 0.76
        assert scale * (h + 1e-6) > 0.76
    # A decimal step finer than the spacing of floats still ends below the margin.
    shortest, width = 446.76435539841333, 0.6004841424855563
    h = plan_spacing(500.0, shortest, (width,), 16)
    assert 0.76 - 1e-12 < 2 * (500.0 / shortest) * width * h <= 0.76
    assert isinstance(select_profile([0.64]), PrefilteredKernelProfile)
    assert isinstance(
        select_profile([math.nextafter(0.64, math.inf)]), sc.KernelProfile
    )
    assert select_profile([0.5], taps=8).taps == 8
    assert (
        sampling_reasons([math.nextafter(0.76, math.inf)]) == Reason.KERNEL_MARGIN_FAIL
    )


@pytest.mark.parametrize(
    "limits",
    [
        (5.0, 5.0),
        (22.42, 35.34),
        (4.18, 5.70),
        (1.1400000006, 3.0),
        (0.2, 1.1400000001),
    ],
)
def test_planned_cell_checks_lie_inside_the_limits(limits):
    """Fails if a check lies at or beyond a limit, repeats another, or leaves the cell.

    The second box is 59 by 93 cells of 0.38 on paper and a little more in floats. The
    fourth and fifth end just above three cells.
    """
    spacing, _, cells, nodes = sc.plan_sampling(500.0, 500.0, (1.0, 1.0), limits)
    exact = [Fraction(str(limit)) / Fraction(str(spacing)) for limit in limits]
    assert cells == tuple(map(math.ceil, exact)) and nodes == tuple(
        n + 16 for n in cells
    )
    # The shells of the other checks reach from the center to the limits.
    shells = np.array(sc.plan_radial_checks(8, limits, "box", spacing, 0)) / limits
    shells = 8 * np.hypot(*shells.T) - np.arange(8)
    assert np.all((shells > 0.1) & (shells < 0.9))
    with pytest.raises(ValueError, match="could not place"):
        # Along y every place is on a node of so wide a lattice.
        sc.plan_radial_checks(2, limits, "box", np.array([spacing, 1e6]), 0)
    checks = np.array(sc.plan_cell_checks(spacing, limits, "box"))
    assert len(np.unique(checks, axis=0)) == 16
    assert np.all((checks > (np.array(cells) - 1) * spacing) & (checks < limits))


def test_a_small_quadrant_gets_what_is_admitted():
    """Fails if a small limit is planned with a grid too small for its kernel.

    A mirror check at the origin shows nothing, and admission refuses it.
    """
    profile = PrefilteredKernelProfile()
    *_, cells, nodes = sc.plan_sampling(
        500.0, 450.0, (1.0, 1.0), (0.2, 3.0), profile=profile
    )
    assert nodes[0] == profile.minimum_size(True) < nodes[1]
    bases = sc.plan_mirror_bases(cells, nodes)
    assert {(x > 0, y > 0) for x, y in bases} == {(1, 0), (0, 1), (1, 1)}


def test_sampling_covers_the_last_float_inside_a_limit():
    """A half-open box ending just above a node still serves the node."""
    from optixstuff.grids import Frame

    limit = math.nextafter(0.38, math.inf)
    h, _, _, nodes = sc.plan_sampling(500.0, 500.0, (1.0, 1.0), (limit, limit))
    frame = Frame(500.0, 6.0, "inscribed")
    grid = sc.source_grid((0.0, 0.0), (h, h), nodes[::-1], frame)
    point = np.array([math.nextafter(limit, 0.0), 0.0])
    assert sc.coverage(point, grid, True)
