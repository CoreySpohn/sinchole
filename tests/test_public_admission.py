"""Host planning and selection share literal sampling thresholds."""

import math

import numpy as np

import sinchole as sc
from sinchole.admission import plan_spacing, sampling_reasons, select_profile
from sinchole.evidence import Reason
from sinchole.kernel import PrefilteredKernelProfile


def test_plan_spacing_and_reader_selection():
    """Exact-algebra basis: 2*(lambda0/lambda_min)*L*h <= margin, no slack."""
    for minimum, support in ((1000.0, (0.982, 0.946)), (800.0, (1.0, 1.0))):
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


def test_planned_checks_and_nodes_are_admitted():
    """Fails if a planned check lies beyond the limits or a small grid is too small.

    With limits of whole cells the positions do not depend on passing the limits.
    """
    for limits in ((5.0, 5.0), (4.18, 5.70), (0.2, 3.0)):
        spacing, _, cells, _ = sc.plan_sampling(500.0, 500.0, (1.0, 1.0), limits)
        checks = np.array(sc.plan_cell_checks(cells, spacing, "box", limits))
        assert np.all((checks > 0) & (checks < limits))
        assert np.all(checks > (np.array(cells) - 1) * spacing)
        if limits == (4.18, 5.70):
            whole = sc.plan_cell_checks(cells, spacing, "box")
            np.testing.assert_array_equal(checks, whole)
    profile = PrefilteredKernelProfile()
    *_, nodes = sc.plan_sampling(500.0, 450.0, (1.0, 1.0), (0.2, 3.0), profile=profile)
    assert nodes[0] == profile.minimum_size(True) < nodes[1]
