"""Sampling, reflection and check planning from delivery metadata alone."""

import math

import numpy as np

from sinchole.admission import plan_spacing, sampling_ratio
from sinchole.kernel import KernelProfile


def plan_radial_checks(count, limit, kind, spacing, seed):
    """Draw one positive-quadrant check per radial interval.

    For an annulus, pass the outer radius as ``limit[0]``. The inner radius
    is zero. For a box, the two limits scale the x and y coordinates of a
    unit quarter disk. Limits and spacing are in reference lambda/D.
    Failure to place a check in 100 attempts raises ValueError.
    """
    rng = np.random.default_rng(seed)
    golden = (math.sqrt(5.0) - 1.0) / 2.0
    phase = float(rng.uniform())
    points = []
    for k in range(count):
        for _ in range(100):
            t = (k + float(rng.uniform(0.1, 0.9))) / count
            turn = (phase + golden * (k + 1)) % 1.0
            theta = (0.05 + 0.9 * turn) * math.pi / 2.0
            if kind == "annulus":
                x, y = t * limit[0] * math.cos(theta), t * limit[0] * math.sin(theta)
            else:
                x, y = t * limit[0] * math.cos(theta), t * limit[1] * math.sin(theta)
            cell = np.array([x, y]) / spacing
            off_node = np.all(np.abs(cell - np.rint(cell)) > 1e-3)
            inside = (
                x * x + y * y < limit[0] ** 2
                if kind == "annulus"
                else x < limit[0] and y < limit[1]
            )
            if off_node and inside:
                break
        else:
            raise ValueError("could not place an interior check; change the seed")
        points.append((x, y))
    return points


def _cells(limit, spacing):
    """Return the number of cells up to a limit, and the served width of the last."""
    count = limit / spacing
    # Whole on paper is whole here: as floats, 22.42 / 0.38 is a little above 59.
    if math.isclose(count, round(count), rel_tol=1e-15):  # tol: floating-point, 4 eps
        return round(count), spacing
    count = math.ceil(count)
    return count, limit - (count - 1) * spacing


def plan_sampling(
    reference_nm, minimum_nm, support_extent, limits_lod, decimals=6, *, profile=None
):
    """Return spacing, ratios, served cell counts and halo-padded node counts.

    The positive quadrant serves half-open limits along both axes. The upper
    coverage margin comes from the selected kernel, including its filter halo.
    Small limits get the fewest nodes that the kernel admits. Supply two
    positive finite limits in reference lambda/D. The returned spacing is
    a scalar in that unit. Ratios, cells, and nodes are in (x, y) order.
    Reverse the node pair for the shape passed to ``source_grid``.
    """
    profile = KernelProfile() if profile is None else profile
    if len(limits_lod) != 2 or not all(math.isfinite(v) and v > 0 for v in limits_lod):
        raise ValueError("Need two finite positive served limits")
    spacing = plan_spacing(
        reference_nm, minimum_nm, support_extent, decimals, profile=profile
    )
    ratios = tuple(
        sampling_ratio(reference_nm, minimum_nm, extent, spacing)
        for extent in support_extent
    )
    cells = tuple(_cells(value, spacing)[0] for value in limits_lod)
    fewest = profile.minimum_size(True)
    nodes = tuple(
        # Cell counts round near integers for planning. Keep enough taps
        # for the last representable query even when it is on the next node.
        max(
            math.ceil(n + profile.coverage_margins[1])
            + int(profile.taps % 2 == 0 and limit > n * spacing),
            fewest,
        )
        for n, limit in zip(cells, limits_lod, strict=True)
    )
    return spacing, ratios, cells, nodes


def plan_mirror_bases(cells_xy, nodes_xy):
    """Return distinct (ix, iy) bases near the origin, limits, axes, and edges.

    Both count pairs are in (x, y) order. Small grids may have fewer than
    eight distinct bases.
    """
    # The origin is its own mirror image, also where one cell holds the whole field.
    jx, jy = (max(n - 1, 1) for n in cells_xy)
    nx, ny = nodes_xy
    ordered = (
        (1, 1),
        (1, jy),
        (jx, 1),
        (jx, jy),
        (0, jy),
        (jx, 0),
        (nx - 1, 1),
        (3, ny - 1),
    )
    return tuple(dict.fromkeys(b for b in ordered if b[0] < nx and b[1] < ny))


def plan_cell_checks(spacing_lod, limits_lod, kind):
    """Place sixteen off-node checks in the served part of the outermost box cell.

    A check beyond the limits is a read that admission refuses, so in a cell that a
    limit cuts, the checks keep to the part below it. Supply the spacing
    and (x, y) upper limits in reference lambda/D. The result lists (x, y)
    positions with x varying fastest. Only ``kind="box"`` is accepted.
    """
    if kind != "box":
        raise ValueError("the cell check layout needs two limits (a box)")
    (nx, wide), (ny, high) = (_cells(limit, spacing_lod) for limit in limits_lod)
    x, y = (nx - 1) * spacing_lod, (ny - 1) * spacing_lod
    return [
        (x + fx * wide, y + fy * high)
        for fy in (0.001, 0.25, 0.625, 0.999)
        for fx in (0.001, 0.375, 0.75, 0.999)
    ]
