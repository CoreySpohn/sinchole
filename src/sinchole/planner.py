"""Sampling, reflection and check planning from delivery metadata alone."""

import math

import numpy as np

from sinchole.admission import plan_spacing, sampling_ratio
from sinchole.kernel import KernelProfile


def plan_radial_checks(count, limit, kind, spacing, seed):
    """Stratify the served radius into ``count`` shells, one off-node check each."""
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


def plan_sampling(
    reference_nm, minimum_nm, support_extent, limits_lod, decimals=6, *, profile=None
):
    """Return spacing, ratios, served cell counts and halo-padded node counts.

    The positive quadrant serves half-open limits along both axes. The upper
    coverage margin comes from the selected kernel, including its filter halo.
    Small limits get the fewest nodes that the kernel admits.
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
    cells = tuple(math.ceil(value / spacing) for value in limits_lod)
    fewest = profile.minimum_size(True)
    nodes = tuple(
        max(math.ceil(n + profile.coverage_margins[1]), fewest) for n in cells
    )
    return spacing, ratios, cells, nodes


def plan_mirror_bases(cells_xy, nodes_xy):
    """Choose interior, axis and outer-edge nodes for reflection checks."""
    jx, jy = (n - 1 for n in cells_xy)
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


def plan_cell_checks(cells_xy, spacing_lod, kind, limits_lod=None):
    """Place sixteen off-node checks in the outermost served box cell.

    Where the served limits are not whole multiples of the spacing, pass them: the
    checks then keep to the served part of that cell. A check beyond the limits is a
    read that admission refuses.
    """
    if kind != "box":
        raise ValueError("the cell check layout needs two limits (a box)")
    jx, jy = (n - 1 for n in cells_xy)
    wide = high = spacing_lod
    if limits_lod is not None:
        # Rounded, so that a whole cell keeps its spacing.
        wide, high = (
            min(spacing_lod, round(limit - j * spacing_lod, 9))
            for limit, j in zip(limits_lod, (jx, jy), strict=True)
        )
    return [
        (jx * spacing_lod + fx * wide, jy * spacing_lod + fy * high)
        for fy in (0.001, 0.25, 0.625, 0.999)
        for fx in (0.001, 0.375, 0.75, 0.999)
    ]
