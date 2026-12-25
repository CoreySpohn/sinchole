"""Deapodization filter design and the coefficient build for prefiltered reads.

The kernel and its filters are those of ``hwoutils.short_read``, which every library
reads band-limited samples with. This module applies them to a delivery: a stored
quadrant with its mirror images, the reads that a domain can make, and the figures
that an admission records.

On a tone exp(2 pi i f n), f in cycles per node, a read at fractional
registration tau returns R(tau, f) times the tone, with

    R(tau, f) = sum_k w(tau - k) D_k(f) exp(2 pi i f (k - tau)),

where w is the bump over its scale and D_k is the transfer function of the
filter that built coefficient node k. The tone error ``max |R - 1|`` over the
admitted band and over every covered read is the design figure recorded with
an admission. It is a property of the kernel under the declared band limit,
not an error bound on a delivered image.

Everything here runs eagerly in float64 on the host, once per load.
"""

import math
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from hwoutils.short_read import filtered_kernel

from sinchole.admission import sampling_ratio
from sinchole.geometry import origin_xy, spacing_xy
from sinchole.kernel import PREFILTER_HALO

_CHECK_FREQUENCIES = 301
# Float64 working-memory target per detector-row chunk of the coefficient build,
# and the working bytes one stored sample needs while its chunk is filtered.
BUILD_CHUNK_BYTES = 64 * 2**20
BUILD_SAMPLE_BYTES = 56


def _registrations():
    """Registrations in [0, 1] clustered at the stencil switch points.

    The bump is cut at a nonzero value, so the tone error jumps where the
    stencil changes (registration 0 for even tap counts, one half for odd) and
    is largest there. The set holds both points, their one-sided limits and
    Chebyshev clustering toward them.
    """
    lobatto = 0.25 * (1.0 - np.cos(np.pi * np.arange(65) / 64))
    limits = np.asarray([1e-9, 0.5 - 1e-9, 0.5 + 1e-9, 1.0 - 1e-9])
    return np.unique(np.concatenate([lobatto, 0.5 + lobatto, limits]))


@dataclass(frozen=True)
class AxisDesign:
    """Host design of one source axis: filter matrices and their figures.

    ``direct`` [size, size] multiplies the stored samples and ``mirrored``
    [size, size] multiplies their detector-flipped images (None without
    reflection), so that coefficients = direct @ samples + mirrored @ flipped.
    ``tone_error`` is the worst in-band tone error over every covered read the
    served cells can make, edge reads included; ``interior_tone_error`` is the
    figure of reads whose coefficient nodes all have the full filter half-width
    (equal to ``tone_error`` when the served cells hold no such read).
    ``sample_gain`` is the worst absolute weight sum that carries a stored-sample
    error into a read. All three are maxima over a finite set of frequencies and
    registrations: estimates of the kernel's worst case, not outward bounds.

    Attributes:
        taps: Bump taps per axis.
        filter_half_width: Half-width of the interior filter, in nodes.
        band: Band edge, in cycles per node.
        beta: Kaiser-Bessel shape parameter, dimensionless.
        scale: Mean tap sum of the bump, dimensionless.
        tone_error: Worst in-band tone error over every covered read,
            dimensionless.
        interior_tone_error: Worst in-band tone error over interior reads,
            dimensionless.
        sample_gain: Worst absolute weight sum carrying a stored-sample error
            into a read, dimensionless.
        direct: Filter matrix applied to the stored samples, shape (size, size).
        mirrored: Filter matrix applied to the detector-flipped samples, shape
            (size, size); None without reflection.
    """

    taps: int
    filter_half_width: int
    band: float
    beta: float
    scale: float
    tone_error: float
    interior_tone_error: float
    sample_gain: float
    direct: np.ndarray
    mirrored: np.ndarray | None


@lru_cache(maxsize=32)
def design_axis(taps, filter_half_width, band, size, reflected, cells=None):
    """Assemble the filters one source axis needs, and their figures.

    Designs are cached by their arguments and always use host float64.

    Args:
        taps: Bump taps per axis.
        filter_half_width: Half-width of the interior filter in nodes.
        band: Band edge in cycles per node (half the sampling ratio), below 0.5.
        size: Stored node count along the axis.
        reflected: Whether the stored nodes are the nonnegative half of a
            mirror-symmetric signed table.
        cells: Optional (first, last) signed cell indices floor(t) that reads
            may fall in; None means every covered cell. It only narrows the
            reads that the recorded figures cover.

    Returns:
        The AxisDesign. A coefficient node closer than the half-width to an
        end of the signed table gets a one-sided minimum-norm filter that uses
        only stored nodes; across a mirror axis the filter runs over reflected
        samples and needs no edge treatment.
    """
    kernel = filtered_kernel(taps, filter_half_width, band)
    low, high = (1 - size, size - 1) if reflected else (0, size - 1)
    signed = high - low + 1
    sides = [
        (min(filter_half_width, node - low), min(filter_half_width, high - node))
        for node in range(low, high + 1)
    ]
    matrix = kernel.matrix(signed)
    registration = _registrations()
    frequency = np.linspace(0.0, band, _CHECK_FREQUENCIES)
    offsets, weight, terms = kernel.terms(registration, frequency)
    # First tap of the stencil relative to the cell base, per registration.
    if taps % 2:
        first = np.where(registration >= 0.5, 1, 0) - (taps - 1) // 2
    else:
        first = np.full(registration.shape, 1 - taps // 2)
    worst, interior, gain = {}, 0.0, 0.0
    first_cell, last_cell = (low, high) if cells is None else cells
    for base in range(max(low, first_cell), min(high, last_cell) + 1):
        covered = (base + first >= low + PREFILTER_HALO) & (
            base + first + taps - 1 <= high - PREFILTER_HALO
        )
        if not bool(np.any(covered)):
            continue
        rows = [min(max(base + int(k), low), high) - low for k in offsets]
        pattern = tuple(sides[row] for row in rows)
        key = (pattern, tuple(covered.tolist()))
        if key not in worst:
            transfer = np.stack(
                [kernel.transfer(left, right, frequency) for left, right in pattern]
            )
            response = np.einsum("tkf,kf->tf", terms, transfer)
            error = np.max(np.abs(response - 1.0), axis=1)
            composite = np.zeros((registration.size, offsets.size + 2 * signed))
            for column, (left, right) in enumerate(pattern):
                start = signed + column - left
                composite[:, start : start + left + right + 1] += (
                    weight[:, column : column + 1] * kernel.filter(left, right)[None, :]
                )
            l1 = np.sum(np.abs(composite), axis=1)
            worst[key] = (
                float(np.max(np.where(covered, error, 0.0))),
                float(np.max(np.where(covered, l1, 0.0))),
            )
            # Spare columns for the other half-cell are not part of a read.
            full = (base + first >= low + filter_half_width) & (
                base + first + taps - 1 <= high - filter_half_width
            )
            interior = max(
                interior, float(np.max(np.where(full & covered, error, 0.0)))
            )
        gain = max(gain, worst[key][1])
    tone_error = max((value[0] for value in worst.values()), default=math.inf)
    if reflected:
        direct = matrix[size - 1 :, size - 1 :]
        mirrored = matrix[size - 1 :, size - 1 :: -1].copy()
        mirrored[:, 0] = 0.0
        mirrored.setflags(write=False)
    else:
        direct, mirrored = matrix, None
    direct.setflags(write=False)
    return AxisDesign(
        taps,
        filter_half_width,
        band,
        kernel.beta,
        kernel.scale,
        tone_error,
        interior or tone_error,
        gain,
        direct,
        mirrored,
    )


def sampling_ratios(products, spacing) -> Iterator[tuple[int, float]]:
    """Yield (axis, ratio) for every declared minimum wavelength of every product.

    The ratio is 2 B h with B = (reference / wavelength) * support extent, the
    quantity admission compares against Nyquist and the kernel margin.
    Non-finite and non-positive minima are skipped; admission refuses those
    through its metadata checks.

    Args:
        products: Delivery products; supply the reference wavelength, the
            minimum sampling wavelengths (nm) and the support extents.
        spacing: Source node pitches (x, y), in lambda/D.

    Yields:
        Tuples of the axis index (0 for x, 1 for y) and the sampling ratio
        2 B h, dimensionless.
    """
    reference = float(products.frame.reference_wavelength_nm)
    campaign = float(products.campaign_sampling_min_nm)
    for minimum, extents in zip(
        products.sampling_min_nm.tolist(),
        products.support_extent_xy.tolist(),
        strict=True,
    ):
        minima = [minimum] if math.isnan(campaign) else [minimum, campaign]
        for value in minima:
            if not math.isfinite(value) or value <= 0:
                continue
            for axis, (extent, pitch) in enumerate(zip(extents, spacing, strict=True)):
                # Python binary64 operations preserve the declared separate rounding.
                yield axis, sampling_ratio(reference, value, extent, pitch)


def design_band(products, spacing):
    """Band edge per source axis in cycles per node, at the shortest wavelength.

    The value is half the largest sampling ratio 2 B h over products and over
    their declared minimum wavelengths, so the filter is designed for the blue
    edge of the band and covers every longer wavelength.

    Args:
        products: Delivery products, as for ``sampling_ratios``.
        spacing: Source node pitches (x, y), in lambda/D.

    Returns:
        Tuple of the band edges (x, y), in cycles per node.
    """
    edges = [0.0, 0.0]
    for axis, ratio in sampling_ratios(products, spacing):
        edges[axis] = max(edges[axis], ratio / 2.0)
    return tuple(edges)


def served_cells(domain, lattice):
    """Signed cell range per axis, (x, y), that the domain's bounding box spans.

    One extra cell on each side absorbs coordinate rounding. Coverage, not this
    range, decides which reads are served; the range only keeps unreachable
    table ends out of the recorded design figures.

    Args:
        domain: Permission domain whose bounding box is spanned.
        lattice: Source pixel grid.

    Returns:
        Tuple of two (first, last) signed cell index pairs, for x and y.
    """
    origin = origin_xy(lattice).tolist()
    spacing = spacing_xy(lattice).tolist()
    if domain.kind == "box":
        limits = domain.limits_xy_lod.tolist()
    else:
        outer = float(domain.radii_lod[1])
        limits = [[-outer, -outer], [outer, outer]]
    return tuple(
        (
            math.floor((limits[0][axis] - origin[axis]) / spacing[axis]) - 1,
            math.floor((limits[1][axis] - origin[axis]) / spacing[axis]) + 1,
        )
        for axis in range(2)
    )


def design_grid(profile, products, lattice, reflected, domain=None):
    """Return the (x, y) AxisDesign pair for an admitted lattice and profile.

    Args:
        profile: Prefiltered kernel profile giving taps and filter half-width.
        products: Delivery products, as for ``sampling_ratios``.
        lattice: Source pixel grid.
        reflected: Whether the stored nodes are one reflected quadrant.
        domain: Optional permission domain; if given, it narrows the reads
            the recorded figures cover. None means every covered read.

    Returns:
        Tuple of the x and y AxisDesign.
    """
    spacing = spacing_xy(lattice).tolist()
    band = design_band(products, spacing)
    sy, sx = lattice.shape
    cells = (None, None) if domain is None else served_cells(domain, lattice)
    return tuple(
        design_axis(
            profile.taps,
            profile.filter_half_width,
            edge,
            size,
            bool(reflected),
            cell,
        )
        for edge, size, cell in zip(band, (sx, sy), cells, strict=True)
    )


def design_record(designs):
    """Flatten an (x, y) design pair into the (key, value) pairs of a receipt.

    Args:
        designs: The (x, y) pair of AxisDesign.

    Returns:
        Tuple of (key, value) pairs of the design figures, with the two-axis
        tone error e_x + e_y + e_x * e_y.
    """
    x, y = designs
    two_axis = x.tone_error + y.tone_error + x.tone_error * y.tone_error
    return (
        ("taps", x.taps),
        ("filter_half_width", x.filter_half_width),
        ("halo", PREFILTER_HALO),
        ("band_x", x.band),
        ("band_y", y.band),
        ("beta_x", x.beta),
        ("beta_y", y.beta),
        ("tone_error_x", x.tone_error),
        ("tone_error_y", y.tone_error),
        ("tone_error_two_axis", two_axis),
        ("interior_tone_error_x", x.interior_tone_error),
        ("interior_tone_error_y", y.interior_tone_error),
        ("sample_gain_x", x.sample_gain),
        ("sample_gain_y", y.sample_gain),
    )


def build_chunk_rows(nodes, shape_yx):
    """Detector rows filtered per chunk under the float64 working-memory target.

    Args:
        nodes: Number of stored source nodes (rows times columns).
        shape_yx: Detector shape as (rows, columns), in pixels.

    Returns:
        Number of detector rows per chunk, at least 1 and at most the detector
        row count.
    """
    row_bytes = BUILD_SAMPLE_BYTES * nodes * shape_yx[1]
    return max(1, min(shape_yx[0], BUILD_CHUNK_BYTES // row_bytes))


def _filter_rows(samples, flipped, direct, mirrored):
    """Filter one detector-row chunk [sy, sx, rows, px] along both source axes."""
    direct_x, direct_y = direct
    samples = np.asarray(samples, dtype=np.float64)
    along_x = np.einsum("km,jmrc->jkrc", direct_x, samples, optimize=True)
    if mirrored is None:
        return np.einsum("kj,jmrc->kmrc", direct_y, along_x, optimize=True)
    mirrored_x, mirrored_y = mirrored
    flipped = np.asarray(flipped, dtype=np.float64)
    along_x = along_x + np.einsum(
        "km,jmrc->jkrc", mirrored_x, samples[..., ::-1], optimize=True
    )
    flipped_x = np.einsum(
        "km,jmrc->jkrc", direct_x, flipped, optimize=True
    ) + np.einsum("km,jmrc->jkrc", mirrored_x, flipped[..., ::-1])
    return np.einsum("kj,jmrc->kmrc", direct_y, along_x, optimize=True) + np.einsum(
        "kj,jmrc->kmrc", mirrored_y, flipped_x, optimize=True
    )


def build_coefficients(intensity, designs, *, storage_dtype=None):
    """Filter stored samples [P, sy, sx, py, px] into coefficients of the same shape.

    The filter arithmetic is float64 whatever the storage dtype; the result is
    rounded once to the storage dtype. Detector rows are processed in chunks so
    the float64 working set stays near a fixed size. With reflection, samples at
    negative node indices are the detector-flipped stored images, which lets the
    filter run across both mirror axes without an edge.

    Args:
        intensity: Stored samples, shape (P, sy, sx, py, px): product, source
            row, source column, detector row, detector column.
        designs: The (x, y) pair of AxisDesign whose filters are applied.
        storage_dtype: Coefficient storage precision. Defaults to the sample dtype.

    Returns:
        Coefficients with the shape of ``intensity`` in the chosen storage precision.

    Raises:
        ValueError: If a coefficient overflows or underflows to zero in storage.
    """
    design_x, design_y = designs
    direct = (design_x.direct, design_y.direct)
    mirrored = None
    if design_x.mirrored is not None:
        mirrored = (design_x.mirrored, design_y.mirrored)
    count, sy, sx, py, px = intensity.shape
    rows = build_chunk_rows(sy * sx, (py, px))
    dtype = np.dtype(intensity.dtype if storage_dtype is None else storage_dtype)
    if dtype not in (np.float32, np.float64):
        raise TypeError("Coefficient storage requires float32 or float64")
    limit = float(np.finfo(dtype).max)
    products = []
    for product in range(count):
        pieces = []
        for start in range(0, py, rows):
            stop = min(py, start + rows)
            samples = intensity[product, :, :, start:stop]
            flipped = None
            if mirrored is not None:
                flipped = intensity[product, :, :, py - stop : py - start][:, :, ::-1]
            with np.errstate(over="ignore", invalid="ignore"):
                wide = _filter_rows(samples, flipped, direct, mirrored)
            if not (-limit <= wide.min() and wide.max() <= limit):
                raise ValueError(f"Prefilter coefficients exceed {dtype} storage range")
            stored = wide.astype(dtype, copy=False)
            if dtype != wide.dtype and np.any((wide != 0) & (stored == 0)):
                raise ValueError(f"Prefilter coefficients underflow to zero in {dtype}")
            pieces.append(stored)
        products.append(np.concatenate(pieces, axis=2))
    return np.stack(products)
