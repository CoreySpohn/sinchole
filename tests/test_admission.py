"""Admission refusal, canonicalization, and independent empirical evidence."""

import math
from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import analytic, delivery, make_reader, replace_at
from hwoutils.leaves import HostTable
from hwoutils.precision import PrecisionError

import sinchole as sc
from sinchole.evidence import Reason
from sinchole.geometry import origin_xy, source_grid, spacing_xy
from sinchole.grid import CheckSet, Reflection
from sinchole.kernel import PrefilteredKernelProfile
from sinchole.reader import Interpolator, read_batch


def changed(data, key, where, value):
    return {**data, key: replace_at(data[key], where, value)}


@pytest.mark.parametrize(
    "case,reason",
    [
        ("duplicate", Reason.GRID_DUPLICATE),
        ("missing", Reason.GRID_INCOMPLETE),
        ("offset", Reason.GRID_NONUNIFORM),
        ("negative", Reason.DATA_INVALID),
        ("premise", Reason.METADATA_MISSING),
        ("support", Reason.UNKNOWN_BANDWIDTH),
        ("disjoint_support", Reason.UNKNOWN_BANDWIDTH | Reason.INCOMPLETE_STENCIL),
    ],
)
def test_grid_and_evidence_refusals(full_delivery, case, reason):
    """Fails if corrupted coordinates, samples or unknown premises admit."""
    data = dict(full_delivery)
    if case == "duplicate":
        data["indices_xy"] = data["indices_xy"].at[0].set(data["indices_xy"][1])
    elif case == "missing":
        data["intensity_nodes"] = data["intensity_nodes"][:, 1:]
        data["indices_xy"] = data["indices_xy"][1:]
        data["offsets_xy_lod"] = data["offsets_xy_lod"][1:]
    elif case == "offset":
        data["offsets_xy_lod"] = np.array(data["offsets_xy_lod"], dtype=np.float64)
        data["offsets_xy_lod"][0, 0] += 1e-10
    elif case == "negative":
        data["intensity_nodes"] = data["intensity_nodes"].at[0, 0, 0, 0].set(-1)
    elif case == "premise":
        data = changed(
            data,
            "products",
            lambda p: p.premises.evidence,
            jnp.ones(6, dtype=jnp.int32).at[2].set(0),
        )
    else:
        data = changed(
            data,
            "products",
            lambda p: p.support_evidence,
            jnp.zeros(1, dtype=jnp.int32),
        )
        if case == "disjoint_support":
            data["domain"] = sc.Domain(
                "box", "closed", [[100, 100], [101, 101]], [0, 0]
            )
    result = sc.admit_grid(**data)
    assert not result.admitted and result.reason_bits & reason == reason
    with pytest.raises(sc.AdmissionRefused) as error:
        result.require()
    assert error.value.receipt is result.receipt


@pytest.mark.parametrize(
    "case,reason",
    [
        ("normalization", Reason.NORMALIZATION_UNSUPPORTED),
        ("conflict", Reason.METADATA_CONFLICT),
        ("frame", Reason.FRAME_UNSUPPORTED),
        ("halo", Reason.INCOMPLETE_STENCIL),
        ("memory", Reason.MEMORY_LIMIT),
        ("layout", Reason.LAYOUT_UNSUPPORTED),
    ],
)
def test_metadata_geometry_resources(full_delivery, case, reason):
    """Fails if unsupported units, frames, layouts or allocations are repaired."""
    data = dict(full_delivery)
    if case == "normalization":
        values = data["products"].premises.values.at[4].set(False)
        data = changed(data, "products", lambda p: p.premises.values, values)
    elif case == "conflict":
        data = changed(
            data, "products", lambda p: p.sampling_min_nm, jnp.array([600.0])
        )
    elif case == "frame":
        products = data["products"]
        data["products"] = replace(
            products, pixels=replace(products.pixels, basis=((0.25, 0.1), (0.0, 0.25)))
        )
    elif case == "halo":
        data["domain"] = sc.Domain(
            "box", "closed", jnp.array([[4.0, 4.0], [5.0, 5.0]]), jnp.zeros(2)
        )
    elif case == "memory":
        data["memory"] = sc.MemoryBudget(1, 1, 1, 1)
    else:
        r = data["reflection"]
        data["reflection"] = Reflection(
            "radial",
            r.axes,
            r.declaration_id,
            r.argument_id,
            r.evidence,
            r.check_report_id,
            r.check_passed,
            r.tolerance,
        )
    result = sc.admit_grid(**data)
    assert not result.admitted and result.reason_bits & reason


@pytest.mark.parametrize(
    "case,reason",
    [
        ("missing", Reason.SYMMETRY_CHECK_MISSING),
        ("invalid", Reason.SYMMETRY_REFERENCE_INVALID),
        ("failed", Reason.SYMMETRY_CHECK_FAILED),
        ("declaration", Reason.SYMMETRY_UNSUPPORTED),
        ("center", Reason.FRAME_UNSUPPORTED),
        ("origin", Reason.GRID_NONUNIFORM),
    ],
)
def test_quadrant_refusals(quadrant_delivery, case, reason):
    """Fails if caller flags bypass symmetry checks or midpoint/zero-anchor rules."""
    data = dict(quadrant_delivery)
    data = changed(data, "reflection", lambda r: r.check_passed, jnp.array([True]))
    if case == "missing":
        data["mirror_checks"] = None
    elif case == "invalid":
        data = changed(
            data,
            "mirror_checks",
            lambda c: c.intensity,
            np.where(
                np.indices(data["mirror_checks"].intensity.shape).sum(axis=0) == 0,
                np.nan,
                np.asarray(data["mirror_checks"].intensity),
            ),
        )
    elif case == "failed":
        data = changed(
            data,
            "mirror_checks",
            lambda c: c.intensity,
            np.asarray(data["mirror_checks"].intensity)
            + (np.indices(data["mirror_checks"].intensity.shape).sum(axis=0) == 0)
            * 0.1,
        )
    elif case == "declaration":
        data = changed(data, "reflection", lambda r: r.axes, jnp.array([True, False]))
    elif case == "center":
        products = data["products"]
        data["products"] = replace(
            products, pixels=replace(products.pixels, center_x=3.0, center_y=4.0)
        )
    else:
        grid = data["declared_lattice"]
        data["declared_lattice"] = source_grid(
            [0.25, 0.0], spacing_xy(grid), grid.shape, grid.frame
        )
    result = sc.admit_grid(**data)
    assert not result.admitted and result.reason_bits & reason


@pytest.mark.parametrize(
    "pitch,campaign,margin,nyquist",
    [
        (0.38, math.nan, False, False),
        (math.nextafter(0.38, math.inf), math.nan, True, False),
        (0.5, math.nan, True, True),
        (0.342, 450.0, True, False),
        (0.34199999999999997, 450.0, False, False),
    ],
)
def test_literal_sampling_threshold(full_delivery, pitch, campaign, margin, nyquist):
    """Fails on tolerance-relaxed margins or reassociated wavelength arithmetic."""
    grid = full_delivery["declared_lattice"]
    data = dict(
        full_delivery,
        declared_lattice=source_grid(
            origin_xy(grid), [pitch, pitch], grid.shape, grid.frame
        ),
    )
    data = changed(
        data, "products", lambda p: p.campaign_sampling_min_nm, jnp.array(campaign)
    )
    data["offsets_xy_lod"] = origin_xy(data["declared_lattice"]) + data[
        "indices_xy"
    ] * spacing_xy(data["declared_lattice"])
    # Keep permission in the interior after changing pitch; no endpoint fitting.
    midpoint = origin_xy(data["declared_lattice"]) + 20 * pitch
    data["domain"] = sc.Domain(
        "box", "closed", jnp.stack((midpoint - 0.1, midpoint + 0.1)), jnp.zeros(2)
    )
    result = sc.admit_grid(**data)
    assert bool(result.reason_bits & Reason.KERNEL_MARGIN_FAIL) == margin
    assert bool(result.reason_bits & Reason.NYQUIST_FAIL) == nyquist
    assert result.admitted == (not margin and not nyquist)


def test_shuffled_coordinates_and_float32_offsets(full_delivery):
    """Fails on trusted row order or a float64 ULP allowance for float32 offsets."""
    base = sc.admit_grid(**full_delivery)
    data = dict(full_delivery)
    order = jax.random.permutation(jax.random.key(0), data["indices_xy"].shape[0])
    data["intensity_nodes"] = data["intensity_nodes"][:, order].astype(jnp.float32)
    data["indices_xy"] = data["indices_xy"][order]
    data["offsets_xy_lod"] = data["offsets_xy_lod"][order].astype(jnp.float32)
    result = sc.admit_grid(**data)
    np.testing.assert_array_equal(
        result.require().intensity, base.require().intensity.astype(jnp.float32)
    )
    assert result.receipt.offset_dtype == "float32"
    assert result.receipt.floor_rule == "exact_quotient_floor_v1"
    assert "exact_quotient_floor_v1" in result.receipt.profile_id


def test_checkset_is_empirical(full_delivery):
    """Fails if independent residuals become a bound or lose their scope."""
    positions = jnp.array([[0.13, -0.21], [-0.21, 0.13]])
    truth = jax.vmap(analytic)(positions).at[0].add(1e-3)
    peaks = jnp.array([3.0, 4.0])
    checks = CheckSet(
        positions,
        truth,
        jnp.zeros(2, dtype=jnp.int32),
        peaks,
        "independent",
        "closed_form",
        "synthetic",
    )
    data = {**full_delivery, "checks": checks}
    admission = sc.admit_grid(**data)
    reader = Interpolator(
        admission.require(),
        data["domain"],
        sc.KernelProfile(),
        sc.Tiling(),
        data["memory"],
    )
    result = eqx.filter_jit(read_batch)(reader, positions, checks.product_index)
    residual = jnp.max(jnp.abs(result.intensity - truth), axis=(1, 2))
    np.testing.assert_allclose(
        admission.receipt.empirical_absolute, residual, atol=3e-15, rtol=0
    )
    np.testing.assert_allclose(
        admission.receipt.empirical_local_peak, residual / peaks, atol=1e-15, rtol=0
    )
    np.testing.assert_array_equal(
        result.empirical_max_abs, jnp.full(2, admission.receipt.empirical_max_abs)
    )
    assert bool(jnp.all((result.reason_bits & Reason.EMPIRICAL_ONLY) != 0))
    np.testing.assert_allclose(result.empirical_max_abs, 1e-3, rtol=1e-3)
    # A check that cannot be read has not passed.
    data["checks"] = replace(checks, source_xy_lod=positions.at[1].set(3.0))
    refused = Reason.OUTSIDE_DOMAIN | Reason.DATA_INVALID
    assert sc.admit_grid(**data).reason_bits & refused == refused


def test_a_mirror_error_is_a_share_of_the_light_at_the_source():
    """Fails if a bright pixel far from the source makes a mirror error look small.

    Four corners more than 1 lambda/D from any source of the checks hold 50 times the
    light of the peak, and one pixel of a check is off by 1e-7.
    """
    shape = 12, 10
    corners = jnp.zeros(shape).at[jnp.array([0, 0, -1, -1]), jnp.array([0, -1] * 2)]

    def truth(source):
        return analytic(source, shape=shape) + corners.set(150.0)

    data = delivery(quadrant=True, shape=shape, truth=truth)
    checks = data["mirror_checks"]
    images = jnp.asarray(checks.intensity).at[0, 5, 5].add(1e-7)
    data["mirror_checks"] = replace(checks, intensity=images)
    share = sc.admit_grid(**data).receipt.mirror_local_peak[0]
    peak = analytic(checks.source_xy_lod[0], shape=shape).max()
    np.testing.assert_allclose(share, 1e-7 / peak, rtol=1e-5)


def test_each_of_two_products_counts(quadrant_delivery):
    """Fails if what is known, or was checked, of one product passes for both."""
    data = dict(quadrant_delivery)
    products, checks = data["products"], data["mirror_checks"]
    twice = {
        name: np.repeat(np.asarray(getattr(products, name)), 2, axis=0)
        for name in (
            "wavelength_nm",
            "limits_nm",
            "sampling_min_nm",
            "support_extent_xy",
            "support_evidence",
        )
    }
    units = replace(
        products.normalization,
        photon_conversion=np.ones(2),
        reference_uncertainty_fraction=np.full(2, np.nan),
    )
    sources = products.support_source_ids * 2
    twice |= dict(normalization=units, support_source_ids=sources)
    data["products"] = replace(products, **twice)
    data["intensity_nodes"] = jnp.repeat(data["intensity_nodes"], 2, axis=0)
    data["reflection"] = replace(data["reflection"], check_passed=jnp.zeros(2, bool))
    both = {
        name: jnp.concatenate([jnp.asarray(getattr(checks, name))] * 2)
        for name in ("source_xy_lod", "indices_xy", "intensity")
    }
    both["product_index"] = jnp.repeat(jnp.arange(2, dtype=jnp.int32), 3)
    data["mirror_checks"] = replace(checks, **both)
    grid = sc.admit_grid(**data).require()

    unsure = replace(data["products"], support_evidence=jnp.array([1, 0], jnp.int32))
    result = sc.admit_grid(**data | {"products": unsure})
    assert result.reason_bits & Reason.UNKNOWN_BANDWIDTH
    fewer = both | {"product_index": both["product_index"].at[-1].set(0)}
    result = sc.admit_grid(**data | {"mirror_checks": replace(checks, **fewer)})
    assert result.reason_bits & Reason.SYMMETRY_CHECK_MISSING
    failed = eqx.tree_at(
        lambda g: g.reflection.check_passed, grid, jnp.array([True, False])
    )
    with pytest.raises(ValueError, match="have not passed"):
        Interpolator(
            failed, data["domain"], sc.KernelProfile(), sc.Tiling(), data["memory"]
        )


@pytest.mark.parametrize(
    "profile",
    [sc.KernelProfile(), PrefilteredKernelProfile()],
    ids=["raw", "prefiltered"],
)
@pytest.mark.parametrize(
    "value,error,message",
    [
        (
            HostTable(np.array([500], dtype=np.float32)),
            PrecisionError,
            r"Products\.sampling_min_nm must be float64, got float32",
        ),
        (np.array([500], dtype=np.complex64), TypeError, "real values"),
    ],
)
def test_grid_rejects_invalid_sampling_precision(profile, value, error, message):
    """Validate float64 metadata on every path into an admitted grid.

    A host table is a static field, so no pytree update reaches it; a
    rebuilt grid refuses a float32 table and a complex value.
    """
    data = delivery(shape=(2, 2))
    grid = sc.admit_grid(**data, profile=profile).require()
    with pytest.raises(TypeError, match="not a leaf"):
        eqx.tree_at(lambda g: g.products.sampling_min_nm, grid, value)
    with pytest.raises(error, match=message):
        replace_at(grid, lambda g: g.products.sampling_min_nm, value)


def test_allocation_limits(full_delivery, full_reader):
    """Reject batch and admission allocations past their byte ceilings."""
    memory = sc.MemoryBudget(100_000_000, 1000, 10_000_000, 400_000_000)
    reader = eqx.tree_at(lambda r: r.memory, full_reader, memory)
    with pytest.raises(sc.MemoryLimit) as caught:
        read_batch(reader, jnp.zeros((10, 2)), jnp.zeros(10, dtype=jnp.int32))
    assert caught.value.reason_bits == Reason.MEMORY_LIMIT
    assert sc.AdmissionRefused("no receipt").reason_bits == 0
    tiny = {**full_delivery, "memory": sc.MemoryBudget(1, 1, 1, 1)}
    with pytest.raises(sc.MemoryLimit):
        sc.admit_grid(**tiny).require()


def test_axis_invariance_and_odd_detector(quadrant_delivery):
    """Fails if stored axes escape checks; odd frames use the same midpoint rule."""
    data = dict(quadrant_delivery)
    # The independent mirrors use (1,1); alter a different axis node only.
    data["intensity_nodes"] = data["intensity_nodes"].at[0, 0, 0, 0].add(0.01)
    result = sc.admit_grid(**data)
    assert result.reason_bits & Reason.SYMMETRY_CHECK_FAILED
    odd = delivery(quadrant=True, shape=(7, 5))
    assert make_reader(odd).grid.reflection.check_passed[0]
