"""Extended-scene rendering against brute-force sums of reads."""

from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import make_prefiltered
from hwoutils.numerics import roundoff
from hwoutils.testing import ulps
from jax.test_util import check_grads

import sinchole as sc
from sinchole import scene as scene_module
from sinchole.evidence import Reason, Status
from sinchole.geometry import origin_xy, source_grid, spacing_xy
from sinchole.reader import Interpolator, read_batch

render_raster = eqx.filter_jit(
    lambda renderer, scene, x, y: renderer.render_raster(scene, x, y)
)


def brute(reader, points, flux):
    reads = read_batch(reader, points, jnp.zeros(points.shape[0], dtype=jnp.int32))
    assert bool(jnp.all(reads.accepted))
    return jnp.einsum("q,qrc->rc", flux, reads.intensity)


def scene_raster():
    """Return x, y, flux and the centers of a raster that crosses both mirror axes."""
    x, y = jnp.linspace(-0.9, 1.3, 6), jnp.linspace(-1.1, 0.66, 4)
    # One column sits on an axis and one row beside the other.
    x, y = x.at[2].set(0.0), y.at[2].set(-0.02)
    flux = jax.random.uniform(jax.random.key(1), (4, 6), minval=0.5, maxval=2.0)
    centers = jnp.stack(jnp.meshgrid(x, y), axis=-1).reshape(-1, 2)
    return x, y, flux, centers


@pytest.mark.medium(reason="compiles two scene paths with and without jit, 8 s")
def test_translated_host_scenes_keep_distinct_sources_and_flux_tangents(full_delivery):
    """Translation preserves the two source responses and their flux derivatives.

    The dyadic translation, offsets and pitch are exact in binary64, and the
    two sources are one binary32 unit apart at the translation. The signed
    difference of two nearby reads exposes a collapsed coordinate.
    Only a scene on a grid takes the conversion of the renderer, here 4.
    Each scene fold can regroup the two tap contractions, budgeted at 128
    working epsilon units on the sum of the absolute source image peaks.
    """
    full_delivery = dict(
        full_delivery,
        memory=sc.MemoryBudget(100_000_000, 10_000_000, 60_000_000, 400_000_000),
    )
    local, _ = make_prefiltered(full_delivery)
    lattice = local.grid.source
    shift = 2.0**19
    axes = np.array([0.125, 0.15625])
    offsets = np.column_stack((axes, np.full(2, axes[0])))
    positions = offsets + shift
    domain = sc.Domain("box", "closed", [positions[0], positions[-1]], [0, 0])
    shifted_grid = source_grid(
        origin_xy(lattice) + shift, spacing_xy(lattice), lattice.shape, lattice.frame
    )
    reader, _ = make_prefiltered(
        dict(
            full_delivery,
            declared_lattice=shifted_grid,
            offsets_xy_lod=np.asarray(full_delivery["offsets_xy_lod"], np.float64)
            + shift,
            domain=domain,
        )
    )
    reads = [local.read(q, jnp.int32(0)).intensity for q in offsets]
    expected = reads[0] - reads[1]
    scale = sum(jnp.max(jnp.abs(image)) for image in reads)
    budget = float(roundoff(scale, n_ops=128, dtype=expected.dtype))
    assert jnp.max(jnp.abs(expected)) > budget
    x, y = positions[:, 0], positions[:1, 1]
    raster = sc.SceneRenderer.from_raster(reader, 0, x, y, scale=4.0)
    raster_grid = source_grid(positions[0], (0.03125, 0.03125), (1, 2), lattice.frame)
    direction = jnp.array([1.0, -1.0])
    for render in (
        lambda f: raster.render_raster(f[None, :], x, y).intensity,
        lambda f: raster.render(f[None, :], raster_grid)[0] / 4,
    ):
        for run in (render, eqx.filter_jit(render)):
            np.testing.assert_allclose(run(direction), expected, rtol=0, atol=budget)
            _, tangent = jax.jvp(run, (jnp.zeros_like(direction),), (direction,))
            np.testing.assert_allclose(tangent, expected, rtol=0, atol=budget)


@pytest.fixture(scope="module", params=["tone_full", "tone_quadrant"])
def case(request):
    return request.getfixturevalue(request.param)


@pytest.mark.medium(reason="compiles the raster and batch paths per table, 4 s")
def test_raster_equals_summed_reads(case):
    """Fails if the raster fold swaps axes, or drops or mis-flips a touched node.

    The raster is not square and crosses both mirror axes; one pixel is dark.
    No center sits on a half cell, where the stencil choice can depend on how
    each path compiles. At scene scale, 128 rounding operations allow for
    the two tap contractions and the alternative flux summation orders.
    """
    reader = case["reader"]
    x, y, scene, centers = scene_raster()
    scene = scene.at[1, 2].set(0.0)
    renderer = sc.SceneRenderer.from_raster(reader, 0, x, y)
    result = render_raster(renderer, scene, x, y)
    expected = brute(reader, centers, scene.ravel())
    scale = case["norm"] * float(jnp.sum(scene))
    np.testing.assert_allclose(
        result.intensity,
        expected,
        rtol=0,
        atol=float(roundoff(scale, n_ops=128, dtype=result.intensity.dtype)),
    )
    assert bool(result.accepted)
    assert int(result.status) == Status.SAMPLING_ADMITTED
    assert int(result.reason_bits) == Reason.BOUND_UNKNOWN
    assert np.isnan(float(result.empirical_max_abs))


@pytest.mark.parametrize(
    ("boundary", "outer"),
    [("closed", 1.125), ("lower_closed_upper_open", np.nextafter(1.125, 2))],
)
def test_annular_raster_keeps_admitted_edges(tone_full, boundary, outer):
    """Fails if rounding a lit center across either radius refuses the image.

    Both squared distances tie the limits 0.325 and 1.125 on the host. Fusing the y
    square at the inner edge or the x square at the outer edge puts it one ulp
    outside. In float32 both land one ulp outside even without fusion.
    """
    domain = sc.Domain("annulus", boundary, np.zeros((2, 2)), [0.325, outer])
    reader, _ = make_prefiltered(dict(tone_full["data"], domain=domain))
    x, y = np.array([0.08, 1.08]), np.array([0.315])
    renderer = sc.SceneRenderer.from_raster(reader, 0, x, y)
    flux = jnp.ones((1, 2))
    # One step up in y reproduces the fused outer sum even without fusion.
    assert render_raster(renderer, flux, x, np.nextafter(y, np.inf)).accepted
    for sx, sy in ((x, y), (x.astype(np.float32), y.astype(np.float32))):
        result = render_raster(renderer, flux, sx, sy)
        assert result.accepted and jnp.isfinite(result.intensity).all()
        # Move the dominant coordinate past the three-epsilon allowance.
        for u, v in ((sx + ulps(4, sx), sy), (sx, sy - ulps(4, sy))):
            refused = render_raster(renderer, flux, u, v)
            assert int(refused.reason_bits) == (
                Reason.OUTSIDE_DOMAIN | Reason.BOUND_UNKNOWN
            )


@pytest.mark.medium(reason="eleven uncompiled renders on one table, 6 s")
def test_refusals_padding_and_margin(tone_quadrant):
    """Fails if an unreadable source is dropped silently or padding refuses.

    A lit pixel outside the domain, off the touched nodes or non-finite
    refuses the whole image; the same entries with zero flux are padding. One
    node of margin lets the raster move by a node spacing.
    """
    reader = tone_quadrant["reader"]
    x, y, flux, centers = scene_raster()
    renderer = sc.SceneRenderer(reader, 0, centers)
    tight = sc.SceneRenderer(reader, 0, centers, margin_nodes=0)
    assert tight.nodes.shape[0] < renderer.nodes.shape[0]
    # A signed node and its mirrors share one stored row.
    signed = np.asarray(renderer.nodes) + np.array(renderer._corner_xy[::-1])
    stored = np.unique(np.abs(signed), axis=0).shape[0]
    assert stored < renderer.nodes.shape[0]
    assert renderer.table.shape == (stored, 30)
    assert renderer.table.dtype == reader.coefficients.dtype
    good = renderer.render_raster(flux, x, y).intensity
    # (3.0, y) is covered by the table but outside the 2.0 box: one reason only.
    outside = renderer.render_raster(flux, x.at[3].set(3.0), y)
    assert not bool(outside.accepted) and bool(jnp.all(jnp.isnan(outside.intensity)))
    assert int(outside.reason_bits) == (Reason.OUTSIDE_DOMAIN | Reason.BOUND_UNKNOWN)
    assert int(outside.status) == Status.REFUSED
    broken = renderer.render_raster(flux, x, y.at[3].set(jnp.nan))
    assert int(broken.reason_bits) & Reason.NONFINITE_QUERY
    for bad in (5.0, jnp.nan):
        dark = flux.at[:, 3].set(0.0)
        padded = renderer.render_raster(dark, x.at[3].set(bad), y)
        without = renderer.render_raster(dark, x, y)
        assert bool(padded.accepted)
        np.testing.assert_array_equal(padded.intensity, without.intensity)
    # A shift of one node spacing stays inside the margin; the tight set refuses.
    shift = jnp.array([0.3, -0.28])
    moved = renderer.render_raster(flux, x + shift[0], y + shift[1])
    assert bool(moved.accepted)
    np.testing.assert_allclose(
        moved.intensity,
        brute(reader, centers + shift, flux.ravel()),
        rtol=0,
        atol=float(roundoff(jnp.max(good), n_ops=128)),
    )
    far = tight.render_raster(flux, x * 0.8 + 3 * shift[0], y * 0.8 + 3 * shift[1])
    assert not bool(far.accepted)
    assert int(far.reason_bits) & Reason.INCOMPLETE_STENCIL
    # A raster moved by four node spacings stays inside the domain and the
    # table's coverage but leaves the node set that was gathered for it.
    x, y = jnp.linspace(-0.5, 0.5, 3), jnp.linspace(-0.5, 0.5, 3)
    grid_x, grid_y = jnp.meshgrid(x, y)
    centers = jnp.stack([grid_x.ravel(), grid_y.ravel()], axis=1)
    patch = sc.SceneRenderer(reader, 0, centers, margin_nodes=0)
    scene = jnp.ones((3, 3))
    assert bool(patch.render_raster(scene, x, y).accepted)
    moved_raster = patch.render_raster(scene, x + 1.2, y)
    assert not bool(moved_raster.accepted)
    assert int(moved_raster.reason_bits) == (
        Reason.INCOMPLETE_STENCIL | Reason.BOUND_UNKNOWN
    )
    dark = patch.render_raster(jnp.zeros((3, 3)), x + 1.2, y)
    assert bool(dark.accepted)
    # Between two sources that lie apart are nodes that neither of them gathered.
    ends = jnp.array([-1.2, 1.2])
    apart = sc.SceneRenderer(reader, 0, jnp.stack([ends, ends], axis=1), margin_nodes=0)
    assert bool(apart.render_raster(jnp.eye(2), ends, ends).accepted)
    assert not bool(apart.render_raster(jnp.ones((2, 2)), ends, ends).accepted)
    # Gather a raster crossing the permission boundary; only lit pixels matter.
    mixed_x = jnp.array([0.0, 3.0])
    mixed = sc.SceneRenderer.from_raster(reader, 0, mixed_x, y)
    padded = jnp.ones((3, 2)).at[:, 1].set(0.0)
    good = render_raster(mixed, padded, mixed_x, y)
    assert good.accepted and jnp.isfinite(good.intensity).all()
    assert not render_raster(mixed, padded.at[0, 1].set(1.0), mixed_x, y).accepted


@pytest.mark.medium(reason="admits and builds a float32 table, 5 s")
def test_float32_storage_renders_like_summed_reads(tone_full):
    """Fails if a float32 table is contracted in float32.

    A read contracts float32 coefficients in float64. The render must do the
    same: it then equals the summed reads to float64 rounding (1e-12 of the
    scene scale), where a float32 contraction differs by about 1e-6.
    """
    data = tone_full["data"]
    single = {
        **data,
        "intensity_nodes": data["intensity_nodes"].astype(jnp.float32),
        "mirror_checks": None,
    }
    reader, _ = make_prefiltered(single)
    x, y, flux, centers = scene_raster()
    renderer = sc.SceneRenderer(reader, 0, centers, margin_nodes=0)
    assert renderer.table.dtype == jnp.float32
    result = render_raster(renderer, flux, x, y)
    assert bool(result.accepted) and result.intensity.dtype == jnp.float64
    np.testing.assert_allclose(
        result.intensity,
        brute(reader, centers, flux.ravel()),
        rtol=0,
        atol=1e-12 * tone_full["norm"] * float(jnp.sum(flux)),
    )


def test_construction_refusals(tone_full):
    """Fails if a renderer is built on unreadable positions or past a budget."""
    reader, data = tone_full["reader"], tone_full["data"]
    *_, points = scene_raster()
    with pytest.raises(ValueError, match="finite, permitted and covered"):
        sc.SceneRenderer(reader, 0, points.at[0, 0].set(9.0))
    with pytest.raises(ValueError, match="product_index"):
        sc.SceneRenderer(reader, 1, points)
    with pytest.raises(ValueError, match="margin_nodes"):
        sc.SceneRenderer(reader, 0, points, margin_nodes=-1)
    with pytest.raises(ValueError, match="scale must"):
        sc.SceneRenderer(reader, 0, points, scale=np.nan)
    # The first row and column of a turned grid misplace its far corner by a pixel.
    grid = source_grid((-0.2, -0.2), (0.1, 0.1), (5, 5), reader.grid.source.frame)
    turned = replace(grid, basis=((0.08, -0.06), (0.06, 0.08)))
    with pytest.raises(ValueError, match="diagonal basis"):
        sc.SceneRenderer(reader, 0, points).render(jnp.ones(grid.shape), turned)
    # The same numbers in another unit, or for another wavelength, are other places.
    redder = replace(grid, frame=replace(grid.frame, reference_wavelength_nm=600.0))
    for other in (grid.to_arcsec(500.0), redder):
        with pytest.raises(ValueError, match="reader's frame"):
            sc.SceneRenderer(reader, 0, points).render(jnp.ones(grid.shape), other)
    raw = Interpolator(
        sc.admit_grid(**data).require(),
        data["domain"],
        sc.KernelProfile(),
        sc.Tiling(),
        data["memory"],
    )
    with pytest.raises(TypeError, match="PrefilteredReader"):
        sc.SceneRenderer(raw, 0, points)
    resident = reader.memory_estimate(1)["resident"]
    lean = eqx.tree_at(
        lambda r: r.memory,
        reader,
        sc.MemoryBudget(resident + 100, 10_000_000, 60_000_000, 400_000_000),
    )
    with pytest.raises(sc.MemoryLimit, match="scene table"):
        sc.SceneRenderer(lean, 0, points)
    # Room for the table and one read in all, but not for a wide raster beside them.
    total = reader.memory_estimate(1)["total"] + 100_000
    tight = eqx.tree_at(
        lambda r: r.memory,
        reader,
        sc.MemoryBudget(100_000_000, 10_000_000, 60_000_000, total),
    )
    wide = jnp.linspace(-1.0, 1.0, 1500)
    renderer = sc.SceneRenderer(tight, 0, points)
    with pytest.raises(sc.MemoryLimit, match="scene scratch"):
        renderer.render_raster(jnp.ones((1500, 1500)), wide, wide)


@pytest.mark.medium(reason="forward and reverse render derivatives")
def test_gradients_through_the_render(tone_quadrant):
    """Fails if flux or position gradients are wrong, or NaN on a refused render.

    Both signed zeros lie inside cells of the odd-tap reflected grid.
    Both AD modes must match central differences. A refused render
    returns NaN values but finite (zero) gradients, because refused lanes are
    evaluated at a safe substitute position.
    """
    reader = tone_quadrant["reader"]
    x, y = jnp.array([0.0, 0.71, -1.13]), jnp.array([-0.05, -0.0])
    flux = jnp.array([[1.0, 0.6, 1.7], [0.4, 1.2, 0.9]])
    centers = jnp.stack(jnp.meshgrid(x, y), axis=-1).reshape(-1, 2)
    renderer = sc.SceneRenderer(reader, 0, centers)
    weights = jax.random.uniform(jax.random.key(3), (6, 5))

    @eqx.filter_jit
    def score(x, y, amounts):
        return jnp.sum(weights * renderer.render_raster(amounts, x, y).intensity)

    # Balance rounding in the sum of 30 pixels against O(step**2) error.
    step, tol = 1e-6, 1e-5
    check_grads(
        score,
        (x, y, flux),
        order=1,
        modes=("fwd", "rev"),
        eps=step,
        rtol=tol,
        atol=tol,
    )
    gradient = jax.grad(score, argnums=(0, 1, 2))(x.at[0].set(7.0), y, flux)
    for g in gradient:
        np.testing.assert_array_equal(g, 0.0)


@pytest.mark.medium(reason="admits a float32 quadrant and renders it twice, 5 s")
def test_float32_table_accumulation(tone_quadrant, monkeypatch):
    """Fails if a float32 table is contracted in the wrong precision or block order.

    With binary64 accumulation the render equals the summed reads, which widen
    each coefficient exactly, to binary64 rounding; seven-column blocks and a
    two-column tail cover the 30-pixel detector. Accumulating in float32 departs
    from them by float32 rounding of the amplitudes and the sums only.
    """
    data = tone_quadrant["data"]
    narrow = {**data, "intensity_nodes": data["intensity_nodes"].astype(jnp.float32)}
    reader, _ = make_prefiltered(narrow)
    monkeypatch.setattr(scene_module, "CONTRACT_COLUMNS", 7)
    x, y, flux, centers = scene_raster()
    expected = brute(reader, centers, flux.ravel())
    scale = tone_quadrant["norm"] * float(jnp.sum(flux))
    wide = sc.SceneRenderer(reader, 0, centers)
    assert wide.table.dtype == jnp.float32
    result = wide.render_raster(flux, x, y)
    assert bool(result.accepted)
    np.testing.assert_allclose(result.intensity, expected, rtol=0, atol=1e-12 * scale)
    storage = sc.SceneRenderer(reader, 0, centers, accumulate="storage")
    result = storage.render_raster(flux, x, y)
    assert bool(result.accepted) and result.intensity.dtype == jnp.float64
    error = float(jnp.max(jnp.abs(result.intensity - expected))) / scale
    assert error <= 1e-6
    with pytest.raises(ValueError, match="accumulate"):
        sc.SceneRenderer(reader, 0, centers, accumulate="float32")


def test_explicit_float64_accumulation_matches_default(tone_full):
    """Both settings select the same float64 contraction, down to the last bit."""
    x, y, flux, centers = scene_raster()
    reader = tone_full["reader"]
    result = sc.SceneRenderer(reader, 0, centers).render_raster(flux, x, y)
    assert result.accepted and result.intensity.dtype == jnp.float64
    explicit = sc.SceneRenderer(reader, 0, centers, accumulate="float64").render_raster(
        flux, x, y
    )
    assert explicit.accepted and explicit.intensity.dtype == jnp.float64
    np.testing.assert_array_equal(explicit.intensity, result.intensity)
