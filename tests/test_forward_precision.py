"""Verify that prepared reads follow their array precision under x64."""

from dataclasses import replace

import jax.numpy as jnp
import numpy as np
import pytest
from conftest import delivery, make_prefiltered, make_reader, tone_delivery
from hwoutils.leaves import canonical
from hwoutils.testing import assert_precision_closed, precision_pair, ulps

from sinchole import Domain, SceneRenderer
from sinchole.geometry import origin_xy, spacing_xy
from sinchole.kernel import read_stencil
from sinchole.reader import read_batch

pytestmark = pytest.mark.float64_only(reason="Trace float32 models with x64 available")


@pytest.fixture(scope="module", params=["raw", "prefiltered"])
def sinc_reader(request):
    """Build readers over the existing analytic sinc test tables."""
    if request.param == "raw":
        return make_reader(delivery())
    data, _, _ = tone_delivery()
    reader, _ = make_prefiltered(data)
    return reader


def _kernel_stencil(reader, query, _products):
    grid = reader.grid.source
    beta, scale = reader._design()
    return read_stencil(
        reader.profile,
        query[0],
        origin_xy(grid),
        spacing_xy(grid),
        beta=beta,
        scale=scale,
    )


@pytest.mark.parametrize(
    "read",
    [
        lambda r, q, p: r.read(q[0], p[0]),
        read_batch,
        lambda r, q, p: read_batch(r, q[:0], p[:0]),
        lambda r, q, p: r.stencil(q[0]),
        _kernel_stencil,
    ],
    ids=["scalar", "batch", "empty", "stencil", "kernel-stencil"],
)
def test_sinc_read_closure(sinc_reader, read):
    """Allow for 32 taps on each of two axes plus kernel evaluation.

    Use 128 peak-scaled epsilons for the two 32-term sums, local phase
    arithmetic and the sinc or Kaiser-Bessel weights. The two queries are
    away from stencil boundaries, and both readers contract admitted samples.
    """
    query = jnp.array([[0.0625, 0.09375], [0.15625, -0.09375]])
    args = (sinc_reader, query, jnp.zeros(2, dtype=jnp.int32))
    assert_precision_closed(read, *canonical(args, precision="float32"))

    def values(*args):
        result = read(*args)
        if hasattr(result, "intensity"):
            return result.intensity, result.accepted
        return result.nodes, result.weights, result.valid

    precision_pair(values, args, bound=float(ulps(128, np.float32(1))))


@pytest.fixture(scope="module")
def sinc_scene():
    """Use a raster whose four nonzero cells share a small coefficient box."""
    data, _, _ = tone_delivery()
    reader, _ = make_prefiltered(data)
    x = np.array([-0.09375, 0.09375])
    y = np.array([-0.0625, 0.0625])
    return SceneRenderer.from_raster(reader, 0, x, y)


@pytest.mark.parametrize("method", ["render_points", "render_raster", "render"])
def test_sinc_scene_closure(sinc_scene, method):
    """Allow 128 peak-scaled epsilons for spread, contraction and image summation.

    Four sources put at most four contributions into each amplitude and a
    seven-tap stencil per axis bounds the number of terms per source.
    """
    x = jnp.array([-0.09375, 0.09375])
    y = jnp.array([-0.0625, 0.0625])
    flux = jnp.array([[1.0, 0.5], [0.25, 0.125]])
    grid = replace(
        sinc_scene.reader.grid.source,
        shape=(2, 2),
        center_x=0.5,
        center_y=0.5,
        basis=((0.1875, 0.0), (0.0, 0.125)),
    )

    def read(scene, flux, x, y):
        if method == "render_points":
            points = jnp.stack(jnp.meshgrid(x, y), axis=-1).reshape(-1, 2)
            return scene.render_points(points, flux.ravel())
        if method == "render_raster":
            return scene.render_raster(flux, x, y)
        return scene.render(flux, grid)

    def values(*args):
        result = read(*args)
        return (
            (result.intensity, result.accepted)
            if hasattr(result, "intensity")
            else result
        )

    args = (sinc_scene, flux, x, y)
    assert_precision_closed(read, *canonical(args, precision="float32"))
    precision_pair(values, args, bound=float(ulps(128, np.float32(1))))


def test_annulus_membership_closure():
    """Require exact membership for ordinary, boundary and rejected queries."""
    domain = Domain("annulus", "closed", ((0, 0), (0, 0)), (0.25, 1.0))
    points = jnp.array([[0.0, 0.0], [0.25, 0.0], [0.5, -0.25], [0, 1.25]])
    assert_precision_closed(domain.contains, points.astype(jnp.float32))
    precision_pair(domain.contains, (points,), bound=0)
