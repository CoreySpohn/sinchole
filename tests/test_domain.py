"""Signed geometric permission boundaries independent of interpolation coverage."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import sinchole as sc
from sinchole.evidence import Reason
from sinchole.geometry import source_grid, spacing_xy


@pytest.mark.parametrize(
    "kind,boundary",
    [
        ("box", "closed"),
        ("box", "lower_closed_upper_open"),
        ("annulus", "closed"),
        ("annulus", "lower_closed_upper_open"),
    ],
)
def test_permission_boundaries(kind, boundary):
    """Fails on expanded bounds, unsigned folding or annulus-box substitution."""
    domain = sc.Domain(
        kind,
        boundary,
        jnp.array([[-2.0, -1.0], [1.0, 2.0]]) if kind == "box" else jnp.zeros((2, 2)),
        jnp.array([1.0, 2.0]) if kind == "annulus" else jnp.zeros(2),
    )
    if kind == "box":
        queries = jnp.array(
            [
                [-2.0, -1.0],
                [1.0, 0.0],
                [np.nextafter(1.0, -np.inf, dtype=np.float32), 0.0],
                [np.nextafter(-2.0, -np.inf, dtype=np.float32), 0.0],
                [0.0, 2.0],
            ]
        )
        expected = [True, boundary == "closed", True, False, boundary == "closed"]
    else:
        queries = jnp.array(
            [
                [1.0, 0.0],
                [-2.0, 0.0],
                [np.nextafter(2.0, np.inf, dtype=np.float32), 0.0],
                [0.0, 0.0],
                [1.5, 1.5],
                [0.0, -1.5],
            ]
        )
        expected = [True, boundary == "closed", False, False, False, True]
    np.testing.assert_array_equal(
        eqx.filter_jit(jax.vmap(lambda d, q: d.contains(q), in_axes=(None, 0)))(
            domain, queries
        ),
        expected,
    )
    wide = np.asarray(queries, np.float64)
    for same in (wide, jnp.asarray(wide), queries.astype(jnp.float32)):
        np.testing.assert_array_equal(domain.contains(same), expected)


@pytest.mark.parametrize("kind", ["box", "annulus"])
def test_an_override_only_narrows_what_is_served(kind, full_delivery):
    """Fails if a user can widen the served range, at either end of it.

    A check has to lie in that range too, and where all its images are.
    """

    def between(low, high, boundary="closed"):
        if kind == "box":
            return sc.Domain("box", boundary, [[low, low], [high, high]], [0, 0])
        return sc.Domain("annulus", boundary, np.zeros((2, 2)), [low, high])

    served, narrow = between(0.5, 0.9), between(0.6, 0.8)
    assert sc.restrict_domain(served, narrow) is narrow
    assert sc.restrict_domain(served) is sc.restrict_domain(None, served) is served
    for wide in (between(0.4, 0.8), between(0.6, 1.0)):
        with pytest.raises(ValueError, match="cannot expand"):
            sc.restrict_domain(served, wide)
    with pytest.raises(ValueError, match="geometry and boundary"):
        sc.restrict_domain(served, between(0.6, 0.8, "lower_closed_upper_open"))

    lattice = full_delivery["declared_lattice"]
    sc.validate_check_positions([[0.6, 0.6]], served, lattice, False)
    for places, where in (([[0.6, 0.6], [0.1, 0.1]], "served"), ([[4, 4]], "stencil")):
        domain = served if where == "served" else None
        with pytest.raises(ValueError, match=f"outside {where}"):
            sc.validate_check_positions(places, domain, lattice, False)


def test_subnormal_host_rejection(full_delivery):
    """Fails if denormal hardware modes decide metadata admission."""
    subnormal = np.nextafter(0.0, 1.0, dtype=np.float64)
    with pytest.raises(ValueError):
        sc.Domain(
            "box", "closed", np.array([[subnormal, 0.0], [1.0, 1.0]]), jnp.zeros(2)
        )
    grid = full_delivery["declared_lattice"]
    data = dict(
        full_delivery,
        declared_lattice=source_grid(
            [subnormal, 0.0], spacing_xy(grid), grid.shape, grid.frame
        ),
    )
    assert sc.admit_grid(**data).reason_bits & Reason.GRID_NONUNIFORM


def test_annular_boundary_uses_the_represented_position():
    """Resolve an outer radius between rounded and exact squared distances."""
    point = np.array([1.0, 2.0**-13], dtype=np.float32)
    exact = np.sum(point.astype(np.float64) ** 2)
    domain = sc.Domain(
        "annulus", "closed", np.zeros((2, 2)), [0.0, np.sqrt(exact - 2.0**-28)]
    )
    assert not bool(eqx.filter_jit(domain.contains)(jnp.asarray(point)))


@pytest.mark.parametrize("boundary", ["closed", "lower_closed_upper_open"])
def test_annular_sum_rounds_to_binary64(boundary, precision):
    """A squared minor axis below half a binary64 ulp ties at the outer edge."""
    domain = sc.Domain("annulus", boundary, np.zeros((2, 2)), [0.0, 1.0])
    points = np.array([[1, 2.0**-30], [1, 2.0**-26], [1, 0]], dtype=precision)
    expected = [boundary == "closed", False, boundary == "closed"]
    np.testing.assert_array_equal(domain._contains_host(points), expected)
    for contains in (domain.contains, eqx.filter_jit(domain.contains)):
        assert [bool(contains(jnp.asarray(q))) for q in points] == expected


@pytest.mark.parametrize("kind", ["annulus", "box"])
def test_runtime_domain_uses_represented_position(kind, precision):
    """Fails if the traced decision narrows an outside point onto the boundary."""
    domain = sc.Domain(
        kind,
        "closed",
        [[-1, -1], [1, 1]] if kind == "box" else np.zeros((2, 2)),
        [0, 1] if kind == "annulus" else [0, 0],
    )
    # In 32 bits, whatever the lane: 0.1 lies between two numbers.
    sizes = [[-0.1, -0.1], [0.1, 0.1]] if kind == "box" else np.zeros((2, 2))
    small = sc.Domain(kind, "closed", sizes, [0, 0.1] if kind == "annulus" else [0, 0])
    above = np.float32(0.1)
    for value, inside in ((above, False), (np.nextafter(above, np.float32(0)), True)):
        assert bool(small.contains(jnp.array([value, 0], jnp.float32))) is inside
    point = np.array([np.nextafter(1.0, np.inf), 0.0])
    assert not domain.contains(point)
    for runtime in (domain.contains, eqx.filter_jit(domain.contains)):
        assert bool(runtime(jnp.asarray(point, dtype=precision))) == (
            precision == np.float32
        )


def test_annular_edges_match_host_under_transforms():
    """Fails if fused squares and addition change a decision at either radius."""
    radii = np.array([0.9, 3.7])
    domain = sc.Domain("annulus", "closed", np.zeros((2, 2)), radii)
    angles = np.random.default_rng(0).uniform(0, 2 * np.pi, 2000)
    points = np.repeat(radii, 1000)[:, None] * np.column_stack(
        (np.cos(angles), np.sin(angles))
    )
    expected = domain.contains(points)
    queries = jnp.asarray(points)
    for contains in (
        domain.contains,
        eqx.filter_jit(domain.contains),
        eqx.filter_jit(jax.vmap(domain.contains)),
        eqx.filter_jit(lambda q: jax.lax.map(domain.contains, q)),
    ):
        np.testing.assert_array_equal(contains(queries), expected)
