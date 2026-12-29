# sinchole

`sinchole` reads sampled intensity images with a raw, 32-tap-per-axis
Kaiser-sinc kernel in JAX and Equinox. It admits complete signed rectangles
or zero-anchored positive quadrants with declared and independently checked
two-axis detector reflection.

Admission verifies geometry, physical premises, declared bandwidth, sampling
margins and allocation estimates. It does **not** certify optical accuracy.
Reads retain the delivered units and signed excursions. Every `ImageRead`
sets `Reason.BOUND_UNKNOWN` in `reason_bits`. It carries no numerical
error bound. Independent check errors are empirical diagnostics.

Documentation: <https://sinchole.readthedocs.io>.

Install with `pip install sinchole`. Enable JAX x64 before creating arrays or
readers for the supported 64-bit workflow. Samples can stay in float32
storage while gathered pixels, weights and contractions use float64.

With x64 disabled, sinchole accepts reader construction and uses float32
for weights and contractions. This mode is outside the 64-bit accuracy
checks. A scene that explicitly requests `accumulate="float64"` raises
`hwoutils.PrecisionError` with a float32 reader. The reader applies no
weight, DC, flux or photon-unit normalization.

## Minimal example

Positions and node indices are ordered `(x, y)`, while an array shape
lists rows before columns. The source lattice describes planet positions,
and the detector grid describes pixels within each image.

This synthetic constant field supplies explicit physical declarations. Real
products must supply their own provenance and justified support extents.

```python
import jax
import jax.numpy as jnp
import sinchole as sc

jax.config.update("jax_enable_x64", True)

from optixstuff.grids import Frame, PixelGrid
from sinchole.geometry import origin_xy, spacing_xy

frame = Frame(500.0, 6.0, "circumscribed")
pixels = PixelGrid.regular((2, 2), 0.25, "lod", frame=frame)
products = sc.Products(
    pixels=pixels,
    normalization=sc.Normalization(
        "incident_photon", jnp.array([1.0]), jnp.array([jnp.nan]), (), "example-units"
    ),
    kind="monochromatic",
    wavelength_nm=jnp.array([500.0]),
    limits_nm=jnp.array([[500.0, 500.0]]),
    sampling_min_nm=jnp.array([500.0]),
    campaign_sampling_min_nm=jnp.array(jnp.nan),
    support_extent_xy=jnp.ones((1, 2)),
    support_evidence=jnp.array([1], dtype=jnp.int32),
    support_source_ids=("constant-field-support",),
    premises=sc.Premises(
        jnp.ones(6, dtype=bool),
        jnp.ones(6, dtype=jnp.int32),
        ("analytic-constant-field",) * 6,
    ),
    optical_id="example",
    spectral_weight_id="mono",
    identity="example-product",
)
lattice = sc.source_grid(
    jnp.array([-5.0, -5.0]),
    jnp.array([0.25, 0.25]),
    (41, 41),
    Frame(500.0, 6.0, "circumscribed"),
)
iy, ix = jnp.indices(lattice.shape, dtype=jnp.int32)
indices = jnp.stack((ix.ravel(), iy.ravel()), axis=1)
offsets = origin_xy(lattice) + indices * spacing_xy(lattice)
reflection = sc.Reflection(
    "none", jnp.array([False, False]), "", "", jnp.int32(0), "", jnp.array([False])
)
domain = sc.Domain("box", "closed", jnp.array([[-1.0, -1.0], [1.0, 1.0]]), jnp.zeros(2))
memory = sc.MemoryBudget(1_000_000, 1_000_000, 2_000_000, 4_000_000)
admission = sc.admit_grid(
    jnp.ones((1, 41 * 41, 2, 2)),
    offsets,
    declared_lattice=lattice,
    indices_xy=indices,
    products=products,
    reflection=reflection,
    domain=domain,
    memory=memory,
)
reader = sc.Interpolator(
    admission.require(),
    domain,
    sc.KernelProfile(),
    sc.Tiling(pixel_tile=4),
    memory,
)
result = sc.require_read(reader.read(jnp.array([0.13, -0.21]), jnp.int32(0)))
assert bool(result.accepted)
```

`Admission.require()` raises `AdmissionRefused` on rejection, with the receipt
and accumulated reasons attached. `MemoryLimit` also inherits from
`hwoutils.memory.MemoryLimit`. Compiled queries return per-query statuses
and NaN images on refusal; `require_read()` is an eager convenience that raises
`ReadRefused` with refused indices, statuses and reasons.

Use `MemoryBudget.for_table(resident_bytes, shape_yx)` for default ceilings
and `budget.check(estimates)` for an explicit check. For integrations that
map over queries, `reader.prepare(positions)` computes permission and local
taps before the map. Pass one element to `reader.read_prepared(query, index)`
on the same geometry. A change of lattice, domain, reflection, precision
or kernel requires fresh preparation.

`read_batch(reader, positions, product_indices)` accepts float32 or float64 `[Q,2]`
positions and int32 `[Q]` product indices. It maps serial chunks and retains
static metadata without batching it. Empty batches perform no interpolation.
`eqx.filter_jit` and outer `jax.vmap` are supported; outer mapped dimensions
require caller memory accounting. Re-admit modified samples before public
reuse so provenance and empirical evidence remain valid. Changing only
dynamic array values preserves the trace when shapes and dtypes stay fixed. A new admission with changed content or
provenance changes the static `receipt_id` and can trigger recompilation. Strings are
static metadata.

## Numerical contract

The profile combines `kaiser_w16_beta12_raw_v1` with
`exact_quotient_floor_v1`. For binary64 queries the reader flushes subnormals to zero. After one rounded subtraction `d = q - origin`, the signed
`fmod` remainder determines the exact-real quotient floor. The signed stencil is
`floor - 15` through `floor + 16`. Kernel phases use the reader precision.
All taps, including zero-weight endpoints, must be present. Permission is
checked at the original signed query. Within a few ulps of an annular edge,
rounding can put a query on either side. A raster recheck allows for this
rounding only where the full stencil is covered and its weighted taps are stored.

The supported metadata range is explicit: each positive lattice spacing and
nonzero origin component has magnitude in `[1e-6, 1e6]` (zero origins are
allowed); box limit magnitudes are at most `1e6`; annulus radii lie in
`[1e-6, 1e6]`, with zero allowed only for the inner radius. Admission refuses
out-of-range lattice metadata with `LAYOUT_UNSUPPORTED` and out-of-range domain
metadata with `METADATA_CONFLICT` because the declared permission region cannot
be represented by this numerical profile.

After query subnormal flushing, nonzero `q - origin` and `fmod` remainders are
normal: cancellation near a nonzero origin and remainders at or above the
minimum spacing have binary resolution at least `2**-73`; below the spacing,
the remainder is the normal difference itself. Permitted quotient magnitudes
are at most `2e12`, below `2**53`, so integer recovery and negative-side floor
correction are exact. Squares of supported radii and boundary-scale coordinates
neither underflow nor overflow. Tiny coordinate squares can round to zero but
cannot change the rounded comparison with these radius limits. Queries far
outside the lattice fail coverage before gathering. The floor algorithm itself
is unchanged and does not promise exact results outside the admitted range.

Safe-point selection tests coverage endpoints, box corners/centers and annulus
corner rays, side intersections and axis crossings using host membership
and the exact floor rule. The finite candidate list may refuse an unresolved
exotic intersection with `INCOMPLETE_STENCIL`; it never expands the domain.

Raw-profile quadrants require origin `(0,0)`, at least 17 nodes per axis, an axis-aligned
detector centered at `((nx-1)/2,(ny-1)/2)`, and a `MirrorCheckSet`. Mirror checks
contain signed coordinates, signed int32 node indices, independent images,
product indices and a provenance ID. Each product needs x-negative,
y-negative and both-negative counterparts. The library computes their
local-peak residuals and every stored-axis invariance check. The versioned
relative tolerance is `1e-6`; `Reflection.tolerance` may be stricter, but must
satisfy `0 < tolerance <= 1e-6`. A larger tolerance refuses with
`SYMMETRY_UNSUPPORTED` before comparison. Caller-provided
`check_passed` flags have no authority. Local peaks include pixel centers
within radius 1 in reference angular units. A stored-axis image whose source
lies farther than that from every pixel center (a halo node beyond the
detector) is measured against its own maximum instead. An axis discrepancy requires a reference at least as large
as the smallest normal value in the sample dtype. Otherwise the receipt
stores NaN in `axis_relative`. It records `axis_exact` independently. An axis image
passes if exactly invariant OR if its relative residual is within tolerance.
Full grids
require reflection kind `none` and no mirror checks.

Adapters may pass `offset_original_dtype=jnp.float32` when original float32
coordinates were converted to float64 angular units. The four-ULP allowance
uses `nextafter` in that original dtype at the converted scale; converted values
are preserved, and `Receipt.offset_dtype` records the original precision.
Omitting the keyword uses the supplied offset array's dtype. Adapters may also
pass `provenance=(("key", "full text"), ...)`: ordered pairs, including duplicate
keys, are retained verbatim in the host receipt and hashed into its identity.
This is a preservation channel, not validation of the supplied physical claims.

Memory budgets cover native resident samples, admission staging/reorder,
output leaves and estimated tiled scratch. Admission checks unique index pairs and sorts by linear
index, with no source-sized Python tuple/set storage.
The estimate allows for coordinate and index casts, residual arrays, linear
indices, occupancy, sorting, and canonical reorder. The upper estimate of
the source count is `resident_bytes // (4 * ny * nx)`, assuming one float32
product with `ny` detector rows and `nx` columns. Hashing and sample validation
use bounded blocks. Compiler workspace and whole-process peaks are outside
these estimates. The
library does no file I/O, spectral interpolation, fallback interpolation or
certificate evaluation.

### Prefiltered profile

`PrefilteredKernelProfile(taps=7)` (`kaiser_bessel_prefiltered_v1`) uses a
shorter stencil on grids that meet its sampling and coverage limits. Admission with
`profile=...` designs a minimum-norm least-squares filter for the declared
band, in binary64. Constructing a `PrefilteredReader` filters the samples once
along both source axes into coefficient images (admission builds them too,
but only to evaluate an independent `CheckSet`). A read then sums `taps` by
`taps` coefficient images with Kaiser-Bessel bump weights: 49 images for 7
taps where the raw profile sums 1024. The delivery always holds raw samples;
the tap count (5 to 10) is a load-time choice.

The profile requires sampling ratios of at most 0.64 (0.76 for the raw
profile), every tap at least 6 stored nodes inside each table end, and at
least 25 nodes per axis for 7 taps and 33 otherwise (13 and 17 for
quadrants).
`Receipt.kernel_design` records the tap count, filter half-width, halo, design
band, bump shape, sampled worst tone errors and sample gain (the largest
absolute weight sum a read puts on the samples of one axis). Those figures are
sampled maxima for the kernel, not error bounds: no read has one. The normalized weight approaches `1/(I0(beta) * scale)` from inside
the bump and is zero at the cutoff. The resulting step depends on the
coefficient values. The reader keeps the
coefficients in place of the samples (its `grid.stored` is
`"prefiltered_coefficients"`), so resident memory stays at one table.

`SceneRenderer(reader, product_index, source_xy_lod, margin_nodes=1,
accumulate=None)` renders a raster of sources as one contraction over the
coefficient images they touch, with `render_raster(scene, x_lod, y_lod)`. On a mirror-symmetric
grid it keeps one row per distinct pair of absolute node indices, then combines
four partial images with the appropriate detector flips. With x64 enabled,
the default contraction uses binary64 for either storage dtype. For the
same stencils and weights, the result agrees with the flux-weighted sum of
single reads to binary64 rounding.
With x64 disabled, the default uses storage precision. To require binary64,
pass `accumulate="float64"`. To contract a float32 table in float32 even
with x64 enabled, pass `accumulate="storage"`.

## License

MIT. See [LICENSE](LICENSE).
