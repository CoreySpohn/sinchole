"""Admission records and explicit refusal reasons."""

from dataclasses import dataclass
from enum import IntEnum, IntFlag
from typing import TYPE_CHECKING

from hwoutils.memory import MemoryLimit as _SizeLimit

if TYPE_CHECKING:
    import sinchole.grid


class Reason(IntFlag):
    """Version-one uint32 reason masks; multiple reasons can apply.

    The bits are numbered here, for the admission of a table and the reads of it. They
    are not those of ``hwoutils.status``, which has other reasons at the same numbers.
    Its functions refuse a member of this enum and the unsigned ``reason_bits`` of a
    read. Decode them with :func:`reason_names`.

    Attributes:
        LAYOUT_UNSUPPORTED: Source layout or numeric range is not supported.
        GRID_INCOMPLETE: Stored nodes do not fill the declared rectangle.
        GRID_DUPLICATE: Stored node indices repeat.
        GRID_NONUNIFORM: Source nodes are not a uniform axis-aligned lattice.
        DATA_INVALID: Samples or independent checks are invalid.
        METADATA_MISSING: Required declaration is absent.
        METADATA_CONFLICT: Declarations contradict each other.
        NORMALIZATION_UNSUPPORTED: Normalization reference is not supported.
        FRAME_UNSUPPORTED: Coordinate frame is not supported.
        UNKNOWN_BANDWIDTH: Support bandwidth is not declared.
        NYQUIST_FAIL: Sampling ratio is not below the Nyquist limit.
        KERNEL_MARGIN_FAIL: Sampling ratio exceeds the kernel profile margin.
        INCOMPLETE_STENCIL: A kernel stencil would leave the stored table.
        OUTSIDE_DOMAIN: Query lies outside the permitted domain.
        SYMMETRY_UNSUPPORTED: Declared symmetry is not supported.
        MEMORY_LIMIT: Static allocation plan exceeds the memory budget.
        NONFINITE_QUERY: Query coordinate is not finite.
        PRODUCT_UNAVAILABLE: Requested product is not available.
        BOUND_UNKNOWN: No error bound is known.
        FALLBACK_USED: A fallback evaluation path was used.
        EMPIRICAL_ONLY: Evidence is empirical rather than a bound.
        SYMMETRY_CHECK_FAILED: A symmetry check did not pass.
        SYMMETRY_CHECK_MISSING: A required symmetry check was not supplied.
        SYMMETRY_REFERENCE_INVALID: The symmetry check reference is invalid.
    """

    LAYOUT_UNSUPPORTED = 1 << 0
    GRID_INCOMPLETE = 1 << 1
    GRID_DUPLICATE = 1 << 2
    GRID_NONUNIFORM = 1 << 3
    DATA_INVALID = 1 << 4
    METADATA_MISSING = 1 << 5
    METADATA_CONFLICT = 1 << 6
    NORMALIZATION_UNSUPPORTED = 1 << 7
    FRAME_UNSUPPORTED = 1 << 8
    UNKNOWN_BANDWIDTH = 1 << 9
    NYQUIST_FAIL = 1 << 10
    KERNEL_MARGIN_FAIL = 1 << 11
    INCOMPLETE_STENCIL = 1 << 12
    OUTSIDE_DOMAIN = 1 << 13
    SYMMETRY_UNSUPPORTED = 1 << 14
    MEMORY_LIMIT = 1 << 16
    NONFINITE_QUERY = 1 << 17
    PRODUCT_UNAVAILABLE = 1 << 18
    BOUND_UNKNOWN = 1 << 19
    FALLBACK_USED = 1 << 22
    EMPIRICAL_ONLY = 1 << 23
    SYMMETRY_CHECK_FAILED = 1 << 24
    SYMMETRY_CHECK_MISSING = 1 << 25
    SYMMETRY_REFERENCE_INVALID = 1 << 26


class Status(IntEnum):
    """Read outcome categories, independent of reason masks.

    They are not status words of ``hwoutils.status``, where 0 means that a value is
    known. A refused read is 0 here. Ask ``ImageRead.accepted`` instead.

    Attributes:
        REFUSED: The read was refused.
        SAMPLING_ADMITTED: The read was admitted on sampling grounds.
        FALLBACK: The read used a fallback path.
    """

    REFUSED = 0
    SAMPLING_ADMITTED = 1
    FALLBACK = 3


def reason_names(bits):
    """Decode accumulated reason masks in stable bit order.

    Args:
        bits: Integer reason mask.

    Returns:
        Tuple of the names of the reasons set in the mask, in bit order.
    """
    return tuple(reason.name for reason in Reason if int(bits) & int(reason))


@dataclass(frozen=True)
class Receipt:
    """Opaque immutable host evidence; no resident image cube is retained.

    Allocation estimates include native staging and canonical reorder copies.
    Compiler workspace and externally owned tables are not measurable here.
    axis_exact records native-value flip identity independently of axis_relative,
    whose entries are NaN without a positive normal reference. An axis passes
    either by exact identity or by a defined relative residual within tolerance.
    provenance retains ordered (key, text) pairs verbatim and is never traced.
    kernel_design holds ordered (key, value) pairs for a prefiltered profile and
    is empty for the raw profile. Its tone errors are sampled maxima of the
    kernel's response to in-band tones on the declared band: design figures
    under the delivery's premises, not error bounds on a delivered image.

    Attributes:
        identity: Identity string of the admitted delivery.
        schema_version: Receipt schema identifier.
        profile_id: Identifier of the kernel profile.
        floor_rule: Name of the index floor rule.
        execution_profile: Identifier of the execution configuration.
        offset_dtype: Name of the precision the source offsets were stored in.
        offset_tolerance_xy: Per-axis offset tolerance (x, y), in source
            coordinate units.
        canonicalization_residual_xy: Per-axis worst residual between delivered
            and canonical coordinates (x, y), in source coordinate units.
        stored_bounds_xy: Bounds of the stored nodes along each axis.
        served_geometry: Description of the served geometry.
        premise_evidence: Recorded evidence for the physical premises.
        provenance_ids: Identifiers of the provenance records.
        allocation_estimate: Pairs of (name, size) for the estimated host
            allocations, in bytes.
        empirical_absolute: Absolute interior check residuals.
        empirical_local_peak: Relative interior check residuals; NaN without a
            positive peak reference.
        empirical_max_abs: Largest absolute interior residual; NaN if none.
        mirror_local_peak: Relative mirror check residuals.
        axis_relative: One relative residual per axis image, NaN without
            a normal positive reference in the sample dtype.
        axis_exact: Exact flip flags in product order, first the x=0 column
            then the y=0 row, counting the origin in both.
        provenance: Ordered (key, text) provenance pairs, kept verbatim.
        kernel_design: Ordered (key, value) design figures of a prefiltered
            profile; empty for the raw profile.
    """

    identity: str = ""
    schema_version: str = "sinchole-admission-1"
    profile_id: str = ""
    floor_rule: str = "exact_quotient_floor_v1"
    execution_profile: str = ""
    offset_dtype: str = ""
    offset_tolerance_xy: tuple[float, ...] = ()
    canonicalization_residual_xy: tuple[float, ...] = ()
    stored_bounds_xy: tuple = ()
    served_geometry: tuple = ()
    premise_evidence: tuple = ()
    provenance_ids: tuple[str, ...] = ()
    allocation_estimate: tuple[tuple[str, int], ...] = ()
    empirical_absolute: tuple[float, ...] = ()
    empirical_local_peak: tuple[float, ...] = ()
    empirical_max_abs: float = float("nan")
    mirror_local_peak: tuple[float, ...] = ()
    axis_relative: tuple[float, ...] = ()
    axis_exact: tuple[bool, ...] = ()
    provenance: tuple[tuple[str, str], ...] = ()
    kernel_design: tuple[tuple[str, int | float], ...] = ()


@dataclass(frozen=True)
class Admission:
    """Opaque host result; call require() for strict construction.

    Attributes:
        grid: Admitted sampled grid, or None when admission was refused.
        receipt: Evidence record of the admission.
        reason_bits: Integer reason mask; zero or informational when admitted.
    """

    grid: "sinchole.grid.SampledGrid | None"
    receipt: Receipt
    reason_bits: int

    @property
    def admitted(self):
        """Whether a complete admitted grid is available."""
        return self.grid is not None

    def require(self) -> "sinchole.grid.SampledGrid":
        """Return the grid, or raise an admission exception with this receipt.

        Returns:
            The admitted sampled grid.
        """
        if self.grid is None:
            exception = AdmissionRefused
            if self.reason_bits & Reason.MEMORY_LIMIT:
                exception = MemoryLimit
            raise exception(self)
        return self.grid


class AdmissionRefused(ValueError):
    """Host construction refused, carrying its admission receipt and reasons."""

    def __init__(self, admission):
        """Attach an Admission or a standalone static resource failure.

        Args:
            admission: Refused Admission or a standalone message. Only a
                MemoryLimit supplies a reason bit without an admission.
        """
        if isinstance(admission, Admission):
            self.admission = admission
            self.receipt = admission.receipt
            self.reason_bits = admission.reason_bits
            message = ", ".join(reason_names(admission.reason_bits))
        else:
            self.admission = None
            self.receipt = None
            self.reason_bits = (
                int(Reason.MEMORY_LIMIT) if isinstance(self, MemoryLimit) else 0
            )
            message = str(admission)
        super().__init__(message)


class MemoryLimit(AdmissionRefused, _SizeLimit):
    """The requested static allocation plan exceeds the supplied budget.

    Also a ``hwoutils.memory.MemoryLimit``, so one ``except`` serves every
    library's size refusal.
    """


class ReadRefused(ValueError):
    """Eager read failure containing flattened query indices and diagnostics."""

    def __init__(self, indices, statuses, reasons):
        """Attach per-query diagnostics without retaining images.

        Args:
            indices: Flattened indices of the refused queries.
            statuses: Read status of each refused query.
            reasons: Reason mask of each refused query.
        """
        self.indices = tuple(indices)
        self.statuses = tuple(statuses)
        self.reasons = tuple(reasons)
        super().__init__(
            f"Refused queries {self.indices}: statuses={self.statuses}, "
            f"reasons={tuple(reason_names(r) for r in reasons)}"
        )
