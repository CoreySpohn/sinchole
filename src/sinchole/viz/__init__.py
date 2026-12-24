"""Stateless views of sinchole types and arrays, built on eyepiece.

Install ``sinchole[viz]`` to use the lazily exported plotting functions.
Importing this package does not load eyepiece or activate a style. Each
function accepts one ``ax`` (never an axes array) and returns a PlotResult.
"""

from hwoutils.lazy import lazy_names

_LAZY = {
    "plot_kernel": "kernel",
    "plot_stencil": "kernel",
    "plot_stencil_2d": "stencil2d",
    "plot_spacing_rule": "rule",
    "plot_coverage": "coverage",
    "plot_read": "images",
    "plot_residual": "images",
    "plot_check_residuals": "checks",
    "plot_band_spectrum": "spectra",
}

__all__ = sorted(_LAZY)
__getattr__, __dir__ = lazy_names(__name__, _LAZY, needs="eyepiece")
