"""Photon accounting in the documentation example."""

import numpy as np
from toy_coronagraph import ToyCoronagraph, products_for


def test_open_pupil_returns_one_photon():
    """Fails if peak-normalized samples are treated as photon densities.

    With both stops open, a full Fourier period at unit spacing collects
    all the light. The tolerance allows roundoff in the two transforms.
    """
    toy = ToyCoronagraph(n_pupil=8, n_pix=8, pixscale_lod=1, occulter_lod=0, lyot=1)
    norm = products_for(toy).normalization
    assert norm.reference == "unocculted_peak"
    density = toy.psf([0, 0]) * np.asarray(norm.photon_conversion)[0]
    np.testing.assert_allclose(density.sum(), 1, rtol=0, atol=32 * np.finfo(float).eps)
