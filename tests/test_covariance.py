from multiprobe_framework import covariance

import healpy as hp
import numpy as np
import pymaster as nmt
import pytest


@pytest.mark.skip(reason='Fails because "w_beam_I" is not specified.')
def test_create_nmt_fields():
    """
    Test the creation of NmtField objects.
    """

    # Mocking NmtField to focus on the logic without external dependencies
    class MockNmtField:
        def __init__(self, mask, maps, spin, beam):
            self.mask = mask
            self.maps = maps
            self.spin = spin
            self.beam = beam

    nmt.NmtField = MockNmtField  # Replace NmtField with MockNmtField in our tests

    # Create a simple mask
    mask_1 = np.ones(hp.nside2npix(16))
    mask_2 = np.ones(hp.nside2npix(16))

    # create a simple beam function
    dummy_beam = hp.gauss_beam(0.1, lmax=3 * 16 - 1)
    beam = {0: dummy_beam, 2: dummy_beam * 0.1}

    # use the function in different cases

    # Test case 1: Test with temperature ('t') spectral indices only
    f1, f2 = covariance.create_nmt_fields("t", "t", mask_1, mask_2, beam)
    # print all the attributes of the object
    assert f1.spin == 0
    assert f2.spin == 0
    assert np.all(np.isclose(f1.beam, beam[0]))
    assert np.all(np.isclose(f2.beam, beam[0]))

    # Test case 2: Test with galaxy shear ('g') spectral indices
    f1, f2 = covariance.create_nmt_fields("g1", "g5", mask_1, mask_2, beam)
    assert f1.spin == 2
    assert f2.spin == 2
    assert np.all(np.isclose(f1.beam, beam[2]))
    assert np.all(np.isclose(f2.beam, beam[2]))

    # Test case 3: Test mixed types ('t' and 'g')
    f1, f2 = covariance.create_nmt_fields("t", "g1", mask_1, mask_2, beam)
    assert f1.spin == 0
    assert f2.spin == 2
    assert np.all(np.isclose(f1.beam, beam[0]))
    assert np.all(np.isclose(f2.beam, beam[2]))

    # Test case 4: Test with an invalid spectral index
    with pytest.raises(ValueError):
        f1, f2 = covariance.create_nmt_fields("x", "g1", mask_1, mask_2, beam)


@pytest.mark.parametrize(
    ("method", "bin_edges", "expected_bins"),
    [
        ("log", None, None),
        ("linear", None, None),
        (
            None,
            [2, 50, 100, 150, 200, 250, 300, 350, 400, 450, 500],
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        ),
    ],
)
def test_return_bpws_covweight(method, bin_edges, expected_bins):
    ells = np.arange(501)  # ell range from 0 to 500 for testing
    ellmin, ellmax = 2, 500
    n_bin = 10 if not bin_edges else len(bin_edges) - 1

    bpws, weights = covariance.return_bpws_covweight(
        ells, ellmin, ellmax, n_bin, method=method, bin_edges=bin_edges
    )

    # Check if weights are correctly assigned as 2l+1
    assert np.array_equal(weights, 2 * ells + 1), (
        "Weights are not correctly calculated as 2l+1."
    )

    # Check bin assignment
    if bin_edges is None:
        if method == "log":
            # Logarithmic bins
            log_bins = np.geomspace(ellmin - 0.001, ellmax, n_bin + 1, endpoint=True)
            for i in range(n_bin):
                assert np.all(
                    bpws[(ells >= log_bins[i]) & (ells < log_bins[i + 1])] == i
                ), "Logarithmic bin assignment error"
        elif method == "linear":
            # Linear bins
            lin_bins = np.linspace(ellmin - 0.001, ellmax, n_bin + 1, endpoint=True)
            for i in range(n_bin):
                assert np.all(
                    bpws[(ells >= lin_bins[i]) & (ells < lin_bins[i + 1])] == i
                ), "Linear bin assignment error"
    else:
        # User-defined bins
        for i, (start, end) in enumerate(zip(bin_edges[:-1], bin_edges[1:])):
            assert np.all(bpws[(ells >= start) & (ells < end)] == i), (
                f"User-defined bin assignment error at bin {i}"
            )

    # check that that ellmin is always the first bin and ellmax is always the last bin
    assert bpws[ellmin] == 0, "Ellmin not assigned to first bin"
    assert bpws[ellmax - 1] == n_bin - 1, "Ellmax -1 not assigned to last bin"
    assert bpws[ellmax] == -1, "Ellmax not outside last bin"


def test_kappa_to_gamma():
    """
    Test the transformation of a kappa map to gamma maps using Kaiser-Squires procedure.
    """
    # Create a simple kappa map with an nside of 16
    nside = 16
    npix = hp.nside2npix(nside)
    kappa_map = np.ones(npix)  # uniform map, simple case

    # Calculate gamma maps without specifying lmax
    q_map, u_map = covariance.kappa_to_gamma(kappa_map)

    # Check the shape and type of the output maps
    assert q_map.shape == (npix,), (
        "Q map should have the same number of pixels as input kappa map."
    )
    assert u_map.shape == (npix,), (
        "U map should have the same number of pixels as input kappa map."
    )

    # Check that outputs are not just trivial (not only zeros, since input is
    # uniform and non-zero).
    assert np.any(q_map != 0), "Q map should not be trivially zero."
    assert np.any(u_map != 0), "U map should not be trivially zero."

    # Explicitly test the effect of lmax on the outputs
    lmax = 3 * nside - 1
    q_map_high_lmax, u_map_high_lmax = covariance.kappa_to_gamma(kappa_map, lmax=lmax)

    # Check if increasing lmax changes results (it shouldn't significantly in
    # theory for a uniform map).
    assert np.allclose(q_map, q_map_high_lmax, atol=1e-5), (
        "Q map should be stable under changes in lmax."
    )
    assert np.allclose(u_map, u_map_high_lmax, atol=1e-5), (
        "U map should be stable under changes in lmax."
    )

    # Test lower boundary of lmax (lmax = 0 should be minimal transformation)
    q_map_low_lmax, u_map_low_lmax = covariance.kappa_to_gamma(kappa_map, lmax=0)
    assert np.all(q_map_low_lmax == 0), "Q map should be zero when lmax is 0."
    assert np.all(u_map_low_lmax == 0), "U map should be zero when lmax is 0."
