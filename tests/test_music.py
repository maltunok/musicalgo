import numpy as np
import pytest

from music_doa import (
    bartlett_spectrum, crb_stochastic, esprit, estimate_num_sources, find_doas,
    music_spectrum, root_music, sample_covariance, simulate_snapshots,
    spatial_smoothing, steering_vector,
)

SCAN = np.arange(-90, 90.01, 0.05)


def test_broadside_steering_is_all_ones():
    assert np.allclose(steering_vector(0.0, 8), np.ones(8))


def test_steering_shape_and_unit_modulus():
    A = steering_vector([-30, 0, 45], 6)
    assert A.shape == (6, 3)
    assert np.allclose(np.abs(A), 1)


def test_covariance_is_hermitian():
    X, *_ = simulate_snapshots(8, [10], 100, rng=0)
    R = sample_covariance(X)
    assert np.allclose(R, R.conj().T)


@pytest.mark.parametrize("method", ["mdl", "aic"])
def test_source_count(method):
    X, *_ = simulate_snapshots(8, [-20, 5, 40], 500, snr_db=10, rng=1)
    assert estimate_num_sources(sample_covariance(X), 500, method) == 3


def test_music_resolves_two_close_sources():
    truth = [10, 16]
    X, *_ = simulate_snapshots(8, truth, 500, snr_db=20, rng=2)
    R = sample_covariance(X)
    est = find_doas(music_spectrum(R, 2, SCAN), SCAN, 2)
    assert est.size == 2 and np.allclose(est, truth, atol=0.5)
    # the conventional beamformer cannot separate them with 8 elements
    assert find_doas(bartlett_spectrum(R, SCAN), SCAN, 2).size < 2 or \
        not np.allclose(find_doas(bartlett_spectrum(R, SCAN), SCAN, 2), truth, atol=1)


def test_root_music_matches_truth():
    truth = [-35, 0, 22]
    X, *_ = simulate_snapshots(10, truth, 1000, snr_db=15, rng=3)
    est = root_music(sample_covariance(X), 3)
    assert np.allclose(est, truth, atol=0.3)


@pytest.mark.parametrize("method", ["tls", "ls"])
def test_esprit_matches_truth(method):
    truth = [-35, 0, 22]
    X, *_ = simulate_snapshots(10, truth, 1000, snr_db=15, rng=3)
    est = esprit(sample_covariance(X), 3, method=method)
    assert est.size == 3 and np.allclose(est, truth, atol=0.3)


def test_esprit_respects_element_spacing():
    truth = [-12, 8]
    X, *_ = simulate_snapshots(8, truth, 1000, snr_db=20, d=0.25, rng=5)
    assert np.allclose(esprit(sample_covariance(X), 2, d=0.25), truth, atol=0.3)


def test_esprit_with_spatial_smoothing_handles_coherent_sources():
    truth = [-10, 20]
    X, *_ = simulate_snapshots(10, truth, 1000, snr_db=20, coherent=True, rng=4)
    Rs = spatial_smoothing(sample_covariance(X), L=7)
    assert np.allclose(esprit(Rs, 2), truth, atol=0.5)


def test_esprit_rejects_unknown_method():
    with pytest.raises(ValueError):
        esprit(np.eye(4), 1, method="foo")


def test_spatial_smoothing_fixes_coherent_sources():
    truth = [-10, 20]
    X, *_ = simulate_snapshots(10, truth, 1000, snr_db=20, coherent=True, rng=4)
    Rs = spatial_smoothing(sample_covariance(X), L=7)
    est = find_doas(music_spectrum(Rs, 2, SCAN), SCAN, 2)
    assert np.allclose(est, truth, atol=0.5)


def test_crb_decreases_with_snr_and_snapshots():
    a = crb_stochastic([0], 8, 100, 0)
    assert crb_stochastic([0], 8, 100, 10) < a
    assert crb_stochastic([0], 8, 1000, 0) < a
