"""
Direction-of-arrival (DOA) estimation with the MUSIC algorithm.

Everything here assumes a Uniform Linear Array (ULA) of ``M`` isotropic
elements, narrowband far-field sources, and angles measured from broadside
(0 deg = perpendicular to the array axis, positive towards element M-1).

Element spacing ``d`` is expressed in *wavelengths* (d = 0.5 -> lambda/2),
so the carrier frequency never appears explicitly.

Reference
---------
R. O. Schmidt, "Multiple emitter location and signal parameter estimation,"
IEEE Trans. Antennas Propag., vol. 34, no. 3, pp. 276-280, 1986.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

__all__ = [
    "steering_vector",
    "steering_derivative",
    "simulate_snapshots",
    "sample_covariance",
    "estimate_num_sources",
    "noise_subspace",
    "music_spectrum",
    "bartlett_spectrum",
    "find_doas",
    "root_music",
    "esprit",
    "spatial_smoothing",
    "crb_stochastic",
    "match_rmse",
]


# --------------------------------------------------------------------------
# 1. Array model
# --------------------------------------------------------------------------
def steering_vector(theta_deg, M: int, d: float = 0.5) -> np.ndarray:
    """ULA steering vector(s).

    a_m(theta) = exp(-j * 2*pi * d * m * sin(theta)),  m = 0 .. M-1

    Parameters
    ----------
    theta_deg : float or array_like, shape (K,)
        Arrival angle(s) in degrees.
    M : int
        Number of array elements.
    d : float
        Element spacing in wavelengths. Keep d <= 0.5 to avoid grating lobes.

    Returns
    -------
    A : ndarray, shape (M,) for a scalar angle, otherwise (M, K)
    """
    theta = np.deg2rad(np.atleast_1d(np.asarray(theta_deg, dtype=float)))
    m = np.arange(M)[:, None]                                  # (M, 1)
    A = np.exp(-2j * np.pi * d * m * np.sin(theta)[None, :])   # (M, K)
    return A[:, 0] if np.ndim(theta_deg) == 0 else A


def steering_derivative(theta_deg, M: int, d: float = 0.5) -> np.ndarray:
    """d a(theta) / d theta  (theta in *radians*), shape (M, K)."""
    theta = np.deg2rad(np.atleast_1d(np.asarray(theta_deg, dtype=float)))
    m = np.arange(M)[:, None]
    A = steering_vector(np.rad2deg(theta), M, d)
    return A * (-2j * np.pi * d * m * np.cos(theta)[None, :])


# --------------------------------------------------------------------------
# 2. Signal simulation
# --------------------------------------------------------------------------
def simulate_snapshots(
    M: int,
    doas_deg,
    N: int,
    snr_db=20.0,
    d: float = 0.5,
    coherent: bool = False,
    signals: np.ndarray | None = None,
    rng: np.random.Generator | int | None = None,
):
    """Generate array snapshots  X = A S + W.

    Parameters
    ----------
    M, N : number of elements, number of snapshots (time samples)
    doas_deg : array_like, shape (K,)
        True arrival angles in degrees.
    snr_db : float or array_like (K,)
        Per-source SNR at a single element, in dB. Noise power is fixed at 1.
    coherent : bool
        If True every source transmits the *same* waveform (multipath case).
    signals : ndarray (K, N), optional
        Your own baseband waveforms (e.g. a complex tone). They are rescaled to
        unit average power before the SNR is applied.
    rng : Generator, seed or None

    Returns
    -------
    X : ndarray (M, N)   received snapshots
    A : ndarray (M, K)   true steering matrix
    S : ndarray (K, N)   transmitted signals (after SNR scaling)
    """
    rng = np.random.default_rng(rng)
    doas = np.atleast_1d(np.asarray(doas_deg, dtype=float))
    K = doas.size
    A = steering_vector(doas, M, d)

    if signals is None:
        # circular complex Gaussian waveforms, unit power
        S = (rng.standard_normal((K, N)) + 1j * rng.standard_normal((K, N))) / np.sqrt(2)
        if coherent:
            S = np.repeat(S[:1], K, axis=0)
    else:
        S = np.asarray(signals, dtype=complex).reshape(K, N)
        S = S / np.sqrt(np.mean(np.abs(S) ** 2, axis=1, keepdims=True))

    amp = np.sqrt(10 ** (np.broadcast_to(np.asarray(snr_db, float), (K,)) / 10))
    S = S * amp[:, None]

    W = (rng.standard_normal((M, N)) + 1j * rng.standard_normal((M, N))) / np.sqrt(2)
    return A @ S + W, A, S


# --------------------------------------------------------------------------
# 3. Second-order statistics
# --------------------------------------------------------------------------
def sample_covariance(X: np.ndarray) -> np.ndarray:
    """R = X X^H / N.

    Note: np.cov(X) is *not* the same thing — it subtracts the mean of every
    row and divides by N-1. For zero-mean RF snapshots the difference is
    small, but X X^H / N is the textbook estimator MUSIC is built on.
    """
    return (X @ X.conj().T) / X.shape[1]


def _eigh_descending(R: np.ndarray):
    """Hermitian eigendecomposition, eigenvalues sorted large -> small."""
    w, V = np.linalg.eigh(R)          # eigh: real eigenvalues, orthonormal V
    idx = np.argsort(w)[::-1]
    return w[idx], V[:, idx]


def estimate_num_sources(R: np.ndarray, N: int, method: str = "mdl") -> int:
    """Estimate how many sources are present (Wax & Kailath, 1985).

    Instead of a hand-tuned eigenvalue threshold, compare — for every
    candidate k — how "equal" the M-k smallest eigenvalues are
    (ratio of geometric to arithmetic mean), plus a model-complexity penalty.

    method : "mdl" (consistent, recommended) or "aic" (tends to over-estimate)
    """
    lam, _ = _eigh_descending(R)
    lam = np.clip(lam.real, 1e-12, None)
    M = lam.size
    scores = []
    for k in range(M):
        tail = lam[k:]
        geo = np.exp(np.mean(np.log(tail)))
        ari = np.mean(tail)
        loglik = -N * (M - k) * np.log(geo / ari)
        free_params = k * (2 * M - k)
        if method.lower() == "mdl":
            scores.append(loglik + 0.5 * free_params * np.log(N))
        elif method.lower() == "aic":
            scores.append(2 * loglik + 2 * free_params)
        else:
            raise ValueError("method must be 'mdl' or 'aic'")
    return int(np.argmin(scores))


def noise_subspace(R: np.ndarray, K: int) -> np.ndarray:
    """Eigenvectors of the M-K smallest eigenvalues, shape (M, M-K)."""
    _, V = _eigh_descending(R)
    return V[:, K:]


# --------------------------------------------------------------------------
# 4. Spectral estimators
# --------------------------------------------------------------------------
def music_spectrum(R: np.ndarray, K: int, scan_deg, d: float = 0.5) -> np.ndarray:
    """MUSIC pseudo-spectrum  P(theta) = 1 / || E_n^H a(theta) ||^2.

    Steering vectors of the true DOAs are orthogonal to the noise subspace,
    so the denominator collapses towards 0 and P(theta) spikes there.
    Fully vectorised: one matrix product for the whole scan grid.
    """
    M = R.shape[0]
    En = noise_subspace(R, K)                          # (M, M-K)
    A = steering_vector(np.asarray(scan_deg), M, d)    # (M, G)
    denom = np.sum(np.abs(En.conj().T @ A) ** 2, axis=0)
    return 1.0 / np.maximum(denom, 1e-15)


def bartlett_spectrum(R: np.ndarray, scan_deg, d: float = 0.5) -> np.ndarray:
    """Conventional (delay-and-sum) beamformer  P(theta) = a^H R a / M^2."""
    M = R.shape[0]
    A = steering_vector(np.asarray(scan_deg), M, d)
    return np.real(np.sum(A.conj() * (R @ A), axis=0)) / M**2


def find_doas(spectrum: np.ndarray, scan_deg, K: int) -> np.ndarray:
    """Return the K highest local maxima of a spatial spectrum, sorted by angle.

    If the spectrum has fewer than K peaks (sources not resolved), fewer
    angles are returned — that is information, not an error.
    """
    scan = np.asarray(scan_deg)
    peaks, _ = find_peaks(spectrum)
    if peaks.size == 0:
        return np.array([])
    best = peaks[np.argsort(spectrum[peaks])[::-1][:K]]
    return np.sort(scan[best])


def root_music(R: np.ndarray, K: int, d: float = 0.5) -> np.ndarray:
    """Root-MUSIC: grid-free DOA estimates for a ULA.

    With z = exp(-j 2 pi d sin(theta)), the MUSIC denominator
    a^H E_n E_n^H a becomes a polynomial in z whose coefficients are the
    diagonal sums of C = E_n E_n^H. Its K roots inside — and closest to —
    the unit circle give the DOAs directly, with no scanning grid.
    """
    M = R.shape[0]
    En = noise_subspace(R, K)
    C = En @ En.conj().T
    coeffs = np.array([np.trace(C, offset=k) for k in range(M - 1, -M, -1)])
    roots = np.roots(coeffs)
    roots = roots[np.abs(roots) < 1.0]                      # one of each mirror pair
    roots = roots[np.argsort(np.abs(np.abs(roots) - 1.0))][:K]
    sin_theta = -np.angle(roots) / (2 * np.pi * d)
    return np.sort(np.rad2deg(np.arcsin(np.clip(sin_theta, -1, 1))))


def esprit(R: np.ndarray, K: int, d: float = 0.5, method: str = "tls") -> np.ndarray:
    """ESPRIT: grid-free DOA estimates from the array's shift invariance (Roy & Kailath, 1989).

    A ULA contains two identical, overlapping sub-arrays: elements 0..M-2 and
    1..M-1. Their steering matrices differ only by a per-source phase shift,
    A2 = A1 Phi with Phi = diag(z_k), z_k = exp(-j 2 pi d sin(theta_k)).
    The signal subspace E_s (K largest eigenvectors) spans the same space as A,
    so E_s2 = E_s1 Psi, and the eigenvalues of Psi are exactly the z_k.
    MUSIC works with the noise subspace. ESPRIT uses the signal subspace and
    needs neither a scan grid nor polynomial rooting: one K x K eigenproblem.

    method : "tls" (total least squares, recommended) or "ls" (least squares)
    """
    _, V = _eigh_descending(R)
    Es = V[:, :K]                                   # signal subspace (M, K)
    E1, E2 = Es[:-1], Es[1:]                        # the two shifted sub-arrays
    if method.lower() == "ls":
        Psi = np.linalg.lstsq(E1, E2, rcond=None)[0]
    elif method.lower() == "tls":
        E12 = np.hstack([E1, E2])
        _, W = _eigh_descending(E12.conj().T @ E12)  # (2K, 2K)
        Psi = -W[:K, K:] @ np.linalg.inv(W[K:, K:])
    else:
        raise ValueError("method must be 'tls' or 'ls'")
    z = np.linalg.eigvals(Psi)
    sin_theta = -np.angle(z) / (2 * np.pi * d)
    return np.sort(np.rad2deg(np.arcsin(np.clip(sin_theta, -1, 1))))


# --------------------------------------------------------------------------
# 5. Coherent sources
# --------------------------------------------------------------------------
def spatial_smoothing(R: np.ndarray, L: int, forward_backward: bool = True) -> np.ndarray:
    """Forward(-backward) spatial smoothing (Shan, Wax & Kailath, 1985).

    Coherent sources (e.g. multipath) make the source covariance rank-1, so
    the signal subspace collapses and MUSIC fails. Averaging the covariance
    of the P = M-L+1 overlapping sub-arrays of length L restores the rank.
    Returns an (L, L) matrix: the effective array is now L elements long.
    Forward-only smoothing can decorrelate up to P sources; adding the
    backward pass roughly doubles that.
    """
    M = R.shape[0]
    if not 1 < L <= M:
        raise ValueError("sub-array length L must satisfy 1 < L <= M")
    P = M - L + 1
    Rf = sum(R[i:i + L, i:i + L] for i in range(P)) / P
    if not forward_backward:
        return Rf
    J = np.eye(L)[::-1]
    return 0.5 * (Rf + J @ Rf.conj() @ J)


# --------------------------------------------------------------------------
# 6. Performance bound
# --------------------------------------------------------------------------
def crb_stochastic(doas_deg, M: int, N: int, snr_db, d: float = 0.5) -> np.ndarray:
    """Stochastic Cramér-Rao bound for uncorrelated sources (Stoica & Nehorai, 1990).

    CRB(theta) = (sigma^2 / 2N) * { Re[ (D^H P_A_perp D) ⊙ (P A^H R^-1 A P)^T ] }^-1

    Returns the per-source bound on the standard deviation, in degrees.
    """
    doas = np.atleast_1d(np.asarray(doas_deg, float))
    K = doas.size
    A = steering_vector(doas, M, d)
    D = steering_derivative(doas, M, d)
    P = np.diag(10 ** (np.broadcast_to(np.asarray(snr_db, float), (K,)) / 10))
    sigma2 = 1.0
    R = A @ P @ A.conj().T + sigma2 * np.eye(M)
    PA_perp = np.eye(M) - A @ np.linalg.pinv(A)
    H = (D.conj().T @ PA_perp @ D) * (P @ A.conj().T @ np.linalg.solve(R, A) @ P).T
    crb_rad2 = sigma2 / (2 * N) * np.linalg.inv(np.real(H))
    return np.rad2deg(np.sqrt(np.diag(crb_rad2)))


def match_rmse(estimates, truth, miss_penalty_deg: float = 90.0) -> float:
    """RMSE between estimates and truth after sorting.

    If the estimator returned fewer angles than there are sources (failed to
    resolve them), each missing source counts as an error of
    ``miss_penalty_deg`` so failures stay visible in Monte-Carlo curves.
    """
    est = np.sort(np.asarray(estimates, float))
    tru = np.sort(np.asarray(truth, float))
    if est.size < tru.size:
        err = np.full(tru.size, miss_penalty_deg)
        # match what we have to the nearest truths
        for e in est:
            i = np.argmin(np.abs(tru - e))
            err[i] = min(err[i], abs(tru[i] - e))
        return float(np.sqrt(np.mean(err ** 2)))
    return float(np.sqrt(np.mean((est[: tru.size] - tru) ** 2)))
