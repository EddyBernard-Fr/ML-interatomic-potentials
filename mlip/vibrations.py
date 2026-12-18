"""Mass weighting of a Cartesian Hessian (harmonic vibrations of a diatomic).

Units: Hessian in eV / angstrom**2, masses in atomic mass units (u), so the
mass-weighted Hessian is in eV / (angstrom**2 u). Its eigenvalues are
``omega**2`` in these units (no conversion to rad/s is done here).
"""

from __future__ import annotations

import numpy as np

__all__ = ["mass_weighted_hessian"]


def _as_real_float(value, name):
    """Return ``value`` as a float64 array; only real integers/floats are allowed."""
    arr = np.asarray(value)
    if not (np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.floating)):
        raise ValueError(f"{name} must contain real integers or floats, got dtype {arr.dtype}")
    return arr.astype(np.float64, copy=False)


def mass_weighted_hessian(hessian, masses):
    """Return ``D = M**(-1/2) H M**(-1/2)`` for a two-nucleus system.

    Parameters
    ----------
    hessian : array_like of shape (6, 6)
        Real, finite, symmetric Cartesian Hessian in eV / angstrom**2, in the
        order ``(x1, y1, z1, x2, y2, z2)``. Symmetry is checked with an
        absolute tolerance of ``1e-12 * max(1, max|H|)``.
    masses : array_like of shape (2,)
        Nuclear masses ``(m1, m2)`` in u: real, finite and strictly positive.
        ``M = diag(m1 I3, m2 I3)``.

    Returns
    -------
    numpy.ndarray of shape (6, 6)
        The symmetric matrix ``D`` in eV / (angstrom**2 u), float64. Its
        eigenpairs ``D w = omega**2 w`` give the harmonic modes; Cartesian
        displacements are recovered with ``a = M**(-1/2) w``. The inputs are
        not modified.

    Raises
    ------
    ValueError
        If an input has the wrong shape, a non-real dtype or a non-finite
        value, if ``hessian`` is not symmetric, or if a mass is not strictly
        positive.
    """
    H = _as_real_float(hessian, "hessian")
    if H.shape != (6, 6):
        raise ValueError(f"hessian must have shape (6, 6), got {H.shape}")
    if not np.all(np.isfinite(H)):
        raise ValueError("hessian must contain only finite values")
    scale = max(1.0, float(np.max(np.abs(H))))
    if not np.allclose(H, H.T, rtol=0.0, atol=1e-12 * scale):
        raise ValueError("hessian must be symmetric")

    m = _as_real_float(masses, "masses")
    if m.shape != (2,):
        raise ValueError(f"masses must have shape (2,), got {m.shape}")
    if not np.all(np.isfinite(m)):
        raise ValueError("masses must be finite")
    if not np.all(m > 0.0):
        raise ValueError("masses must be strictly positive")

    inv_sqrt = 1.0 / np.sqrt(np.repeat(m, 3))
    D = H * np.outer(inv_sqrt, inv_sqrt)
    return 0.5 * (D + D.T)
