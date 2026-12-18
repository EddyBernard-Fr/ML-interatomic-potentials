"""Analytical Morse potential, used as a reference for diatomic molecules.

Conventions
-----------
* Distances are in angstrom (Angstrom).
* Energies are in eV, with the zero of energy at dissociation:
  ``V(r) -> 0`` when ``r -> +infinity`` and ``V(r_e) = -D_e``.
* Forces are in eV / Angstrom.
* Cartesian geometries are arrays of shape (2, 3): one row per nucleus,
  columns (x, y, z), in angstrom. The bond points from nucleus 1 to nucleus 2.

The Morse potential is

    V(r) = D_e * (1 - u)**2 - D_e,    u = exp(-a * (r - r_e)).
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "morse_energy",
    "morse_radial_force",
    "morse_energy_and_forces",
    "morse_hessian",
]


def _check_parameter(value, name):
    """Return ``value`` as a float after checking it is a finite positive scalar."""
    arr = np.asarray(value)
    if arr.ndim != 0 or arr.dtype == bool or not np.issubdtype(arr.dtype, np.number) \
            or np.iscomplexobj(arr):
        raise ValueError(f"{name} must be a real scalar, got {value!r}")
    val = float(arr)
    if not np.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and strictly positive, got {val!r}")
    return val


def _check_distances(r):
    """Return ``r`` as a float64 array (no modification of the input)."""
    arr = np.asarray(r)
    if arr.dtype == bool or not np.issubdtype(arr.dtype, np.number) \
            or np.iscomplexobj(arr):
        raise ValueError("r must be a real scalar or a real NumPy array")
    arr = arr.astype(np.float64, copy=False)
    if not np.all(np.isfinite(arr)):
        raise ValueError("r must contain only finite values")
    if not np.all(arr > 0.0):
        raise ValueError("r must contain only strictly positive distances")
    return arr


def _u(r, D_e, a, r_e):
    """Validate inputs and return ``(u, D_e, a)`` with ``u = exp(-a (r - r_e))``."""
    D_e = _check_parameter(D_e, "D_e")
    a = _check_parameter(a, "a")
    r_e = _check_parameter(r_e, "r_e")
    arr = _check_distances(r)
    return np.exp(-a * (arr - r_e)), D_e, a


def _restore_shape(result, r):
    """Return a Python float for scalar input, else the array unchanged."""
    return float(result) if np.ndim(r) == 0 else result


def morse_energy(r, *, D_e, a, r_e):
    """Morse potential energy ``V(r)`` in eV.

    Parameters
    ----------
    r : float or numpy.ndarray
        Interatomic distance(s) in angstrom. Must be finite and strictly
        positive. The shape of an array is preserved; the input is not modified.
    D_e : float
        Well depth in eV, measured from the minimum (finite, > 0).
    a : float
        Width parameter in 1/angstrom (finite, > 0).
    r_e : float
        Equilibrium distance in angstrom (finite, > 0).

    Returns
    -------
    float or numpy.ndarray
        ``V(r) = D_e * (1 - u)**2 - D_e`` in eV, with ``u = exp(-a (r - r_e))``.
        The zero of energy is the dissociation limit, so ``V(r_e) = -D_e``.

    Raises
    ------
    ValueError
        If a distance or a parameter is not finite and strictly positive.
    """
    u, D_e, _ = _u(r, D_e, a, r_e)
    return _restore_shape(D_e * u * (u - 2.0), r)


def morse_radial_force(r, *, D_e, a, r_e):
    """Signed radial force ``f(r) = -dV/dr`` in eV / angstrom.

    The force on nucleus 2 is ``f(r) * n`` and the force on nucleus 1 is
    ``-f(r) * n``, where ``n`` points from nucleus 1 to nucleus 2. Hence
    ``f > 0`` is repulsive (``r < r_e``) and ``f < 0`` is attractive
    (``r > r_e``). The magnitude of the force on each nucleus is ``|f|``.

    Parameters
    ----------
    r : float or numpy.ndarray
        Interatomic distance(s) in angstrom. Must be finite and strictly
        positive. The shape of an array is preserved; the input is not modified.
    D_e : float
        Well depth in eV (finite, > 0).
    a : float
        Width parameter in 1/angstrom (finite, > 0).
    r_e : float
        Equilibrium distance in angstrom (finite, > 0).

    Returns
    -------
    float or numpy.ndarray
        ``f(r) = 2 * D_e * a * u * (u - 1)`` in eV / angstrom, computed
        analytically, with ``u = exp(-a (r - r_e))``.

    Raises
    ------
    ValueError
        If a distance or a parameter is not finite and strictly positive.
    """
    u, D_e, a = _u(r, D_e, a, r_e)
    return _restore_shape(2.0 * D_e * a * u * (u - 1.0), r)


def _check_positions(positions):
    """Return ``positions`` as a float64 array of shape (2, 3), after checks."""
    arr = np.asarray(positions)
    if not (np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.floating)):
        raise ValueError(
            "positions must contain real integers or floats, "
            f"got dtype {arr.dtype}"
        )
    if arr.shape != (2, 3):
        raise ValueError(f"positions must have shape (2, 3), got {arr.shape}")
    arr = arr.astype(np.float64, copy=False)
    if not np.all(np.isfinite(arr)):
        raise ValueError("positions must contain only finite values")
    return arr


def morse_energy_and_forces(positions, *, D_e, a, r_e):
    """Morse energy and Cartesian forces for one diatomic molecule.

    Parameters
    ----------
    positions : array_like of shape (2, 3)
        Cartesian coordinates in angstrom, one row per nucleus
        ``(R1, R2)``. Coordinates may be negative or zero. Only real integer
        and floating-point dtypes are accepted. The input is not modified.
    D_e : float
        Well depth in eV (finite, > 0).
    a : float
        Width parameter in 1/angstrom (finite, > 0).
    r_e : float
        Equilibrium distance in angstrom (finite, > 0).

    Returns
    -------
    energy : float
        ``V(r)`` in eV, with ``r = ||R2 - R1||``. The zero of energy is the
        dissociation limit.
    forces : numpy.ndarray of shape (2, 3)
        Forces in eV / angstrom, in the order of the input nuclei:
        ``F1 = -f(r) n`` and ``F2 = +f(r) n``, with ``n = (R2 - R1) / r`` and
        ``f(r) = -V'(r)``. ``F2 . n = f(r)``: positive (repulsive) when the
        bond is compressed, negative (attractive) when it is stretched.

    Raises
    ------
    ValueError
        If ``positions`` has the wrong shape, an unsupported dtype or a
        non-finite value; if the two nuclei coincide; or if a parameter is
        not finite and strictly positive.
    """
    pos = _check_positions(positions)
    d = pos[1] - pos[0]
    r = float(np.linalg.norm(d))
    if r == 0.0:
        raise ValueError("the two nuclei coincide: the bond direction is undefined")
    energy = morse_energy(r, D_e=D_e, a=a, r_e=r_e)
    f = morse_radial_force(r, D_e=D_e, a=a, r_e=r_e)
    n = d / r
    forces = np.empty((2, 3), dtype=np.float64)
    forces[0] = -f * n
    forces[1] = f * n
    return energy, forces


def morse_hessian(positions, *, D_e, a, r_e):
    """Analytical Cartesian Hessian of the Morse energy of one diatomic.

    Parameters
    ----------
    positions : array_like of shape (2, 3)
        Cartesian coordinates in angstrom, one row per nucleus. Same input
        conventions and checks as :func:`morse_energy_and_forces`. The input
        is not modified.
    D_e : float
        Well depth in eV (finite, > 0).
    a : float
        Width parameter in 1/angstrom (finite, > 0).
    r_e : float
        Equilibrium distance in angstrom (finite, > 0).

    Returns
    -------
    numpy.ndarray of shape (6, 6)
        ``H = d2E / dxi_i dxi_j`` in eV / angstrom**2, float64, for the stacked
        coordinates ``xi = (x1, y1, z1, x2, y2, z2)`` (row-major reading of
        the (2, 3) array). With ``d = R2 - R1``, ``r = ||d||`` and
        ``n = d / r``::

            K = V''(r) n n^T + (V'(r) / r) (I - n n^T)
            H = [[ K, -K],
                 [-K,  K]]

        where ``V'(r) = -f(r)`` and ``V''(r) = 2 D_e a**2 u (2u - 1)`` with
        ``u = exp(-a (r - r_e))``. The matrix is exactly symmetric.

    Raises
    ------
    ValueError
        If ``positions`` has the wrong shape, an unsupported dtype or a
        non-finite value; if the two nuclei coincide; or if a parameter is
        not finite and strictly positive.
    """
    pos = _check_positions(positions)
    d = pos[1] - pos[0]
    r = float(np.linalg.norm(d))
    if r == 0.0:
        raise ValueError("the two nuclei coincide: the bond direction is undefined")
    u, D_e, a = _u(r, D_e, a, r_e)
    u = float(u)
    v1 = -2.0 * D_e * a * u * (u - 1.0)        # V'(r)  = -f(r)
    v2 = 2.0 * D_e * a * a * u * (2.0 * u - 1.0)  # V''(r) = -f'(r)
    n = d / r
    parallel = np.outer(n, n)
    perpendicular = np.eye(3) - parallel
    K = v2 * parallel + (v1 / r) * perpendicular
    return np.block([[K, -K], [-K, K]])