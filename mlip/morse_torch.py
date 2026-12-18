"""Morse diatomic with PyTorch automatic differentiation.

Only the energy formula is written here; forces and Hessian come from
automatic differentiation. The NumPy functions of :mod:`mlip.morse` remain the
independent analytical references.

Conventions (as in the NumPy modules)
-------------------------------------
* ``X`` is a tensor of shape (2, 3): one row per nucleus, in angstrom.
* Energies are in eV, forces in eV / angstrom, Hessians in eV / angstrom**2,
  with the zero of energy at dissociation.
* The Hessian is returned as a (6, 6) tensor for the stacked coordinates
  ``(x1, y1, z1, x2, y2, z2)``: ``H[3 i + alpha, 3 j + beta]`` is the second
  derivative with respect to ``X[i, alpha]`` and ``X[j, beta]``.

Inputs are checked before any differentiable computation. The differentiable
part (:func:`_energy`) only uses tensor operations: no ``torch.tensor``
rebuilding, no NumPy and no ``.item()`` on a quantity that must still be
differentiated.
"""

from __future__ import annotations

import math
import numbers

import numpy as np
import torch

__all__ = [
    "morse_energy_torch",
    "morse_energy_and_forces_torch",
    "morse_hessian_torch",
]

_FLOAT_DTYPES = (torch.float32, torch.float64)


# ------------------------------------------------------------------ checks
def _is_real_number(value):
    return isinstance(value, numbers.Real) and not isinstance(value, (bool, np.bool_))


def _check_positions(X):
    """Check ``X`` (a floating tensor of shape (2, 3), finite, distinct nuclei)."""
    if not isinstance(X, torch.Tensor):
        raise ValueError(f"X must be a torch.Tensor, got {type(X).__name__}")
    if X.dtype not in _FLOAT_DTYPES:
        raise ValueError(f"X must have dtype float32 or float64, got {X.dtype}")
    if tuple(X.shape) != (2, 3):
        raise ValueError(f"X must have shape (2, 3), got {tuple(X.shape)}")
    data = X.detach()
    if not bool(torch.isfinite(data).all()):
        raise ValueError("X must contain only finite values")
    if float(torch.linalg.vector_norm(data[1] - data[0])) == 0.0:
        raise ValueError("the two nuclei coincide: the bond direction is undefined")


def _check_fixed_parameter(value, name):
    """Return a float for a finite, strictly positive real number."""
    if not _is_real_number(value):
        raise ValueError(f"{name} must be a real number, got {type(value).__name__}")
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and strictly positive, got {val!r}")
    return val


def _check_well_depth(D_e):
    """Accept a real number or a differentiable scalar tensor (kept as is)."""
    if isinstance(D_e, torch.Tensor):
        if D_e.ndim != 0:
            raise ValueError(f"D_e must be a scalar tensor, got shape {tuple(D_e.shape)}")
        if D_e.dtype not in _FLOAT_DTYPES:
            raise ValueError(f"D_e must have dtype float32 or float64, got {D_e.dtype}")
        data = D_e.detach()
        if not bool(torch.isfinite(data)) or not bool(data > 0):
            raise ValueError("D_e must be finite and strictly positive")
        return D_e
    return _check_fixed_parameter(D_e, "D_e")


# ------------------------------------------------- the differentiable part
def _energy(X, D_e, a, r_e):
    """Morse energy ``D_e u (u - 2)`` with ``u = exp(-a (r - r_e))``.

    Computation graph: X -> d = R2 - R1 -> r = ||d|| -> u -> E. Inputs are
    assumed to be checked already and are never modified.
    """
    d = X[1] - X[0]
    r = torch.linalg.vector_norm(d)
    u = torch.exp(-a * (r - r_e))
    return D_e * u * (u - 2.0)


# ----------------------------------------------------------- public API
def morse_energy_torch(X, *, D_e, a, r_e):
    """Morse energy as a scalar tensor, in eV.

    Parameters
    ----------
    X : torch.Tensor of shape (2, 3)
        Positions in angstrom (float32 or float64), one row per nucleus. The
        nuclei must be distinct. ``requires_grad`` is not required.
    D_e : float or scalar torch.Tensor
        Well depth in eV (finite, > 0). A tensor keeps its autograd history, so
        the energy can be differentiated with respect to it.
    a : float
        Width parameter in 1/angstrom (finite, > 0), a fixed scalar.
    r_e : float
        Equilibrium distance in angstrom (finite, > 0), a fixed scalar.

    Returns
    -------
    torch.Tensor
        Scalar (0-d) energy, attached to the autograd graph of ``X`` and
        ``D_e`` when they require gradients.

    Raises
    ------
    ValueError
        For an invalid tensor (type, dtype, shape, non-finite values,
        coincident nuclei) or an invalid parameter.
    """
    _check_positions(X)
    D_e = _check_well_depth(D_e)
    a = _check_fixed_parameter(a, "a")
    r_e = _check_fixed_parameter(r_e, "r_e")
    return _energy(X, D_e, a, r_e)


def morse_energy_and_forces_torch(X, *, D_e, a, r_e, create_graph=False):
    """Morse energy and forces ``F = -dE/dX`` by reverse-mode differentiation.

    Parameters
    ----------
    X : torch.Tensor of shape (2, 3)
        Positions in angstrom with ``requires_grad=True``.
    D_e, a, r_e
        As in :func:`morse_energy_torch`.
    create_graph : bool, default False
        Passed to :func:`torch.autograd.grad`. If True, the operations that
        produce the forces are recorded, so the forces can be differentiated
        again (with respect to ``X`` or to a tensor ``D_e``) and the returned
        energy keeps its graph. If False, the returned energy is detached,
        because the graph is released by the gradient computation.

    Returns
    -------
    energy : torch.Tensor
        Scalar energy in eV.
    forces : torch.Tensor of shape (2, 3)
        Forces in eV / angstrom, in the order of the rows of ``X``.

    Raises
    ------
    ValueError
        As in :func:`morse_energy_torch`, and if ``X.requires_grad`` is False
        or ``create_graph`` is not a bool.

    Notes
    -----
    ``torch.autograd.grad`` returns the derivative without accumulating it in
    ``X.grad``.
    """
    _check_positions(X)
    D_e = _check_well_depth(D_e)
    a = _check_fixed_parameter(a, "a")
    r_e = _check_fixed_parameter(r_e, "r_e")
    if not isinstance(create_graph, bool):
        raise ValueError("create_graph must be a bool")
    if not X.requires_grad:
        raise ValueError("X must have requires_grad=True to compute forces")

    energy = _energy(X, D_e, a, r_e)
    (gradient,) = torch.autograd.grad(energy, X, create_graph=create_graph)
    forces = -gradient
    if not create_graph:
        energy = energy.detach()
    return energy, forces


def morse_hessian_torch(X, *, D_e, a, r_e):
    """Cartesian Hessian of the Morse energy with ``torch.func.hessian``.

    Parameters
    ----------
    X : torch.Tensor of shape (2, 3)
        Positions in angstrom. ``requires_grad`` is not required.
    D_e, a, r_e
        As in :func:`morse_energy_torch`.

    Returns
    -------
    torch.Tensor of shape (6, 6)
        ``H`` in eV / angstrom**2, in the coordinate order
        ``(x1, y1, z1, x2, y2, z2)`` used by :func:`mlip.morse.morse_hessian`:
        ``H[3 i + alpha, 3 j + beta] = d2E / dX[i, alpha] dX[j, beta]``.

    Raises
    ------
    ValueError
        As in :func:`morse_energy_torch`.
    """
    _check_positions(X)
    D_e = _check_well_depth(D_e)
    a = _check_fixed_parameter(a, "a")
    r_e = _check_fixed_parameter(r_e, "r_e")

    def energy_of_positions(Y):
        return _energy(Y, D_e, a, r_e)

    H4 = torch.func.hessian(energy_of_positions)(X)  # shape (2, 3, 2, 3)
    return H4.reshape(6, 6)
