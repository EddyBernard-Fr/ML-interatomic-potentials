"""Tests for h2_rhf_energy_and_forces (B.2).

Run with the environment that has PySCF:

    python -m pytest -q tests/test_quantum_forces.py

Skipped when PySCF is not installed. The symmetry and finite-difference
checks use broader tolerances than the numerical objectives of the experiment.
The experiment selects a step from a grid. This suite uses a fixed step.
"""

import numpy as np
import pytest

pytest.importorskip("pyscf")

from pyscf.lib import param  # noqa: E402

from experiments.b1_h2 import E_Z, N_STAR, T_VEC, geometries  # noqa: E402
from mlip import quantum  # noqa: E402
from mlip.quantum import HARTREE_EV, h2_rhf, h2_rhf_energy_and_forces  # noqa: E402

TOL = 1e-6   # eV/angstrom, symmetry and structure checks
CASES = ["G1", "G2", "G3"]


@pytest.fixture(scope="module")
def geoms():
    return geometries()


@pytest.fixture(scope="module")
def solved(geoms):
    return {name: h2_rhf_energy_and_forces(X) for name, X in geoms.items()}


def bond(X):
    d = X[1] - X[0]
    r = np.linalg.norm(d)
    return d / r


# ------------------------------------------------------------- structure
@pytest.mark.parametrize("name", CASES)
def test_output_types_and_shapes(solved, name):
    energy, forces = solved[name]
    assert type(energy) is float and np.isfinite(energy)
    assert isinstance(forces, np.ndarray)
    assert forces.shape == (2, 3) and forces.dtype == np.float64
    assert np.all(np.isfinite(forces))


@pytest.mark.parametrize("name", CASES)
def test_energy_matches_h2_rhf(geoms, solved, name):
    assert abs(solved[name][0] - h2_rhf(geoms[name])["e_tot_ev"]) < 1e-9


@pytest.mark.parametrize("name", CASES)
def test_forces_are_opposite_and_along_the_bond(geoms, solved, name):
    X = geoms[name]
    F1, F2 = solved[name][1]
    n = bond(X)
    p = F2 @ n
    assert np.linalg.norm(F1 + F2) < TOL
    assert np.linalg.norm(F2 - p * n) < TOL


def test_stretched_bond_is_attractive_with_the_right_orientation(geoms, solved):
    # B.2 gives p(G1) near -1.423 eV/angstrom. The B.1 secant by itself
    # only constrains the average derivative across the interval.
    F1, F2 = solved["G1"][1]
    n = bond(geoms["G1"])
    assert F2 @ n < 0.0
    assert F2[2] < 0.0 < F1[2]          # second nucleus pulled back towards the first


# ------------------------------------------------------------- symmetries
def test_energy_and_forces_transform_from_g1_to_g2(solved):
    u = np.array([3.0, 2.0, 0.0]) / np.sqrt(13.0)
    Q = np.column_stack([u, np.cross(N_STAR, u), N_STAR])
    P = np.array([[0.0, 1.0], [1.0, 0.0]])
    assert abs(solved["G2"][0] - solved["G1"][0]) < 1e-8
    np.testing.assert_allclose(solved["G2"][1], P @ solved["G1"][1] @ Q.T, atol=TOL, rtol=0)


def test_oblique_component_is_three_sevenths_of_the_radial_force(geoms, solved):
    # In G2, n = -n*, so n_y = +3/7 and F2y = p n_y.
    p = solved["G1"][1][1] @ bond(geoms["G1"])
    np.testing.assert_allclose(solved["G2"][1][1, 1], (3.0 / 7.0) * p, atol=TOL, rtol=0)


# ----------------------------------------------- consistency with the energy
def test_force_matches_a_centred_difference_of_the_energy():
    # Fixed-step regression check. B.2 measured a truncation error near
    # 1.15e-5 eV/angstrom here. The experiment selects a more accurate step.
    h = 5e-4
    X = np.vstack([np.zeros(3), 0.745 * E_Z])
    _, forces = h2_rhf_energy_and_forces(X)
    p_an = forces[1] @ E_Z
    up = h2_rhf(X + h * np.vstack([np.zeros(3), E_Z]))["e_tot_ev"]
    um = h2_rhf(X - h * np.vstack([np.zeros(3), E_Z]))["e_tot_ev"]
    p_h = -(up - um) / (2.0 * h)
    assert abs(p_h - p_an) < 1e-4


# ----------------------------------------------------------- unit conversion
class _FakeMF:
    converged = True

    def __init__(self, e_tot, gradient):
        self.e_tot = e_tot
        self._gradient = gradient

    def nuc_grad_method(self):
        return self

    def kernel(self):
        return self._gradient


def patch_solver(monkeypatch, e_tot, gradient, r=0.74):
    monkeypatch.setattr(quantum, "_solve_h2_rhf", lambda X: (_FakeMF(e_tot, gradient), r))


def test_conversion_uses_the_pyscf_bohr_radius(monkeypatch, geoms):
    gradient = np.array([[0.1, -0.2, 0.3], [-0.1, 0.2, -0.3]])
    patch_solver(monkeypatch, -1.25, gradient)
    energy, forces = h2_rhf_energy_and_forces(geoms["G1"])
    assert energy == -1.25 * HARTREE_EV
    np.testing.assert_allclose(forces, -(HARTREE_EV / float(param.BOHR)) * gradient, atol=0.0, rtol=1e-15)
    assert forces.dtype == np.float64 and forces.shape == (2, 3)


@pytest.mark.parametrize("shape", [(3, 3), (6,), (2, 2)])
def test_unexpected_gradient_shape_raises(monkeypatch, geoms, shape):
    patch_solver(monkeypatch, -1.0, np.zeros(shape))
    with pytest.raises(RuntimeError, match=r"0\.740000"):
        h2_rhf_energy_and_forces(geoms["G1"])


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_non_finite_gradient_raises(monkeypatch, geoms, bad):
    gradient = np.zeros((2, 3))
    gradient[0, 0] = bad
    patch_solver(monkeypatch, -1.0, gradient)
    with pytest.raises(RuntimeError, match=r"0\.740000"):
        h2_rhf_energy_and_forces(geoms["G1"])


def test_non_finite_energy_raises(monkeypatch, geoms):
    patch_solver(monkeypatch, float("nan"), np.zeros((2, 3)))
    with pytest.raises(RuntimeError, match=r"0\.740000"):
        h2_rhf_energy_and_forces(geoms["G1"])


# ------------------------------------------------------------- B.1 rules
def test_input_is_not_modified(geoms):
    X = geoms["G2"].copy()
    before = X.copy()
    h2_rhf_energy_and_forces(X)
    np.testing.assert_array_equal(X, before)


def test_integer_positions_are_accepted():
    energy, forces = h2_rhf_energy_and_forces(np.array([[0, 0, 0], [0, 0, 1]]))
    assert np.isfinite(energy) and forces.shape == (2, 3)


@pytest.mark.parametrize("shape", [(3, 2), (6,), (2, 2)])
def test_wrong_shape(shape):
    with pytest.raises(ValueError):
        h2_rhf_energy_and_forces(np.ones(shape))


def test_non_finite_coordinate(geoms):
    X = geoms["G1"].copy()
    X[1, 2] = np.nan
    with pytest.raises(ValueError):
        h2_rhf_energy_and_forces(X)


def test_identical_positions():
    X = np.vstack([T_VEC, T_VEC])
    with pytest.raises(ValueError):
        h2_rhf_energy_and_forces(X)


@pytest.mark.parametrize(
    "X",
    [
        np.array([[0, 0, 0], [0, 0, 1]], dtype=complex),
        np.array([[0, 0, 0], [0, 0, 1]], dtype=bool),
    ],
    ids=["complex", "bool"],
)
def test_unsupported_dtype(X):
    with pytest.raises(ValueError):
        h2_rhf_energy_and_forces(X)
