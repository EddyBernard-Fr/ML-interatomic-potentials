"""Tests for the mass-weighted Hessian and the HD stretching mode (A.4)."""

import numpy as np
import pytest

from mlip.morse import morse_hessian
from mlip.vibrations import mass_weighted_hessian

PARAMS = dict(D_e=4.0, a=2.0, r_e=0.75)
TOL = 1e-10
K_SPRING = 2.0 * PARAMS["D_e"] * PARAMS["a"] ** 2   # 32 eV / angstrom^2

R1 = np.array([-4.0, 2.0, 1.0]) / 10.0
N_STAR = np.array([2.0, -3.0, 6.0]) / 7.0
R_C = PARAMS["r_e"] - np.log(3.0 / 2.0) / PARAMS["a"]
R_E = PARAMS["r_e"]
R_S = PARAMS["r_e"] + np.log(2.0) / PARAMS["a"]

# name -> (masses in u, reduced mass in u, lambda_max(D), omega / omega_H2)
ISOTOPOLOGUES = {
    "H2": ([1.0, 1.0], 1.0 / 2.0, 64.0, 1.0),
    "HD": ([1.0, 2.0], 2.0 / 3.0, 48.0, np.sqrt(3.0) / 2.0),
    "D2": ([2.0, 2.0], 1.0, 32.0, 1.0 / np.sqrt(2.0)),
}
NAMES = list(ISOTOPOLOGUES)


def geometry(r):
    return np.vstack([R1, R1 + r * N_STAR])


def equilibrium_hessian():
    return morse_hessian(geometry(R_E), **PARAMS)


def diagonalize(masses, r=R_E):
    H = morse_hessian(geometry(r), **PARAMS)
    D = mass_weighted_hessian(H, masses)
    values, vectors = np.linalg.eigh(D)
    return D, values, vectors


# ------------------------------------------------------- mass weighting
@pytest.mark.parametrize("isotopologue", NAMES)
def test_mass_weighting_formula(isotopologue):
    masses = np.array(ISOTOPOLOGUES[isotopologue][0])
    H = equilibrium_hessian()
    M_inv_sqrt = np.diag(np.repeat(1.0 / np.sqrt(masses), 3))
    expected = M_inv_sqrt @ H @ M_inv_sqrt
    D = mass_weighted_hessian(H, masses)
    np.testing.assert_allclose(D, expected, atol=1e-13, rtol=0)
    np.testing.assert_array_equal(D, D.T)
    assert D.dtype == np.float64 and D.shape == (6, 6)


@pytest.mark.parametrize("isotopologue", NAMES)
def test_equilibrium_matrix_is_rank_one(isotopologue):
    masses, mu, _, _ = ISOTOPOLOGUES[isotopologue]
    D = mass_weighted_hessian(equilibrium_hessian(), masses)
    b = np.concatenate([-N_STAR / np.sqrt(masses[0]), N_STAR / np.sqrt(masses[1])])
    np.testing.assert_allclose(D, K_SPRING * np.outer(b, b), atol=TOL, rtol=0)
    assert b @ b == pytest.approx(1.0 / mu, abs=1e-12, rel=0)


# ---------------------------------------------------------- eigenvalues
@pytest.mark.parametrize("isotopologue", NAMES)
def test_single_vibration_and_five_null_modes(isotopologue):
    masses, mu, lam_max, _ = ISOTOPOLOGUES[isotopologue]
    _, values, _ = diagonalize(masses)
    assert np.sum(np.abs(values) < TOL) == 5
    assert values[-1] == pytest.approx(lam_max, abs=TOL, rel=0)
    assert values[-1] == pytest.approx(K_SPRING / mu, abs=TOL, rel=0)


def test_pulsation_ratios_between_isotopologues():
    lam = {n: diagonalize(ISOTOPOLOGUES[n][0])[1][-1] for n in NAMES}
    for name in NAMES:
        ratio = np.sqrt(lam[name] / lam["H2"])
        assert ratio == pytest.approx(ISOTOPOLOGUES[name][3], abs=1e-12, rel=0)


def test_isotopic_effect_comes_only_from_the_masses():
    # The Hessian is the same for H2, HD and D2; only the weighting differs.
    lam = {n: diagonalize(ISOTOPOLOGUES[n][0])[1][-1] for n in NAMES}
    assert np.sqrt(lam["H2"] / lam["D2"]) == pytest.approx(np.sqrt(2.0), abs=1e-12, rel=0)


# ------------------------------------------------ HD displacements
@pytest.mark.parametrize("isotopologue", NAMES)
def test_reduced_stretching_displacements(isotopologue):
    masses = np.array(ISOTOPOLOGUES[isotopologue][0])
    _, _, vectors = diagonalize(masses)
    w = vectors[:, -1]                                  # largest eigenvalue
    a = w / np.repeat(np.sqrt(masses), 3)               # a = M^(-1/2) w
    a1, a2 = a[:3], a[3:]
    scale = a1 @ N_STAR
    a1_red, a2_red = a1 / scale, a2 / scale             # sign- and scale-free

    np.testing.assert_allclose(a1_red, N_STAR, atol=1e-12, rtol=0)
    np.testing.assert_allclose(a2_red, -(masses[0] / masses[1]) * N_STAR, atol=1e-12, rtol=0)
    # centre of mass at rest: m1 a1 + m2 a2 = 0
    np.testing.assert_allclose(masses[0] * a1_red + masses[1] * a2_red, np.zeros(3), atol=1e-12, rtol=0)


def test_hd_hydrogen_moves_twice_as_much_and_opposite_to_deuterium():
    masses = np.array(ISOTOPOLOGUES["HD"][0])
    _, _, vectors = diagonalize(masses)
    a = vectors[:, -1] / np.repeat(np.sqrt(masses), 3)
    a1, a2 = a[:3], a[3:]
    assert np.linalg.norm(a1) == pytest.approx(2.0 * np.linalg.norm(a2), abs=1e-12, rel=0)
    assert a1 @ a2 < 0


def test_h2_and_d2_have_equal_and_opposite_displacements():
    for name in ("H2", "D2"):
        masses = np.array(ISOTOPOLOGUES[name][0])
        _, _, vectors = diagonalize(masses)
        a = vectors[:, -1] / np.repeat(np.sqrt(masses), 3)
        np.testing.assert_allclose(a[:3], -a[3:], atol=1e-12, rtol=0)


# --------------------- why the five null modes do not all persist in compression
@pytest.mark.parametrize("isotopologue", NAMES)
def test_compression_keeps_only_translations_and_makes_transverse_modes_negative(isotopologue):
    masses, mu, _, _ = ISOTOPOLOGUES[isotopologue]
    _, values, _ = diagonalize(masses, r=R_C)
    assert np.sum(np.abs(values) < TOL) == 3             # translations only
    # Transverse eigenvalues: (V'/r) / mu = -(12 / r_c) / mu, twice; longitudinal: V'' / mu = 96 / mu.
    expected = np.sort([0.0, 0.0, 0.0, -12.0 / R_C / mu, -12.0 / R_C / mu, 96.0 / mu])
    np.testing.assert_allclose(values, expected, atol=TOL, rtol=0)
    assert np.sum(values < -TOL) == 2


@pytest.mark.parametrize("isotopologue", NAMES)
def test_stretched_bond_has_positive_transverse_and_zero_longitudinal_curvature(isotopologue):
    masses, mu, _, _ = ISOTOPOLOGUES[isotopologue]
    _, values, _ = diagonalize(masses, r=R_S)
    expected = np.sort([0.0, 0.0, 0.0, 0.0, 4.0 / R_S / mu, 4.0 / R_S / mu])
    np.testing.assert_allclose(values, expected, atol=TOL, rtol=0)


# ------------------------------------------------------------- interface
def test_inputs_are_preserved():
    H = equilibrium_hessian()
    masses = np.array([1.0, 2.0])
    H_copy, m_copy = H.copy(), masses.copy()
    mass_weighted_hessian(H, masses)
    np.testing.assert_array_equal(H, H_copy)
    np.testing.assert_array_equal(masses, m_copy)


def test_integer_inputs_are_accepted():
    H = np.diag([1, 2, 3, 4, 5, 6])
    D = mass_weighted_hessian(H, [1, 4])
    np.testing.assert_allclose(D, np.diag([1, 2, 3, 1, 1.25, 1.5]), atol=1e-15, rtol=0)


@pytest.mark.parametrize("shape", [(5, 5), (36,), (6, 3), (2, 6, 6)])
def test_wrong_hessian_shape(shape):
    with pytest.raises(ValueError):
        mass_weighted_hessian(np.zeros(shape), [1.0, 1.0])


def test_non_symmetric_hessian():
    H = equilibrium_hessian()
    H[0, 1] += 1e-3
    with pytest.raises(ValueError, match="symmetric"):
        mass_weighted_hessian(H, [1.0, 1.0])


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_hessian(bad):
    H = np.eye(6)
    H[2, 2] = bad
    with pytest.raises(ValueError):
        mass_weighted_hessian(H, [1.0, 1.0])


@pytest.mark.parametrize(
    "H",
    [np.eye(6, dtype=complex), np.eye(6, dtype=bool), np.full((6, 6), "1")],
    ids=["complex", "bool", "str"],
)
def test_unsupported_hessian_dtype(H):
    with pytest.raises(ValueError):
        mass_weighted_hessian(H, [1.0, 1.0])


@pytest.mark.parametrize("masses", [[1.0], [1.0, 1.0, 1.0], [[1.0], [2.0]], 1.0])
def test_wrong_masses_shape(masses):
    with pytest.raises(ValueError):
        mass_weighted_hessian(np.eye(6), masses)


@pytest.mark.parametrize("masses", [[0.0, 1.0], [1.0, -2.0], [np.nan, 1.0], [1.0, np.inf]])
def test_invalid_masses(masses):
    with pytest.raises(ValueError):
        mass_weighted_hessian(np.eye(6), masses)


def test_unsupported_masses_dtype():
    with pytest.raises(ValueError):
        mass_weighted_hessian(np.eye(6), np.array([1.0, 2.0], dtype=complex))
