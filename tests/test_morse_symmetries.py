"""Symmetry tests (A.3): invariance of the energy, equivariance of the forces.

For Y = P X Q^T + 1 t^T the Morse reference must satisfy

    E(Y) = E(X)          (invariance)
    F(Y) = P F(X) Q^T    (equivariance; the translation t drops out)

with X of shape (2, 3), one row per nucleus.
"""

import numpy as np
import pytest

from mlip.morse import morse_energy, morse_energy_and_forces

PARAMS = dict(D_e=4.0, a=2.0, r_e=0.75)
TOL = 1e-12

R1 = np.array([-4.0, 2.0, 1.0]) / 10.0
N_STAR = np.array([2.0, -3.0, 6.0]) / 7.0

R_C = PARAMS["r_e"] - np.log(3.0 / 2.0) / PARAMS["a"]
R_E = PARAMS["r_e"]
R_S = PARAMS["r_e"] + np.log(2.0) / PARAMS["a"]
DISTANCES = {"compressed": R_C, "equilibrium": R_E, "stretched": R_S}

# --------------------------------------------------------------- isometries
I2 = np.eye(2)
I3 = np.eye(3)
ZERO_T = np.zeros(3)
SWAP = np.array([[0.0, 1.0], [1.0, 0.0]])
T_VEC = np.array([1.0, -2.0, 0.5])
Q_Z = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # (x,y,z) -> (-y,x,z)
Q_Y = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])  # (x,y,z) -> (z,y,-x)
S_X = np.diag([-1.0, 1.0, 1.0])                                        # (x,y,z) -> (-x,y,z)
Q_COMP = np.array([[1.0, -2.0, 2.0], [2.0, 2.0, 1.0], [-2.0, 1.0, 2.0]]) / 3.0

# name -> (P, Q, t); P = I2 or Q = I3 when the operation is absent.
TRANSFORMS = {
    "translation": (I2, I3, T_VEC),
    "quarter_turn_z": (I2, Q_Z, ZERO_T),
    "quarter_turn_y": (I2, Q_Y, ZERO_T),
    "reflection_x": (I2, S_X, ZERO_T),
    "swap": (SWAP, I3, ZERO_T),
    "composition": (SWAP, Q_COMP, T_VEC),
}


def geometry(r):
    """Two-nucleus geometry built from the distance r (as in A.2)."""
    return np.vstack([R1, R1 + r * N_STAR])


def apply_isometry(X, P, Q, t):
    """Return Y = P X Q^T + 1 t^T."""
    return P @ X @ Q.T + np.outer(np.ones(2), t)


def symmetry_violation(model, X, P, Q, t):
    """Return (|E' - E|, max |F' - P F Q^T|) for a model X -> (E, F)."""
    e, f = model(X)
    e2, f2 = model(apply_isometry(X, P, Q, t))
    return abs(e2 - e), float(np.max(np.abs(f2 - P @ f @ Q.T)))


def morse_model(X):
    return morse_energy_and_forces(X, **PARAMS)


# -------------------------------------------------- the transformation matrices
@pytest.mark.parametrize("name", ["quarter_turn_z", "quarter_turn_y", "reflection_x", "composition"])
def test_q_is_orthogonal(name):
    Q = TRANSFORMS[name][1]
    np.testing.assert_allclose(Q.T @ Q, I3, atol=1e-15, rtol=0)


@pytest.mark.parametrize(
    "name, det",
    [
        ("quarter_turn_z", 1.0),
        ("quarter_turn_y", 1.0),
        ("composition", 1.0),
        ("reflection_x", -1.0),
    ],
)
def test_q_determinant(name, det):
    assert np.linalg.det(TRANSFORMS[name][1]) == pytest.approx(det, abs=1e-12, rel=0)


# ----------------------------------------------- the 18 cases (3 x 6) of A.3
@pytest.mark.parametrize("transform_name", list(TRANSFORMS))
@pytest.mark.parametrize("distance_name", list(DISTANCES))
def test_energy_invariance_and_force_equivariance(distance_name, transform_name):
    P, Q, t = TRANSFORMS[transform_name]
    X = geometry(DISTANCES[distance_name])

    e, forces = morse_energy_and_forces(X, **PARAMS)
    Y = apply_isometry(X, P, Q, t)
    e2, forces2 = morse_energy_and_forces(Y, **PARAMS)

    assert abs(e2 - e) < TOL
    assert np.max(np.abs(forces2 - P @ forces @ Q.T)) < TOL


def test_stretched_composition_exact_values():
    P, Q, t = TRANSFORMS["composition"]
    Y = apply_isometry(geometry(R_S), P, Q, t)
    e2, forces2 = morse_energy_and_forces(Y, **PARAMS)
    assert e2 == pytest.approx(-3.0, abs=TOL, rel=0)
    np.testing.assert_allclose(forces2[1], np.array([80.0, 16.0, 20.0]) / 21.0, atol=TOL, rtol=0)


def test_swap_keeps_signed_projection_on_the_bond():
    # n(PX) = -n(X), F2(PX) = F1(X), so F2(PX) . n(PX) = f(r) is unchanged.
    X = geometry(R_S)
    _, f = morse_energy_and_forces(X, **PARAMS)
    _, f_swapped = morse_energy_and_forces(SWAP @ X, **PARAMS)
    np.testing.assert_allclose(f_swapped[1], f[0], atol=TOL, rtol=0)
    assert f_swapped[1] @ (-N_STAR) == pytest.approx(-4.0, abs=TOL, rel=0)


# ------------------------------------------- a defect that must be detected
LAMBDA = 0.1  # eV / angstrom^2
README_BOND = np.vstack([np.zeros(3), R_S * np.array([4.0, 3.0, 0.0]) / 5.0])


def perturbed_model(X):
    """Morse plus the fictitious term lambda * dz^2."""
    e, f = morse_energy_and_forces(X, **PARAMS)
    dz = X[1, 2] - X[0, 2]
    f = f.copy()
    f[0, 2] += 2.0 * LAMBDA * dz
    f[1, 2] -= 2.0 * LAMBDA * dz
    return e + LAMBDA * dz**2, f


def rotation_y(phi):
    c, s = np.cos(phi), np.sin(phi)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def test_perturbed_energy_gap_quarter_turn_z_is_zero():
    de, _ = symmetry_violation(perturbed_model, README_BOND, *TRANSFORMS["quarter_turn_z"])
    assert de == pytest.approx(0.0, abs=1e-10, rel=0)


def test_perturbed_energy_gap_quarter_turn_y_is_detected():
    de, _ = symmetry_violation(perturbed_model, README_BOND, *TRANSFORMS["quarter_turn_y"])
    assert de == pytest.approx(0.07695831289, abs=1e-10, rel=0)


def test_perturbed_force_deviation_quarter_turn_y():
    P, Q, t = TRANSFORMS["quarter_turn_y"]
    _, df = symmetry_violation(perturbed_model, README_BOND, P, Q, t)
    assert df == pytest.approx(8.0 * LAMBDA * R_S / 5.0, abs=1e-10, rel=0)
    assert df == pytest.approx(0.17545, abs=1e-5, rel=0)


@pytest.mark.parametrize("transform_name", ["translation", "quarter_turn_z", "swap"])
def test_perturbed_model_passes_blind_transformations(transform_name):
    # These three invariance tests do not see the defect.
    de, df = symmetry_violation(perturbed_model, README_BOND, *TRANSFORMS[transform_name])
    assert de < TOL and df < TOL


@pytest.mark.parametrize("phi_deg", [0, 30, 60, 90, 120, 150, 180])
def test_perturbed_gap_follows_sin_squared_of_the_angle(phi_deg):
    phi = np.radians(phi_deg)
    gap = LAMBDA * (4.0 * R_S / 5.0) ** 2 * np.sin(phi) ** 2
    de, _ = symmetry_violation(perturbed_model, README_BOND, I2, rotation_y(phi), ZERO_T)
    assert de == pytest.approx(gap, abs=TOL, rel=0)
    # The Morse reference is invariant for every angle.
    de_ref, _ = symmetry_violation(morse_model, README_BOND, I2, rotation_y(phi), ZERO_T)
    assert de_ref < TOL


# ------------------- exercise: Morse energy with the opposite of the forces
def negated_model(X):
    e, f = morse_energy_and_forces(X, **PARAMS)
    return e, -f


def finite_difference_forces(X, h=1e-5):
    """Central differences of morse_energy, independent of the force code."""
    X = np.asarray(X, dtype=np.float64)
    fd = np.empty((2, 3))
    for i in range(2):
        for alpha in range(3):
            minus, plus = X.copy(), X.copy()
            minus[i, alpha] -= h
            plus[i, alpha] += h
            e_minus = morse_energy(np.linalg.norm(minus[1] - minus[0]), **PARAMS)
            e_plus = morse_energy(np.linalg.norm(plus[1] - plus[0]), **PARAMS)
            fd[i, alpha] = (e_minus - e_plus) / (2 * h)
    return fd


@pytest.mark.parametrize("transform_name", list(TRANSFORMS))
@pytest.mark.parametrize("distance_name", ["compressed", "stretched"])
def test_sign_flipped_forces_still_satisfy_the_symmetry_identities(distance_name, transform_name):
    de, df = symmetry_violation(negated_model, geometry(DISTANCES[distance_name]), *TRANSFORMS[transform_name])
    assert de < TOL and df < TOL


@pytest.mark.parametrize("distance_name", ["compressed", "stretched"])
def test_finite_difference_check_rejects_sign_flipped_forces(distance_name):
    # The A.2 gradient test needs only the energy function, not the formula of f.
    X = geometry(DISTANCES[distance_name])
    fd = finite_difference_forces(X)
    assert np.max(np.abs(fd - morse_model(X)[1])) < 1e-7
    assert np.max(np.abs(fd - negated_model(X)[1])) > 1.0
