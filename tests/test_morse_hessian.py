"""Tests for the analytical Cartesian Hessian of the Morse diatomic (A.4)."""

import numpy as np
import pytest

from mlip.morse import morse_energy_and_forces, morse_hessian

PARAMS = dict(D_e=4.0, a=2.0, r_e=0.75)
TOL = 1e-10  # eigenvalues with |value| < 1e-10 are treated as zero

R1 = np.array([-4.0, 2.0, 1.0]) / 10.0
N_STAR = np.array([2.0, -3.0, 6.0]) / 7.0

R_C = PARAMS["r_e"] - np.log(3.0 / 2.0) / PARAMS["a"]
R_E = PARAMS["r_e"]
R_S = PARAMS["r_e"] + np.log(2.0) / PARAMS["a"]
DISTANCES = {"compressed": R_C, "equilibrium": R_E, "stretched": R_S}

# Eigenvalues of H (eV / angstrom^2), page 4 of the course, sorted ascending.
EXPECTED_EIGENVALUES = {
    "compressed": np.sort([0.0, 0.0, 0.0, -24.0 / R_C, -24.0 / R_C, 192.0]),
    "equilibrium": np.sort([0.0, 0.0, 0.0, 0.0, 0.0, 64.0]),
    "stretched": np.sort([0.0, 0.0, 0.0, 0.0, 8.0 / R_S, 8.0 / R_S]),
}
# Second derivatives of V along and across the bond: V''(r) and V'(r)/r = -f/r.
V_SECOND = {"compressed": 96.0, "equilibrium": 32.0, "stretched": 0.0}
V_FIRST_OVER_R = {"compressed": -12.0 / R_C, "equilibrium": 0.0, "stretched": 4.0 / R_S}


def geometry(r):
    return np.vstack([R1, R1 + r * N_STAR])


def hessian_at(r, **overrides):
    return morse_hessian(geometry(r), **{**PARAMS, **overrides})


def transverse_unit_vectors():
    """Two orthonormal vectors orthogonal to N_STAR."""
    t1 = np.cross(N_STAR, [1.0, 0.0, 0.0])
    t1 /= np.linalg.norm(t1)
    t2 = np.cross(N_STAR, t1)
    return t1, t2


# ----------------------------------------------------------- structure
@pytest.mark.parametrize("distance_name", list(DISTANCES))
def test_hessian_is_exactly_symmetric(distance_name):
    H = hessian_at(DISTANCES[distance_name])
    np.testing.assert_array_equal(H, H.T)


@pytest.mark.parametrize("distance_name", list(DISTANCES))
def test_hessian_block_structure(distance_name):
    H = hessian_at(DISTANCES[distance_name])
    K = H[:3, :3]
    np.testing.assert_array_equal(H[3:, 3:], K)
    np.testing.assert_array_equal(H[:3, 3:], -K)
    np.testing.assert_array_equal(H[3:, :3], -K)


@pytest.mark.parametrize("distance_name", list(DISTANCES))
def test_longitudinal_and_transverse_curvatures_of_K(distance_name):
    # n^T K n = V''(r);  t^T K t = V'(r)/r = -f(r)/r for t perpendicular to n.
    K = hessian_at(DISTANCES[distance_name])[:3, :3]
    assert N_STAR @ K @ N_STAR == pytest.approx(V_SECOND[distance_name], abs=TOL, rel=0)
    for t in transverse_unit_vectors():
        assert t @ K @ t == pytest.approx(V_FIRST_OVER_R[distance_name], abs=TOL, rel=0)
        assert t @ K @ N_STAR == pytest.approx(0.0, abs=TOL, rel=0)


# ------------------------------------------------------ eigenvalue table
@pytest.mark.parametrize("distance_name", list(DISTANCES))
def test_eigenvalues_match_the_table(distance_name):
    H = hessian_at(DISTANCES[distance_name])
    np.testing.assert_allclose(
        np.linalg.eigvalsh(H), EXPECTED_EIGENVALUES[distance_name], atol=TOL, rtol=0
    )


@pytest.mark.parametrize("distance_name", list(DISTANCES))
def test_common_translations_are_in_the_kernel(distance_name):
    H = hessian_at(DISTANCES[distance_name])
    for v in np.eye(3):
        np.testing.assert_allclose(H @ np.concatenate([v, v]), np.zeros(6), atol=TOL, rtol=0)


@pytest.mark.parametrize("distance_name", list(DISTANCES))
def test_relative_displacements_are_eigenvectors(distance_name):
    H = hessian_at(DISTANCES[distance_name])
    longitudinal = np.concatenate([-N_STAR, N_STAR])
    np.testing.assert_allclose(
        H @ longitudinal, 2.0 * V_SECOND[distance_name] * longitudinal, atol=TOL, rtol=0
    )
    for t in transverse_unit_vectors():
        transverse = np.concatenate([-t, t])
        np.testing.assert_allclose(
            H @ transverse, 2.0 * V_FIRST_OVER_R[distance_name] * transverse, atol=TOL, rtol=0
        )


# --------------------------------------------- consistency with the forces
def finite_difference_hessian(x, h=1e-5):
    """H_ij = -dF_i/dxi_j from central differences of the A.2 forces."""
    def forces(vec):
        return morse_energy_and_forces(vec.reshape(2, 3), **PARAMS)[1].reshape(6)

    H = np.empty((6, 6))
    for j in range(6):
        e = np.zeros(6)
        e[j] = h
        H[:, j] = -(forces(x + e) - forces(x - e)) / (2 * h)
    return H


@pytest.mark.parametrize("distance_name", list(DISTANCES))
def test_hessian_matches_finite_differences_of_forces(distance_name):
    X = geometry(DISTANCES[distance_name])
    fd = finite_difference_hessian(X.reshape(6))
    assert np.max(np.abs(fd - morse_hessian(X, **PARAMS))) < 1e-6


# -------------------------------------------- A.3 symmetries: H(Y) = U H U^T
I2, I3 = np.eye(2), np.eye(3)
SWAP = np.array([[0.0, 1.0], [1.0, 0.0]])
T_VEC = np.array([1.0, -2.0, 0.5])
Q_Z = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
S_X = np.diag([-1.0, 1.0, 1.0])
Q_COMP = np.array([[1.0, -2.0, 2.0], [2.0, 2.0, 1.0], [-2.0, 1.0, 2.0]]) / 3.0
TRANSFORMS = {
    "translation": (I2, I3, T_VEC),
    "quarter_turn_z": (I2, Q_Z, np.zeros(3)),
    "reflection_x": (I2, S_X, np.zeros(3)),
    "swap": (SWAP, I3, np.zeros(3)),
    "composition": (SWAP, Q_COMP, T_VEC),
}


@pytest.mark.parametrize("transform_name", list(TRANSFORMS))
@pytest.mark.parametrize("distance_name", list(DISTANCES))
def test_hessian_equivariance(distance_name, transform_name):
    P, Q, t = TRANSFORMS[transform_name]
    X = geometry(DISTANCES[distance_name])
    Y = P @ X @ Q.T + np.outer(np.ones(2), t)
    U = np.kron(P, Q)
    np.testing.assert_allclose(
        morse_hessian(Y, **PARAMS), U @ morse_hessian(X, **PARAMS) @ U.T, atol=TOL, rtol=0
    )


# ----------------- rotations: H (W x) = -W^T grad E, zero only at equilibrium
def skew(w):
    return np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])


@pytest.mark.parametrize("axis", [0, 1, 2], ids=["about_x", "about_y", "about_z"])
@pytest.mark.parametrize("distance_name", list(DISTANCES))
def test_rotation_generators_are_null_vectors_only_at_equilibrium(distance_name, axis):
    X = geometry(DISTANCES[distance_name])
    W = np.kron(np.eye(2), skew(np.eye(3)[axis]))        # acts on stacked coordinates
    forces = morse_energy_and_forces(X, **PARAMS)[1].reshape(6)
    H = morse_hessian(X, **PARAMS)
    # Differentiating E(R x) = E(x) twice gives H W x = W grad E = -W F.
    np.testing.assert_allclose(H @ (W @ X.reshape(6)), -W @ forces, atol=TOL, rtol=0)
    if distance_name == "equilibrium":
        np.testing.assert_allclose(H @ (W @ X.reshape(6)), np.zeros(6), atol=TOL, rtol=0)
    else:
        assert np.linalg.norm(H @ (W @ X.reshape(6))) > 1e-3


def test_kernel_dimension_drops_away_from_equilibrium():
    dims = {
        name: int(np.sum(np.abs(np.linalg.eigvalsh(hessian_at(r))) < TOL))
        for name, r in DISTANCES.items()
    }
    assert dims["equilibrium"] == 5
    assert dims["compressed"] == 3          # only the translations remain
    assert dims["stretched"] == 4           # translations + inflection point


# -------------------------------------------------- other parameter set
def test_other_parameters_detect_hardcoded_constants():
    params = dict(D_e=2.0, a=1.0, r_e=1.0)
    r = 1.0 + np.log(2.0)                    # u = 1/2: V'' = 0, V' = 1
    H = morse_hessian([[0.0, 0.0, 0.0], [r, 0.0, 0.0]], **params)
    np.testing.assert_allclose(
        np.linalg.eigvalsh(H), [0.0, 0.0, 0.0, 0.0, 2.0 / r, 2.0 / r], atol=TOL, rtol=0
    )


# ----------------------------------------------------- perturbed model (A.3)
LAMBDA = 0.1
E_Z = np.array([0.0, 0.0, 1.0])


def test_perturbed_hessian_gains_a_vibration_out_of_the_plane():
    # Equilibrium bond in the xy plane; the Hessian of E + lambda dz^2 is H + 2 lambda B^T ez ez^T B.
    n = np.array([4.0, 3.0, 0.0]) / 5.0
    X = np.vstack([np.zeros(3), R_E * n])
    H = morse_hessian(X, **PARAMS)
    Kz = 2.0 * LAMBDA * np.outer(E_Z, E_Z)
    H_pert = H + np.block([[Kz, -Kz], [-Kz, Kz]])

    morse_eigs = np.linalg.eigvalsh(H)
    pert_eigs = np.linalg.eigvalsh(H_pert)
    np.testing.assert_allclose(morse_eigs, [0, 0, 0, 0, 0, 64.0], atol=TOL, rtol=0)
    np.testing.assert_allclose(pert_eigs, [0, 0, 0, 0, 4 * LAMBDA, 64.0], atol=TOL, rtol=0)
    assert int(np.sum(np.abs(morse_eigs) < TOL)) == 5   # kernel of the Morse Hessian
    assert int(np.sum(np.abs(pert_eigs) < TOL)) == 4    # kernel of the perturbed one

    # The extra eigenvector is the relative displacement along z.
    relative_z = np.concatenate([-E_Z, E_Z])
    np.testing.assert_allclose(H_pert @ relative_z, 4 * LAMBDA * relative_z, atol=TOL, rtol=0)
    np.testing.assert_allclose(H @ relative_z, np.zeros(6), atol=TOL, rtol=0)


# ------------------------------------------------------------- interface
def test_output_shape_dtype_and_input_preserved():
    X = geometry(R_S)
    copy = X.copy()
    H = morse_hessian(X, **PARAMS)
    assert isinstance(H, np.ndarray) and H.shape == (6, 6) and H.dtype == np.float64
    np.testing.assert_array_equal(X, copy)


def test_integer_array_is_accepted():
    X = np.array([[0, 0, 0], [1, 0, 0]])
    H = morse_hessian(X, **PARAMS)
    np.testing.assert_allclose(
        H, morse_hessian(X.astype(float), **PARAMS), atol=0, rtol=0
    )
    assert X.dtype == np.array([[0, 0, 0], [1, 0, 0]]).dtype


@pytest.mark.parametrize("shape", [(3, 2), (6,), (2, 2), (1, 2, 3)])
def test_wrong_shape(shape):
    with pytest.raises(ValueError):
        morse_hessian(np.ones(shape), **PARAMS)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_coordinate(bad):
    X = geometry(R_S)
    X[0, 1] = bad
    with pytest.raises(ValueError):
        morse_hessian(X, **PARAMS)


@pytest.mark.parametrize(
    "X",
    [
        np.array([[0, 0, 0], [1, 0, 0]], dtype=complex),
        np.array([[0, 0, 0], [1, 0, 0]], dtype=bool),
        np.array([["0", "0", "0"], ["1", "0", "0"]]),
    ],
    ids=["complex", "bool", "str"],
)
def test_unsupported_dtype(X):
    with pytest.raises(ValueError):
        morse_hessian(X, **PARAMS)


def test_coincident_nuclei():
    with pytest.raises(ValueError, match="coincide"):
        morse_hessian(np.ones((2, 3)), **PARAMS)


@pytest.mark.parametrize("name", ["D_e", "a", "r_e"])
@pytest.mark.parametrize("bad", [-1.0, 0.0, np.nan, np.inf])
def test_invalid_parameter(name, bad):
    with pytest.raises(ValueError):
        morse_hessian(geometry(R_S), **{**PARAMS, name: bad})
