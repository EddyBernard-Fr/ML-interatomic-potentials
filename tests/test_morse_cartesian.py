"""Tests for the Cartesian energy and forces of a Morse diatomic."""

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

# (name, distance, energy, F1, F2, projection of F2 on n_star)
CASES = [
    ("compressed", R_C, -3.0, np.array([-24, 36, -72]) / 7, np.array([24, -36, 72]) / 7, 12.0),
    ("equilibrium", R_E, -4.0, np.zeros(3), np.zeros(3), 0.0),
    ("stretched", R_S, -3.0, np.array([8, -12, 24]) / 7, np.array([-8, 12, -24]) / 7, -4.0),
]
IDS = [c[0] for c in CASES]


def geometry(r):
    """Two-nucleus geometry built from the distance r."""
    return np.vstack([R1, R1 + r * N_STAR])


def assert_close(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=TOL, rtol=0)


# --------------------------------------------------------------- exact values
@pytest.mark.parametrize("name, r, energy, f1, f2, proj", CASES, ids=IDS)
def test_exact_energy_and_forces(name, r, energy, f1, f2, proj):
    e, forces = morse_energy_and_forces(geometry(r), **PARAMS)
    assert e == pytest.approx(energy, abs=TOL, rel=0)
    assert_close(forces[0], f1)
    assert_close(forces[1], f2)


@pytest.mark.parametrize("name, r, energy, f1, f2, proj", CASES, ids=IDS)
def test_net_force_and_torque_vanish(name, r, energy, f1, f2, proj):
    pos = geometry(r)
    _, forces = morse_energy_and_forces(pos, **PARAMS)
    assert_close(forces.sum(axis=0), np.zeros(3))
    torque = np.cross(pos, forces).sum(axis=0)  # about the origin
    assert_close(torque, np.zeros(3))


@pytest.mark.parametrize("name, r, energy, f1, f2, proj", CASES, ids=IDS)
def test_force_projection_on_bond_has_right_sign(name, r, energy, f1, f2, proj):
    _, forces = morse_energy_and_forces(geometry(r), **PARAMS)
    assert forces[1] @ N_STAR == pytest.approx(proj, abs=TOL, rel=0)
    assert forces[0] @ N_STAR == pytest.approx(-proj, abs=TOL, rel=0)


def test_swapped_force_rows_would_be_detected():
    # Swapping the rows keeps the net force, the torque and the norms correct,
    # but flips the radial projection: only F2 . n reveals the error.
    _, forces = morse_energy_and_forces(geometry(R_S), **PARAMS)
    swapped = forces[::-1]
    assert_close(swapped.sum(axis=0), np.zeros(3))
    assert swapped[1] @ N_STAR > 0 > forces[1] @ N_STAR


def test_oblique_bond_in_xy_plane():
    n = np.array([4.0, 3.0, 0.0]) / 5.0
    positions = np.vstack([np.zeros(3), R_S * n])
    e, forces = morse_energy_and_forces(positions, **PARAMS)
    assert e == pytest.approx(-3.0, abs=TOL, rel=0)
    assert_close(forces, [[3.2, 2.4, 0.0], [-3.2, -2.4, 0.0]])
    assert np.linalg.norm(forces[0]) == pytest.approx(4.0, abs=TOL, rel=0)


def test_other_parameters_along_x():
    params = dict(D_e=2.0, a=1.0, r_e=1.0)
    r = 1.0 + np.log(2.0)
    e, forces = morse_energy_and_forces([[0.0, 0.0, 0.0], [r, 0.0, 0.0]], **params)
    assert e == pytest.approx(-1.5, abs=TOL, rel=0)
    assert_close(forces, [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])


# ------------------------------------------------------------------- gradient
def finite_difference_forces(pos, h=1e-5):
    """Central differences of the energy along each Cartesian coordinate.

    The distance is recomputed on each displaced geometry and passed directly
    to morse_energy, independently of the force code.
    """
    pos = np.asarray(pos, dtype=np.float64)
    fd = np.empty((2, 3))
    for i in range(2):
        for alpha in range(3):
            minus = pos.copy()
            plus = pos.copy()
            minus[i, alpha] -= h
            plus[i, alpha] += h
            e_minus = morse_energy(np.linalg.norm(minus[1] - minus[0]), **PARAMS)
            e_plus = morse_energy(np.linalg.norm(plus[1] - plus[0]), **PARAMS)
            fd[i, alpha] = (e_minus - e_plus) / (2 * h)
    return fd


@pytest.mark.parametrize("name, r, energy, f1, f2, proj", CASES, ids=IDS)
def test_forces_match_finite_differences(name, r, energy, f1, f2, proj):
    pos = geometry(r)
    _, forces = morse_energy_and_forces(pos, **PARAMS)
    fd = finite_difference_forces(pos)
    assert np.max(np.abs(fd - forces)) < 1e-7


# ------------------------------------------------------------------ interface
def test_output_types_and_shapes():
    e, forces = morse_energy_and_forces(geometry(R_S), **PARAMS)
    assert isinstance(e, float)
    assert isinstance(forces, np.ndarray)
    assert forces.shape == (2, 3)
    assert forces.dtype == np.float64


def test_input_is_preserved():
    pos = geometry(R_S)
    copy = pos.copy()
    morse_energy_and_forces(pos, **PARAMS)
    np.testing.assert_array_equal(pos, copy)

    int_pos = np.array([[0, 0, 0], [1, 0, 0]])
    int_copy = int_pos.copy()
    morse_energy_and_forces(int_pos, **PARAMS)
    np.testing.assert_array_equal(int_pos, int_copy)
    assert int_pos.dtype == int_copy.dtype


def test_integer_array_is_accepted():
    pos = np.array([[0, 0, 0], [1, 0, 0]])
    e, forces = morse_energy_and_forces(pos, **PARAMS)
    assert e == pytest.approx(morse_energy(1.0, **PARAMS), abs=TOL, rel=0)
    assert forces[0, 0] > 0 > forces[1, 0]  # stretched: attraction
    assert forces.dtype == np.float64


def test_negative_and_zero_coordinates_are_allowed():
    pos = np.array([[-1.0, 0.0, -2.0], [0.0, 0.0, -2.0]])
    e, forces = morse_energy_and_forces(pos, **PARAMS)
    assert e == pytest.approx(morse_energy(1.0, **PARAMS), abs=TOL, rel=0)
    assert_close(forces[0] + forces[1], np.zeros(3))


@pytest.mark.parametrize("shape", [(3, 2), (6,), (2, 2), (1, 2, 3)])
def test_wrong_shape(shape):
    with pytest.raises(ValueError):
        morse_energy_and_forces(np.ones(shape), **PARAMS)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_coordinate(bad):
    pos = geometry(R_S)
    pos[1, 2] = bad
    with pytest.raises(ValueError):
        morse_energy_and_forces(pos, **PARAMS)


@pytest.mark.parametrize(
    "pos",
    [
        np.array([[0, 0, 0], [1, 0, 0]], dtype=complex),
        np.array([[0, 0, 0], [1, 0, 0]], dtype=bool),
        np.array([["0", "0", "0"], ["1", "0", "0"]]),
    ],
    ids=["complex", "bool", "str"],
)
def test_unsupported_dtype(pos):
    with pytest.raises(ValueError):
        morse_energy_and_forces(pos, **PARAMS)


@pytest.mark.parametrize("dtype", [float, int])
def test_coincident_nuclei(dtype):
    pos = np.array([[0.3, -1.0, 2.0], [0.3, -1.0, 2.0]]).astype(dtype)
    with pytest.raises(ValueError, match="coincide"):
        morse_energy_and_forces(pos, **PARAMS)


@pytest.mark.parametrize("name", ["D_e", "a", "r_e"])
@pytest.mark.parametrize("bad", [-1.0, 0.0, np.nan, np.inf])
def test_invalid_parameter(name, bad):
    params = dict(PARAMS, **{name: bad})
    with pytest.raises(ValueError):
        morse_energy_and_forces(geometry(R_S), **params)