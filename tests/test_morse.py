"""Tests for the analytical Morse reference (mlip.morse)."""

import numpy as np
import pytest

from mlip.morse import morse_energy, morse_radial_force

PARAMS = dict(D_e=4.0, a=2.0, r_e=0.75)
EXACT_TOL = 1e-12

R_C = PARAMS["r_e"] - np.log(3.0 / 2.0) / PARAMS["a"]
R_E = PARAMS["r_e"]
R_S = PARAMS["r_e"] + np.log(2.0) / PARAMS["a"]


# --------------------------------------------------------------- exact values
@pytest.mark.parametrize(
    "r, expected",
    [(R_C, -3.0), (R_E, -4.0), (R_S, -3.0)],
    ids=["compressed", "equilibrium", "stretched"],
)
def test_exact_energies(r, expected):
    assert morse_energy(r, **PARAMS) == pytest.approx(expected, abs=EXACT_TOL, rel=0)


@pytest.mark.parametrize(
    "r, expected",
    [(R_C, 12.0), (R_E, 0.0), (R_S, -4.0)],
    ids=["compressed", "equilibrium", "stretched"],
)
def test_exact_forces(r, expected):
    assert morse_radial_force(r, **PARAMS) == pytest.approx(
        expected, abs=EXACT_TOL, rel=0
    )


def test_reference_distances_decimals():
    assert R_C == pytest.approx(0.547267446, abs=1e-9)
    assert R_S == pytest.approx(1.096573590, abs=1e-9)


def test_force_signs_and_opposite_forces_at_equal_energy():
    # Same energy (-3 eV) on both sides of the minimum, opposite force signs.
    assert morse_energy(R_C, **PARAMS) == pytest.approx(morse_energy(R_S, **PARAMS))
    assert morse_radial_force(R_C, **PARAMS) > 0  # repulsion
    assert morse_radial_force(R_S, **PARAMS) < 0  # attraction


def test_dissociation_limit_is_zero():
    assert morse_energy(50.0, **PARAMS) == pytest.approx(0.0, abs=EXACT_TOL)
    assert morse_radial_force(50.0, **PARAMS) == pytest.approx(0.0, abs=EXACT_TOL)


# ------------------------------------------------------ differential coherence
@pytest.mark.parametrize("r", [0.50, 0.65, 0.75, 0.95, 1.20, 1.60])
def test_force_matches_finite_difference_of_energy(r):
    h = 1e-5
    f_h = -(morse_energy(r + h, **PARAMS) - morse_energy(r - h, **PARAMS)) / (2 * h)
    assert abs(f_h - morse_radial_force(r, **PARAMS)) < 1e-7


# ------------------------------------------------------------------ interface
def test_scalar_input_returns_scalar():
    assert np.ndim(morse_energy(0.9, **PARAMS)) == 0
    assert np.ndim(morse_radial_force(0.9, **PARAMS)) == 0


def test_array_shape_preserved():
    r = np.linspace(0.5, 1.6, 6).reshape(2, 3)
    assert morse_energy(r, **PARAMS).shape == (2, 3)
    assert morse_radial_force(r, **PARAMS).shape == (2, 3)


def test_array_matches_scalar_evaluation():
    r = np.array([[R_C, R_E, R_S], [0.5, 1.2, 1.6]])
    e = morse_energy(r, **PARAMS)
    f = morse_radial_force(r, **PARAMS)
    for idx in np.ndindex(r.shape):
        assert e[idx] == pytest.approx(morse_energy(r[idx], **PARAMS), abs=EXACT_TOL)
        assert f[idx] == pytest.approx(
            morse_radial_force(r[idx], **PARAMS), abs=EXACT_TOL
        )


def test_input_array_not_modified():
    r = np.array([[0.5, 0.75, 1.0], [1.2, 1.4, 1.6]])
    r_copy = r.copy()
    morse_energy(r, **PARAMS)
    morse_radial_force(r, **PARAMS)
    np.testing.assert_array_equal(r, r_copy)


@pytest.mark.parametrize("func", [morse_energy, morse_radial_force])
class TestDomain:
    def test_zero_distance_in_array(self, func):
        with pytest.raises(ValueError):
            func(np.array([0.5, 0.0, 1.0]), **PARAMS)

    def test_zero_scalar_distance(self, func):
        with pytest.raises(ValueError):
            func(0.0, **PARAMS)

    def test_negative_distance(self, func):
        with pytest.raises(ValueError):
            func(-0.5, **PARAMS)

    @pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
    def test_non_finite_distance(self, func, bad):
        with pytest.raises(ValueError):
            func(np.array([0.5, bad]), **PARAMS)
        with pytest.raises(ValueError):
            func(bad, **PARAMS)

    @pytest.mark.parametrize("name", ["D_e", "a", "r_e"])
    @pytest.mark.parametrize("bad", [-1.0, 0.0, np.nan, np.inf])
    def test_invalid_parameter(self, func, name, bad):
        params = dict(PARAMS, **{name: bad})
        with pytest.raises(ValueError):
            func(0.9, **params)


# ------------------------------------------------------- other parameter set
def test_other_parameters_detect_hardcoded_constants():
    params = dict(D_e=2.0, a=1.0, r_e=1.0)
    r = params["r_e"] + np.log(2.0) / params["a"]
    assert morse_energy(r, **params) == pytest.approx(-1.5, abs=EXACT_TOL, rel=0)
    assert morse_radial_force(r, **params) == pytest.approx(-1.0, abs=EXACT_TOL, rel=0)