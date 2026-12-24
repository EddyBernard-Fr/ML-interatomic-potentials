"""Tests for the RHF/STO-3G energy of H2 (B.1).

Run with the environment that has PySCF:

    python -m pytest -q tests/test_quantum.py

The module is skipped when PySCF is not installed, so that the tests of part A
keep running in the environment of part A.
"""

import numpy as np
import pytest

pytest.importorskip("pyscf")

from experiments.b1_h2 import geometries, reconstruct_energy  # noqa: E402
from mlip import quantum  # noqa: E402
from mlip.morse import morse_energy  # noqa: E402
from mlip.quantum import _converged_rhf, h2_rhf  # noqa: E402

# Independent copies of the CODATA 2022 constants and of the published value.
A0_ANG = 0.529177210544
EH_EV = 27.211386245981
U_PUBLISHED_HA = -1.116759307396
U_PUBLISHED_EV = -30.388569
MORSE_PARAMS = dict(D_e=4.0, a=2.0, r_e=0.750)

FIELDS = {"r_ang", "e_el_ha", "e_nn_ha", "e_tot_ha", "e_tot_ev", "converged"}
CASES = ["G1", "G2", "G3"]


def assert_abs_close(value, reference, atol, label):
    """Absolute comparison only (rtol = 0), with an explicit tolerance."""
    assert np.isclose(value, reference, rtol=0.0, atol=atol), (
        f"{label}: {value!r} differs from {reference!r} by "
        f"{abs(value - reference):.3e} (tolerance {atol:g})"
    )


# --------------------------------------------------- shared calculations
@pytest.fixture(scope="module")
def geoms():
    return geometries()


@pytest.fixture(scope="module")
def public_calls(geoms):
    # Save the inputs around the actual calls to the public API.
    calls = {}
    for name, X in geoms.items():
        before = X.copy()
        result = h2_rhf(X)
        calls[name] = (result, before, X.copy())
    return calls


@pytest.fixture(scope="module")
def results(public_calls):
    return {name: call[0] for name, call in public_calls.items()}


@pytest.fixture(scope="module")
def mf_g1(geoms):
    # Share this state between shape and contraction checks. The public API
    # remains exercised independently for all three geometries in results.
    return _converged_rhf(geoms["G1"])


@pytest.fixture(scope="module")
def reconstruction(mf_g1):
    return reconstruct_energy(mf_g1)


# ------------------------------------------------------ output structure
@pytest.mark.parametrize("name", CASES)
def test_result_fields_and_types(results, name):
    res = results[name]
    assert set(res) == FIELDS
    assert res["converged"] is True
    for key in FIELDS - {"converged"}:
        assert isinstance(res[key], float) and np.isfinite(res[key])


@pytest.mark.parametrize("name", CASES)
def test_distance_is_the_norm_of_the_row_difference(geoms, results, name):
    X = geoms[name]
    assert_abs_close(results[name]["r_ang"], np.linalg.norm(X[1] - X[0]), 1e-12, name)


def test_reference_distances(results):
    assert_abs_close(results["G1"]["r_ang"], 0.740, 1e-12, "G1")
    assert_abs_close(results["G2"]["r_ang"], 0.740, 1e-12, "G2")
    assert_abs_close(results["G3"]["r_ang"], 0.750, 1e-12, "G3")


@pytest.mark.parametrize("name", CASES)
def test_ev_conversion(results, name):
    res = results[name]
    assert_abs_close(res["e_tot_ev"], res["e_tot_ha"] * EH_EV, 1e-9, name)


# ---------------------------------------------- orders of magnitude (G1)
def test_g1_total_energy_in_hartree(results):
    assert_abs_close(results["G1"]["e_tot_ha"], U_PUBLISHED_HA, 1e-7, "U(G1) in Eh")


def test_g1_total_energy_in_ev(results):
    assert_abs_close(results["G1"]["e_tot_ev"], U_PUBLISHED_EV, 1e-5, "U(G1) in eV")


def test_g1_orders_of_magnitude(results):
    res = results["G1"]
    assert_abs_close(res["r_ang"] / A0_ANG, 1.39839733, 1e-7, "r0 / a0")
    assert_abs_close(res["e_nn_ha"], 0.71510434, 1e-7, "V_NN in Eh")
    assert_abs_close(res["e_el_ha"], -1.83186365, 1e-7, "E_el in Eh")


# --------------------------------------------- consistency of the energies
@pytest.mark.parametrize("name", CASES)
def test_total_energy_is_electronic_plus_nuclear(results, name):
    res = results[name]
    gap = res["e_tot_ha"] - res["e_el_ha"] - res["e_nn_ha"]
    assert_abs_close(gap, 0.0, 1e-9, f"U - E_el - V_NN ({name})")


@pytest.mark.parametrize("name", CASES)
def test_nuclear_repulsion_is_a0_over_r(results, name):
    res = results[name]
    assert_abs_close(res["e_nn_ha"], A0_ANG / res["r_ang"], 1e-8, f"V_NN ({name})")


def test_energy_is_invariant_under_rotation_translation_and_permutation(results):
    assert_abs_close(results["G1"]["e_tot_ha"], results["G2"]["e_tot_ha"], 1e-9, "U(G1) - U(G2)")


# ------------------------------- reconstruction from the integrals (G1)
def test_integral_shapes(mf_g1):
    mf = mf_g1
    assert mf.mol.intor("int1e_ovlp").shape == (2, 2)
    assert mf.get_hcore().shape == (2, 2)
    assert mf.mol.intor("int2e", aosym="s1").shape == (2, 2, 2, 2)


def test_bonding_orbital_is_normalised(reconstruction):
    assert_abs_close(reconstruction["c_s_c"], 1.0, 1e-12, "c^T S c")


def test_reconstructed_energy_matches_pyscf(results, reconstruction):
    assert_abs_close(reconstruction["urec"], results["G1"]["e_tot_ha"], 1e-8, "U_rec - U")


def test_reconstructed_nuclear_repulsion(results, reconstruction):
    assert_abs_close(reconstruction["v_nn"], results["G1"]["e_nn_ha"], 1e-8, "V_NN (rebuilt)")


# ------------------------------------------------- comparison with Morse
def test_variation_between_the_two_distances_is_opposite_to_morse(results):
    d_u = results["G3"]["e_tot_ev"] - results["G1"]["e_tot_ev"]
    d_v = morse_energy(0.750, **MORSE_PARAMS) - morse_energy(0.740, **MORSE_PARAMS)
    # Morse (minimum at 0.750 A): the energy decreases from 0.740 to 0.750 A.
    assert d_v < 0.0
    # The RHF/STO-3G secant slope is positive on this interval.
    # The two endpoints alone do not locate the minimum.
    assert d_u > 0.0


# ------------------------------------------------------------- interface
def test_input_is_not_modified(public_calls):
    for _, before, after in public_calls.values():
        np.testing.assert_array_equal(after, before)


def test_integer_positions_are_accepted():
    X = np.array([[0, 0, 0], [0, 0, 1]])
    before = X.copy()
    res = h2_rhf(X)
    np.testing.assert_array_equal(X, before)
    assert X.dtype == before.dtype
    assert_abs_close(res["r_ang"], 1.0, 1e-15, "r")


@pytest.mark.parametrize("shape", [(3, 2), (6,), (2, 2), (1, 2, 3)])
def test_wrong_shape(shape):
    with pytest.raises(ValueError):
        h2_rhf(np.ones(shape))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_coordinate(geoms, bad):
    X = geoms["G1"].copy()
    X[1, 2] = bad
    with pytest.raises(ValueError):
        h2_rhf(X)


def test_identical_positions(geoms):
    X = np.vstack([geoms["G2"][0], geoms["G2"][0]])
    with pytest.raises(ValueError):
        h2_rhf(X)


@pytest.mark.parametrize(
    "X",
    [
        np.array([[0, 0, 0], [0, 0, 1]], dtype=complex),
        np.array([[0, 0, 0], [0, 0, 1]], dtype=bool),
        np.array([["0", "0", "0"], ["0", "0", "1"]]),
    ],
    ids=["complex", "bool", "str"],
)
def test_unsupported_dtype(X):
    with pytest.raises(ValueError):
        h2_rhf(X)


# ----------------------------------------------------------- SCF failures
class _FakeRHF:
    """Stand-in for scf.RHF to exercise failure paths without running SCF."""

    converged = False
    e_tot = -1.0

    def __init__(self, mol):
        self.mol = mol

    def kernel(self):
        return self.e_tot


def test_scf_failure_raises_runtime_error_with_the_distance(monkeypatch, geoms):
    monkeypatch.setattr(quantum.scf, "RHF", _FakeRHF)
    with pytest.raises(RuntimeError, match=r"0\.740000"):
        h2_rhf(geoms["G1"])


def test_non_finite_energy_raises_runtime_error_with_the_distance(monkeypatch, geoms):
    class _NanRHF(_FakeRHF):
        converged = True
        e_tot = float("nan")

    monkeypatch.setattr(quantum.scf, "RHF", _NanRHF)
    with pytest.raises(RuntimeError, match=r"0\.750000"):
        h2_rhf(geoms["G3"])
