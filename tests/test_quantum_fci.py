"""Tests for the functions added to mlip/quantum.py in B.3.

Covered: the ``basis`` argument of the private RHF solver, ``h_atom_energy_ha``,
``h2_rhf_fci`` and its private helpers ``_solve_h2_rhf_fci`` / ``_fci_record``.

Run with the environment that has PySCF:

    python -m pytest -q tests/test_quantum_fci.py

The module is skipped when PySCF is not installed. Tests whose name contains
``ccpvdz`` use the cc-pVDZ basis (10 molecular orbitals for H2).
"""

import numpy as np
import pytest

pytest.importorskip("pyscf")

from experiments.b1_h2 import geometries  # noqa: E402
from mlip import quantum  # noqa: E402
from mlip.quantum import (  # noqa: E402
    HARTREE_EV,
    _solve_h2_rhf,
    _solve_h2_rhf_fci,
    h2_rhf,
    h2_rhf_fci,
    h_atom_energy_ha,
)

BASIS = "sto-3g"
U_RHF_PUBLISHED = -1.116759307396      # Eh, STO-3G, 0.740 A
U_FCI_PUBLISHED = -1.137283834489      # Eh, STO-3G, 0.740 A
E_H_STO3G = -0.46658185                # Eh, H atom, STO-3G (published, 8 decimals)
E_H_COMPLETE = -0.5                    # Eh, H atom in the complete basis
DISTANCES = [0.400, 0.740, 1.500, 3.000, 5.000]
RECORD_KEYS = {
    "basis", "r_ang", "norb", "e_rhf_ha", "e_fci_ha", "e_corr_ha", "s2",
    "occupations", "trace_gamma", "rhf_converged", "fci_converged",
}


def axial(r):
    """H2 with the first nucleus at the origin and the second at (0, 0, r), in A."""
    return np.vstack([np.zeros(3), [0.0, 0.0, r]])


# --------------------------------------------------- shared calculations
@pytest.fixture(scope="module")
def records():
    return {r: h2_rhf_fci(axial(r), basis=BASIS) for r in DISTANCES}


@pytest.fixture(scope="module")
def e_atom():
    return h_atom_energy_ha(BASIS)


# ------------------------------------------------------ atom: h_atom_energy_ha
def test_atom_energy_is_a_finite_float(e_atom):
    assert type(e_atom) is float and np.isfinite(e_atom)


def test_atom_energy_respects_the_variational_bound(e_atom):
    assert e_atom >= E_H_COMPLETE - 1e-12


def test_atom_energy_in_sto3g_matches_the_published_value(e_atom):
    assert abs(e_atom - E_H_STO3G) < 1e-6


def test_atom_energy_default_basis_is_sto3g(e_atom):
    assert h_atom_energy_ha() == pytest.approx(e_atom, abs=1e-12, rel=0)


def test_ccpvdz_atom_energy_is_below_sto3g_and_above_the_bound(e_atom):
    e = h_atom_energy_ha("cc-pvdz")
    assert E_H_COMPLETE - 1e-12 <= e < e_atom


# ------------------------------------------------ basis argument (private solver)
def test_private_solver_default_basis_is_unchanged_from_h2_rhf():
    mf, r = _solve_h2_rhf(axial(0.74))
    assert r == pytest.approx(0.74, abs=1e-15, rel=0)
    assert float(mf.e_tot) == pytest.approx(h2_rhf(axial(0.74))["e_tot_ha"], abs=1e-12, rel=0)


def test_private_solver_accepts_the_basis_keyword():
    mf, _ = _solve_h2_rhf(axial(0.74), basis=BASIS)
    assert float(mf.e_tot) == pytest.approx(U_RHF_PUBLISHED, abs=1e-7, rel=0)


def test_basis_is_keyword_only():
    with pytest.raises(TypeError):
        _solve_h2_rhf(axial(0.74), BASIS)
    with pytest.raises(TypeError):
        h2_rhf_fci(axial(0.74), BASIS)


@pytest.mark.parametrize("bad", ["", "   ", None, 3, b"sto-3g", ["sto-3g"]])
def test_invalid_basis_raises_value_error(bad):
    with pytest.raises(ValueError):
        h_atom_energy_ha(bad)
    with pytest.raises(ValueError):
        _solve_h2_rhf(axial(0.74), basis=bad)
    with pytest.raises(ValueError):
        h2_rhf_fci(axial(0.74), basis=bad)


# --------------------------------------------------------- h2_rhf_fci: structure
@pytest.mark.parametrize("r", DISTANCES)
def test_record_fields_and_types(records, r):
    rec = records[r]
    assert set(rec) == RECORD_KEYS
    assert rec["basis"] == BASIS
    assert rec["r_ang"] == pytest.approx(r, abs=1e-12, rel=0)
    assert isinstance(rec["norb"], int) and rec["norb"] == 2
    for key in ("e_rhf_ha", "e_fci_ha", "e_corr_ha", "s2", "trace_gamma"):
        assert type(rec[key]) is float and np.isfinite(rec[key])
    assert rec["rhf_converged"] is True and rec["fci_converged"] is True
    occ = rec["occupations"]
    assert isinstance(occ, np.ndarray) and occ.dtype == np.float64 and occ.shape == (2,)


def test_default_basis_is_sto3g(records):
    rec = h2_rhf_fci(axial(0.74))
    assert rec["basis"] == BASIS
    assert rec["e_fci_ha"] == pytest.approx(records[0.740]["e_fci_ha"], abs=1e-12, rel=0)


@pytest.mark.parametrize("r", DISTANCES)
def test_correlation_energy_is_the_difference(records, r):
    rec = records[r]
    assert rec["e_corr_ha"] == rec["e_fci_ha"] - rec["e_rhf_ha"]


# --------------------------------------------------------- published values
def test_rhf_and_fci_energies_at_0740_match_the_published_values(records):
    rec = records[0.740]
    assert abs(rec["e_rhf_ha"] - U_RHF_PUBLISHED) < 1e-7
    assert abs(rec["e_fci_ha"] - U_FCI_PUBLISHED) < 1e-7


def test_rhf_part_is_the_h2_rhf_energy(records):
    assert records[0.740]["e_rhf_ha"] == pytest.approx(
        h2_rhf(axial(0.74))["e_tot_ha"], abs=1e-10, rel=0
    )


# ------------------------------------------------------- variational principle
@pytest.mark.parametrize("r", DISTANCES)
def test_fci_is_not_above_rhf(records, r):
    assert records[r]["e_fci_ha"] - records[r]["e_rhf_ha"] <= 1e-8


@pytest.mark.parametrize("r", DISTANCES)
def test_correlation_energy_is_negative(records, r):
    assert records[r]["e_corr_ha"] < 0.0


def test_correlation_energy_grows_in_magnitude_with_the_distance(records):
    corr = [abs(records[r]["e_corr_ha"]) for r in DISTANCES]
    assert corr[1] < corr[2] < corr[3]      # 0.74 < 1.5 < 3.0 A


# ------------------------------------------------------ state: spin, occupations
@pytest.mark.parametrize("r", DISTANCES)
def test_fci_state_is_a_singlet(records, r):
    assert abs(records[r]["s2"]) < 1e-7


@pytest.mark.parametrize("r", DISTANCES)
def test_trace_of_the_density_matrix_is_two(records, r):
    rec = records[r]
    assert abs(rec["trace_gamma"] - 2.0) < 1e-8
    assert abs(float(np.sum(rec["occupations"])) - 2.0) < 1e-8


@pytest.mark.parametrize("r", DISTANCES)
def test_occupations_are_ordered_and_physical(records, r):
    occ = records[r]["occupations"]
    assert np.all(np.diff(occ) <= 1e-12)             # decreasing order
    assert occ.min() >= -1e-8 and occ.max() <= 2.0 + 1e-8


def test_occupations_near_equilibrium_are_close_to_the_rhf_ones(records):
    n1, n2 = records[0.740]["occupations"]
    assert n1 > 1.9 and n2 < 0.1


def test_occupations_at_large_distance_tend_to_one_and_one(records):
    n1, n2 = records[5.000]["occupations"]
    assert abs(n1 - 1.0) < 1e-2 and abs(n2 - 1.0) < 1e-2


def test_second_occupation_increases_with_the_distance(records):
    n2 = [records[r]["occupations"][1] for r in DISTANCES]
    assert all(a < b for a, b in zip(n2, n2[1:]))


# --------------------------------------------- hand-made 2 x 2 CI (page 4 of B.3)
def two_by_two_ci(mf):
    """A (RHF energy) and lam_minus (FCI energy) from the integrals of ``mf``."""
    mol = mf.mol
    S = mol.intor("int1e_ovlp")
    h = mf.get_hcore()
    eri = mol.intor("int2e", aosym="s1")
    s = S[0, 1]
    cg = np.array([1.0, 1.0]) / np.sqrt(2.0 * (1.0 + s))
    cu = np.array([1.0, -1.0]) / np.sqrt(2.0 * (1.0 - s))
    vnn = mol.energy_nuc()
    a = 2.0 * (cg @ h @ cg) + np.einsum("m,n,l,s,mnls->", cg, cg, cg, cg, eri) + vnn
    d = 2.0 * (cu @ h @ cu) + np.einsum("m,n,l,s,mnls->", cu, cu, cu, cu, eri) + vnn
    k = np.einsum("m,n,l,s,mnls->", cg, cu, cg, cu, eri)      # K = (gu|gu), not (gg|uu)
    return a, 0.5 * (a + d) - np.sqrt((0.5 * (a - d)) ** 2 + k * k)


@pytest.mark.parametrize("r", [0.740, 1.500, 5.000])
def test_energies_match_the_hand_made_two_by_two_ci(r):
    state = _solve_h2_rhf_fci(axial(r), basis=BASIS)
    rec = quantum._fci_record(state)
    a, lam_minus = two_by_two_ci(state["mf"])
    assert abs(a - rec["e_rhf_ha"]) < 1e-8
    assert abs(lam_minus - rec["e_fci_ha"]) < 1e-8


# ------------------------------------------------------------ binding energy
def test_fci_binding_energy_tends_to_zero_at_large_distance(records, e_atom):
    w_fci = records[5.000]["e_fci_ha"] - 2.0 * e_atom
    assert abs(w_fci) < 1e-5                      # Eh


def test_rhf_fails_to_dissociate_into_two_neutral_atoms(records, e_atom):
    w_rhf = records[5.000]["e_rhf_ha"] - 2.0 * e_atom
    assert 0.25 < w_rhf < 0.40                    # Eh: about J_aa / 2 - 1 / (2 r)


def test_both_methods_bind_at_equilibrium(records, e_atom):
    for key in ("e_rhf_ha", "e_fci_ha"):
        assert (records[0.740][key] - 2.0 * e_atom) * HARTREE_EV < -3.0   # eV


# ---------------------------------------------------- state object (private API)
def test_private_state_contains_the_reusable_objects():
    state = _solve_h2_rhf_fci(axial(0.74), basis=BASIS)
    assert set(state) == {"mf", "solver", "ci", "e_fci", "r", "basis"}
    assert state["basis"] == BASIS and state["r"] == pytest.approx(0.74, abs=1e-15, rel=0)
    assert state["e_fci"] == pytest.approx(U_FCI_PUBLISHED, abs=1e-7, rel=0)
    assert bool(state["mf"].converged)


# -------------------------------------------------------- geometry invariance
def test_energies_are_invariant_under_rotation_translation_and_permutation():
    geoms = geometries()
    g1 = h2_rhf_fci(geoms["G1"], basis=BASIS)
    g2 = h2_rhf_fci(geoms["G2"], basis=BASIS)
    assert abs(g1["e_rhf_ha"] - g2["e_rhf_ha"]) < 1e-8
    assert abs(g1["e_fci_ha"] - g2["e_fci_ha"]) < 1e-8
    np.testing.assert_allclose(g1["occupations"], g2["occupations"], atol=1e-7, rtol=0)


# ---------------------------------------------------------------- input rules
def test_input_is_not_modified():
    X = geometries()["G2"].copy()
    before = X.copy()
    h2_rhf_fci(X, basis=BASIS)
    np.testing.assert_array_equal(X, before)


def test_integer_positions_are_accepted():
    X = np.array([[0, 0, 0], [0, 0, 1]])
    before = X.copy()
    rec = h2_rhf_fci(X, basis=BASIS)
    np.testing.assert_array_equal(X, before)
    assert rec["r_ang"] == pytest.approx(1.0, abs=1e-15, rel=0)


@pytest.mark.parametrize("shape", [(3, 2), (6,), (2, 2), (1, 2, 3)])
def test_wrong_shape(shape):
    with pytest.raises(ValueError):
        h2_rhf_fci(np.ones(shape), basis=BASIS)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_coordinate(bad):
    X = axial(0.74)
    X[1, 2] = bad
    with pytest.raises(ValueError):
        h2_rhf_fci(X, basis=BASIS)


def test_identical_positions():
    with pytest.raises(ValueError):
        h2_rhf_fci(np.vstack([[0.1, 0.2, 0.3], [0.1, 0.2, 0.3]]), basis=BASIS)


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
        h2_rhf_fci(X, basis=BASIS)


# --------------------------------------------------- failures (stand-in solvers)
class _FailingRHF:
    """Stand-in for scf.RHF that never converges."""

    converged = False
    e_tot = -1.0

    def __init__(self, mol):
        self.mol = mol

    def kernel(self):
        return self.e_tot


class _FakeFCI:
    """Stand-in for the FCI solver, with configurable outcome."""

    converged = True
    energy = -1.2
    rdm1 = np.diag([1.0, 1.0])

    def __init__(self, mf, singlet=False):
        self.mf = mf

    def kernel(self):
        return self.energy, np.eye(2) / np.sqrt(2.0)

    def spin_square(self, ci, norb, nelec):
        return 0.0, 1.0

    def make_rdm1(self, ci, norb, nelec):
        return self.rdm1


def test_rhf_failure_states_the_basis_and_the_distance(monkeypatch):
    monkeypatch.setattr(quantum.scf, "RHF", _FailingRHF)
    with pytest.raises(RuntimeError, match=r"RHF/sto-3g.*0\.740000"):
        h2_rhf_fci(axial(0.74), basis=BASIS)


def test_fci_non_convergence_states_the_method_basis_and_distance(monkeypatch):
    class _NotConverged(_FakeFCI):
        converged = False

    monkeypatch.setattr(quantum.fci, "FCI", _NotConverged)
    with pytest.raises(RuntimeError, match=r"FCI/sto-3g.*0\.740000"):
        h2_rhf_fci(axial(0.74), basis=BASIS)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_fci_non_finite_energy_raises(monkeypatch, bad):
    class _BadEnergy(_FakeFCI):
        energy = bad

    monkeypatch.setattr(quantum.fci, "FCI", _BadEnergy)
    with pytest.raises(RuntimeError, match=r"FCI/sto-3g.*0\.740000"):
        h2_rhf_fci(axial(0.74), basis=BASIS)


def test_fci_non_finite_density_matrix_raises(monkeypatch):
    class _BadRdm(_FakeFCI):
        rdm1 = np.full((2, 2), np.nan)

    monkeypatch.setattr(quantum.fci, "FCI", _BadRdm)
    with pytest.raises(RuntimeError, match=r"non-finite.*0\.740000"):
        h2_rhf_fci(axial(0.74), basis=BASIS)


def test_fci_solver_is_configured_as_a_single_root_singlet(monkeypatch):
    seen = {}

    class _Spy(_FakeFCI):
        def __init__(self, mf, singlet=False):
            super().__init__(mf, singlet)
            seen["singlet"] = singlet

        def kernel(self):
            seen["conv_tol"], seen["nroots"] = self.conv_tol, self.nroots
            return super().kernel()

    monkeypatch.setattr(quantum.fci, "FCI", _Spy)
    h2_rhf_fci(axial(0.74), basis=BASIS)
    assert seen == {"singlet": True, "conv_tol": 1e-10, "nroots": 1}


def test_atom_failure_states_the_method_and_the_basis(monkeypatch):
    class _AtomFailing:
        converged = False
        e_tot = -0.5

        def __init__(self, mol):
            pass

        def kernel(self):
            return self.e_tot

    monkeypatch.setattr(quantum.scf, "ROHF", _AtomFailing)
    with pytest.raises(RuntimeError, match=r"ROHF/sto-3g"):
        h_atom_energy_ha(BASIS)


def test_atom_non_finite_energy_raises(monkeypatch):
    class _AtomNan:
        converged = True
        e_tot = float("nan")

        def __init__(self, mol):
            pass

        def kernel(self):
            return self.e_tot

    monkeypatch.setattr(quantum.scf, "ROHF", _AtomNan)
    with pytest.raises(RuntimeError, match=r"ROHF/sto-3g.*non-finite"):
        h_atom_energy_ha(BASIS)


# ---------------------------------------------------------- larger basis (cc-pVDZ)
def test_ccpvdz_has_ten_molecular_orbitals():
    rec = h2_rhf_fci(axial(0.74), basis="cc-pvdz")
    assert rec["basis"] == "cc-pvdz" and rec["norb"] == 10
    assert rec["occupations"].shape == (10,)


@pytest.mark.parametrize("r", [0.740, 5.000])
def test_ccpvdz_fci_state_is_a_physical_singlet(r):
    rec = h2_rhf_fci(axial(r), basis="cc-pvdz")
    assert rec["e_fci_ha"] - rec["e_rhf_ha"] <= 1e-8
    assert abs(rec["s2"]) < 1e-7 and abs(rec["trace_gamma"] - 2.0) < 1e-8
    assert rec["occupations"].min() >= -1e-8 and rec["occupations"].max() <= 2.0 + 1e-8


def test_ccpvdz_changes_the_energies_with_respect_to_sto3g(records):
    rec = h2_rhf_fci(axial(0.74), basis="cc-pvdz")
    assert rec["e_rhf_ha"] < records[0.740]["e_rhf_ha"]
    assert rec["e_fci_ha"] < records[0.740]["e_fci_ha"]
