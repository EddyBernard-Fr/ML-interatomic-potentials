"""B.1 - RHF/STO-3G energy of H2 on three geometries, and its reconstruction.

Run from the repository root:

    python -m experiments.b1_h2

Geometries (angstrom, one row per nucleus):

    G1  (0, 0, 0)           (0, 0, 0.740)      reference energy and integrals
    G2  t + 0.740 n*        t                  rotated, translated, permuted G1
    G3  (0, 0, 0)           (0, 0, 0.750)      equilibrium distance of the Morse model

with t = (-0.4, 0.2, 0.1) and n* = (2, -3, 6) / 7.

For G1 the energy is rebuilt from the atomic-orbital integrals, without the
orbital coefficients of PySCF:

    s = S_AB,  c = (1, 1) / sqrt(2 (1 + s)),
    h_gg = c^T h c,  J_gg = sum c_m c_n c_l c_s (mn|ls),
    U_rec = 2 h_gg + J_gg + 1 / (r / a0).
"""

from __future__ import annotations

import platform
import sys

import numpy as np
import pyscf
from pyscf import lib

from mlip.morse import morse_energy
from mlip.quantum import (
    BASIS, BOHR_ANG, CONV_TOL, HARTREE_EV, MAX_CYCLE,
    _energy_record, _solve_h2_rhf, h2_rhf,
)

R0_ANG = 0.740      # reference distance, angstrom
R_MORSE_ANG = 0.750  # equilibrium distance of the Morse model, angstrom
T_VEC = np.array([-0.4, 0.2, 0.1])
N_STAR = np.array([2.0, -3.0, 6.0]) / 7.0
E_Z = np.array([0.0, 0.0, 1.0])
MORSE_PARAMS = dict(D_e=4.0, a=2.0, r_e=0.750)   # eV, 1/angstrom, angstrom


def geometries():
    """The three geometries G1, G2, G3 as arrays of shape (2, 3), in angstrom."""
    return {
        "G1": np.vstack([np.zeros(3), R0_ANG * E_Z]),
        "G2": np.vstack([T_VEC + R0_ANG * N_STAR, T_VEC]),
        "G3": np.vstack([np.zeros(3), R_MORSE_ANG * E_Z]),
    }


def reconstruct_energy(mf):
    """Rebuild U from integrals for a converged H2 / STO-3G calculation.

    The orbital coefficients ``mf.mo_coeff`` are not used: the bonding orbital is
    built from the overlap alone. Returns a dict with s, c_s_c, hgg, jgg, v_nn
    (Eh) and urec (Eh).
    """
    mol = mf.mol
    S = mol.intor("int1e_ovlp")
    h = mf.get_hcore()
    eri = mol.intor("int2e", aosym="s1")
    if S.shape != (2, 2) or h.shape != (2, 2) or eri.shape != (2, 2, 2, 2):
        raise RuntimeError(
            f"unexpected integral shapes {S.shape}, {h.shape}, {eri.shape}; "
            "expected (2, 2), (2, 2) and (2, 2, 2, 2)"
        )
    s = float(S[0, 1])
    c = np.ones(2) / np.sqrt(2.0 * (1.0 + s))
    c_s_c = float(c @ S @ c)
    hgg = float(c @ h @ c)
    jgg = float(np.einsum("m,n,l,s,mnls->", c, c, c, c, eri))
    coords = mol.atom_coords(unit="Bohr")
    r_bohr = float(np.linalg.norm(coords[1] - coords[0]))
    v_nn = 1.0 / r_bohr                       # Eh / (r / a0)
    return {
        "s": s, "c_s_c": c_s_c, "hgg": hgg, "jgg": jgg,
        "v_nn": v_nn, "urec": 2.0 * hgg + jgg + v_nn,
    }


def main():
    lib.num_threads(1)

    print("Versions")
    print(f"  python {sys.version.split()[0]} ({platform.system()} {platform.machine()})")
    print(f"  numpy  {np.__version__}")
    print(f"  pyscf  {pyscf.__version__}")
    print(f"  basis {BASIS}, conv_tol = {CONV_TOL:g} Eh, "
          f"max_cycle = {MAX_CYCLE}, threads = {lib.num_threads()}")
    print(f"  a0 = {BOHR_ANG} A, Eh = {HARTREE_EV} eV")
    print()

    geoms = geometries()
    # Keep the converged state of G1 for reconstruction. One SCF per geometry.
    mf_g1, r_g1 = _solve_h2_rhf(geoms["G1"])
    results = {"G1": _energy_record(mf_g1, r_g1)}
    for name, X in geoms.items():
        if name != "G1":
            results[name] = h2_rhf(X)

    print("RHF/STO-3G results")
    print(f"{'case':<5}{'r (A)':>10}{'E_el (Eh)':>20}{'V_NN (Eh)':>20}{'U (Eh)':>20}"
          f"{'U (eV)':>20}  converged")
    for name, res in results.items():
        print(f"{name:<5}{res['r_ang']:10.6f}{res['e_el_ha']:20.12f}{res['e_nn_ha']:20.12f}"
              f"{res['e_tot_ha']:20.12f}{res['e_tot_ev']:20.9f}  {res['converged']}")
    print()

    print("Checks on each geometry")
    for name, res in results.items():
        gap = res["e_tot_ha"] - res["e_el_ha"] - res["e_nn_ha"]
        vnn_ref = BOHR_ANG / res["r_ang"]
        print(f"  {name}: U - E_el - V_NN = {gap:.3e} Eh, "
              f"V_NN - a0/r = {res['e_nn_ha'] - vnn_ref:.3e} Eh")
    print(f"  U(G1) - U(G2) = {results['G1']['e_tot_ha'] - results['G2']['e_tot_ha']:.3e} Eh")
    print()

    # Reconstruction from the integrals, on G1.
    rec = reconstruct_energy(mf_g1)
    u_g1 = results["G1"]["e_tot_ha"]
    print("G1: reconstruction from the integrals")
    print(f"  s                = {rec['s']:.12f}")
    print(f"  c^T S c          = {rec['c_s_c']:.15f}   (|c^T S c - 1| = {abs(rec['c_s_c'] - 1.0):.2e})")
    print(f"  h_gg             = {rec['hgg']:.12f} Eh")
    print(f"  J_gg             = {rec['jgg']:.12f} Eh")
    print(f"  V_NN = 1/(r/a0)  = {rec['v_nn']:.12f} Eh")
    print(f"  U_rec            = {rec['urec']:.12f} Eh")
    print(f"  U (PySCF)        = {u_g1:.12f} Eh")
    print(f"  |U_rec - U|      = {abs(rec['urec'] - u_g1):.3e} Eh")
    print()

    # Taking differences removes the arbitrary energy reference in each model.
    d_u = results["G3"]["e_tot_ev"] - results["G1"]["e_tot_ev"]
    d_v = (morse_energy(R_MORSE_ANG, **MORSE_PARAMS) - morse_energy(R0_ANG, **MORSE_PARAMS))
    same_sign = np.sign(d_u) == np.sign(d_v)
    print("Variation between 0.740 A and 0.750 A")
    print(f"  Delta U (RHF/STO-3G) = U(G3) - U(G1)          = {d_u:+.6e} eV")
    print(f"  Delta V (Morse)      = V(0.750 A) - V(0.740 A) = {d_v:+.6e} eV")
    print(f"  same sign: {bool(same_sign)}")


if __name__ == "__main__":
    main()
