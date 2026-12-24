"""B.3 - Dissociation of H2: RHF versus FCI, STO-3G and cc-pVDZ.

Run from the repository root (environment of B.2):

    python -m experiments.b3_dissociation

Geometry: first nucleus at the origin, second at (0, 0, r), float64.

Calculations (43 basis-distance pairs, 43 RHF, 43 FCI and 2 atomic ROHF):

* STO-3G, 36 distances: 0.400, 0.500, 0.600, 0.650 (compression); r_k = (680 + 5k) / 1000
  for k = 0..20 (around the minimum); 0.800, 0.850, 0.900, 1.000, 1.200 (stretching);
  1.500, 2.000, 2.500, 3.000, 4.000, 5.000 (dissociation), plus r_star;
* cc-pVDZ at 0.740, 1.000, 1.500, 2.500, 5.000, plus r_star;
* r_star = 1.4011 bohr (PySCF's Bohr radius), where Pachucki's reference energy
  E_ref = -1.1744759314002167 Eh is known.

At each point one RHF calculation is followed by a singlet FCI on the same
orbitals. The atomic energy E_H^B (ROHF) is computed once per basis. With
U the total energy (nuclear repulsion included):

    W_M^B(r) = U_M^B(r) - 2 E_H^B,      E_corr^B(r) = U_FCI^B(r) - U_RHF^B(r) <= 0.

Outputs: results/b3_dissociation.csv, results/b3_dissociation.png and a text
report (controls, minima, decomposition of the RHF error, large distance).
Units: energies in Eh and eV, distances in angstrom.
"""

from __future__ import annotations

import csv
import math
import platform
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pyscf  # noqa: E402
from pyscf import lib  # noqa: E402
from pyscf.lib import param  # noqa: E402

from mlip.quantum import (  # noqa: E402
    HARTREE_EV,
    _fci_record,
    _solve_h2_rhf_fci,
    h_atom_energy_ha,
)

# ----------------------------------------------------------------- settings
MAIN_BASIS = "sto-3g"
SECOND_BASIS = "cc-pvdz"
BASES = (MAIN_BASIS, SECOND_BASIS)

GRID_COMPRESSION = [0.400, 0.500, 0.600, 0.650]
GRID_MINIMUM = [(680 + 5 * k) / 1000 for k in range(21)]          # 0.680 .. 0.780
GRID_STRETCH = [0.800, 0.850, 0.900, 1.000, 1.200]
GRID_DISSOCIATION = [1.500, 2.000, 2.500, 3.000, 4.000, 5.000]
MAIN_GRID = GRID_COMPRESSION + GRID_MINIMUM + GRID_STRETCH + GRID_DISSOCIATION   # 36 points
SECOND_GRID = [0.740, 1.000, 1.500, 2.500, 5.000]
CONTROL_DISTANCES = (0.740, 1.500, 5.000)                          # matrix control, STO-3G
STEP_MINIMUM = 0.005                                               # angstrom, uniform zone

R_STAR_BOHR = 1.4011
E_REF = -1.1744759314002167          # Eh, Pachucki (2010), at r_star
E_H_INF = -0.5                       # Eh, hydrogen atom in the complete basis

U_RHF_PUBLISHED = -1.116759307396    # Eh, STO-3G, 0.740 A
U_FCI_PUBLISHED = -1.137283834489    # Eh, STO-3G, 0.740 A (CASSCF(2, 2))

# RHF/STO-3G energies of the B.2 geometries (eV), as printed in the B.2 README.
B2_ENERGIES_EV = {0.740: -30.388568857, 0.745: -30.380869550, 0.750: -30.372028186}
# RHF/STO-3G radial forces of B.2 (eV/angstrom) at 0.740, 0.745 and 0.750 A.
B2_P_MINUS, B2_P_MID, B2_P_PLUS = -1.423342295, -1.655215048, -1.880200071

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"

FIELDNAMES = [
    "basis", "r_ang", "is_r_star", "norb", "e_atom_ha",
    "e_rhf_ha", "e_fci_ha", "e_corr_ha", "w_rhf_ev", "w_fci_ev",
    "n1", "n2", "trace_gamma", "s2", "rhf_converged", "fci_converged",
]


# ------------------------------------------------------------- calculations
def solve_point(basis, r):
    """One RHF followed by one FCI at distance r (angstrom); returns the state."""
    X = np.vstack([np.zeros(3), [0.0, 0.0, r]])
    return _solve_h2_rhf_fci(X, basis=basis)


def make_row(basis, e_atom, record, is_r_star):
    """Table row from a result record; raw energies in Eh, W in eV."""
    occ = record["occupations"]
    return {
        "basis": basis,
        "r_ang": record["r_ang"],
        "is_r_star": int(is_r_star),
        "norb": record["norb"],
        "e_atom_ha": e_atom,
        "e_rhf_ha": record["e_rhf_ha"],
        "e_fci_ha": record["e_fci_ha"],
        "e_corr_ha": record["e_corr_ha"],
        "w_rhf_ev": (record["e_rhf_ha"] - 2.0 * e_atom) * HARTREE_EV,
        "w_fci_ev": (record["e_fci_ha"] - 2.0 * e_atom) * HARTREE_EV,
        "n1": float(occ[0]),
        "n2": float(occ[1]),
        "trace_gamma": record["trace_gamma"],
        "s2": record["s2"],
        "rhf_converged": int(record["rhf_converged"]),
        "fci_converged": int(record["fci_converged"]),
        "_occupations": occ,          # all occupations, for the checks (not written)
    }


def matrix_control(mf):
    """2 x 2 CI by hand (page 4) from the integrals of the RHF object.

    Returns A (= RHF energy), D, K and the lowest eigenvalue lam_minus (= FCI
    energy), all in Eh with the nuclear repulsion counted once per diagonal
    element, plus s and J_aa = (aa|aa).
    """
    mol = mf.mol
    S = mol.intor("int1e_ovlp")
    h = mf.get_hcore()
    eri = mol.intor("int2e", aosym="s1")
    if S.shape != (2, 2) or h.shape != (2, 2) or eri.shape != (2, 2, 2, 2):
        raise RuntimeError(
            f"unexpected integral shapes {S.shape}, {h.shape}, {eri.shape} "
            "in the matrix control (expected STO-3G H2)"
        )
    s = float(S[0, 1])
    cg = np.array([1.0, 1.0]) / math.sqrt(2.0 * (1.0 + s))
    cu = np.array([1.0, -1.0]) / math.sqrt(2.0 * (1.0 - s))
    hgg, huu = float(cg @ h @ cg), float(cu @ h @ cu)
    jgg = float(np.einsum("m,n,l,s,mnls->", cg, cg, cg, cg, eri))     # (gg|gg)
    juu = float(np.einsum("m,n,l,s,mnls->", cu, cu, cu, cu, eri))     # (uu|uu)
    k = float(np.einsum("m,n,l,s,mnls->", cg, cu, cg, cu, eri))       # K = (gu|gu)
    vnn = float(mol.energy_nuc())
    a = 2.0 * hgg + jgg + vnn
    d = 2.0 * huu + juu + vnn
    lam_minus = 0.5 * (a + d) - math.sqrt((0.5 * (a - d)) ** 2 + k * k)
    return {"s": s, "A": a, "D": d, "K": k, "lam_minus": lam_minus, "jaa": float(eri[0, 0, 0, 0])}


# ------------------------------------------------------------------ minima
def parabolic_minimum(r, w, step=STEP_MINIMUM, tol=1e-9):
    """Minimum of W from a parabola through three equidistant points (page 6).

    Uses the smallest sampled W. Returns a dict with the sampled minimum, the
    interpolated (r_be, w_cmin) when the conditions hold, and a status string.
    """
    r, w = np.asarray(r, dtype=float), np.asarray(w, dtype=float)
    if r.ndim != 1 or w.shape != r.shape or r.size == 0:
        raise ValueError("r and w must be nonempty one-dimensional arrays of the same length")
    if not np.all(np.isfinite(r)) or not np.all(np.isfinite(w)):
        raise ValueError("the interpolation grid and all energies must be finite")
    if np.any(np.diff(r) <= 0):
        raise ValueError("distances must be strictly increasing")
    if not (math.isfinite(step) and step > 0 and math.isfinite(tol) and tol >= 0):
        raise ValueError("the step must be positive and the tolerance nonnegative and finite")
    i = int(np.argmin(w))
    out = {"r_sampled": float(r[i]), "w_sampled": float(w[i]), "r_be": math.nan,
           "w_cmin": math.nan, "status": "ok"}
    if i == 0 or i == len(r) - 1:
        out["status"] = "sampled minimum at the edge of the grid: no interior parabola"
        return out
    if abs((r[i] - r[i - 1]) - step) > tol or abs((r[i + 1] - r[i]) - step) > tol:
        out["status"] = f"neighbours of the sampled minimum are not at +-{step} A"
        return out
    w_m, w_0, w_p = w[i - 1], w[i], w[i + 1]
    curvature = w_m - 2.0 * w_0 + w_p
    if not curvature > 0.0:
        out["status"] = "D <= 0: the three points do not bracket a minimum"
        return out
    r_be = r[i] + step * (w_m - w_p) / (2.0 * curvature)
    w_cmin = w_0 - (w_p - w_m) ** 2 / (8.0 * curvature)
    if not (r[i - 1] <= r_be <= r[i + 1]):
        out["status"] = "vertex outside the interval [r_(i-1), r_(i+1)]"
        return out
    out["r_be"], out["w_cmin"] = float(r_be), float(w_cmin)
    return out


# ------------------------------------------------------------------ figure
def make_figure(rows, path):
    """Absolute dissociation energies, local well shapes and natural occupations."""
    path.parent.mkdir(parents=True, exist_ok=True)
    sto = sorted((p for p in rows if p["basis"] == MAIN_BASIS), key=lambda p: p["r_ang"])
    dz = [p for p in rows if p["basis"] == SECOND_BASIS]
    near = [p for p in sto if not p["is_r_star"] and 0.680 <= p["r_ang"] <= 0.780]
    x = [p["r_ang"] for p in sto]
    red, blue, ink, grey = "#b5441d", "#12688e", "#173248", "#506778"
    fig = plt.figure(figsize=(13.6, 7.5))
    grid = fig.add_gridspec(2, 2, width_ratios=(1.34, 1), left=.069, right=.972,
                            bottom=.126, top=.818, hspace=.65, wspace=.28)
    full = fig.add_subplot(grid[:, 0])
    zoom = fig.add_subplot(grid[0, 1])
    occ = fig.add_subplot(grid[1, 1])
    fig.text(.028, .938, "How correlation changes the H₂ bond", fontsize=20,
             color=ink, weight="bold")
    fig.text(.029, .889, "RHF and full CI   /   STO-3G curves and six cc-pVDZ points"
             "   /   Energies relative to two H atoms in the same basis",
             fontsize=11, color=grey)

    for ax, title in ((full, "A    Dissociation"), (zoom, "B    Near each minimum  ·  STO-3G"),
                      (occ, "C    Natural occupations  ·  STO-3G")):
        ax.set_title(title, fontsize=12, weight="bold", color=ink, loc="left", pad=10)
        ax.tick_params(colors=ink, labelsize=9.6)
        ax.set_axisbelow(True)
        ax.grid(color="#e0e8ed", lw=.8)
        ax.set_xlabel("Internuclear distance (Å)", fontsize=10, color=ink)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#92a5b1")
    full.axhline(0, color=grey, lw=1.1, ls="--", label="H + H threshold")
    for key, name, colour, marker, other in (
            ("w_rhf_ev", "RHF", red, "o", "^"), ("w_fci_ev", "FCI", blue, "s", "v")):
        full.plot(x, [p[key] for p in sto], "-", color=colour, marker=marker, ms=4.5,
                  lw=2, label=f"{name}, STO-3G")
        full.plot([p["r_ang"] for p in dz], [p[key] for p in dz], marker=other,
                  color=colour, mfc="none", mew=1.7, ms=10, ls="none",
                  label=f"{name}, cc-pVDZ")
        # Only the local panel uses a separate zero per method. Leave W untouched.
        if near:
            minimum = min(near, key=lambda p: p[key])
            zoom.plot([p["r_ang"] for p in near],
                      [1000 * (p[key] - minimum[key]) for p in near],
                      color=colour, marker=marker, ms=3.7, lw=1.7, label=name)
            zoom.plot(minimum["r_ang"], 0, "o", color=colour, ms=7.5, mfc="white", mew=1.9)
    full.set_ylabel(r"$W=U-2E_{\mathrm{H}}^{B}$  (eV)", color=ink, fontsize=11)
    full.set_ylim(-6.3, 10.1)
    full.set_xticks([.4, 1, 2, 3, 4, 5])
    full.legend(loc="upper left", framealpha=.96, edgecolor="none", fontsize=10)
    zoom.set_ylabel("Above sample minimum (meV)", color=ink, fontsize=9.3)
    zoom.set_xticks([.68, .70, .72, .74, .76, .78])
    if near:
        zoom.legend(loc="upper center", ncol=2, frameon=False, fontsize=9)
    occ.plot(x, [p["n1"] for p in sto], "-s", color=blue, ms=3.8, lw=1.8, label=r"FCI  $n_1$")
    occ.plot(x, [p["n2"] for p in sto], "--d", color=blue, ms=4, lw=1.8, label=r"FCI  $n_2$")
    occ.axhline(2, color=red, lw=1.4, ls="-.", label=r"RHF  $n_1=2$")
    occ.axhline(0, color=red, lw=1.6, ls=":", label=r"RHF  $n_2=0$")
    occ.set_ylabel("Occupation (electrons)", fontsize=10, color=ink)
    occ.set_xticks([.4, 1, 2, 3, 4, 5])
    occ.set_ylim(-.115, 2.12)
    occ.legend(loc="center right", bbox_to_anchor=(1, .775), ncol=2, columnspacing=1.2,
               fontsize=8.5, framealpha=.97, edgecolor="none")
    fig.text(.029, .027, "A   The zero is shared by both methods within each basis."
             "       B   Only the local view subtracts each method’s sampled minimum (open circle).",
             fontsize=9.6, color=grey)
    fig.savefig(path, dpi=185, bbox_inches="tight", pad_inches=.18)
    plt.close(fig)


def write_csv(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDNAMES)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (repr(row[k]) if isinstance(row[k], float) else row[k])
                             for k in FIELDNAMES})


# ----------------------------------------------------------------- printing
def print_header():
    print("Versions")
    print(f"  python     {sys.version.split()[0]} ({platform.system()} {platform.machine()})")
    print(f"  numpy      {np.__version__}")
    print(f"  pyscf      {pyscf.__version__}")
    print(f"  matplotlib {matplotlib.__version__}")
    print("Constants")
    print(f"  HARTREE_EV (CODATA 2022) = {HARTREE_EV} eV/Eh")
    print(f"  PySCF BOHR (param.BOHR)  = {float(param.BOHR)!r} A/a0")
    print(f"  r_star = {R_STAR_BOHR} a0 = {R_STAR_BOHR * float(param.BOHR)!r} A")
    print(f"  E_ref(r_star) = {E_REF!r} Eh (Pachucki 2010), E_H(inf) = {E_H_INF} Eh")
    print()


def status(value, threshold):
    return "PASS" if value < threshold else "FAIL"


def find(rows, basis, r, tol=1e-12):
    for row in rows:
        if row["basis"] == basis and abs(row["r_ang"] - r) < tol and not row["is_r_star"]:
            return row
    raise KeyError((basis, r))


def main():
    lib.num_threads(1)
    print_header()

    # Atoms: once per basis.
    e_atom = {}
    for basis in BASES:
        e_atom[basis] = h_atom_energy_ha(basis)
    print("Atomic energies E_H^B (ROHF, spin = 1)")
    for basis in BASES:
        e = e_atom[basis]
        print(f"  {basis:<8} E_H = {e:.12f} Eh  (E_H + 1/2 = {1e3 * (e - E_H_INF):+.6f} mEh, "
              f"bound E_H >= -1/2: {'PASS' if e >= E_H_INF - 1e-12 else 'FAIL'})")
    print()

    r_star = R_STAR_BOHR * float(param.BOHR)           # unrounded
    plan = [(MAIN_BASIS, r, False) for r in MAIN_GRID] + [(MAIN_BASIS, r_star, True)]
    plan += [(SECOND_BASIS, r, False) for r in SECOND_GRID] + [(SECOND_BASIS, r_star, True)]

    rows, controls = [], {}
    for basis, r, is_star in plan:
        state = solve_point(basis, r)
        record = _fci_record(state)
        rows.append(make_row(basis, e_atom[basis], record, is_star))
        if basis == MAIN_BASIS and not is_star and r in CONTROL_DISTANCES:
            ctrl = matrix_control(state["mf"])
            ctrl["u_rhf"], ctrl["u_fci"] = record["e_rhf_ha"], record["e_fci_ha"]
            controls[r] = ctrl

    write_csv(rows, RESULTS_DIR / "b3_dissociation.csv")
    make_figure(rows, RESULTS_DIR / "b3_dissociation.png")
    print(f"Wrote {RESULTS_DIR / 'b3_dissociation.csv'}  ({len(rows)} rows)")
    print(f"Wrote {RESULTS_DIR / 'b3_dissociation.png'}")
    print()

    # ------------------------------------------------------- controls
    checks = []
    sto_074 = find(rows, MAIN_BASIS, 0.740)
    checks.append(("|U_RHF - published| at 0.740 A (STO-3G)",
                   abs(sto_074["e_rhf_ha"] - U_RHF_PUBLISHED), 1e-7, "Eh"))
    checks.append(("|U_FCI - published| at 0.740 A (STO-3G)",
                   abs(sto_074["e_fci_ha"] - U_FCI_PUBLISHED), 1e-7, "Eh"))
    print("Matrix control (page 4): 2 x 2 CI from the integrals of the RHF object")
    print(f"  {'r (A)':>6} {'s':>14} {'A (Eh)':>18} {'D (Eh)':>16} {'K (Eh)':>14} "
          f"{'lam_minus (Eh)':>18}")
    for r in CONTROL_DISTANCES:
        c = controls[r]
        print(f"  {r:6.3f} {c['s']:14.9f} {c['A']:18.12f} {c['D']:16.10f} {c['K']:14.10f} "
              f"{c['lam_minus']:18.12f}")
        checks.append((f"|A - U_RHF| at {r:.3f} A", abs(c["A"] - c["u_rhf"]), 1e-8, "Eh"))
        checks.append((f"|lam_minus - U_FCI| at {r:.3f} A",
                       abs(c["lam_minus"] - c["u_fci"]), 1e-8, "Eh"))
    print()

    worst_corr = max(r["e_fci_ha"] - r["e_rhf_ha"] for r in rows)         # must be <= 1e-8
    checks.append(("max(U_FCI - U_RHF) over the 43 points", worst_corr, 1e-8, "Eh"))
    checks.append(("max |<S^2>| over the 43 FCI", max(abs(r["s2"]) for r in rows), 1e-7, ""))
    checks.append(("max |sum n_i - 2| over the 43 FCI",
                   max(abs(float(np.sum(r["_occupations"])) - 2.0) for r in rows), 1e-8, ""))
    occ_excess = max(max(float(np.max(r["_occupations"])) - 2.0,
                         -float(np.min(r["_occupations"]))) for r in rows)
    checks.append(("max occupation outside [0, 2]", max(occ_excess, 0.0), 1e-8, ""))
    for r, ref_ev in B2_ENERGIES_EV.items():
        row = find(rows, MAIN_BASIS, r)
        u_ev = row["e_rhf_ha"] * HARTREE_EV
        checks.append((f"|U_RHF - B.2 README| at {r:.3f} A (9 decimals)", abs(u_ev - ref_ev),
                       1e-9, "eV"))

    print("Numerical controls (signed upper bound for U_FCI - U_RHF)")
    for label, value, threshold, unit in checks:
        print(f"  {label:<52} {value:11.3e} {unit:<3} < {threshold:g}  {status(value, threshold)}")
    print()

    # ------------------------------------------------------------ minima
    sto_main = sorted((r for r in rows if r["basis"] == MAIN_BASIS and not r["is_r_star"]),
                      key=lambda r: r["r_ang"])
    r_main = [r["r_ang"] for r in sto_main]
    minima = {}
    print("Minima of W in STO-3G (36-point grid, r_star excluded)")
    for method, key in (("RHF", "w_rhf_ev"), ("FCI", "w_fci_ev")):
        m = parabolic_minimum(r_main, [r[key] for r in sto_main])
        minima[method] = m
        print(f"  {method}: sampled minimum r = {m['r_sampled']:.3f} A, "
              f"W = {m['w_sampled']:.9f} eV")
        if m["status"] == "ok":
            print(f"       parabola: r_be = {m['r_be']:.6f} A, W_cmin = {m['w_cmin']:.9f} eV")
        else:
            print(f"       no parabolic estimate: {m['status']}")
    d = 0.005
    k_m = -(B2_P_PLUS - B2_P_MINUS) / (2.0 * d)
    r_lin = 0.745 + B2_P_MID / k_m
    c2 = (B2_P_MINUS - 2.0 * B2_P_MID + B2_P_PLUS) / (2.0 * d * d)
    disc = k_m**2 - 4.0 * c2 * B2_P_MID
    # The local root for k_m > 0, rationalised to avoid cancellation as c2 -> 0.
    r_quad = (0.745 + 2.0 * B2_P_MID / (k_m + math.sqrt(disc))
              if k_m > 0.0 and disc >= 0.0 else math.nan)
    print(f"  B.2 extrapolation of the zero of p: linear {r_lin:.4f} A "
          f"(k_m = {k_m:.4f} eV/A^2), quadratic {r_quad:.4f} A")
    if minima["RHF"]["status"] == "ok":
        print(f"  r_be(RHF) - r_lin(B.2) = {minima['RHF']['r_be'] - r_lin:+.4f} A, "
              f"r_be(RHF) - r_quad(B.2) = {minima['RHF']['r_be'] - r_quad:+.4f} A")
    if minima["RHF"]["status"] == "ok" and minima["FCI"]["status"] == "ok":
        shift = minima["FCI"]["r_be"] - minima["RHF"]["r_be"]
        print(f"  r_be(FCI) - r_be(RHF) = {shift:+.6f} A")
    print()

    # --------------------------------------------- decomposition at r_star
    w_ref = E_REF - 2.0 * E_H_INF
    print(f"Decomposition of the RHF error at r_star = {r_star:.9f} A (mEh), E_ref = {E_REF!r} Eh")
    print(f"  {'basis':<8} {'total':>12} {'correlation':>13} {'basis error':>13} {'identity':>10}")
    star = {row["basis"]: row for row in rows if row["is_r_star"]}
    for basis in BASES:
        row = star[basis]
        total = 1e3 * (row["e_rhf_ha"] - E_REF)
        corr = 1e3 * (row["e_rhf_ha"] - row["e_fci_ha"])
        berr = 1e3 * (row["e_fci_ha"] - E_REF)
        ok_sign = corr >= -1e-5 and berr >= -1e-5
        print(f"  {basis:<8} {total:12.4f} {corr:13.4f} {berr:13.4f} {total - corr - berr:10.1e}"
              f"  {'signs OK' if ok_sign else 'SIGN PROBLEM'}")
    print("  columns: U_RHF - E_ref = (U_RHF - U_FCI) + (U_FCI - E_ref)")
    print()

    print(f"Binding energy at r_star: W_ref = E_ref - 2 E_H(inf) = {w_ref:.9f} Eh "
          f"= {w_ref * HARTREE_EV:.6f} eV")
    for basis in BASES:
        row, e_h = star[basis], e_atom[basis]
        w_fci = row["e_fci_ha"] - 2.0 * e_h
        w_rhf = row["e_rhf_ha"] - 2.0 * e_h
        diff = w_fci - w_ref
        decomposed = (row["e_fci_ha"] - E_REF) - 2.0 * (e_h - E_H_INF)
        print(f"  {basis:<8} W_RHF = {w_rhf * HARTREE_EV:+.6f} eV, W_FCI = {w_fci * HARTREE_EV:+.6f} eV; "
              f"W_FCI - W_ref = {1e3 * diff:+.4f} mEh = {diff * HARTREE_EV:+.6f} eV "
              f"(decomposition gap {abs(diff - decomposed):.1e} Eh)")
        print(f"           = (U_FCI - E_ref) {1e3 * (row['e_fci_ha'] - E_REF):+.4f} mEh "
              f"- 2 (E_H - E_H(inf)) {2e3 * (e_h - E_H_INF):+.4f} mEh")
    print()

    # ------------------------------------------------------ large distance
    print("Large distance, r = 5 A")
    for basis in BASES:
        row = find(rows, basis, 5.000)
        occ = row["_occupations"]
        print(f"  {basis:<8} W_RHF = {row['w_rhf_ev']:+.6f} eV, W_FCI = {row['w_fci_ev']:+.6f} eV, "
              f"E_corr = {1e3 * row['e_corr_ha']:+.4f} mEh")
        print(f"           natural occupations: " + ", ".join(f"{x:.6f}" for x in occ[:4])
              + (" ..." if len(occ) > 4 else "") + f"   (n1 + n2 = {occ[0] + occ[1]:.6f})")
    c5 = controls[5.000]
    r5_bohr = 5.0 / float(param.BOHR)
    print(f"  STO-3G: J_aa = (aa|aa) = {c5['jaa']:.9f} Eh, J_aa / 2 = {0.5 * c5['jaa'] * HARTREE_EV:.6f} eV "
          f"(limit of W_RHF as r -> infinity); s = {c5['s']:.3e}")
    print(f"          (J_aa - 1/r) / 2 = {0.5 * (c5['jaa'] - 1.0 / r5_bohr) * HARTREE_EV:.6f} eV: "
          "rough finite-distance estimate, adding the Coulomb attraction -1/r of the ionic pair")
    print("  STO-3G occupations (FCI) at 0.740, 1.500, 5.000 A:")
    for r in CONTROL_DISTANCES:
        row = find(rows, MAIN_BASIS, r)
        print(f"    r = {r:.3f} A: n1 = {row['n1']:.6f}, n2 = {row['n2']:.6f}")
    print()

    # Each completed row uses one RHF and one FCI. Counts are local to this run.
    print(f"Completed calculations: {len(rows)} RHF, {len(rows)} FCI, "
          f"{len(e_atom)} atomic (total {2 * len(rows) + len(e_atom)})")


if __name__ == "__main__":
    main()
