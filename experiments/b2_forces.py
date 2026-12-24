"""B.2 - Nuclear forces of H2 (RHF/STO-3G): symmetries and finite-difference check.

Run from the repository root (environment of B.1, plus Matplotlib):

    python -m experiments.b2_forces

Four geometries (angstrom, one row per nucleus):

    G1  0               0.740 e_z           axial reference
    G2  t + 0.740 n*    t                   G1 rotated, translated and permuted
    M   0               0.745 e_z           centre of the finite differences
    G3  0               0.750 e_z           second distance of B.1

with t = (-0.4, 0.2, 0.1), n* = (2, -3, 6) / 7 and e_z = (0, 0, 1).

Contents
--------
1. energy and analytic forces on G1, G2, M, G3 (one SCF with gradient each),
   p = F2 . n, d_sum = ||F1 + F2||, d_perp = ||F2 - p n||;
2. transformation G1 -> G2 = P X Q^T + 1 t^T and F_G2 = P F_G1 Q^T;
3. centred differences of the energy at M for h_k = 5e-k angstrom, k = 2..10;
4. one oblique Cartesian component (y of nucleus 2 in G2) with the retained step.

SCF budget: 4 calculations with gradient and 18 energy-only calculations, i.e. 22
(the energies of G1 and G3 are reused for h = 0.005 angstrom).

Outputs: a text report on the standard output and results/b2_forces.png.
Units: energies in eV, forces in eV/angstrom, steps in angstrom.
"""

from __future__ import annotations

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

from experiments.b1_h2 import E_Z, N_STAR, T_VEC, geometries  # noqa: E402
from mlip.morse import morse_radial_force  # noqa: E402
from mlip.quantum import BOHR_ANG, HARTREE_EV, h2_rhf, h2_rhf_energy_and_forces  # noqa: E402

# ----------------------------------------------------------------- settings
R_M = 0.745                                    # angstrom
K_VALUES = list(range(2, 11))                  # nine steps
STEPS = [5.0 * 10.0 ** (-k) for k in K_VALUES]  # h_k = 5e-k angstrom
RULE_THRESHOLD = 1e-5                          # eV/angstrom, rule of page 5
MORSE_PARAMS = dict(D_e=4.0, a=2.0, r_e=0.750)

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"

# Numerical objectives of page 6 (absolute, relative tolerance zero).
OBJECTIVES = {
    "energy_transformation": 1e-8,   # eV
    "residuals": 1e-8,               # eV/angstrom (d_sum and d_perp)
    "force_transformation": 1e-8,    # eV/angstrom (max norm)
    "central_difference": 1e-5,      # eV/angstrom, at M with the retained step
    "oblique_component": 1e-5,       # eV/angstrom, F2y in G2
}

SCF_COUNT = {"gradient": 0, "energy": 0}


# ------------------------------------------------------- counted SCF calls
def energy_and_forces(X):
    """Energy (eV) and forces (eV/angstrom): one SCF with gradient."""
    SCF_COUNT["gradient"] += 1
    return h2_rhf_energy_and_forces(X)


def energy_ev(X):
    """Energy (eV): one SCF, no gradient."""
    SCF_COUNT["energy"] += 1
    return h2_rhf(X)["e_tot_ev"]


# --------------------------------------------------------- bond analysis
def bond_analysis(X, u, F):
    """p = F2 . n, d_sum and d_perp; n is recomputed from the rows of X."""
    d = X[1] - X[0]
    r = float(np.linalg.norm(d))
    n = d / r
    F1, F2 = F[0], F[1]
    p = float(F2 @ n)
    return {
        "r": r, "n": n, "u": float(u), "F1": F1, "F2": F2, "p": p,
        "d_sum": float(np.linalg.norm(F1 + F2)),
        "d_perp": float(np.linalg.norm(F2 - p * n)),
    }


def rotation_matrix():
    """Q with columns (u, v, n*), u = (3, 2, 0)/sqrt(13), v = n* x u."""
    u = np.array([3.0, 2.0, 0.0]) / math.sqrt(13.0)
    v = np.cross(N_STAR, u)
    return np.column_stack([u, v, N_STAR])


# --------------------------------------------------------- finite differences
def displaced_axial(rm_x, shift):
    """M with the second nucleus moved by `shift` angstrom along e_z."""
    X = rm_x.copy()
    X[1] = X[1] + shift * E_Z
    return X


def scan_steps(m_geometry, u_g1, u_g3, p_an):
    """Centred differences of the energy at M for each step of the grid."""
    endpoints = geometries()
    rows = []
    for k, h in zip(K_VALUES, STEPS):
        X_plus = displaced_axial(m_geometry, +h)
        X_minus = displaced_axial(m_geometry, -h)
        # Reuse the two energies only when the actual endpoint geometries match.
        reused = (
            np.array_equal(X_plus, endpoints["G3"])
            and np.array_equal(X_minus, endpoints["G1"])
        )
        if reused:
            u_plus, u_minus = u_g3, u_g1
        else:
            u_plus = energy_ev(X_plus)
            u_minus = energy_ev(X_minus)
        p_h = -(u_plus - u_minus) / (2.0 * h)
        rows.append({
            "k": k, "h": h, "u_plus": u_plus, "u_minus": u_minus, "p_h": p_h,
            "err": abs(p_h - p_an), "reused": reused, "alpha": math.nan,
        })
    for i in range(len(rows) - 1):
        e0, e1 = rows[i]["err"], rows[i + 1]["err"]
        if e0 > 0.0 and e1 > 0.0:
            rows[i]["alpha"] = math.log(e0 / e1) / math.log(rows[i]["h"] / rows[i + 1]["h"])
    return rows


def retained_step(rows, threshold=RULE_THRESHOLD):
    """Largest h such that e(h) and e(h/10) are both below the threshold."""
    ordered = sorted(rows, key=lambda row: row["h"], reverse=True)
    for row, smaller in zip(ordered, ordered[1:]):
        if not math.isclose(smaller["h"], row["h"] / 10.0, rel_tol=1e-12):
            continue
        if row["err"] < threshold and smaller["err"] < threshold:
            return row
    return None


def minimising_step(rows):
    """Minimum over all observed errors, including exact zeros."""
    return min(rows, key=lambda row: row["err"], default=None)


# ------------------------------------------------------------------ figure
def make_figure(rows, retained, minimiser, path):
    """Plot the measured errors. Zero is a valid minimum but has no log ordinate."""
    path.parent.mkdir(parents=True, exist_ok=True)
    navy, blue, teal, amber = "#152f44", "#285d88", "#006e61", "#b74716"
    fig, ax = plt.subplots(figsize=(9.0, 5.85))
    fig.subplots_adjust(left=.122, right=.965, bottom=.155, top=.805)
    fig.text(.08, .914, "Estimating the radial force from energy differences",
             fontsize=16.6, weight="bold", color=navy)
    fig.text(.08, .859, f"H₂   /   RHF · STO-3G   /   r = {R_M:.3f} Å"
             "     •     Centred difference vs analytic gradient", fontsize=11, color="#456376")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_axisbelow(True)
    ax.grid(which="major", color="#dce6eb", linewidth=.7)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=navy, labelsize=10)
    ax.set_xlabel("Displacement h (Å)", fontsize=11, color=navy)
    ax.set_ylabel("Absolute force error (eV/Å)", fontsize=11, color=navy)
    h = np.array([row["h"] for row in rows])
    e = np.array([row["err"] for row in rows])
    ax.axhline(RULE_THRESHOLD, color="#697e8b", ls=(0, (3, 3)), lw=1.1)
    ax.text(.40, RULE_THRESHOLD * 1.55, f"Tolerance  {RULE_THRESHOLD:g} eV/Å",
            transform=ax.get_yaxis_transform(), va="bottom", color="#50697a", fontsize=9)
    ax.plot(h, np.where(e > 0, e, np.nan), "o-", color=blue, lw=2.0,
            markeredgecolor="white", markersize=7, zorder=3)
    # Anchor within the large-step range, away from the round-off region.
    large = sorted((row for row in rows if row["k"] <= 5 and row["err"] > 0),
                   key=lambda row: abs(row["k"] - 3))
    if len(large) >= 2:
        anchor = large[0]
        x = np.array([min(row["h"] for row in large), max(row["h"] for row in large)])
        ax.plot(x, anchor["err"] * (x / anchor["h"]) ** 2, "--",
                color=amber, lw=1.8, zorder=4, label=r"Reference slope $2$")
        ax.legend(loc="upper left", frameon=False, labelcolor=navy, fontsize=10)

    def label(row, title, colour, dx, dy):
        if row is None:
            return
        if row["err"] == 0:
            ax.text(.02, .10 if title == "Retained" else .025,
                    f"{title}: h = {row['h']:.0e} Å, zero error",
                    transform=ax.transAxes, fontsize=9, color=colour)
            return
        point = row["h"], row["err"]
        ax.plot(*point, "o", ms=10, markerfacecolor="white",
                markeredgecolor=colour, markeredgewidth=2.2, zorder=5)
        ax.annotate(f"{title}   {row['h']:.0e} Å\n{row['err']:.2e} eV/Å",
                    xy=point, xytext=(dx, dy), textcoords="offset points",
                    color=colour, fontsize=9.5, weight="bold", ha="center",
                    arrowprops=dict(arrowstyle="-", color=colour, shrinkB=6),
                    bbox=dict(boxstyle="round,pad=.35", fc="white", ec="none", alpha=.94))

    if retained is minimiser and retained is not None:
        label(retained, "Retained & minimum", teal, -12, 42)
    else:
        label(minimiser, "Minimum", amber, -157, -6)
        label(retained, "Retained", teal, 88, -7)
    ax.margins(x=.055, y=.15)
    fig.savefig(path, dpi=190, bbox_inches="tight", pad_inches=.18)
    plt.close(fig)



# ----------------------------------------------------------------- printing
def print_header():
    bohr_pyscf = float(param.BOHR)
    print("Versions")
    print(f"  python     {sys.version.split()[0]} ({platform.system()} {platform.machine()})")
    print(f"  numpy      {np.__version__}")
    print(f"  pyscf      {pyscf.__version__}")
    print(f"  matplotlib {matplotlib.__version__}")
    print("Constants")
    print(f"  HARTREE_EV (CODATA 2022)       = {HARTREE_EV} eV/Eh")
    print(f"  BOHR_ANG   (CODATA 2022)       = {BOHR_ANG} A/a0 (independent checks only)")
    print(f"  PySCF BOHR (param.BOHR)        = {bohr_pyscf!r} A/a0 (used for the forces)")
    print(f"  force factor HARTREE_EV / BOHR = {HARTREE_EV / bohr_pyscf:.9f} eV/A per Eh/a0")
    print(f"  ratio b_P / b_C                = {bohr_pyscf / BOHR_ANG:.12f}")
    print()


def fmt_vec(v):
    return "(" + ", ".join(f"{x:+.9f}" for x in v) + ")"


def status(value, threshold):
    return "PASS" if value < threshold else "FAIL"


def main():
    # Keep the budget local to this run, including repeated calls from a REPL.
    SCF_COUNT.update(gradient=0, energy=0)
    lib.num_threads(1)
    print_header()

    geoms = geometries()
    geoms["M"] = np.vstack([np.zeros(3), R_M * E_Z])
    order = ["G1", "G2", "M", "G3"]

    # 1. analytic forces on the four geometries (4 SCF with gradient)
    data = {}
    for name in order:
        u, F = energy_and_forces(geoms[name])
        data[name] = bond_analysis(geoms[name], u, F)

    print("Energies and analytic forces (eV, eV/A)")
    for name in order:
        d = data[name]
        print(f"  {name}: r = {d['r']:.6f} A, U = {d['u']:.9f} eV, n = {fmt_vec(d['n'])}")
        print(f"      F1 = {fmt_vec(d['F1'])}")
        print(f"      F2 = {fmt_vec(d['F2'])}")
        print(f"      p = F2.n = {d['p']:+.9f}   d_sum = {d['d_sum']:.3e}   d_perp = {d['d_perp']:.3e}")
    print()

    # 2. transformation G1 -> G2
    Q = rotation_matrix()
    P = np.array([[0.0, 1.0], [1.0, 0.0]])
    ones = np.ones((2, 1))
    q_orth = float(np.max(np.abs(Q.T @ Q - np.eye(3))))
    q_det = float(np.linalg.det(Q))
    q_ez = float(np.max(np.abs(Q @ E_Z - N_STAR)))
    x_pred = P @ geoms["G1"] @ Q.T + ones @ T_VEC[None, :]
    x_dev = float(np.max(np.abs(x_pred - geoms["G2"])))
    F_g1 = np.vstack([data["G1"]["F1"], data["G1"]["F2"]])
    F_g2 = np.vstack([data["G2"]["F1"], data["G2"]["F2"]])
    f_pred = P @ F_g1 @ Q.T
    f_defect = float(np.max(np.abs(F_g2 - f_pred)))
    u_defect = abs(data["G2"]["u"] - data["G1"]["u"])
    p_defect = abs(data["G2"]["p"] - data["G1"]["p"])

    print("Transformation G1 -> G2 = P X Q^T + 1 t^T")
    print(f"  max|Q^T Q - I| = {q_orth:.2e},  det Q = {q_det:.15f},  max|Q e_z - n*| = {q_ez:.2e}")
    print(f"  max|X_pred - X_G2| = {x_dev:.2e} A")
    print(f"  |U(G2) - U(G1)|              = {u_defect:.3e} eV")
    print(f"  max|F_G2 - P F_G1 Q^T|       = {f_defect:.3e} eV/A")
    print(f"  |p(G2) - p(G1)|              = {p_defect:.3e} eV/A")
    print(f"  F_G2 (raw)  = {fmt_vec(F_g2[0])} ; {fmt_vec(F_g2[1])}")
    print(f"  prediction  = {fmt_vec(f_pred[0])} ; {fmt_vec(f_pred[1])}")
    print()

    # 3. centred differences at M
    p_an = data["M"]["p"]
    rows = scan_steps(geoms["M"], data["G1"]["u"], data["G3"]["u"], p_an)
    print(f"Centred differences at M (r_m = {R_M} A): analytic p = {p_an:+.9f} eV/A")
    print(f"  Morse analytic force at M (A.1 parameters) = "
          f"{morse_radial_force(R_M, **MORSE_PARAMS):+.6f} eV/A (for comparison)")
    print(f"  {'k':>2} {'h (A)':>10} {'p_h (eV/A)':>20} {'e(h) (eV/A)':>16} {'alpha_k':>9}  note")
    for r in rows:
        alpha = f"{r['alpha']:9.3f}" if not math.isnan(r["alpha"]) else f"{'-':>9}"
        note = "energies of G3, G1 reused" if r["reused"] else ""
        print(f"  {r['k']:>2} {r['h']:10.1e} {r['p_h']:20.12f} {r['err']:16.6e} {alpha}  {note}")
    zeros = [r["h"] for r in rows if r["err"] == 0.0]
    print(f"  zero errors: {', '.join(f'{h:.0e}' for h in zeros) if zeros else 'none'}")
    second_order = [row for row in rows if 1.8 <= row["alpha"] <= 2.2]
    print("  steps starting an interval with alpha in [1.8, 2.2] (A):",
          ", ".join(f"{row['h']:.0e}" for row in second_order) or "none")
    for row in rows:
        if row["reused"]:
            ratio = f"{row['p_h'] / p_an:.6f}" if p_an != 0.0 else "undefined"
            print(f"  h = {row['h']:g} A: p_h = {row['p_h']:+.6f} eV/A, p_h / p_an = {ratio}")

    retained = retained_step(rows)
    minimiser = minimising_step(rows)
    if retained is not None:
        print(f"  retained step (largest h with e(h) and e(h/10) < {RULE_THRESHOLD:g}): "
              f"{retained['h']:.0e} A, e = {retained['err']:.3e} eV/A")
    else:
        print("  No pair of successive steps meets the selection rule.")
        print("  The oblique check is skipped. Inspect the error curve before choosing a step.")
    if minimiser is not None:
        print(f"  step minimising the error: {minimiser['h']:.0e} A, e = {minimiser['err']:.3e} eV/A")
    print()

    # 4. oblique Cartesian component in G2
    oblique = None
    if retained is not None:
        h = retained["h"]
        X_plus, X_minus = geoms["G2"].copy(), geoms["G2"].copy()
        X_plus[1, 1] += h
        X_minus[1, 1] -= h
        u_plus, u_minus = energy_ev(X_plus), energy_ev(X_minus)
        f_diff = -(u_plus - u_minus) / (2.0 * h)
        f2y = float(data["G2"]["F2"][1])
        third = (3.0 / 7.0) * data["G1"]["p"]
        oblique = {"h": h, "f_diff": f_diff, "f2y": f2y, "third": third}
        print(f"Oblique component F2y in G2 (step {h:.0e} A)")
        print(f"  F2y_diff        = {f_diff:+.9f} eV/A")
        print(f"  F2y analytic    = {f2y:+.9f} eV/A")
        print(f"  (3/7) p(G1)     = {third:+.9f} eV/A")
        print(f"  |F2y_diff - F2y|   = {abs(f_diff - f2y):.3e} eV/A")
        print(f"  |F2y - (3/7) p(G1)| = {abs(f2y - third):.3e} eV/A")
        print()

    # Figure
    fig_path = RESULTS_DIR / "b2_forces.png"
    make_figure(rows, retained, minimiser, fig_path)
    print(f"Wrote {fig_path}")
    print()

    # Objectives of page 6
    print("Numerical objectives (absolute thresholds)")
    checks = [
        ("|U(G2) - U(G1)|", u_defect, OBJECTIVES["energy_transformation"], "eV"),
        ("max|F_G2 - P F_G1 Q^T|", f_defect, OBJECTIVES["force_transformation"], "eV/A"),
    ]
    for name in order:
        checks.append((f"d_sum ({name})", data[name]["d_sum"], OBJECTIVES["residuals"], "eV/A"))
        checks.append((f"d_perp ({name})", data[name]["d_perp"], OBJECTIVES["residuals"], "eV/A"))
    if retained is not None:
        checks.append((f"|p_h - p_an| at M (h = {retained['h']:.0e} A)", retained["err"],
                       OBJECTIVES["central_difference"], "eV/A"))
    if oblique is not None:
        checks.append(("|F2y_diff - F2y| in G2", abs(oblique["f_diff"] - oblique["f2y"]),
                       OBJECTIVES["oblique_component"], "eV/A"))
    if retained is None:
        print("  Step selection failed. The two retained-step objectives are unevaluated.")
    for label, value, threshold, unit in checks:
        print(f"  {label:<36} {value:11.3e} {unit:<5} < {threshold:g}  {status(value, threshold)}")
    print()

    total = SCF_COUNT["gradient"] + SCF_COUNT["energy"]
    print(f"SCF calls: {total} ({SCF_COUNT['gradient']} with gradient, "
          f"{SCF_COUNT['energy']} energy only)")
    if retained is None:
        print("Overall status: INCOMPLETE (no retained step)")
    else:
        passed = all(value < threshold for _, value, threshold, _ in checks)
        print("Overall status:", "PASS" if passed else "FAIL")


if __name__ == "__main__":
    main()
