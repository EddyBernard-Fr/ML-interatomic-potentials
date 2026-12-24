"""B.4 - The two lowest doublets of neutral H3 in FCI/STO-3G.

Run from the repository root (environment of B.3):

    python -m experiments.b4_h3

Geometry (angstrom, common Cartesian frame): R1 = (-r/2, 0, 0), R2 = (r/2, 0, 0)
with r = 0.740, and

* axial cut:   R3 = (R, 0, 0),  R > r/2;
* lateral cut: R3 = (0, R, 0),  with R_tri = sqrt(3)/2 r (equilateral triangle)
  and delta = R - R_tri.

Lists of points (sorted by decreasing R, one identifier per point):

* both cuts: R_k = (50 - 2k) / 10, k = 0..20 (21 points, 5.0 to 1.0);
* lateral only: R = 0.900, 0.800, 0.750 and R = R_tri + delta with
  delta in {0, +-0.080, +-0.040, +-0.020, +-0.010, +-0.005, +-0.001, +-0.0001}
  (3 + 15 points): 21 axial points and 39 lateral points, 60 spectra, 20 + 38 = 58
  neighbouring pairs.

At each point mlip.quantum.h3_fci_spectrum computes the nine states of the sector
M_S = 1/2 (eight doublets and one quartet), the doublets are ranked by energy
(D0 <= D1 <= ...) after identifying the spin, and, with W_j = C_E (U_j - E_sep),
E_sep = E_H + U_FCI(H2, 0.740 A) read in results/b3_dissociation.csv, the script
records W0, W1, Delta01 = C_E (U1 - U0) and Delta12 = C_E (U2 - U1). Between two
neighbours the overlaps P_ij = <Psi_i(X)|Psi_j(Y)>^2 of the two lowest doublets
and sigma_min^2 (smallest squared singular value of O) are computed.

Outputs (results/): b4_h3.csv (one row per geometry), b4_links.csv (one row per
neighbouring pair), b4_cross.csv (the non-adjacent pair delta = +0.040 / -0.040,
kept apart from the 58 pairs), b4_h3.png, and a text report on the console.
Units: energies in Eh (columns *_ha) and eV (*_ev), lengths in angstrom (*_ang).
The pure helpers (geometry, flags) do not need PySCF; it is imported only to
compute.
"""

from __future__ import annotations

import csv
import math
import platform
import sys
from pathlib import Path

import numpy as np

from mlip.h3_rules import P_WEAK, TAU_E, link_decision, point_flags  # noqa: F401

# ----------------------------------------------------------------- settings
HARTREE_EV = 27.211386245981      # CODATA 2022, same value as mlip.quantum
R_DIMER = 0.740                   # angstrom, fixed distance between nuclei 1 and 2
BASIS = "sto-3g"
ORTHO_TOL = 1e-10                 # max abs(C^T S C - I)
SPIN_TOL = 1e-7                   # abs(<S^2> - S(S+1))
EQUILATERAL_GAP_TOL = 1e-7        # eV, Delta01 at the equilateral triangle
RANGE_TOL = 1e-8                  # P_ij and sigma_min^2 in [0, 1 + RANGE_TOL]
THRESHOLD_TOL = 1e-9              # Eh, the B.3 values against the document

# Values quoted in the document (page 1), to check the content of the B.3 CSV.
E_ATOM_DOC = -0.4665818495572753
E_FCI_H2_DOC = -1.1372838344885023
E_SEP_DOC = -1.603865684045778

GRID_R = [(50 - 2 * k) / 10 for k in range(21)]          # 5.0, 4.8, ..., 1.0
LATERAL_EXTRA = [0.900, 0.800, 0.750]
DELTAS = [0.0] + [s * d for d in (0.080, 0.040, 0.020, 0.010, 0.005, 0.001, 0.0001)
                  for s in (+1, -1)]
N_AXIAL, N_LATERAL = 21, 39

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
B3_CSV = RESULTS_DIR / "b3_dissociation.csv"

POINT_FIELDS = [
    "id", "cut", "source", "R_ang", "d12_ang", "d13_ang", "d23_ang", "delta_ang",
    "e_d0_ha", "e_d1_ha", "e_d2_ha", "e_quartet_ha",
    "s2_d0", "s2_d1", "s2_quartet", "quartet_rank", "doublets_below_quartet",
    "w0_ev", "w1_ev", "delta01_ev", "delta12_ev",
    "ortho_err", "s_min", "spin_dev_max", "ci_orth_err",
    "converged", "status", "reasons", "cause", "e_all_ha", "s2_all",
]
LINK_FIELDS = [
    "id_x", "id_y", "cut", "R_x_ang", "R_y_ang", "R_mid_ang", "delta_mid_ang",
    "delta01_x_ev", "delta01_y_ev", "delta12_x_ev", "delta12_y_ev",
    "p00", "p01", "p10", "p11", "sigma2_min",
    "domain", "switch", "weak_link", "weak_plane", "reasons", "cause", "controls_ok",
    "minors_err",
]


# ----------------------------------------------------------------- geometry
def _positive_float(x, name):
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a real number, got {x!r}")
    x = float(x)
    if not math.isfinite(x) or x <= 0.0:
        raise ValueError(f"{name} must be finite and positive, got {x!r}")
    return x


def r_triangle(r):
    """Height R_tri = sqrt(3)/2 r for which the lateral triangle is equilateral (unrounded)."""
    return math.sqrt(3.0) / 2.0 * _positive_float(r, "r")


def geometry(r, R, cut):
    """Return the 3 x 3 float64 array of the three nuclei, in angstrom.

    R1 = (-r/2, 0, 0), R2 = (r/2, 0, 0) and R3 = (R, 0, 0) for ``cut='axial'``
    (requires R > r/2) or R3 = (0, R, 0) for ``cut='lateral'`` (requires R > 0).
    """
    r = _positive_float(r, "r")
    R = _positive_float(R, "R")
    if cut == "axial":
        if R <= r / 2:
            raise ValueError(f"axial approach needs R > r/2 = {r / 2}, got R = {R}")
        third = (R, 0.0, 0.0)
    elif cut == "lateral":
        third = (0.0, R, 0.0)
    else:
        raise ValueError(f"cut must be 'axial' or 'lateral', got {cut!r}")
    return np.array([[-r / 2, 0.0, 0.0], [r / 2, 0.0, 0.0], third], dtype=np.float64)


def distances(X):
    """Return (d12, d13, d23) in angstrom."""
    return (math.dist(X[0], X[1]), math.dist(X[0], X[2]), math.dist(X[1], X[2]))


def build_cut(cut, r=R_DIMER):
    """Return the points of one cut, sorted by decreasing R.

    Each point is a dict with ``id``, ``cut``, ``source`` (grid, extra or delta), ``R``
    and ``delta`` (None on the axial cut, ``R - R_tri`` on the lateral one).
    """
    r_tri = r_triangle(r)
    if cut == "axial":
        pts = [{"id": f"ax_R{R:.4f}", "cut": cut, "source": "grid", "R": R, "delta": None}
               for R in GRID_R]
    elif cut == "lateral":
        pts = [{"id": f"lat_R{R:.4f}", "cut": cut, "source": "grid", "R": R, "delta": R - r_tri}
               for R in GRID_R]
        pts += [{"id": f"lat_R{R:.4f}", "cut": cut, "source": "extra", "R": R, "delta": R - r_tri}
                for R in LATERAL_EXTRA]
        pts += [{"id": f"lat_d{d:+.4f}", "cut": cut, "source": "delta", "R": r_tri + d, "delta": d}
                for d in DELTAS]
    else:
        raise ValueError(f"cut must be 'axial' or 'lateral', got {cut!r}")
    pts.sort(key=lambda p: -p["R"])
    ids = [p["id"] for p in pts]
    if len(set(ids)) != len(ids):
        raise RuntimeError("duplicate identifiers in a cut")
    return pts


# The decision rules (point_flags, link_decision, TAU_E, P_WEAK) live in mlip/h3_rules.py,
# shared with B.5.


# --------------------------------------------------------------------- I/O
def fmt(v):
    """CSV value: empty for None and non-finite numbers, true/false for booleans."""
    if v is None:
        return ""
    if isinstance(v, (bool, np.bool_)):
        return "true" if v else "false"
    if isinstance(v, (float, np.floating)):
        return repr(float(v)) if math.isfinite(float(v)) else ""
    if isinstance(v, (int, np.integer)):
        return int(v)
    return str(v)


def write_csv(rows, fields, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: fmt(row.get(k)) for k in fields})


def read_threshold(path=None):
    """Return (e_atom, e_fci, e_sep) of B.3: the STO-3G row at 0.740 A with is_r_star = 0."""
    path = B3_CSV if path is None else path
    with Path(path).open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    sel = [row for row in rows
           if row["basis"] == BASIS and int(row["is_r_star"]) == 0
           and math.isclose(float(row["r_ang"]), R_DIMER, rel_tol=0.0, abs_tol=1e-12)]
    if len(sel) != 1:
        raise SystemExit(f"{path}: expected one sto-3g row at 0.740 A with is_r_star=0, "
                         f"found {len(sel)}")
    e_atom, e_fci = float(sel[0]["e_atom_ha"]), float(sel[0]["e_fci_ha"])
    for name in ("rhf_converged", "fci_converged"):
        if name in sel[0] and str(sel[0][name]).strip().lower() not in ("1", "true"):
            raise SystemExit(f"{path}: missing or false {name} in the B.3 reference")
    if not all(math.isfinite(x) for x in (e_atom, e_fci, e_atom + e_fci)):
        raise SystemExit(f"{path}: non-finite B.3 reference")
    return e_atom, e_fci, e_atom + e_fci


# ------------------------------------------------------------ calculations
def _empty_point(pt, r):
    return {"id": pt["id"], "cut": pt["cut"], "source": pt["source"], "R_ang": pt["R"],
            "delta_ang": pt["delta"], "status": "invalid", "reasons": "", "cause": "",
            "converged": None}


def compute_point(pt, r, e_sep, quantum):
    """Compute one geometry. Returns (record, state); state is None if no spectrum exists.

    A failure is recorded (status ``invalid`` or ``spin_unresolved`` and its cause)
    and never raises: the other points are not affected.
    """
    rec = _empty_point(pt, r)
    try:
        X = geometry(r, pt["R"], pt["cut"])
        rec["d12_ang"], rec["d13_ang"], rec["d23_ang"] = distances(X)
        state = quantum.h3_fci_spectrum(X)
    except Exception as exc:  # recorded, see the report
        rec["cause"] = f"{type(exc).__name__}: {exc}"
        return rec, None

    en, s2 = state["energies_ha"], state["s2"]
    rec["converged"] = state["converged"]
    rec["ortho_err"] = state["ortho_err"]
    rec["s_min"] = float(state["overlap_eigenvalues"].min())
    rec["spin_dev_max"] = state["spin_dev_max"]
    rec["ci_orth_err"] = state["ci_orth_err"]
    rec["e_all_ha"] = ";".join(repr(float(x)) for x in en)
    rec["s2_all"] = ";".join(repr(float(x)) for x in s2) if len(s2) == len(en) else ""
    rec["status"], rec["cause"] = state["status"], state["cause"]
    if state["status"] != "ok":
        return rec, state

    reasons = []
    dist = (rec["d12_ang"], rec["d13_ang"], rec["d23_ang"])
    if not all(math.isfinite(d) and d > 0 for d in dist):
        rec["status"], rec["cause"] = "invalid", "non_positive_or_non_finite_distance"
        return rec, state
    if not state["ortho_err"] < ORTHO_TOL:
        rec["status"], rec["cause"] = "invalid", "bad_orthonormality"
        return rec, state

    d, q = state["doublet_idx"], state["quartet_idx"][0]
    u = [float(en[k]) for k in d[:3]]
    rec.update({
        "e_d0_ha": u[0], "e_d1_ha": u[1], "e_d2_ha": u[2], "e_quartet_ha": float(en[q]),
        "s2_d0": float(s2[d[0]]), "s2_d1": float(s2[d[1]]), "s2_quartet": float(s2[q]),
        "quartet_rank": q + 1,                  # 1 = lowest of the nine states
        "doublets_below_quartet": sum(1 for k in d if en[k] < en[q]),
        "w0_ev": HARTREE_EV * (u[0] - e_sep),
        "w1_ev": HARTREE_EV * (u[1] - e_sep),
        "delta01_ev": HARTREE_EV * (u[1] - u[0]),
        "delta12_ev": HARTREE_EV * (u[2] - u[1]),
    })
    flags = point_flags(rec["delta01_ev"], rec["delta12_ev"])
    reasons += [name for name, on in flags.items() if on]
    if max(dist) - min(dist) < 1e-12 and not rec["delta01_ev"] < EQUILATERAL_GAP_TOL:
        reasons.append("control_failed:equilateral_gap")
        rec["status"], rec["cause"] = "invalid", "equilateral_gap"
    rec["reasons"] = ";".join(reasons)
    return rec, state


def minors_check(state_x, state_y, ov, quantum):
    """max abs(O - O_minors): the PySCF overlap against the sum over minors of T."""
    worst = 0.0
    for a, ka in enumerate(ov["ranks"]):
        vx = state_x["vectors"][state_x["doublet_idx"][ka]]
        for b, kb in enumerate(ov["ranks"]):
            vy = state_y["vectors"][state_y["doublet_idx"][kb]]
            ref = quantum._overlap_by_minors(vx, vy, ov["T"])
            err = float(abs(ov["O"][a, b] - ref))
            if not math.isfinite(err):
                raise ValueError("non-finite discrepancy in the minors comparison")
            worst = max(worst, err)
    return worst


def make_link(px, py, sx, sy, cut, quantum):
    """Record of the pair (X, Y); fields are left empty when a diagnostic is unavailable."""
    rec = {"id_x": px["id"], "id_y": py["id"], "cut": cut,
           "R_x_ang": px["R_ang"], "R_y_ang": py["R_ang"],
           "R_mid_ang": 0.5 * (px["R_ang"] + py["R_ang"]),
           "domain": "unavailable", "reasons": "", "cause": "", "controls_ok": None,
           "minors_err": float("nan")}
    if px["delta_ang"] is not None and py["delta_ang"] is not None:
        rec["delta_mid_ang"] = 0.5 * (px["delta_ang"] + py["delta_ang"])
    for tag, p in (("x", px), ("y", py)):
        rec[f"delta01_{tag}_ev"] = p.get("delta01_ev")
        rec[f"delta12_{tag}_ev"] = p.get("delta12_ev")
    bad = [p["id"] + f" ({p['status']})" for p in (px, py) if p["status"] != "ok"]
    if bad:
        rec["cause"] = "endpoint unavailable: " + ", ".join(bad)
        return rec
    try:
        ov = quantum.h3_state_overlap(sx, sy)
    except Exception as exc:
        rec["cause"] = f"{type(exc).__name__}: {exc}"
        return rec
    P, s2min = ov["P"], ov["sigma2_min"]
    rec.update({"p00": P[0, 0], "p01": P[0, 1], "p10": P[1, 0], "p11": P[1, 1],
                "sigma2_min": s2min})
    # Keep the raw overlap even if the independent comparison fails.
    # controls_ok is the range check. The report checks minors separately.
    minor_issue = ""
    try:
        rec["minors_err"] = minors_check(sx, sy, ov, quantum)
    except Exception as exc:
        minor_issue = f"minors: {type(exc).__name__}: {exc}"
    values = [P[0, 0], P[0, 1], P[1, 0], P[1, 1], s2min]
    rec["controls_ok"] = bool(all(-RANGE_TOL <= v <= 1.0 + RANGE_TOL for v in values))
    if not rec["controls_ok"]:
        rec.update(domain="raw_only", reasons="control_failed:overlap_range",
                   cause=minor_issue or "invalid squared overlaps", switch=None,
                   weak_link=None, weak_plane=None)
        return rec
    dec = link_decision(
        "low_gap" in px["reasons"].split(";"), "low_gap" in py["reasons"].split(";"),
        "third_close" in px["reasons"].split(";"), "third_close" in py["reasons"].split(";"),
        P[0, 0], P[0, 1], s2min,
    )
    rec["domain"] = dec["domain"]
    rec["cause"] = " | ".join(x for x in (dec["cause"], minor_issue) if x)
    for key in ("switch", "weak_link", "weak_plane"):
        rec[key] = dec[key]
    reasons = [k for k in ("switch", "weak_link", "weak_plane") if dec[k]]
    if "low_gap" in px["reasons"].split(";") or "low_gap" in py["reasons"].split(";"):
        reasons.append("endpoint_low_gap")
    if "third_close" in px["reasons"].split(";") or "third_close" in py["reasons"].split(";"):
        reasons.append("endpoint_third_close")
    rec["reasons"] = ";".join(reasons)
    return rec


# ------------------------------------------------------------------ figure
def make_figure(points, links, path):
    """Show gaps in the series and distinguish raw from interpretable overlaps."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    blue, orange, teal = "#16649c", "#c65616", "#008372"
    ink, red = "#16304a", "#b42550"
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.1))
    fig.subplots_adjust(left=.073, right=.978, top=.874, bottom=.08, hspace=.43, wspace=.2)
    fig.text(.073, .961, "H₃   /   Two lowest doublets", color=ink, size=20, weight="bold")
    fig.text(.073, .925, f"FCI / STO-3G     •     Fixed H₂ distance {R_DIMER:.3f} Å"
             "     •     Interaction energy relative to H + H₂", color="#435971", size=11)
    for ax, title in zip(axes.flat, ("A    Interaction energy", "B    Lateral cut near the triangle",
                                    "C    Lateral neighbours", "D    Axial neighbours")):
        ax.set_title(title, loc="left", pad=10, color=ink, fontsize=13, weight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=9, colors=ink)
        ax.set_axisbelow(True)
        ax.grid(True, color="#e1e9ef", lw=.75)

    def series(rows, key, valid):
        return np.array([r[key] if valid(r) else np.nan for r in rows], dtype=float)

    def usable(p):
        return p["status"] == "ok"

    a, b = axes[0]
    a.axhline(0, color="#8295a1", lw=.8)
    for cut, key, tag, color, style in (
        ("axial", "w0_ev", r"$W_0$  axial", blue, "o-"),
        ("lateral", "w0_ev", r"$W_0$  lateral", orange, "s-"),
        ("lateral", "w1_ev", r"$W_1$  lateral", teal, "^--"),
    ):
        rows = points[cut]
        a.plot([r["R_ang"] for r in rows], series(rows, key, usable),
               style, ms=3.5, color=color, label=tag, lw=1.6)
    flagged = [p for rows in points.values() for p in rows if usable(p) and p["reasons"]]
    if flagged:
        a.scatter([p["R_ang"] for p in flagged], [p["w0_ev"] for p in flagged],
                  c=red, marker="x", s=65, zorder=5, label="Flagged centre")
    a.set(xlabel=r"$R$  (Å)", ylabel=r"$W$  (eV)")
    a.legend(loc="center right", fontsize=9, frameon=False)
    near = sorted((p for p in points["lateral"] if p["source"] == "delta"),
                  key=lambda p: p["delta_ang"])
    inset = b.inset_axes([.337, .585, .34, .395])
    for ax in (b, inset):
        zoom = ax is inset
        pts = [p for p in near if not zoom or abs(p["delta_ang"]) <= .001000001]
        x = np.array([p["delta_ang"] for p in pts]) * (1000 if zoom else 1)
        y = series(pts, "delta01_ev", usable) * (1000 if zoom else 1)
        tau = TAU_E * (1000 if zoom else 1)
        ax.axhspan(0, tau, facecolor="#fbe1e6")
        ax.plot(x, y, "o-", color=orange, ms=3.4 if zoom else 4.2, lw=1.5)
        ax.scatter(x[y <= tau], y[y <= tau], s=16, zorder=4, c=red)
        if zoom:
            ax.set(ylim=(-2, 43), xlim=(-1.12, 1.12), xticks=[-1, 0, 1], yticks=[0, 10, 30])
            ax.text(.5, .82, "meV  /  mÅ", transform=ax.transAxes, ha="center",
                    color=ink, fontsize=8)
            ax.tick_params(labelsize=8, length=2)
            ax.axhline(tau, color=red, ls=":", lw=1)
    b.set(xlabel=r"$\delta = R - R_{\rm tri}$  (Å)", ylabel=r"$\Delta_{01}$  (eV)")
    b.text(.97, .058, f"Pink band ≤ {TAU_E * 1000:g} meV", color=red, ha="right",
           transform=b.transAxes, fontsize=9)

    def diagnostics(ax, cut):
        lateral = cut == "lateral"
        rows = links[cut]
        key = "delta_mid_ang" if lateral else "R_mid_ang"
        x = np.array([r[key] for r in rows])
        if lateral:
            ax.set_xscale("symlog", linthresh=.001)
            ax.set_xticks([-.05, -.01, -.001, 0, .001, .01, .1, 1],
                          ["−.05", "−.01", "−.001", "0", ".001", ".01", ".1", "1"])
        for r in rows:
            if r["domain"] != "state_and_plane" or r["reasons"]:
                half = .5 * abs(r["R_x_ang"] - r["R_y_ang"])
                ax.axvspan(r[key] - half, r[key] + half, color="#fbe1e6", lw=0, zorder=-2)
        ax.axhline(P_WEAK, color="#748391", lw=1, ls=":")
        state = "state_and_plane"
        plane = "plane_only"
        raw = np.array([r["domain"] == plane for r in rows], dtype=bool)
        for k, c, symbol, label in (("p00", blue, "o", r"$P_{00}$"),
                                    ("p01", orange, "s", r"$P_{01}$")):
            ax.plot(x, series(rows, k, lambda r: r["domain"] == state),
                    marker=symbol, color=c, ms=4, label=label, lw=1.5)
            if raw.any():
                ax.scatter(x[raw], series(rows, k, lambda r: r["domain"] == plane)[raw],
                           facecolors="white", edgecolors=c, marker=symbol, lw=1.5, s=34, zorder=4)
        sig = series(rows, "sigma2_min", lambda r: r["domain"] in (state, plane))
        ax.plot(x, sig, "^--", color=ink, ms=3.1, label=r"$\sigma_{\min}^2$", lw=1.3, zorder=5)
        ax.set(ylim=(-.055, 1.07), ylabel="Squared overlap",
               xlabel=(r"Midpoint $\delta$  (Å, symmetric log scale)" if lateral else
                       r"Midpoint $R$  (Å)"))
        handles, labs = ax.get_legend_handles_labels()
        if raw.any():
            handles.append(Line2D([], [], marker="o", mfc="white", mec=ink, ls="none"))
            labs.append("Raw only for $P_{ij}$")
        ax.legend(handles, labs, loc="center right", fontsize=9, frameon=False)

    diagnostics(axes[1, 0], "lateral")
    diagnostics(axes[1, 1], "axial")
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)


# ------------------------------------------------------------------ report
def verdict(ok_):
    return "PASS" if ok_ else "FAIL"


def _f(v, spec):
    return "-" if v is None or (isinstance(v, float) and not math.isfinite(v)) else format(v, spec)


def main():
    import matplotlib
    import pyscf
    from pyscf import lib

    from mlip import quantum

    lib.num_threads(1)
    print("B.4 - H3, two lowest doublets, FCI/STO-3G")
    print(f"  Python {platform.python_version()} ({platform.system()} {platform.machine()})")
    print(f"  NumPy {np.__version__}, PySCF {pyscf.__version__}, matplotlib {matplotlib.__version__}")
    print(f"  r = {R_DIMER} A, tau_E = {TAU_E} eV, weak threshold = {P_WEAK}")

    # --- threshold from B.3
    e_atom, e_fci, e_sep = read_threshold()
    print("\nThreshold read in", B3_CSV)
    print(f"  E_H   = {e_atom!r} Eh")
    print(f"  U_FCI = {e_fci!r} Eh   (H2, 0.740 A)")
    print(f"  E_sep = {e_sep!r} Eh")
    controls = []   # (name, measured, threshold text, passed)
    controls.append(("E_H against the document", abs(e_atom - E_ATOM_DOC), f"{THRESHOLD_TOL:g} Eh",
                     abs(e_atom - E_ATOM_DOC) < THRESHOLD_TOL))
    controls.append(("U_FCI(H2) against the document", abs(e_fci - E_FCI_H2_DOC),
                     f"{THRESHOLD_TOL:g} Eh", abs(e_fci - E_FCI_H2_DOC) < THRESHOLD_TOL))
    controls.append(("E_sep against the document", abs(e_sep - E_SEP_DOC), f"{THRESHOLD_TOL:g} Eh",
                     abs(e_sep - E_SEP_DOC) < THRESHOLD_TOL))
    controls.append(("HARTREE_EV of the script = mlip.quantum", abs(HARTREE_EV - quantum.HARTREE_EV),
                     "0", HARTREE_EV == quantum.HARTREE_EV))

    cuts = {c: build_cut(c) for c in ("axial", "lateral")}
    controls.append(("number of axial / lateral points", f"{len(cuts['axial'])} / {len(cuts['lateral'])}",
                     f"{N_AXIAL} / {N_LATERAL}",
                     (len(cuts["axial"]), len(cuts["lateral"])) == (N_AXIAL, N_LATERAL)))
    r_tri = r_triangle(R_DIMER)
    print(f"  R_tri = {r_tri!r} A")

    cache = {}        # id -> (record, state): the first points are reused by the sweep

    def get(pt):
        if pt["id"] not in cache:
            cache[pt["id"]] = compute_point(pt, R_DIMER, e_sep, quantum)
        return cache[pt["id"]]

    by_id = {p["id"]: p for c in cuts.values() for p in c}

    # --- first points of the plan
    print("\nFirst points")
    first = [("axial R = 5 A", "ax_R5.0000"),
             ("lateral R = R_tri + 0.040 A", "lat_d+0.0400"),
             ("lateral R = R_tri", "lat_d+0.0000")]
    for label, pid in first:
        rec, _ = get(by_id[pid])
        print(f"  {label}  [{pid}]  status {rec['status']}"
              + (f" ({rec['cause']})" if rec["cause"] else ""))
        print(f"    distances d12, d13, d23 = {_f(rec.get('d12_ang'), '.9f')}, "
              f"{_f(rec.get('d13_ang'), '.9f')}, {_f(rec.get('d23_ang'), '.9f')} A")
        if rec["status"] != "ok":
            continue
        print(f"    U0 = {rec['e_d0_ha']!r} Eh, U0 - E_sep = {rec['e_d0_ha'] - e_sep:+.9e} Eh, "
              f"W0 = {rec['w0_ev']:+.9f} eV")
        print(f"    <S^2> of D0, D1 = {rec['s2_d0']:.9f}, {rec['s2_d1']:.9f}; quartet rank "
              f"{rec['quartet_rank']} of 9 ({rec['doublets_below_quartet']} doublets below); "
              f"W1 = {rec['w1_ev']:+.9f} eV; Delta01 = {rec['delta01_ev']:.3e} eV")
    rec_t, _ = get(by_id["lat_d+0.0000"])
    if rec_t["status"] == "ok":
        spread = max(rec_t["d12_ang"], rec_t["d13_ang"], rec_t["d23_ang"]) - min(
            rec_t["d12_ang"], rec_t["d13_ang"], rec_t["d23_ang"])
        print(f"    equilateral check: max(d) - min(d) = {spread:.3e} A, "
              f"Delta01 = {rec_t['delta01_ev']:.3e} eV")

    # --- sweep
    points = {}
    states = {}
    for cut, pts in cuts.items():
        points[cut] = []
        for pt in pts:           # already sorted by decreasing R
            rec, st = get(pt)
            points[cut].append(rec)
            states[pt["id"]] = st
        n_ok = sum(1 for r in points[cut] if r["status"] == "ok")
        print(f"\n{cut}: {len(pts)} spectra, {n_ok} ok")

    links = {}
    for cut in cuts:
        recs, ps = [], points[cut]
        for px, py in zip(ps[:-1], ps[1:]):
            recs.append(make_link(px, py, states[px["id"]], states[py["id"]], cut, quantum))
        links[cut] = recs
    n_pairs = sum(len(v) for v in links.values())
    controls.append(("number of neighbouring pairs", n_pairs, "58", n_pairs == 58))

    # non-adjacent pair across the crossing, kept apart
    cross = []
    pid_p, pid_m = "lat_d+0.0400", "lat_d-0.0400"
    cross.append(make_link(cache[pid_p][0], cache[pid_m][0], cache[pid_p][1], cache[pid_m][1],
                           "lateral", quantum))

    all_points = points["axial"] + points["lateral"]
    all_links = links["axial"] + links["lateral"]
    write_csv(all_points, POINT_FIELDS, RESULTS_DIR / "b4_h3.csv")
    write_csv(all_links, LINK_FIELDS, RESULTS_DIR / "b4_links.csv")
    write_csv(cross, LINK_FIELDS, RESULTS_DIR / "b4_cross.csv")
    make_figure(points, links, RESULTS_DIR / "b4_h3.png")
    print(f"\nWrote {RESULTS_DIR / 'b4_h3.csv'} ({len(all_points)} rows), "
          f"{RESULTS_DIR / 'b4_links.csv'} ({len(all_links)} rows), "
          f"{RESULTS_DIR / 'b4_cross.csv'} ({len(cross)} row), {RESULTS_DIR / 'b4_h3.png'}")

    # --- controls on every geometry
    ok_pts = [p for p in all_points if p["status"] == "ok"]
    n_pts = len(all_points)
    statuses = {}
    for p in all_points:
        statuses[p["status"]] = statuses.get(p["status"], 0) + 1
    finite_dist = all(all(math.isfinite(p.get(k, float("nan"))) and p[k] > 0
                          for k in ("d12_ang", "d13_ang", "d23_ang")) for p in all_points)
    controls.append(("three distances positive and finite", "all" if finite_dist else "not all",
                     "all", finite_dist))
    ortho = max((p["ortho_err"] for p in all_points if p.get("ortho_err") is not None),
                default=float("nan"))
    controls.append(("max abs(C^T S C - I)", ortho, f"< {ORTHO_TOL:g}", ortho < ORTHO_TOL))
    nconv = sum(1 for p in all_points if p.get("converged"))
    controls.append(("geometries with nine converged states", f"{nconv} / {n_pts}", f"{n_pts}",
                     nconv == n_pts))
    spin = max((p["spin_dev_max"] for p in all_points
                if p.get("spin_dev_max") is not None and math.isfinite(p["spin_dev_max"])),
               default=float("nan"))
    controls.append(("max abs(<S^2> - S(S+1)) of identified states", spin, f"< {SPIN_TOL:g}",
                     spin < SPIN_TOL))
    controls.append(("geometries with 8 doublets and 1 quartet", f"{len(ok_pts)} / {n_pts}",
                     f"{n_pts}", len(ok_pts) == n_pts))
    eq_pts = [p for p in ok_pts
              if max(p["d12_ang"], p["d13_ang"], p["d23_ang"])
              - min(p["d12_ang"], p["d13_ang"], p["d23_ang"]) < 1e-12]
    controls.append(("valid equilateral reference", len(eq_pts), "1", len(eq_pts) == 1))
    for p in eq_pts:
        controls.append((f"Delta01 at the equilateral triangle [{p['id']}]", p["delta01_ev"],
                         f"< {EQUILATERAL_GAP_TOL:g} eV", p["delta01_ev"] < EQUILATERAL_GAP_TOL))
    # A missing overlap or minors check must not disappear from the denominator.
    for title, records, expected in (("neighbours", all_links, 58), ("crossing", cross, 1)):
        available = sum(r["domain"] != "unavailable" and r["controls_ok"] is True
                        for r in records)
        controls.append((f"{title}: available overlaps in range", f"{available}/{expected}",
                         str(expected), len(records) == available == expected))
        errors = [r["minors_err"] for r in records
                  if r.get("minors_err") is not None and math.isfinite(r["minors_err"])]
        worst = max(errors, default=float("nan"))
        controls.append((f"{title}: sum over minors of T", f"{len(errors)}/{expected}, max={worst:.3e}",
                         "complete, max < 1e-9", len(errors) == expected and worst < 1e-9))
    ci_orth = max((p["ci_orth_err"] for p in all_points
                   if p.get("ci_orth_err") is not None and math.isfinite(p["ci_orth_err"])),
                  default=float("nan"))

    print("\nControls")
    for name, measured, threshold, passed in controls:
        shown = f"{measured:.3e}" if isinstance(measured, float) else str(measured)
        print(f"  {verdict(passed)}  {name}: {shown}   (threshold {threshold})")
    print(f"  info  max abs(<v_i|v_j> - delta_ij) of the CI vectors: {ci_orth:.3e}")
    print(f"  statuses: {statuses}")

    # --- fragmentation threshold and ranks
    print("\nW0 at R = 5 A (threshold of the fragments H + H2)")
    for cut, pid in (("axial", "ax_R5.0000"), ("lateral", "lat_R5.0000")):
        p = cache[pid][0]
        if p["status"] == "ok":
            print(f"  {cut:8s} W0 = {p['w0_ev']:+.9f} eV = {p['w0_ev'] / HARTREE_EV * 1e3:+.6f} mEh,"
                  f"  W1 = {p['w1_ev']:+.6f} eV")
    print("\nRank of the quartet among the nine states (1 = lowest)")
    for cut in cuts:
        ranks = {}
        for p in points[cut]:
            if p["status"] == "ok":
                ranks.setdefault(p["quartet_rank"], []).append(p["id"])
        print(f"  {cut}: " + "; ".join(f"rank {k}: {len(v)} points" for k, v in sorted(ranks.items())))
        for k, v in sorted(ranks.items()):
            print(f"    rank {k}: {v[0]} ... {v[-1]}" if len(v) > 1 else f"    rank {k}: {v[0]}")

    # --- gap near the crossing
    print("\nLateral cut near R_tri: Delta01 and Delta01 / abs(delta)")
    print("  delta (A)    Delta01 (eV)    Delta01/abs(delta) (eV/A)")
    near = sorted((p for p in points["lateral"] if p["source"] == "delta" and p["status"] == "ok"),
                  key=lambda p: p["delta_ang"])
    for p in near:
        d = p["delta_ang"]
        ratio = p["delta01_ev"] / abs(d) if d != 0 else float("nan")
        print(f"  {d:+.4f}    {p['delta01_ev']:.9e}    {_f(ratio, '.6f')}")
    by_delta = {round(p["delta_ang"], 6): p for p in near}
    print("  ratio Delta01(+delta) / Delta01(-delta):")
    for d in (0.0001, 0.001, 0.005, 0.010, 0.020, 0.040, 0.080):
        pp, pm = by_delta.get(round(d, 6)), by_delta.get(round(-d, 6))
        if pp and pm and pm["delta01_ev"] > 0.0:
            print(f"    delta = {d:.4f}: {pp['delta01_ev'] / pm['delta01_ev']:.6f}")
        else:
            print(f"    delta = {d:.4f}: ratio unavailable")

    # --- flagged points and links
    print("\nFlagged points (low_gap: leave out of the single-state batch; "
          "third_close: suspend interpretation)")
    n_flag = 0
    for p in all_points:
        if p["status"] != "ok" or p["reasons"]:
            n_flag += 1
            print(f"  {p['id']:14s} status {p['status']:16s} {p['reasons'] or p['cause']}"
                  + (f"   Delta01 = {p['delta01_ev']:.3e} eV, Delta12 = {p['delta12_ev']:.3e} eV"
                     if p["status"] == "ok" else ""))
    if not n_flag:
        print("  none")
    print("\nFlagged links")
    n_flag = 0
    for cut in cuts:
        for r in links[cut]:
            if (r["domain"] != "state_and_plane" or r["reasons"]
                    or not r["minors_err"] < 1e-9):
                n_flag += 1
                print(f"  {r['id_x']} -> {r['id_y']}  domain {r['domain']:15s} "
                      f"P00 = {_f(r.get('p00'), '.6f')}, P01 = {_f(r.get('p01'), '.6f')}, "
                      f"sigma2_min = {_f(r.get('sigma2_min'), '.6f')}  [{r['reasons'] or r['cause']}]")
    if not n_flag:
        print("  none")

    # --- the pair across the intersection
    print(f"\nNon-adjacent pair {pid_p} -> {pid_m} (kept apart from the 58 pairs)")
    c = cross[0]
    if c["domain"] == "unavailable":
        print(f"  unavailable: {c['cause']}")
    else:
        print(f"  P = [[{c['p00']:.6f}, {c['p01']:.6f}], [{c['p10']:.6f}, {c['p11']:.6f}]], "
              f"sigma2_min = {c['sigma2_min']:.6f}")
        print(f"  domain {c['domain']}; flags switch={c['switch']}, weak_link={c['weak_link']}, "
              f"weak_plane={c['weak_plane']}; {c['cause']}")

    failed = [name for name, _, _, passed in controls if not passed]
    print("\nAll controls passed." if not failed else
          f"\n{len(failed)} control(s) failed: " + "; ".join(failed))
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
