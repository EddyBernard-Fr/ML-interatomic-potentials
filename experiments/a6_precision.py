"""A.6 - Precision of derivatives: AD versus centred finite differences.

Run from the repository root with

    python -m experiments.a6_precision

For the Morse dimer (D_e = 4 eV, a = 2 / angstrom, r_e = 0.75 angstrom),
the displacement s q with q = (0, n*) changes the bond length by s.
At each of r_c, r_e and r_s, the script compares five estimates in
float32 and float64.

* two automatic-differentiation (AD) estimates at the centre,
  p_AD = F2 . n*  and  k_AD = q^T H q
* three centred finite differences with step h,
  p_E,h = -(E+ - E-) / (2h),
  k_E,h = (E+ - 2 E0 + E-) / h^2,
  k_F,h = -(p+ - p-) / (2h),
  where E± = E(x ± h q) and p± = F2(x ± h q) . n*.

All errors are absolute and measured against the exact values
p = 2 D_e a u (u - 1) and k = 2 D_e a^2 u (2u - 1), with u = 3/2, 1, 1/2.

The results directory receives a CSV with one row per dtype, distance and
step, plus a PNG and a vector PDF of the maximum errors. The summary on
standard output reports versions, grid minima and the log-log slope.
Units are eV/Å for p, eV/Å² for k and Å for h.
"""

from __future__ import annotations

import csv
import math
import platform
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from mlip.morse import morse_energy_and_forces, morse_hessian  # noqa: E402
from mlip.morse_torch import (  # noqa: E402
    morse_energy_and_forces_torch,
    morse_hessian_torch,
)

# ----------------------------------------------------------------- settings
D_E, A, R_EQ = 4.0, 2.0, 0.75                      # eV, 1/angstrom, angstrom
PARAMS = dict(D_e=D_E, a=A, r_e=R_EQ)
AXIS = (2.0, -3.0, 6.0)
N_STAR_NP = np.array(AXIS) / 7.0

DISTANCES = {                                      # angstrom, from the expressions
    "r_c": R_EQ - math.log(3.0 / 2.0) / A,
    "r_e": R_EQ,
    "r_s": R_EQ + math.log(2.0) / A,
}
U_EXACT = {"r_c": 1.5, "r_e": 1.0, "r_s": 0.5}     # u = exp(-a (r - r_e))

N_STEPS = 45
H_GRID = [10.0 ** (-1.0 - j / 4.0) for j in range(N_STEPS)]   # angstrom
H_A1 = 1e-5                                        # step used in A.1
L_A = 1.0                                          # reference length in Å

DTYPES = {"float32": torch.float32, "float64": torch.float64}

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"

FIELDNAMES = [
    "dtype", "distance", "r_A", "j", "h_A", "resolved",
    "p_ref", "k_ref", "e0",
    "p_ad", "k_ad", "p_E", "k_E", "k_F",
    "err_p_ad", "err_k_ad", "err_p_E", "err_k_E", "err_k_F",
]
ERR_KEYS = ["err_p_ad", "err_k_ad", "err_p_E", "err_k_E", "err_k_F"]

# Each entry gives the error column, display label and physical unit.
FORMULAS = {
    "p_E": ("err_p_E", "p_E,h", "eV/Å"),
    "k_E": ("err_k_E", "k_E,h", "eV/Å²"),
    "k_F": ("err_k_F", "k_F,h", "eV/Å²"),
}


def _build_geometry(r, n, dtype):
    """x = (0, r n*) and q = (0, n*), both of shape (2, 3), built in `dtype`."""
    zero = torch.zeros(3, dtype=dtype)
    x = torch.stack([zero, torch.tensor(r, dtype=dtype) * n])
    q = torch.stack([zero, n])
    return x, q


def _energy_and_forces(X):
    """Energy and forces at X (A.5 function), without creating a second graph."""
    Xg = X.detach().clone().requires_grad_(True)
    return morse_energy_and_forces_torch(Xg, create_graph=False, **PARAMS)


# ------------------------------------------------------------- references
def exact_references():
    """Evaluate the exact (p, k) pairs with u = 3/2, 1 and 1/2."""
    refs = {}
    for name, u in U_EXACT.items():
        p = 2.0 * D_E * A * u * (u - 1.0)
        k = 2.0 * D_E * A**2 * u * (2.0 * u - 1.0)
        refs[name] = (p, k)
    return refs


def check_numpy_references(refs, tol_p=1e-10, tol_k=1e-10):
    """Compare NumPy projections with separate tolerances in eV/Å and eV/Å²."""
    q = np.concatenate([np.zeros(3), N_STAR_NP])
    print("Reference check (NumPy analytic projections vs exact values)")
    print(f"{'distance':>8} {'p exact':>12} {'p NumPy':>22} {'k exact':>12} {'k NumPy':>22}")
    worst_p = worst_k = 0.0
    for name, r in DISTANCES.items():
        positions = np.vstack([np.zeros(3), r * N_STAR_NP])
        _, forces = morse_energy_and_forces(positions, **PARAMS)
        p_np = float(forces[1] @ N_STAR_NP)
        k_np = float(q @ morse_hessian(positions, **PARAMS) @ q)
        p_ex, k_ex = refs[name]
        if not (math.isfinite(p_np) and math.isfinite(k_np)):
            raise FloatingPointError(f"Non-finite NumPy projection at {name}")
        worst_p = max(worst_p, abs(p_np - p_ex))
        worst_k = max(worst_k, abs(k_np - k_ex))
        print(f"{name:>8} {p_ex:12.6f} {p_np:22.15f} {k_ex:12.6f} {k_np:22.15f}")
    print(f"max |p_NumPy - p_ref| = {worst_p:.3e} eV/Å")
    print(f"max |k_NumPy - k_ref| = {worst_k:.3e} eV/Å²")
    if worst_p > tol_p:
        raise RuntimeError(f"Force error {worst_p:.3e} exceeds {tol_p:.3e} eV/Å")
    if worst_k > tol_k:
        raise RuntimeError(f"Curvature error {worst_k:.3e} exceeds {tol_k:.3e} eV/Å²")


# -------------------------------------------------------------- experiment
def run_experiment(refs=None):
    """Return one row per dtype, distance and step."""
    if refs is None:
        refs = exact_references()
    rows = []
    for dtype_name, dtype in DTYPES.items():
        n = torch.tensor(AXIS, dtype=dtype) / 7.0
        for name, r in DISTANCES.items():
            x, q = _build_geometry(r, n, dtype)
            q6 = q.reshape(6)
            p_ref, k_ref = refs[name]

            # AD at the centre: one energy/force evaluation and one Hessian.
            e0, f0 = _energy_and_forces(x)
            with warnings.catch_warnings():
                # Some PyTorch builds emit this warning inside torch.func.hessian.
                warnings.filterwarnings(
                    "ignore", message=r"`torch\.jit\.script` is deprecated", category=FutureWarning
                )
                hessian = morse_hessian_torch(x, **PARAMS)
            p_ad = (f0[1] @ n).item()
            k_ad = (q6 @ hessian @ q6).item()
            e0_f = e0.item()
            if not all(math.isfinite(v) for v in (e0_f, p_ad, k_ad)):
                raise FloatingPointError(f"Non-finite centre value for {dtype_name} at {name}")

            for j, h in enumerate(H_GRID):
                h_t = torch.tensor(h, dtype=dtype)
                shift = h_t * q
                x_plus, x_minus = x + shift, x - shift
                # This flag concerns coordinates only. The second difference
                # of the energies can vanish even when both positions move.
                resolved = not (torch.equal(x_plus, x) or torch.equal(x_minus, x))

                e_plus, f_plus = _energy_and_forces(x_plus)
                e_minus, f_minus = _energy_and_forces(x_minus)
                p_plus, p_minus = f_plus[1] @ n, f_minus[1] @ n

                # Keep the entire quotient in the selected dtype before .item().
                p_E = (-(e_plus - e_minus) / (2 * h_t)).item()
                k_E = ((e_plus - 2 * e0 + e_minus) / (h_t * h_t)).item()
                k_F = (-(p_plus - p_minus) / (2 * h_t)).item()

                rows.append({
                    "dtype": dtype_name, "distance": name, "r_A": r, "j": j,
                    "h_A": h, "resolved": resolved,
                    "p_ref": p_ref, "k_ref": k_ref, "e0": e0_f,
                    "p_ad": p_ad, "k_ad": k_ad, "p_E": p_E, "k_E": k_E, "k_F": k_F,
                    "err_p_ad": abs(p_ad - p_ref), "err_k_ad": abs(k_ad - k_ref),
                    "err_p_E": abs(p_E - p_ref), "err_k_E": abs(k_E - k_ref),
                    "err_k_F": abs(k_F - k_ref),
                })
    return rows


def write_csv(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDNAMES)
        writer.writeheader()
        for row in rows:
            out = {}
            for key in FIELDNAMES:
                value = row[key]
                if key == "resolved":
                    out[key] = int(value)
                elif isinstance(value, float):
                    out[key] = repr(value)       # shortest round-trip representation
                else:
                    out[key] = value
            writer.writerow(out)


# ------------------------------------------------------------- aggregation
def aggregate(rows, dtype_name):
    """Max over the three distances of each absolute error, for each step."""
    by_j = {}
    for row in rows:
        if row["dtype"] == dtype_name:
            by_j.setdefault(row["j"], []).append(row)
    js = sorted(by_j)
    agg = {
        "h": np.array([by_j[j][0]["h_A"] for j in js]),
        # resolved at all three distances
        "resolved": np.array([all(r["resolved"] for r in by_j[j]) for j in js]),
    }
    for key in ERR_KEYS:
        agg[key] = np.array([np.max([r[key] for r in by_j[j]]) for j in js])
    return agg


def best_step(agg, key):
    """Step minimising the max error among steps resolved at all distances."""
    err = np.where(agg["resolved"] & np.isfinite(agg[key]), agg[key], np.inf)
    i = int(np.argmin(err))
    if not np.isfinite(err[i]):
        return None
    return float(agg["h"][i]), float(err[i])


def slope_estimate(agg, key, h_best, h_max=1e-2):
    """Log-log slope of the error in the truncation-dominated zone.

    Use resolved steps with 10 * h_best <= h <= h_max and positive error.
    Return both slopes, the sample count and the bounds of the fitted window.
    """
    h, err = agg["h"], agg[key]
    sel = agg["resolved"] & np.isfinite(err) & (err > 0) & (h >= 10.0 * h_best) & (h <= h_max)
    if np.count_nonzero(sel) < 2:
        return math.nan, math.nan, int(np.count_nonzero(sel)), (math.nan, math.nan)
    lh, le = np.log(h[sel]), np.log(err[sel])
    fit = float(np.polyfit(lh, le, 1)[0])
    two_point = float((le[0] - le[-1]) / (lh[0] - lh[-1]))
    return fit, two_point, int(np.count_nonzero(sel)), (float(h[sel].min()), float(h[sel].max()))


# ------------------------------------------------------------------ figure
OBSERVABLES = [
    {
        "title": r"Force  $p = F_2 \cdot n^\star$",
        "unit": "eV/Å",
        "fd": [("err_p_E", r"$p_{E,h}$", "o", "#1266A4")],
        "ad": "err_p_ad",
    },
    {
        "title": r"Curvature  $k = q^{\mathsf{T}} H q$",
        "unit": "eV/Å²",
        "fd": [
            ("err_k_E", r"$k_{E,h}$", "o", "#1266A4"),
            ("err_k_F", r"$k_{F,h}$", "s", "#C45211"),
        ],
        "ad": "err_k_ad",
    },
]


def _shade_unresolved(ax, h, resolved):
    """Place cell boundaries halfway between adjacent steps on a log axis."""
    order = np.argsort(h)
    log_h = np.log(h[order])
    if len(log_h) == 1:
        edges = np.array([h[0] / 2, h[0] * 2])
    else:
        mid = (log_h[:-1] + log_h[1:]) / 2
        edges = np.exp(np.r_[2 * log_h[0] - mid[0], mid, 2 * log_h[-1] - mid[-1]])
    for i in np.flatnonzero(~resolved[order]):
        ax.axvspan(edges[i], edges[i + 1], color="#E5E9ED", lw=0, zorder=0)
    ax.set_xlim(edges[0], edges[-1])


def _plot_order_two(ax, agg, obs):
    """Draw a rescaled h² guide on the last decade in h, independent of the fit."""
    err = agg[obs["fd"][0][0]]
    valid = agg["resolved"] & np.isfinite(err) & (err > 0)
    if np.count_nonzero(valid) < 2:
        return
    h0 = agg["h"][valid].max()
    h1 = max(h0 / 10.0, agg["h"][valid].min())
    end = err[agg["h"] == h0][0]
    # Offset the guide vertically so that it does not hide the data.
    scale = 0.1 if obs["ad"] == "err_p_ad" else 100.0
    h = np.array([h1, h0])
    ax.plot(h, scale * end * (h / h0) ** 2, color="#007C63", ls="-.", lw=1.6)


def make_figure(rows, path):
    """Save matching PNG and vector PDF figures from the same data."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(
        len(DTYPES), len(OBSERVABLES), figsize=(12, 8.8), sharex=True, squeeze=False
    )
    fig.subplots_adjust(left=0.085, right=0.98, bottom=0.09, top=0.80, wspace=0.19, hspace=0.31)
    legend = {}
    for i, dtype_name in enumerate(DTYPES):
        agg = aggregate(rows, dtype_name)
        for j, obs in enumerate(OBSERVABLES):
            ax = axes[i, j]
            ax.set_xscale("log")
            ax.set_yscale("log")
            _shade_unresolved(ax, agg["h"], agg["resolved"])
            for key, label, marker, colour in obs["fd"]:
                err = agg[key]
                visible = agg["resolved"] & np.isfinite(err) & (err > 0)
                line, = ax.plot(
                    agg["h"], np.where(visible, err, np.nan),
                    color=colour, marker=marker, ms=3.7, lw=1.2, label=label,
                )
                legend[label] = line
                best = best_step(agg, key)
                if best is not None and best[1] > 0:
                    ax.plot(
                        best[0], best[1], marker="*", ms=13, color=colour,
                        markeredgecolor="#172738", markeredgewidth=0.9, zorder=5,
                    )
            _plot_order_two(ax, agg, obs)

            # The AD value is computed once at the centre, independently of h.
            ad_err = float(agg[obs["ad"]][0])
            if not math.isfinite(ad_err):
                raise FloatingPointError(f"Non-finite {obs['ad']} for {dtype_name}")
            if ad_err == 0.0:
                note = "AD error is zero for all three sampled geometries"
            else:
                ax.axhline(ad_err, color="#263746", ls="--", lw=1.25)
                note = f"AD error = {ad_err:.2e} {obs['unit']}"
            ax.text(
                0.025, 0.037, note, transform=ax.transAxes, fontsize=9, color="#263746",
                bbox=dict(facecolor="white", alpha=0.88, edgecolor="none", pad=2),
            )
            ax.set_title(f"{obs['title']}   ·   {dtype_name}", fontsize=11, pad=8)
            ax.set_ylabel(f"Max absolute error ({obs['unit']})", fontsize=10)
            ax.tick_params(labelsize=9, labelbottom=True)
            ax.grid(True, which="major", color="#AAB5BE", alpha=0.35)
            ax.set_axisbelow(True)
            ax.margins(y=0.11)
            if i == len(DTYPES) - 1:
                ax.set_xlabel(r"Step $h$ (Å)")

    fig.suptitle(
        r"Maximum absolute error over $r_c$, $r_e$ and $r_s$",
        y=0.972, fontsize=15, color="#172738",
    )
    fig.text(
        0.5, 0.92,
        f"Morse dimer    $D_e = {D_E:g}$ eV     $a = {A:g}$ Å$^{{-1}}$     $r_e = {R_EQ:g}$ Å",
        ha="center", fontsize=10,
    )
    handles = [
        *legend.values(),
        Line2D([], [], color="#263746", ls="--", label="AD"),
        Line2D([], [], color="#007C63", ls="-.", label=r"$h^2$ guide"),
        Line2D([], [], color="#172738", marker="*", ms=11, ls="none", label="Grid minimum"),
        Patch(facecolor="#E5E9ED", label="Unresolved step"),
    ]
    fig.legend(
        handles=handles, loc="center", bbox_to_anchor=(0.5, 0.875),
        frameon=False, ncol=len(handles), fontsize=9.5, columnspacing=1.6,
    )
    fig.savefig(path, dpi=200)
    with matplotlib.rc_context({"pdf.fonttype": 42}):
        fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


# ----------------------------------------------------------------- summary
def print_versions():
    print("Versions")
    print(f"  python     {sys.version.split()[0]} ({platform.system()} {platform.machine()})")
    print(f"  numpy      {np.__version__}")
    print(f"  torch      {torch.__version__}")
    print(f"  matplotlib {matplotlib.__version__}")
    print()


def print_summary(rows):
    summaries = {name: aggregate(rows, name) for name in DTYPES}
    print(f"Machine epsilon and characteristic steps for L = {L_A:g} Å")
    for dtype_name, dtype in DTYPES.items():
        eps = torch.finfo(dtype).eps
        print(f"  {dtype_name}  eps = {eps:.3e}   L eps^(1/3) = {L_A * eps ** (1 / 3):.2e} Å"
              f"   L eps^(1/4) = {L_A * eps ** 0.25:.2e} Å")
    print()

    print("Unresolved coordinate shifts by distance")
    for dtype_name, agg in summaries.items():
        counts = {
            name: sum(1 for r in rows if r["dtype"] == dtype_name
                      and r["distance"] == name and not r["resolved"])
            for name in DISTANCES
        }
        print(f"  {dtype_name}  " + ", ".join(f"{k} = {v}" for k, v in counts.items())
              + f" (of {len(agg['h'])})")
    print()

    print("Maximum AD errors over the three distances")
    for dtype_name, agg in summaries.items():
        print(f"  {dtype_name}  p_AD {agg['err_p_ad'][0]:.3e} eV/Å, "
              f"k_AD {agg['err_k_ad'][0]:.3e} eV/Å²")
    print()

    print("Smallest maximum error on the grid, using steps resolved at all three distances")
    print(f"  {'dtype':<8} {'formula':<8} {'h* (Å)':>12} {'max error':>12}  unit")
    for dtype_name, agg in summaries.items():
        for col, label, unit in FORMULAS.values():
            result = best_step(agg, col)
            if result is None:
                print(f"  {dtype_name:<8} {label:<8} {'none':>12} {'none':>12}  {unit}")
            else:
                print(f"  {dtype_name:<8} {label:<8} {result[0]:12.3e} {result[1]:12.3e}  {unit}")
    print()

    print(f"Maximum errors at the grid step nearest to the A.1 step ({H_A1:g} Å) in log space")
    for dtype_name, agg in summaries.items():
        j = int(np.argmin(np.abs(np.log(agg["h"] / H_A1))))
        h = agg["h"][j]
        flag = "resolved" if agg["resolved"][j] else "UNRESOLVED"
        print(f"  {dtype_name} (h = {h:.3e} Å, {flag})  "
              f"p_E,h {agg['err_p_E'][j]:.3e} eV/Å, "
              f"k_E,h {agg['err_k_E'][j]:.3e} eV/Å², "
              f"k_F,h {agg['err_k_F'][j]:.3e} eV/Å²")
        for r in rows:
            if r["dtype"] == dtype_name and r["h_A"] == h and r["resolved"]:
                if r["k_E"] == 0.0 and r["k_ref"] != 0.0:
                    print(f"    {r['distance']}  coordinates resolved, k_E,h = 0, "
                          f"k_ref = {r['k_ref']:g} eV/Å²")
    print()

    agg64 = summaries["float64"]
    best = best_step(agg64, "err_p_E")
    print("Log-log slope of the maximum force error in float64")
    if best is None:
        print("  No resolved step with finite error.")
        return
    fit, two_point, count, (h_lo, h_hi) = slope_estimate(agg64, "err_p_E", best[0])
    if count < 2:
        print("  Too few points in the selected window to estimate a slope.")
        return
    print(f"  {h_lo:.2e} Å <= h <= {h_hi:.2e} Å ({count} steps, "
          f"h >= 10 h* with h* = {best[0]:.2e} Å)")
    print(f"  Least-squares slope = {fit:.4f}, two-point slope = {two_point:.4f}")


# -------------------------------------------------------------------- main
def main():
    print_versions()
    refs = exact_references()
    check_numpy_references(refs)
    print()

    rows = run_experiment(refs)
    csv_path = RESULTS_DIR / "a6_precision.csv"
    fig_path = RESULTS_DIR / "a6_precision.png"
    write_csv(rows, csv_path)
    make_figure(rows, fig_path)
    print(f"Wrote {csv_path}  ({len(rows)} rows)")
    print(f"Wrote {fig_path}")
    print(f"Wrote {fig_path.with_suffix('.pdf')}")
    print()
    print_summary(rows)


if __name__ == "__main__":
    main()
