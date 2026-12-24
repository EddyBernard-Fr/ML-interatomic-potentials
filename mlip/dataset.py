"""B.5 - FCI data set: plan, displaced geometries, state selection, forces.

This module builds the thirty configurations of the first batch (12 H2 and 18 H3 in
STO-3G), evaluates the FCI energy of the retained electronic state, applies the
acceptance rules of page 5 and assembles the forces by central differences of the
FCI energy:

    F_ia = -C_E (U(X + h e_ia) - U(X - h e_ia)) / (2 h)       [eV / angstrom].

It does not know how results are written: the output format (manifest, JSON Lines,
figure) belongs to ``experiments/b5_dataset.py``. The electronic-structure functions
(``h2_rhf_fci``, ``h3_fci_spectrum``, ``h3_state_overlap``) are reached through an
object passed by the caller, normally the module ``mlip.quantum``. PySCF is therefore
not imported here and the logic can be tested with a stand-in.

Conventions
-----------
* Positions in angstrom, one row per nucleus, float64. Nuclei are numbered from 1 in
  identifiers and events (``3y-`` is the displacement of nucleus 3 along y by ``-h``);
  arrays use 0-based indices.
* ``U_N`` is the raw total energy in Eh (nuclear repulsion included); the energy the
  model learns is ``E_N = C_E (U_N - N E_H)`` in eV.
* Retained state: lowest FCI singlet of H2 (``N_alpha - N_beta = 0``) and lowest
  doublet D0 of H3 (``N_alpha - N_beta = 1``, doublet selected with ``<S^2>``).
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from mlip.h3_rules import P_WEAK, TAU_E, link_decision, point_flags

__all__ = [
    "AXES", "BASIS", "CALC_ERRORS", "CE", "Context", "H3_R_MA", "H3_THETAS_DEG",
    "H2_R_MA", "H_STEP_ANG", "PILOT_IDS", "build_plan", "central_difference_force",
    "compare_states", "component_key", "displaced_geometry", "displacement_key",
    "e2_reference_ev", "evaluate_h2", "evaluate_h3", "force_residuals",
    "geometry_reasons", "h2_id", "h2_positions", "h3_id", "h3_positions",
    "plan_digest", "planned_counts", "process_centre", "relative_energy_ev",
    "sensitivity_estimates", "triangle_slopes", "validate_plan",
]

CE = 27.211386245981            # eV per hartree (CODATA 2022), as in mlip.quantum
BASIS = "sto-3g"
H_STEP_ANG = 5e-5               # angstrom, the step retained in B.2

# Page 5 thresholds (TAU_E and P_WEAK come from mlip.h3_rules).
SPIN_TOL = 1e-7                 # abs(<S^2> - S(S+1)) and abs(s2) for the singlet
ORTHO_TOL = 1e-10               # max abs(C^T S C - I)
RANGE_TOL = 1e-8                # P_jk and sigma_min^2 in [0, 1 + RANGE_TOL]

AXES = ("x", "y", "z")

# Page 3: integer parameters of the plan (milliangstrom, degrees).
H2_R_MA = (550, 650, 700, 735, 740, 750, 800, 900, 1000, 1200, 1500, 2000)
R_DIMER_MA = 740
H3_THETAS_DEG = (0, 45, 90)
H3_R_MA = (1000, 1200, 1600, 2000, 2600, 3000)
PILOT_IDS = ("h2_r0740", "h3_r0740_a045_R1600")

# Errors of the calculation that are recorded as a rejection. Anything else (TypeError,
# KeyError, AttributeError, ...) is a programming error and must stop the program.
CALC_ERRORS = (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError)


# ------------------------------------------------------------------- plan
def _check_int(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return int(value)


def h2_id(r_ma):
    """``h2_r0740`` for the bond of 0.740 angstrom (4 digits, milliangstrom)."""
    return f"h2_r{_check_int(r_ma, 'r_mA'):04d}"


def h3_id(r_ma, theta_deg, R_ma):
    """``h3_r0740_a045_R1600`` for r = 0.740 A, theta = 45 degrees, R = 1.600 A."""
    r_ma = _check_int(r_ma, "r_mA")
    theta_deg = _check_int(theta_deg, "theta_deg")
    R_ma = _check_int(R_ma, "R_mA")
    return f"h3_r{r_ma:04d}_a{theta_deg:03d}_R{R_ma:04d}"


def h2_positions(r_ma):
    """Nuclei at (-r/2, 0, 0) and (r/2, 0, 0), r = r_ma / 1000 angstrom, float64."""
    r = _check_int(r_ma, "r_mA") / 1000.0
    if not r > 0:
        raise ValueError("r must be positive")
    return np.array([[-r / 2, 0.0, 0.0], [r / 2, 0.0, 0.0]], dtype=np.float64)


def h3_positions(r_ma, theta_deg, R_ma):
    """Dimer centred at the origin M and third nucleus at R (cos theta, sin theta, 0).

    theta is measured from the positive x axis. The components that vanish on the axes
    (theta = 0 or 90 degrees) are set to zero directly, not computed by cos and sin.
    """
    theta_deg = _check_int(theta_deg, "theta_deg")
    R = _check_int(R_ma, "R_mA") / 1000.0
    if not R > 0:
        raise ValueError("R must be positive")
    X = np.zeros((3, 3), dtype=np.float64)
    X[:2] = h2_positions(r_ma)
    if theta_deg == 0:
        third = (R, 0.0, 0.0)
    elif theta_deg == 90:
        third = (0.0, R, 0.0)
    else:
        t = math.radians(theta_deg)
        third = (R * math.cos(t), R * math.sin(t), 0.0)
    X[2] = third
    return X


def _entry(order, cid, system, params, X):
    n = int(X.shape[0])
    return {
        "order": order,
        "id": cid,
        "system": system,
        "n_atoms": n,
        "species": ["H"] * n,
        "params": params,
        "positions_ang": X.tolist(),
    }


def build_plan():
    """The ordered plan: 12 dimers, then 18 trimers (theta outer loop, R inner loop).

    No random draw. Each entry holds the identifier, the integer parameters and the
    float64 positions (as nested lists), so the whole plan can be generated before the
    first calculation and compared later.
    """
    plan = []
    for r in H2_R_MA:
        plan.append(_entry(len(plan), h2_id(r), "h2",
                           {"r_mA": r, "theta_deg": None, "R_mA": None}, h2_positions(r)))
    for theta in H3_THETAS_DEG:
        for R in H3_R_MA:
            plan.append(_entry(
                len(plan), h3_id(R_DIMER_MA, theta, R), "h3",
                {"r_mA": R_DIMER_MA, "theta_deg": theta, "R_mA": R},
                h3_positions(R_DIMER_MA, theta, R)))
    validate_plan(plan)
    return plan


def validate_plan(plan):
    """Raise ``ValueError`` if the plan is not the expected one (counts, ids, geometry)."""
    ids = [e["id"] for e in plan]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate identifiers in the plan")
    counts = {"h2": 0, "h3": 0}
    for k, e in enumerate(plan):
        if e["order"] != k:
            raise ValueError(f"entry {e['id']} is out of order")
        counts[e["system"]] += 1
        X = np.asarray(e["positions_ang"], dtype=np.float64)
        if X.shape != (e["n_atoms"], 3) or geometry_reasons(X, e["n_atoms"]):
            raise ValueError(f"invalid positions for {e['id']}")
        if e["species"] != ["H"] * e["n_atoms"]:
            raise ValueError(f"invalid species for {e['id']}")
    if counts != {"h2": 12, "h3": 18}:
        raise ValueError(f"the plan must hold 12 H2 and 18 H3 centres, got {counts}")
    for pid in PILOT_IDS:
        if pid not in ids:
            raise ValueError(f"pilot centre {pid} is missing from the plan")


def plan_digest(plan):
    """SHA-256 of the plan serialised with sorted keys (order, ids, parameters, positions)."""
    text = json.dumps(plan, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def planned_counts(plan):
    """Planned budget if every component is computed and nothing is resumed.

    A centre of N nuclei needs one central energy and 2 x 3N displaced ones. Each H3
    centre also needs 3 comparisons for each of its 3N components.
    """
    fci = sum(1 + 6 * e["n_atoms"] for e in plan)
    links = sum(3 * 3 * e["n_atoms"] for e in plan if e["system"] == "h3")
    return {"centres": len(plan), "fci_calls": fci, "links": links}


# -------------------------------------------------------------- geometry
def geometry_reasons(X, n_atoms):
    """Reasons why ``X`` is not an acceptable geometry (empty list if it is)."""
    arr = np.asarray(X)
    if arr.dtype.kind not in "iuf":
        return ["bad_dtype"]
    if arr.shape != (n_atoms, 3):
        return ["bad_shape"]
    if not np.all(np.isfinite(arr)):
        return ["non_finite_coordinates"]
    for i in range(n_atoms):
        for j in range(i + 1, n_atoms):
            if not math.dist(arr[i], arr[j]) > 0.0:
                return ["coincident_nuclei"]
    return []


def displaced_geometry(X, i, axis, sign, h):
    """Copy of ``X`` with ``X[i, axis]`` replaced by ``X[i, axis] + sign * h`` (angstrom).

    ``sign`` is +1 or -1. Only one coordinate of one nucleus moves: the other
    nucleus (or nuclei) stay fixed.
    """
    if sign not in (-1, 1):
        raise ValueError(f"sign must be +1 or -1, got {sign!r}")
    if not (isinstance(h, (int, float, np.floating, np.integer)) and h > 0 and math.isfinite(h)):
        raise ValueError(f"h must be a positive finite number, got {h!r}")
    Y = np.array(X, dtype=np.float64, copy=True)
    if not (0 <= i < Y.shape[0] and 0 <= axis < 3):
        raise ValueError(f"nucleus index {i} or axis {axis} out of range")
    Y[i, axis] = Y[i, axis] + sign * float(h)
    return Y


def component_key(i, axis):
    """``3y`` for nucleus index 2 (third nucleus) and axis 1."""
    return f"{i + 1}{AXES[axis]}"


def displacement_key(i, axis, sign):
    """``3y+`` or ``3y-``: local key of a displaced geometry."""
    return component_key(i, axis) + ("+" if sign > 0 else "-")


# --------------------------------------------------------------- energies
def relative_energy_ev(u_ha, n_atoms, e_h_ha):
    """``E_N = C_E (U_N - N E_H)`` in eV."""
    return CE * (float(u_ha) - n_atoms * float(e_h_ha))


def e2_reference_ev(e_atom_ha, e_fci_h2_ha):
    """``E_2(r) = C_E (U_2 - 2 E_H)`` in eV from the values of B.3."""
    return CE * (float(e_fci_h2_ha) - 2.0 * float(e_atom_ha))


def central_difference_force(u_plus_ha, u_minus_ha, h_ang):
    """``-C_E (U_+ - U_-) / (2 h)`` in eV/angstrom, from energies in Eh."""
    return -CE * (float(u_plus_ha) - float(u_minus_ha)) / (2.0 * float(h_ang))


def force_residuals(X, F):
    """``dF = norm(sum_i F_i)`` [eV/A] and ``dM = norm(sum_i (R_i - Rbar) x F_i)`` [eV]."""
    X = np.asarray(X, dtype=np.float64)
    F = np.asarray(F, dtype=np.float64)
    dF = float(np.linalg.norm(F.sum(axis=0)))
    centre = X.mean(axis=0)
    dM = float(np.linalg.norm(np.cross(X - centre, F).sum(axis=0)))
    return dF, dM


def sensitivity_estimates(F_h, F_half):
    """Error estimates of page 6 from the forces at h and h/2.

    ``d = max abs(F_h - F_h/2)``; ``err_h = 4 d / 3`` and ``err_half = d / 3`` assume
    that the quadratic term dominates and that the branch stays regular.
    """
    d = float(np.max(np.abs(np.asarray(F_h, dtype=np.float64)
                            - np.asarray(F_half, dtype=np.float64))))
    return {"d_ev_ang": d, "err_h_ev_ang": 4.0 * d / 3.0, "err_half_ev_ang": d / 3.0}


def triangle_slopes(w_minus, w_zero, w_plus, delta):
    """Secant slopes of W0 around the equilateral triangle (page 1), in eV/angstrom.

    ``w_minus``, ``w_zero`` and ``w_plus`` are W0 at -delta, 0 and +delta (eV, delta in
    angstrom). Returns the left and right slopes, the centred one, the mean slope
    ``m = (s_minus + s_plus) / 2``, ``kappa = (s_minus - s_plus) / 2`` and the force
    that a centred difference would give (``-s_centered``), which averages two distinct
    limits.
    """
    if not delta > 0:
        raise ValueError("delta must be positive")
    s_minus = (w_zero - w_minus) / delta
    s_plus = (w_plus - w_zero) / delta
    s_centered = (w_plus - w_minus) / (2.0 * delta)
    return {
        "s_minus": s_minus, "s_plus": s_plus, "s_centered": s_centered,
        "m": 0.5 * (s_minus + s_plus), "kappa": 0.5 * (s_minus - s_plus),
        "force_if_centered": -s_centered,
    }


# ------------------------------------------------------------ evaluation
def _blank():
    return {"ok": False, "reasons": [], "error": None, "u_ha": None, "converged": None,
            "spin_dev": None, "delta01_ev": None, "delta12_ev": None, "ortho_err": None,
            "status": None, "cause": None, "state": None}


def evaluate_h2(X, quantum):
    """Lowest FCI singlet of H2 (``h2_rhf_fci``, STO-3G) and the page-5 checks.

    Requires finite coordinates and a positive distance, both convergence flags true,
    ``abs(s2) < 1e-7`` and a finite ``e_fci_ha``. A calculation error is recorded
    (type and message in ``error``), it does not raise.
    """
    ev = _blank()
    ev["reasons"] = geometry_reasons(X, 2)
    if ev["reasons"]:
        return ev
    try:
        rec = quantum.h2_rhf_fci(X, basis=BASIS)
    except CALC_ERRORS as exc:
        ev["reasons"] = ["calc_error"]
        ev["error"] = f"{type(exc).__name__}: {exc}"
        ev["status"] = "failed"
        return ev
    reasons = []
    converged = bool(rec["rhf_converged"]) and bool(rec["fci_converged"])
    ev["converged"] = converged
    if not converged:
        reasons.append("not_converged")
    s2 = float(rec["s2"])
    ev["spin_dev"] = abs(s2) if math.isfinite(s2) else None
    if not (math.isfinite(s2) and abs(s2) < SPIN_TOL):
        reasons.append("spin_not_singlet")
    u = float(rec["e_fci_ha"])
    if math.isfinite(u):
        ev["u_ha"] = u
    else:
        reasons.append("non_finite_energy")
    ev["reasons"] = reasons
    ev["ok"] = not reasons
    ev["status"] = "ok" if ev["ok"] else "failed"
    return ev


def evaluate_h3(X, quantum):
    """Doublet D0 of H3 from ``h3_fci_spectrum`` and the page-5 checks.

    Requires ``status == "ok"`` (nine converged roots, eight doublets and one quartet),
    ``max abs(C^T S C - I) < 1e-10``, the spin tolerance of 1e-7, and
    ``Delta01 > tau_E`` and ``Delta12 > tau_E`` with D0, D1, D2 ranked after the spin
    identification. The spectrum (``state``) is kept in the result for the
    comparisons, only when it is usable.
    """
    ev = _blank()
    ev["reasons"] = geometry_reasons(X, 3)
    if ev["reasons"]:
        return ev
    try:
        spec = quantum.h3_fci_spectrum(X)
    except CALC_ERRORS as exc:
        ev["reasons"] = ["calc_error"]
        ev["error"] = f"{type(exc).__name__}: {exc}"
        ev["status"] = "failed"
        return ev
    reasons = []
    ev["status"], ev["cause"] = spec["status"], spec["cause"]
    ev["converged"] = bool(spec["converged"])
    ev["ortho_err"] = float(spec["ortho_err"])
    dev = float(spec["spin_dev_max"])
    ev["spin_dev"] = dev if math.isfinite(dev) else None
    if not ev["converged"]:
        reasons.append("not_converged")
    if spec["status"] != "ok":
        reasons.append(f"state_{spec['status']}")
        ev["reasons"] = reasons
        return ev
    if not ev["ortho_err"] < ORTHO_TOL:
        reasons.append("bad_orthonormality")
    if not (ev["spin_dev"] is not None and ev["spin_dev"] < SPIN_TOL):
        reasons.append("spin_tolerance")
    d = spec["doublet_idx"]
    en = np.asarray(spec["energies_ha"], dtype=np.float64)
    u0, u1, u2 = (float(en[d[k]]) for k in range(3))
    if not all(math.isfinite(v) for v in (u0, u1, u2)):
        reasons.append("non_finite_energy")
        ev["reasons"] = reasons
        return ev
    ev["u_ha"] = u0
    ev["delta01_ev"] = CE * (u1 - u0)
    ev["delta12_ev"] = CE * (u2 - u1)
    flags = point_flags(ev["delta01_ev"], ev["delta12_ev"], TAU_E)
    if flags["low_gap"]:
        reasons.append("low_gap")
    if flags["third_close"]:
        reasons.append("third_close")
    ev["reasons"] = reasons
    ev["ok"] = not reasons
    if ev["ok"]:
        ev["state"] = spec
    return ev


def compare_states(state_a, state_b, quantum, ev_a, ev_b):
    """Overlap diagnostics of the two lowest doublets of two geometries (page 5).

    Requires the domain ``state_and_plane`` (gaps above ``tau_E`` at both ends), finite
    values of ``P_jk`` and ``sigma_min^2`` in ``[0, 1 + 1e-8]``, and
    ``P00 >= 0.80``, ``P01 <= P00``, ``sigma_min^2 >= 0.80``. The overlap is built
    with the orbitals of each geometry (``h3_state_overlap``).
    """
    link = {"ok": False, "reasons": [], "error": None, "p00": None, "p01": None,
            "p10": None, "p11": None, "sigma2_min": None, "domain": None}
    try:
        ov = quantum.h3_state_overlap(state_a, state_b)
    except CALC_ERRORS as exc:
        link["reasons"] = ["link_calc_error"]
        link["error"] = f"{type(exc).__name__}: {exc}"
        return link
    P = np.asarray(ov["P"], dtype=np.float64)
    s2m = float(ov["sigma2_min"])
    values = [float(P[0, 0]), float(P[0, 1]), float(P[1, 0]), float(P[1, 1]), s2m]
    if all(math.isfinite(v) for v in values):
        link.update({"p00": values[0], "p01": values[1], "p10": values[2],
                     "p11": values[3], "sigma2_min": s2m})
    reasons = []
    if not (all(math.isfinite(v) for v in values)
            and all(0.0 <= v <= 1.0 + RANGE_TOL for v in values)):
        reasons.append("link_range")
        link["reasons"] = reasons
        return link
    fa = point_flags(ev_a["delta01_ev"], ev_a["delta12_ev"], TAU_E)
    fb = point_flags(ev_b["delta01_ev"], ev_b["delta12_ev"], TAU_E)
    dec = link_decision(fa["low_gap"], fb["low_gap"], fa["third_close"], fb["third_close"],
                        values[0], values[1], s2m)
    link["domain"] = dec["domain"]
    if dec["domain"] != "state_and_plane":
        reasons.append(f"link_domain_{dec['domain']}")
    if not values[0] >= P_WEAK:
        reasons.append("weak_link")
    if not values[1] <= values[0]:
        reasons.append("switch")
    if not s2m >= P_WEAK:
        reasons.append("weak_plane")
    link["reasons"] = reasons
    link["ok"] = not reasons
    return link


# --------------------------------------------------------------- centres
@dataclass
class Context:
    """What ``process_centre`` needs from the caller.

    ``record(event)`` stores one event and returns its number (an integer used to refer
    to it in a rejection). ``clock`` is ``time.perf_counter`` unless a test replaces it.
    ``keep_center`` keeps the central evaluation (with its spectrum) in the outcome, so
    that a second pass with another step can reuse it.
    """

    quantum: Any
    e_h_ha: float
    h_ang: float
    run_id: str
    record: Callable[[dict], int]
    clock: Callable[[], float] = time.perf_counter
    keep_center: bool = False


def _evaluation_event(ev, role, key, nucleus, axis, sign, h, duration):
    return {
        "event": "evaluation", "role": role, "key": key, "nucleus": nucleus, "axis": axis,
        "sign": sign, "h_ang": h, "u_ha": ev["u_ha"], "spin_dev": ev["spin_dev"],
        "converged": ev["converged"], "delta01_ev": ev["delta01_ev"],
        "delta12_ev": ev["delta12_ev"], "ortho_err": ev["ortho_err"],
        "status": ev["status"], "cause": ev["cause"], "ok": ev["ok"],
        "reasons": list(ev["reasons"]), "error": ev["error"], "duration_s": duration,
    }


def _link_event(link, pair, duration):
    return {
        "event": "link", "pair": list(pair), "p00": link["p00"], "p01": link["p01"],
        "p10": link["p10"], "p11": link["p11"], "sigma2_min": link["sigma2_min"],
        "domain": link["domain"], "ok": link["ok"], "reasons": list(link["reasons"]),
        "error": link["error"], "duration_s": duration,
    }


def _update(mins, name, value, largest=False):
    if value is None:
        return
    old = mins.get(name)
    if old is None or (value > old if largest else value < old):
        mins[name] = float(value)


def process_centre(entry, ctx, center_ev=None):
    """Evaluate one centre and all its force components, or reject it.

    Order (page 8): central energy; if it is admissible, for each (nucleus, axis) the
    two displaced energies, then the examination of the spectra and, for H3, of the three
    links (X-, X), (X, X+), (X-, X+). The first failed condition stops the centre; its
    reasons and the event in cause are returned. No zero force and no excited root is
    substituted.

    Errors of the calculation are consumed by the evaluation functions and become
    reasons. Any other exception propagates (it is a programming error).

    Returns a dict with ``decision`` (``accepted`` or ``rejected``), ``record`` (the
    accepted record) or ``reject``, the counts ``n_evaluations``, ``n_evaluations_ok``,
    ``n_links``, ``n_links_ok``, ``duration_s``, ``forces_ev_ang`` and, with
    ``keep_center``, ``center_ev``. ``center_ev`` given as an argument is reused (not
    counted, not recorded again).
    """
    system, n = entry["system"], entry["n_atoms"]
    if system not in ("h2", "h3"):
        raise ValueError(f"unknown system {system!r}")
    evaluate = evaluate_h2 if system == "h2" else evaluate_h3
    q, h = ctx.quantum, float(ctx.h_ang)
    X0 = np.array(entry["positions_ang"], dtype=np.float64)
    counts = {"n_evaluations": 0, "n_evaluations_ok": 0, "n_links": 0, "n_links_ok": 0}
    mins = {}
    t_start = ctx.clock()

    def finish(outcome):
        outcome.update(counts)
        outcome["id"] = entry["id"]
        outcome["duration_s"] = ctx.clock() - t_start
        return outcome

    def reject(reasons, kind, key, event_id, detail):
        return finish({
            "decision": "rejected", "record": None, "forces_ev_ang": None,
            "reject": {
                "id": entry["id"], "geometry": X0.tolist(), "reasons": list(reasons),
                "event": {"kind": kind, "key": key, "event_id": event_id},
                "detail": detail,
            },
        })

    # --- central energy
    if center_ev is None:
        t0 = ctx.clock()
        ev_c = evaluate(X0, q)
        dt = ctx.clock() - t0
        counts["n_evaluations"] += 1
        counts["n_evaluations_ok"] += int(ev_c["ok"])
        eid = ctx.record(_evaluation_event(ev_c, "center", "center", None, None, 0, None, dt))
    else:
        ev_c, eid = center_ev, None
    if not ev_c["ok"]:
        out = reject(ev_c["reasons"], "evaluation", "center", eid, ev_c["error"])
        return out

    forces = np.zeros((n, 3), dtype=np.float64)
    components = []
    _update(mins, "delta01_min_ev", ev_c["delta01_ev"])
    _update(mins, "delta12_min_ev", ev_c["delta12_ev"])
    _update(mins, "spin_dev_max", ev_c["spin_dev"], largest=True)
    _update(mins, "ortho_err_max", ev_c["ortho_err"], largest=True)

    for i in range(n):
        for a in range(3):
            evs, eids = {}, {}
            for sign in (-1, 1):
                key = displacement_key(i, a, sign)
                Xd = displaced_geometry(X0, i, a, sign, h)
                t0 = ctx.clock()
                ev = evaluate(Xd, q)
                dt = ctx.clock() - t0
                counts["n_evaluations"] += 1
                counts["n_evaluations_ok"] += int(ev["ok"])
                eids[sign] = ctx.record(
                    _evaluation_event(ev, "displaced", key, i + 1, AXES[a], sign, h, dt))
                evs[sign] = ev
            # the two spectra are examined before the links
            for sign in (-1, 1):
                if not evs[sign]["ok"]:
                    return reject(evs[sign]["reasons"], "evaluation",
                                  displacement_key(i, a, sign), eids[sign],
                                  evs[sign]["error"])
            for sign in (-1, 1):
                _update(mins, "delta01_min_ev", evs[sign]["delta01_ev"])
                _update(mins, "delta12_min_ev", evs[sign]["delta12_ev"])
                _update(mins, "spin_dev_max", evs[sign]["spin_dev"], largest=True)
                _update(mins, "ortho_err_max", evs[sign]["ortho_err"], largest=True)
            if system == "h3":
                names = {-1: displacement_key(i, a, -1), 0: "center",
                         1: displacement_key(i, a, 1)}
                states = {-1: evs[-1]["state"], 0: ev_c["state"], 1: evs[1]["state"]}
                gaps = {-1: evs[-1], 0: ev_c, 1: evs[1]}
                for sa, sb in ((-1, 0), (0, 1), (-1, 1)):
                    t0 = ctx.clock()
                    link = compare_states(states[sa], states[sb], q, gaps[sa], gaps[sb])
                    dt = ctx.clock() - t0
                    pair = (names[sa], names[sb])
                    counts["n_links"] += 1
                    counts["n_links_ok"] += int(link["ok"])
                    lid = ctx.record(_link_event(link, pair, dt))
                    if not link["ok"]:
                        return reject(link["reasons"], "link", f"{pair[0]}/{pair[1]}", lid,
                                      link["error"])
                    _update(mins, "p00_min", link["p00"])
                    _update(mins, "p01_max", link["p01"], largest=True)
                    _update(mins, "sigma2_min_min", link["sigma2_min"])
            f = central_difference_force(evs[1]["u_ha"], evs[-1]["u_ha"], h)
            if not math.isfinite(f):
                return reject(["non_finite_force"], "evaluation", component_key(i, a),
                              eids[1], None)
            forces[i, a] = f
            components.append({
                "nucleus": i + 1, "axis": AXES[a], "h_ang": h,
                "u_minus_ha": evs[-1]["u_ha"], "u_plus_ha": evs[1]["u_ha"],
                "force_ev_ang": f,
            })
            evs.clear()      # release the displaced spectra

    u_c = float(ev_c["u_ha"])
    dF, dM = force_residuals(X0, forces)
    diagnostics = {
        "converged": True,
        "spin_dev_max": mins.get("spin_dev_max"),
        "ortho_err_max": mins.get("ortho_err_max"),
        "residual_force_sum_ev_ang": dF,
        "residual_moment_ev": dM,
        "delta01_min_ev": mins.get("delta01_min_ev"),
        "delta12_min_ev": mins.get("delta12_min_ev"),
        "p00_min": mins.get("p00_min"),
        "p01_max": mins.get("p01_max"),
        "sigma2_min_min": mins.get("sigma2_min_min"),
    }
    record = {
        "run_id": ctx.run_id,
        "id": entry["id"],
        "species": list(entry["species"]),
        "positions_ang": X0.tolist(),
        "method": "FCI",
        "basis": "STO-3G",
        "state": "singlet" if system == "h2" else "D0",
        "u_ha": u_c,
        "energy_ev": relative_energy_ev(u_c, n, ctx.e_h_ha),
        "forces_ev_ang": forces.tolist(),
        "h_ang": h,
        "diagnostics": diagnostics,
        "components": components,
    }
    out = finish({"decision": "accepted", "record": record, "reject": None,
                  "forces_ev_ang": forces})
    if ctx.keep_center:
        out["center_ev"] = ev_c
    else:
        ev_c["state"] = None
    return out
