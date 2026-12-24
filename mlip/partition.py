"""B.6 - Audit of the B.5 series and common train / validation / test partition.

Pure functions (no file access, no PySCF, no electronic calculation). The reading of
the files, the report and the figure are in ``experiments/b6_partition.py``.

Three parts:

1. *Provenance and consistency* (``audit_series``): reconstruct the decision of every
   centre from the journal, rebuild the energies and the forces from the raw energies
   that were recorded, rebuild the electronic selection (convergence, spin, gaps,
   overlaps) and compare everything with the exports. A missing or inconsistent
   essential quantity is a *blocking* anomaly (observed value, expected value, unit and
   key are kept). Warnings do not block.
2. *Symmetry and groups*: sorted interatomic distances, ``dgeom`` (max norm of the
   difference of the sorted vectors). Connect centres of the same system if
   ``dgeom <= 0.020`` A or if both are trimers with equal integer ``(r_mA, R_mA)``.
3. *Partition*: a deterministic rule based on the integer parameters of the plan, applied
   to whole groups, and the check of the separation of the sets.

Units: positions and distances in angstrom, raw energies in hartree, relative energies in
eV, forces in eV/angstrom, residual moments in eV.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict, deque
from itertools import combinations

import numpy as np

from mlip.h3_rules import link_decision, point_flags

__all__ = [
    "AXES", "DOC_COMPOSITION", "NUMERIC_TOL", "PROTOCOL_VERSION", "RESIDUAL_ALERT", "SPLITS",
    "TAU_GEOM", "TOLERANCES", "anomaly", "audit_series", "build_groups", "build_partition",
    "centre_split", "check_centre", "check_partition", "composition", "duplicate_conflicts",
    "force_from_energies", "geometry_distance", "grid_slope_diagnostics", "quadratic_slope",
    "radius_family_bound", "reconstruct_history", "relative_energy_ev", "residuals",
    "select_main_events", "separation_minima", "sorted_distances",
]

PROTOCOL_VERSION = "b6-1"
AXES = ("x", "y", "z")

# Page 6: thresholds on the centres only.
TAU_GEOM = 0.020            # A, same proximity group up to this value (inclusive)
NUMERIC_TOL = 1e-8          # A, numerical equivalence to examine

# Page 3: absolute tolerances proposed for double precision files.
TOLERANCES = {
    "positions_ang": 1e-12,       # plan against export
    "energy_raw_ha": 1e-12,       # journal against components
    "energy_rel_ev": 1e-10,       # rebuilt against exported
    "force_ev_ang": 1e-8,         # rebuilt against exported
    "diagnostic": 1e-12,          # extrema and residuals rebuilt from the same numbers
    "step_ang": 1e-15,            # step of the events against the manifest
}
RESIDUAL_ALERT = 1e-6           # eV/A for dF, eV for dM: reading marks, not error bounds
ENERGY_EQUIV_TOL_EV = 1e-6      # eV, two equivalent centres must agree to this value
SPLITS = ("train", "validation", "test")
SPLIT_LETTER = {"train": "A", "validation": "V", "test": "T"}

# Page 7: deterministic rule on the integer parameters of the plan.
SPLIT_RULE = {
    "h2": {"parameter": "r_mA", "validation": [650, 1000], "test": [800, 1500]},
    "h3": {"parameter": "R_mA", "validation": [1200], "test": [2000]},
    "other_values": "train",
}

# Page 7: composition announced in the mission for the grid of B.5.
DOC_COMPOSITION = {
    "train": {"groups": 10, "h2": 8, "h3": 12, "centres": 20, "components": 156},
    "validation": {"groups": 3, "h2": 2, "h3": 3, "centres": 5, "components": 39},
    "test": {"groups": 3, "h2": 2, "h3": 3, "centres": 5, "components": 39},
}


# ------------------------------------------------------------------ helpers
def anomaly(kind, severity, message, id=None, key=None, observed=None, expected=None,
            unit=None):
    """One anomaly: ``severity`` is ``blocking``, ``alert`` or ``info``."""
    if severity not in ("blocking", "alert", "info"):
        raise ValueError(f"unknown severity {severity!r}")
    return {"kind": kind, "severity": severity, "id": id, "key": key, "observed": observed,
            "expected": expected, "unit": unit, "message": message}


def _num(x):
    """Finite float or None (booleans and non-numbers give None)."""
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating)):
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def _maxabs(a, b):
    """Largest absolute difference of two arrays, ``inf`` if shapes differ or values are not finite."""
    try:
        a = np.asarray(a, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64)
    except (TypeError, ValueError):
        return math.inf
    if a.shape != b.shape:
        return math.inf
    if a.size == 0:
        return 0.0
    d = np.abs(a - b)
    if not np.all(np.isfinite(d)):
        return math.inf
    return float(d.max())


class Deviations:
    """Largest deviation of each kind of comparison, with the centre and key that give it."""

    def __init__(self):
        self.items = {}

    def add(self, category, value, cid, key, tolerance, unit):
        rec = self.items.setdefault(category, {"max": None, "id": None, "key": None,
                                               "tolerance": tolerance, "unit": unit, "n": 0})
        rec["n"] += 1
        v = math.inf if value is None else float(value)
        if rec["max"] is None or v > rec["max"]:
            rec["max"], rec["id"], rec["key"], rec["unit"] = v, cid, key, unit

    def as_dict(self):
        out = {}
        for name, rec in self.items.items():
            rec = dict(rec)
            if rec["max"] is not None and not math.isfinite(rec["max"]):
                rec["max"] = None
                rec["non_finite"] = True
            out[name] = rec
        return out


# ----------------------------------------------------------- physical formulas
def relative_energy_ev(u_ha, n_atoms, e_h_ha, ce):
    """``E = CE (U - N E_H)`` in eV."""
    return ce * (u_ha - n_atoms * e_h_ha)


def force_from_energies(u_plus_ha, u_minus_ha, h_ang, ce):
    """``F = -CE (U+ - U-) / (2 h)`` in eV/A, energies in Eh, ``h`` in A."""
    return -ce * (u_plus_ha - u_minus_ha) / (2.0 * h_ang)


def residuals(X, F):
    """``dF = norm(sum F_i)`` (eV/A) and ``dM = norm(sum (R_i - Rbar) x F_i)`` (eV)."""
    X = np.asarray(X, dtype=np.float64)
    F = np.asarray(F, dtype=np.float64)
    dF = float(np.linalg.norm(F.sum(axis=0)))
    dM = float(np.linalg.norm(np.cross(X - X.mean(axis=0), F).sum(axis=0)))
    return dF, dM


# ---------------------------------------------------------------- history
def select_main_events(events, run_id):
    """Split journal lines: main series of ``run_id``, other series, other runs."""
    main, other_series, other_runs = [], [], []
    for e in events:
        if e.get("run_id") != run_id:
            other_runs.append(e)
        elif e.get("series", "main") != "main":
            other_series.append(e)
        else:
            main.append(e)
    return main, other_series, other_runs


def reconstruct_history(main_events, plan_ids):
    """Group the events of the main series by centre and attempt (page 2).

    Returns ``(history, anomalies)``. ``history`` has ``references`` (atomic reference events,
    in file order), and for every identifier of the plan ``attempts`` (attempt number ->
    events ordered by ``seq``), ``decided`` (attempts with a decision), ``interrupted``
    (attempts without decision), ``final_attempt`` and ``final_decision`` (last attempt that
    has a decision). The special identifier of the references is not a centre.
    """
    an = []
    refs = [e for e in main_events if e.get("event") == "reference"]
    others = [e for e in main_events if e.get("event") != "reference"]
    plan_ids = list(plan_ids)
    hist = {cid: {"attempts": {}, "decided": [], "interrupted": [], "final_attempt": None,
                  "final_decision": None} for cid in plan_ids}
    unknown = Counter()
    for e in others:
        cid = e.get("id")
        if cid not in hist:
            unknown[cid] += 1
            continue
        att = e.get("attempt")
        if isinstance(att, bool) or not isinstance(att, int) or att < 1:
            an.append(anomaly("bad_attempt", "blocking", "attempt must be an integer >= 1",
                              id=cid, key=str(e.get("seq")), observed=att, expected=">= 1"))
            continue
        hist[cid]["attempts"].setdefault(att, []).append(e)
    for cid, n in sorted(unknown.items(), key=lambda kv: str(kv[0])):
        an.append(anomaly("unknown_centre", "blocking",
                          "journal events for an identifier that is not in the plan",
                          id=str(cid), observed=n, expected=0, unit="events"))
    for cid, h in hist.items():
        for att in sorted(h["attempts"]):
            evs = h["attempts"][att]
            seqs = [e.get("seq") for e in evs]
            if any(isinstance(s, bool) or not isinstance(s, int) for s in seqs):
                an.append(anomaly("bad_seq", "blocking", "seq must be an integer", id=cid,
                                  key=f"attempt {att}"))
                evs.sort(key=lambda e: 0)
            else:
                evs.sort(key=lambda e: e["seq"])      # stable: file order breaks ties
                for s, c in sorted(Counter(seqs).items()):
                    if c > 1:
                        an.append(anomaly("repeated_seq", "blocking",
                                          "sequence number repeated inside an attempt", id=cid,
                                          key=f"attempt {att}, seq {s}", observed=c, expected=1,
                                          unit="lines"))
            decisions = [e for e in evs if e.get("event") == "decision"]
            if len(decisions) > 1:
                same = all(d.get("decision") == decisions[0].get("decision") for d in decisions)
                an.append(anomaly("repeated_decision" if same else "contradictory_decision",
                                  "blocking", "several decisions inside one attempt", id=cid,
                                  key=f"attempt {att}",
                                  observed=[d.get("decision") for d in decisions], expected=1,
                                  unit="decisions"))
            (h["decided"] if decisions else h["interrupted"]).append(att)
        if h["decided"]:
            h["final_attempt"] = max(h["decided"])
            decs = [e for e in h["attempts"][h["final_attempt"]] if e.get("event") == "decision"]
            h["final_decision"] = decs[-1]
            outcomes = [[e for e in h["attempts"][a] if e.get("event") == "decision"][-1]
                        .get("decision") for a in sorted(h["decided"])]
            if len(set(outcomes)) > 1:
                an.append(anomaly("decision_changed", "alert",
                                  "the outcome differs between attempts; the last one is used",
                                  id=cid, observed=outcomes))
        for att in h["interrupted"]:
            an.append(anomaly("interrupted_attempt", "info",
                              "attempt without a final decision (interrupted), kept in the report",
                              id=cid, key=f"attempt {att}", observed=len(h["attempts"][att]),
                              unit="events"))
    return {"references": refs, "centres": hist}, an


# --------------------------------------------------------- consistency, one centre
def _eval_checks(ev, system, const):
    """Quality of one evaluation event: list of (reason, observed, expected, unit)."""
    bad = []
    if ev.get("ok") is not True:
        bad.append(("not_ok", ev.get("ok"), True, None))
    if ev.get("converged") is not True:
        bad.append(("not_converged", ev.get("converged"), True, None))
    spin = _num(ev.get("spin_dev"))
    if spin is None or not spin < const["spin_tol"]:
        bad.append(("spin", ev.get("spin_dev"), f"< {const['spin_tol']:g}", None))
    if system == "h3":
        if ev.get("status") != "ok":
            bad.append(("status", ev.get("status"), "ok", None))
        ortho = _num(ev.get("ortho_err"))
        if ortho is None or not ortho < const["ortho_tol"]:
            bad.append(("orthonormality", ev.get("ortho_err"), f"< {const['ortho_tol']:g}", None))
        for name in ("delta01_ev", "delta12_ev"):
            v = _num(ev.get(name))
            if v is None or not v > const["tau_e"]:
                bad.append((name, ev.get(name), f"> {const['tau_e']:g}", "eV"))
    return bad


def _link_checks(link, ea, eb, const):
    """Quality of one link event, with the domain rebuilt from the gaps of its endpoints."""
    bad = []
    p = {k: _num(link.get(k)) for k in ("p00", "p01", "p10", "p11", "sigma2_min")}
    if any(v is None for v in p.values()):
        bad.append(("non_finite", {k: link.get(k) for k in p}, "finite", None))
        return bad
    top = 1.0 + const["range_tol"]
    if not all(0.0 <= v <= top for v in p.values()):
        bad.append(("range", p, f"[0, 1 + {const['range_tol']:g}]", None))
    # _eval_checks already reports each invalid gap as a blocking anomaly.
    # The domain cannot be reconstructed if one endpoint is incomplete.
    if any(_num(ev.get(k)) is None for ev in (ea, eb) for k in ("delta01_ev", "delta12_ev")):
        return bad
    fa = point_flags(ea["delta01_ev"], ea["delta12_ev"], const["tau_e"])
    fb = point_flags(eb["delta01_ev"], eb["delta12_ev"], const["tau_e"])
    dec = link_decision(fa["low_gap"], fb["low_gap"], fa["third_close"], fb["third_close"],
                        p["p00"], p["p01"], p["sigma2_min"], const["p_weak"])
    if link.get("domain") != dec["domain"]:
        bad.append(("domain_rebuilt", link.get("domain"), dec["domain"], None))
    if dec["domain"] != "state_and_plane":
        bad.append(("domain", dec["domain"], "state_and_plane", None))
    if not p["p01"] <= p["p00"]:
        bad.append(("p01_above_p00", p["p01"], f"<= {p['p00']!r}", None))
    if not p["p00"] >= const["p_weak"]:
        bad.append(("p00_weak", p["p00"], f">= {const['p_weak']:g}", None))
    if not p["sigma2_min"] >= const["p_weak"]:
        bad.append(("sigma2_weak", p["sigma2_min"], f">= {const['p_weak']:g}", None))
    if link.get("ok") is not True:
        bad.append(("not_ok", link.get("ok"), True, None))
    return bad


def check_centre(entry, record, events, const, dev):
    """Rebuild the energy, the forces and the electronic selection of one accepted centre.

    ``entry``: plan entry; ``record``: line of ``accepted.jsonl``; ``events``: events of the
    final attempt ordered by ``seq``; ``const``: ``ce``, ``e_h``, ``h``, ``tau_e``,
    ``p_weak``, ``spin_tol``, ``ortho_tol``, ``range_tol``; ``dev``: ``Deviations``.
    Returns ``(anomalies, info)`` where ``info`` holds the rebuilt forces, the residuals and
    the extrema read in the journal.
    """
    cid, n, system = entry["id"], entry["n_atoms"], entry["system"]
    an = []
    info = {"id": cid}

    def add(kind, message, key=None, observed=None, expected=None, unit=None,
            severity="blocking"):
        an.append(anomaly(kind, severity, message, id=cid, key=key, observed=observed,
                          expected=expected, unit=unit))

    def compare(category, observed, expected, key, unit, kind):
        tol = TOLERANCES[category] if category in TOLERANCES else TOLERANCES["diagnostic"]
        d = _maxabs(observed, expected)
        dev.add(category, d, cid, key, tol, unit)
        if not d <= tol:
            add(kind, f"deviation above {tol:g} {unit}", key=key,
                observed=None if not math.isfinite(d) else d, expected=f"<= {tol:g}", unit=unit)
        return d

    # --- identity, shapes, geometry, step
    if record.get("id") != cid:
        add("identifier", "identifier of the export differs from the plan", observed=record.get("id"),
            expected=cid)
    if record.get("species") != list(entry["species"]):
        add("species", "species differ from the plan", observed=record.get("species"),
            expected=entry["species"])
    try:
        X = np.array(record["positions_ang"], dtype=np.float64)
        P = np.array(entry["positions_ang"], dtype=np.float64)
    except (KeyError, TypeError, ValueError):
        add("positions", "positions missing or not numeric", key="positions_ang")
        return an, info
    if X.shape != (n, 3):
        add("positions", "bad shape of the positions", key="positions_ang",
            observed=list(X.shape), expected=[n, 3])
        return an, info
    if not np.all(np.isfinite(X)):
        add("positions", "non-finite coordinates", key="positions_ang")
        return an, info
    compare("positions_ang", X, P, "positions_ang", "A", "positions_vs_plan")
    for i, j in combinations(range(n), 2):
        d = float(np.linalg.norm(X[i] - X[j]))
        if not d > 0.0:
            add("distance", "non-positive distance between nuclei", key=f"{i + 1}-{j + 1}",
                observed=d, expected="> 0", unit="A")
    h = const["h"]
    if not (math.isfinite(h) and h > 0):
        add("step", "the step of the manifest must be positive", observed=h, expected="> 0",
            unit="A")
        return an, info
    compare("step_ang", record.get("h_ang") if _num(record.get("h_ang")) is not None else math.nan,
            h, "record h_ang", "A", "step_vs_manifest")

    # --- events of the final attempt
    evals = [e for e in events if e.get("event") == "evaluation"]
    centres = [e for e in evals if e.get("role") == "center"]
    displaced = defaultdict(list)
    for e in evals:
        if e.get("role") == "displaced":
            displaced[e.get("key")].append(e)
    if len(centres) != 1:
        add("central_evaluation", "exactly one central evaluation is required", key="center",
            observed=len(centres), expected=1, unit="events")
        return an, info
    centre = centres[0]
    expected_keys = [f"{i + 1}{AXES[a]}{s}" for i in range(n) for a in range(3) for s in "-+"]
    for k in expected_keys:
        if len(displaced.get(k, [])) != 1:
            add("displacement_key", "exactly one evaluation is required for each key", key=k,
                observed=len(displaced.get(k, [])), expected=1, unit="events")
    for k in displaced:
        if k not in expected_keys:
            add("displacement_key", "unexpected displacement key", key=str(k),
                observed=len(displaced[k]), expected=0, unit="events")
    if any(len(displaced.get(k, [])) != 1 for k in expected_keys):
        return an, info

    # --- evaluation quality, step, extrema from the journal
    all_evals = [("center", centre)] + [(k, displaced[k][0]) for k in expected_keys]
    for key, ev in all_evals:
        for reason, obs, exp, unit in _eval_checks(ev, system, const):
            add(f"evaluation_{reason}", "evaluation does not satisfy the acceptance rule",
                key=key, observed=obs, expected=exp, unit=unit)
        if key != "center":
            i, ax, sign = int(key[:-2]) - 1, key[-2], key[-1]
            if (ev.get("nucleus"), ev.get("axis"), ev.get("sign")) != (
                    i + 1, ax, 1 if sign == "+" else -1):
                add("displacement_fields", "nucleus, axis or sign of the event differ from its key",
                    key=key, observed=[ev.get("nucleus"), ev.get("axis"), ev.get("sign")],
                    expected=[i + 1, ax, 1 if sign == "+" else -1])
            hv = _num(ev.get("h_ang"))
            compare("step_ang", math.nan if hv is None else hv, h, key, "A", "step_vs_manifest")

    # --- energy
    u_c = _num(centre.get("u_ha"))
    if u_c is None:
        add("energy", "central raw energy missing or not finite", key="center")
        return an, info
    compare("energy_raw_ha", u_c, record.get("u_ha", math.nan), "center", "Eh",
            "energy_raw_vs_record")
    e_rel = relative_energy_ev(u_c, n, const["e_h"], const["ce"])
    compare("energy_rel_ev", e_rel, record.get("energy_ev", math.nan), "energy_ev", "eV",
            "energy_relative")
    info["energy_ev"] = e_rel

    # --- forces from the raw energies of the journal
    comps = record.get("components")
    if not isinstance(comps, list) or len(comps) != 3 * n:
        add("components", "the table of components must have 3N rows", key="components",
            observed=None if not isinstance(comps, list) else len(comps), expected=3 * n,
            unit="rows")
        return an, info
    by_key = {}
    for c in comps:
        if not isinstance(c, dict):
            add("components", "component is not a JSON object", key="components")
            continue
        k = f"{c.get('nucleus')}{c.get('axis')}"
        if k in by_key:
            add("components", "component repeated", key=k)
        by_key[k] = c
    try:
        F_rec = np.array(record.get("forces_ev_ang"), dtype=np.float64)
    except (TypeError, ValueError):
        add("forces", "forces are not a rectangular numeric array", key="forces_ev_ang")
        return an, info
    if F_rec.shape != (n, 3):
        add("forces", "bad shape of the exported forces", key="forces_ev_ang",
            observed=list(F_rec.shape), expected=[n, 3])
        return an, info
    F_new = np.zeros((n, 3))
    for i in range(n):
        for a in range(3):
            base = f"{i + 1}{AXES[a]}"
            um, up = _num(displaced[base + "-"][0].get("u_ha")), _num(displaced[base + "+"][0].get("u_ha"))
            if um is None or up is None:
                add("energy", "displaced raw energy missing or not finite", key=base)
                return an, info
            F_new[i, a] = force_from_energies(up, um, h, const["ce"])
            c = by_key.get(base)
            if c is None:
                add("components", "component missing", key=base)
                continue
            compare("energy_raw_ha", [um, up], [c.get("u_minus_ha", math.nan),
                                                c.get("u_plus_ha", math.nan)], base, "Eh",
                    "energy_raw_vs_components")
            compare("force_ev_ang", F_new[i, a], c.get("force_ev_ang", math.nan), base,
                    "eV/A", "force_vs_component")
    compare("force_ev_ang", F_new, F_rec, "forces_ev_ang", "eV/A", "force_vs_export")
    info["forces"] = F_new

    # --- residuals
    dF, dM = residuals(X, F_new)
    info["dF"], info["dM"] = dF, dM
    diag = record.get("diagnostics")
    if not isinstance(diag, dict):
        add("diagnostics", "missing or invalid diagnostics", key="diagnostics")
        diag = {}
    compare("diagnostic", [dF, dM], [diag.get("residual_force_sum_ev_ang", math.nan),
                                     diag.get("residual_moment_ev", math.nan)], "residuals",
            "eV/A, eV", "residual_vs_export")
    if dF > RESIDUAL_ALERT:
        add("residual_force", "sum of the forces above the reading mark", key="dF",
            observed=dF, expected=f"<= {RESIDUAL_ALERT:g}", unit="eV/A", severity="alert")
    if dM > RESIDUAL_ALERT:
        add("residual_moment", "moment of the forces above the reading mark", key="dM",
            observed=dM, expected=f"<= {RESIDUAL_ALERT:g}", unit="eV", severity="alert")

    # --- extrema, links
    ev_list = [ev for _, ev in all_evals]
    ext = {"spin_dev_max": max(_num(e.get("spin_dev")) or 0.0 for e in ev_list),
           "ortho_err_max": None, "delta01_min_ev": None, "delta12_min_ev": None,
           "p00_min": None, "p01_max": None, "sigma2_min_min": None}
    if system == "h3":
        ext["ortho_err_max"] = max(_num(e.get("ortho_err")) or 0.0 for e in ev_list)
        ext["delta01_min_ev"] = min((_num(e.get("delta01_ev")) for e in ev_list
                                     if _num(e.get("delta01_ev")) is not None), default=None)
        ext["delta12_min_ev"] = min((_num(e.get("delta12_ev")) for e in ev_list
                                     if _num(e.get("delta12_ev")) is not None), default=None)
        ends = {"center": centre}
        ends.update({k: displaced[k][0] for k in expected_keys})
        expected_pairs = []
        for i in range(n):
            for a in range(3):
                base = f"{i + 1}{AXES[a]}"
                expected_pairs += [(base + "-", "center"), ("center", base + "+"),
                                   (base + "-", base + "+")]
        links = [e for e in events if e.get("event") == "link"]
        counts = Counter(tuple(e.get("pair") or ()) for e in links)
        for pr in expected_pairs:
            if counts.get(pr, 0) != 1:
                add("link_pair", "exactly one comparison is required for each pair",
                    key="/".join(pr), observed=counts.get(pr, 0), expected=1, unit="events")
        for pr, c in counts.items():
            if pr not in set(expected_pairs):
                add("link_pair", "unexpected comparison", key="/".join(map(str, pr)),
                    observed=c, expected=0, unit="events")
        vals = {"p00": [], "p01": [], "sigma2_min": []}
        for lk in links:
            pr = tuple(lk.get("pair") or ())
            if pr not in set(expected_pairs) or counts[pr] != 1:
                continue
            for reason, obs, exp, unit in _link_checks(lk, ends[pr[0]], ends[pr[1]], const):
                add(f"link_{reason}", "comparison does not satisfy the acceptance rule",
                    key="/".join(pr), observed=obs, expected=exp, unit=unit)
            for k in vals:
                v = _num(lk.get(k))
                if v is not None:
                    vals[k].append(v)
        # A partial set of comparisons does not establish a centre-wide extremum.
        for field, name, reduce in (("p00", "p00_min", min), ("p01", "p01_max", max),
                                    ("sigma2_min", "sigma2_min_min", min)):
            if len(vals[field]) == len(expected_pairs):
                ext[name] = reduce(vals[field])
    info["extrema"] = ext
    if diag.get("converged") is not True:
        add("diagnostics", "convergence flag of the export is not true", key="converged",
            observed=diag.get("converged"), expected=True)
    for name, value in ext.items():
        rec_v = diag.get(name)
        if value is None:
            if rec_v is not None:
                add("diagnostics", "exported diagnostic that the journal cannot support",
                    key=name, observed=rec_v, expected=None)
            continue
        if _num(rec_v) is None:
            add("diagnostics", "exported diagnostic missing or not finite", key=name,
                observed=rec_v, expected=value)
            continue
        unit = "eV" if name.endswith("_ev") else "dimensionless"
        compare("diagnostic", value, rec_v, name, unit, "diagnostic_vs_export")
    return an, info


# ------------------------------------------------------------- grid slopes
def quadratic_slope(a, b, e_minus, e_centre, e_plus):
    """Derivative at the centre of the quadratic through three energies (page 4).

    ``a = r - r_minus`` and ``b = r_plus - r``; returns ``(p', s_minus, s_plus)`` with
    ``p' = (b s_minus + a s_plus) / (a + b)``.
    """
    s_minus = (e_centre - e_minus) / a
    s_plus = (e_plus - e_centre) / b
    return (b * s_minus + a * s_plus) / (a + b), s_minus, s_plus


def grid_slope_diagnostics(records):
    """Slope of ``E2(r)`` on the grid of centres against the sign of the force (dimers).

    ``records``: accepted H2 records. The grid slope is a diagnosis of the grid, the force
    comes from the two displaced energies of the centre. ``ambiguous`` when the two
    secants have opposite signs. Endpoints have a one-sided secant only (``no_stencil``).
    Nothing here changes a force.
    """
    rows = []
    for r in records:
        X = np.asarray(r["positions_ang"], dtype=np.float64)
        d = float(np.linalg.norm(X[1] - X[0]))
        u = (X[1] - X[0]) / d
        f_bond = float(np.asarray(r["forces_ev_ang"], dtype=np.float64)[1] @ u)
        rows.append({"id": r["id"], "r_ang": d, "energy_ev": float(r["energy_ev"]),
                     "f2_along_bond_ev_ang": f_bond})
    rows.sort(key=lambda x: x["r_ang"])
    out = []
    for k, row in enumerate(rows):
        item = {"id": row["id"], "r_ang": row["r_ang"], "f2_along_bond_ev_ang": row["f2_along_bond_ev_ang"],
                "neighbours": [], "secant_ev_ang": None, "s_minus_ev_ang": None,
                "s_plus_ev_ang": None, "p_prime_ev_ang": None, "grid_class": "no_stencil",
                "force_vs_grid": "no_stencil"}
        if 0 < k < len(rows) - 1:
            lo, hi = rows[k - 1], rows[k + 1]
            a, b = row["r_ang"] - lo["r_ang"], hi["r_ang"] - row["r_ang"]
            if a == 0.0 or b == 0.0:
                # Coincident radii are handled by the grouping / duplicate checks.
                out.append(item)
                continue
            p, sm, sp = quadratic_slope(a, b, lo["energy_ev"], row["energy_ev"], hi["energy_ev"])
            item.update({"neighbours": [lo["id"], hi["id"]],
                         "secant_ev_ang": (hi["energy_ev"] - lo["energy_ev"]) / (a + b),
                         "s_minus_ev_ang": sm, "s_plus_ev_ang": sp, "p_prime_ev_ang": p,
                         "interval_ang": a + b})
            if sm * sp < 0:
                item["grid_class"] = item["force_vs_grid"] = "ambiguous"
            else:
                item["grid_class"] = "negative" if p < 0 else "positive" if p > 0 else "zero"
                f = row["f2_along_bond_ev_ang"]
                if p == 0 or f == 0:
                    item["force_vs_grid"] = "undetermined"
                else:
                    # F2 along the bond is -dE2/dr
                    item["force_vs_grid"] = "agree" if (p > 0) == (f < 0) else "disagree"
        elif len(rows) > 1:
            other = rows[1] if k == 0 else rows[-2]
            item["neighbours"] = [other["id"]]
            dr = other["r_ang"] - row["r_ang"]
            if dr != 0.0:
                item["secant_ev_ang"] = (other["energy_ev"] - row["energy_ev"]) / dr
        out.append(item)
    return out


# ------------------------------------------------------------- the audit
def audit_series(manifest, history, accepted, rejected, summary, files=None, source=""):
    """Audit of a B.5 series from the parsed files (``None`` marks a missing file).

    Returns ``(audit, accepted_by_id)``. ``audit['status']`` is ``blocked`` if at least one
    blocking anomaly exists. A missing journal is never taken for an empty one; a missing
    ``rejected.jsonl`` is reconstructed as an empty list only if every decision of the plan
    exists and is an acceptance.
    """
    files = files or {}
    anomalies = []
    audit = {"protocol_version": PROTOCOL_VERSION, "source": {"directory": str(source),
                                                              "files": files},
             "status": None}

    def finish():
        audit["anomalies"] = anomalies
        audit["blocking"] = [a for a in anomalies if a["severity"] == "blocking"]
        audit["alerts"] = [a for a in anomalies if a["severity"] == "alert"]
        audit["info"] = [a for a in anomalies if a["severity"] == "info"]
        audit["status"] = "blocked" if audit["blocking"] else "ok"

    required = {"manifest.json": manifest, "history.jsonl": history, "accepted.jsonl": accepted}
    for name, content in required.items():
        if content is None:
            anomalies.append(anomaly("missing_file", "blocking", "file needed by the audit is missing",
                                     key=name, observed="absent", expected="present"))
    if manifest is None or history is None or accepted is None:
        finish()
        return audit, {}
    try:
        plan = manifest["plan"]
        run_id = manifest["run_id"]
        h = float(manifest["h_ang"])
        const = {"ce": float(manifest["constants"]["ce_ev_per_ha"]), "e_h": float(manifest["e_h_ha"]),
                 "h": h, "tau_e": float(manifest["thresholds"]["tau_e_ev"]),
                 "p_weak": float(manifest["thresholds"]["p_weak"]),
                 "spin_tol": float(manifest["thresholds"]["spin_tol"]),
                 "ortho_tol": float(manifest["thresholds"]["ortho_tol"]),
                 "range_tol": float(manifest["thresholds"]["range_tol"])}
        plan_ids = [e["id"] for e in plan]
    except (KeyError, TypeError, ValueError) as exc:
        anomalies.append(anomaly("manifest_incomplete", "blocking",
                                 "the manifest lacks a required field", key=repr(exc)))
        finish()
        return audit, {}
    if len(set(plan_ids)) != len(plan_ids):
        anomalies.append(anomaly("plan", "blocking", "duplicate identifiers in the plan"))
    plan_by_id = {e["id"]: e for e in plan}
    audit["source"]["manifest"] = {
        "run_id": run_id, "format_version": manifest.get("format_version"),
        "created_utc": manifest.get("created_utc"), "h_ang": h, "units": manifest.get("units"),
        "thresholds": manifest.get("thresholds"), "constants": manifest.get("constants"),
        "e_h_ha": const["e_h"], "methods": manifest.get("methods"),
        "versions": manifest.get("versions"), "code": manifest.get("code"),
        "fingerprints": manifest.get("fingerprints"), "n_plan": len(plan)}
    audit["tolerances"] = dict(TOLERANCES)
    audit["thresholds"] = {"tau_geom_ang": TAU_GEOM, "numeric_equivalence_ang": NUMERIC_TOL,
                           "residual_alert": RESIDUAL_ALERT,
                           "energy_equivalence_ev": ENERGY_EQUIV_TOL_EV}

    # --- events
    main, other_series, other_runs = select_main_events(history, run_id)
    by_type = Counter(e.get("event") for e in main)
    hist, an = reconstruct_history(main, plan_ids)
    anomalies += an
    refs = hist["references"]
    ref_rows = [{"line": e.get("_line"), "mode": e.get("mode"), "attempt": e.get("attempt"),
                 "seq": e.get("seq"), "id": e.get("id"), "e_h_ha": e.get("e_h_ha")} for e in refs]
    if not refs:
        anomalies.append(anomaly("reference", "blocking", "no atomic reference event in the journal",
                                 expected=">= 1", observed=0, unit="events"))
    for e in refs:
        v = _num(e.get("e_h_ha"))
        if v is None or abs(v - const["e_h"]) > TOLERANCES["energy_raw_ha"]:
            anomalies.append(anomaly("reference", "blocking",
                                     "atomic reference differs from the manifest",
                                     key=f"line {e.get('_line')}", observed=e.get("e_h_ha"),
                                     expected=const["e_h"], unit="Eh"))
    if len(refs) > 1 and len({(e.get("id"), e.get("attempt"), e.get("seq")) for e in refs}) == 1:
        anomalies.append(anomaly("reference_labels", "info",
                                 "the atomic references share the same identifier, attempt and "
                                 "seq (expected in B.5); they are told apart by line and mode",
                                 observed=len(refs)))
    if other_series:
        anomalies.append(anomaly("other_series", "info",
                                 "events of another series (sensitivity) are kept apart",
                                 observed=len(other_series), unit="lines"))
    if other_runs:
        anomalies.append(anomaly("other_run", "alert", "journal lines of another run_id are ignored",
                                 observed=len(other_runs), unit="lines"))
    decided_att = {(cid, a) for cid, h_ in hist["centres"].items() for a in h_["decided"]}
    in_decided = Counter()
    for cid, h_ in hist["centres"].items():
        for a in h_["decided"]:
            for e in h_["attempts"][a]:
                in_decided[e.get("event")] += 1
    audit["events"] = {
        "lines_total": len(history), "main": len(main), "by_type": dict(by_type),
        "other_series": len(other_series), "other_run": len(other_runs),
        "in_decided_attempts": dict(in_decided),
        "interrupted_attempts": {cid: h_["interrupted"] for cid, h_ in hist["centres"].items()
                                 if h_["interrupted"]},
        "references": ref_rows,
        "decomposition": ("references + attempt starts + evaluations + links + decisions = "
                          f"{len(refs)} + {by_type.get('attempt_start', 0)} + "
                          f"{by_type.get('evaluation', 0)} + {by_type.get('link', 0)} + "
                          f"{by_type.get('decision', 0)} = {len(main)}")}

    # --- decisions and exports
    decisions = {cid: h_["final_decision"] for cid, h_ in hist["centres"].items()
                 if h_["final_decision"] is not None}
    acc_ids = [cid for cid in plan_ids if cid in decisions and decisions[cid].get("decision") == "accepted"]
    rej_ids = [cid for cid in plan_ids if cid in decisions and decisions[cid].get("decision") == "rejected"]
    other_dec = [cid for cid in decisions if cid not in acc_ids and cid not in rej_ids]
    for cid in other_dec:
        anomalies.append(anomaly("decision_value", "blocking", "unknown value of a decision",
                                 id=cid, observed=decisions[cid].get("decision"),
                                 expected="accepted or rejected"))
    undecided = [cid for cid in plan_ids if cid not in decisions]
    for cid in undecided:
        anomalies.append(anomaly("no_decision", "alert", "planned centre without a final decision",
                                 id=cid))
    audit["decisions"] = {"accepted": acc_ids, "rejected": rej_ids, "undecided": undecided}

    acc_by_id, dup = {}, Counter()
    for r in accepted:
        rid = r.get("id")
        dup[rid] += 1
        acc_by_id[rid] = r
    for rid, c in dup.items():
        if c > 1:
            anomalies.append(anomaly("export_duplicate", "blocking", "identifier repeated in accepted.jsonl",
                                     id=str(rid), observed=c, expected=1, unit="lines"))
    for rid in acc_by_id:
        if rid not in acc_ids:
            anomalies.append(anomaly("export_unknown", "blocking",
                                     "accepted.jsonl holds a centre without an accepting decision",
                                     id=str(rid)))
    for cid in acc_ids:
        if cid not in acc_by_id:
            anomalies.append(anomaly("export_missing", "blocking",
                                     "accepted decision without a line in accepted.jsonl", id=cid))
        elif decisions[cid].get("record") != acc_by_id[cid]:
            anomalies.append(anomaly("export_differs", "blocking",
                                     "record of the decision differs from accepted.jsonl", id=cid))
        if cid in acc_by_id and acc_by_id[cid].get("run_id") != run_id:
            anomalies.append(anomaly("export_run_id", "blocking",
                                     "accepted record belongs to a different or unknown series",
                                     id=cid, key="run_id", observed=acc_by_id[cid].get("run_id"),
                                     expected=run_id))
    exports = {"accepted_lines": len(accepted), "rejected_file_present": rejected is not None}
    if rejected is None:
        if not undecided and not rej_ids and not other_dec:
            rejected = []
            exports["rejected_reconstructed_empty"] = True
            anomalies.append(anomaly("missing_file", "info",
                                     "rejected.jsonl was not transferred; the empty list is rebuilt "
                                     "because every planned decision is present and accepted",
                                     key="rejected.jsonl"))
        else:
            anomalies.append(anomaly("missing_file", "blocking",
                                     "rejected.jsonl is missing and the journal does not show an "
                                     "all-accepted series", key="rejected.jsonl",
                                     observed="absent", expected="present"))
    if rejected is not None:
        rej_exp = {r.get("id"): r for r in rejected}
        if set(rej_exp) != set(rej_ids) or len(rejected) != len(rej_exp):
            anomalies.append(anomaly("export_rejected", "blocking",
                                     "rejected.jsonl differs from the decisions of the journal",
                                     observed=sorted(map(str, rej_exp)), expected=rej_ids))
        # Match the B.5 export, which adds the series and attempt to the rejection.
        for cid in rej_ids:
            if cid not in rej_exp:
                continue
            decision = decisions[cid]
            reject = decision.get("reject")
            if not isinstance(reject, dict) or rej_exp[cid] != {
                    **reject, "run_id": run_id, "attempt": decision["attempt"]}:
                anomalies.append(anomaly("export_rejected_differs", "blocking",
                                         "rejection details differ from rejected.jsonl", id=cid))
        exports["rejected_lines"] = len(rejected)
    audit["exports"] = exports

    # --- confront summary.json
    if summary is None:
        anomalies.append(anomaly("missing_file", "alert", "summary.json is missing",
                                 key="summary.json"))
    else:
        checks = [
            ("accepted", summary.get("centres", {}).get("accepted"), len(acc_ids)),
            ("rejected", summary.get("centres", {}).get("rejected"), len(rej_ids)),
            ("evaluations", summary.get("calls_completed_attempts", {}).get("evaluations"),
             in_decided["evaluation"]),
            ("links", summary.get("calls_completed_attempts", {}).get("links"), in_decided["link"]),
            ("reference_calls", summary.get("reference_calls"), len(refs)),
        ]
        audit["summary_check"] = []
        for name, observed, expected in checks:
            audit["summary_check"].append({"quantity": name, "summary": observed,
                                           "journal": expected})
            if observed != expected:
                anomalies.append(anomaly("summary", "alert",
                                         "summary.json differs from the journal", key=name,
                                         observed=observed, expected=expected))
        audit["summary_run_id"] = summary.get("run_id")
        if summary.get("run_id") != run_id:
            anomalies.append(anomaly("summary", "alert", "summary.json has another run_id",
                                     key="run_id", observed=summary.get("run_id"), expected=run_id))

    # --- every accepted centre
    dev = Deviations()
    infos, residual_rows = {}, []
    for cid in acc_ids:
        if cid not in acc_by_id:
            continue
        fa = hist["centres"][cid]["final_attempt"]
        an, info = check_centre(plan_by_id[cid], acc_by_id[cid],
                                hist["centres"][cid]["attempts"][fa], const, dev)
        anomalies += an
        infos[cid] = info
        if "dF" in info:
            residual_rows.append({"id": cid, "system": plan_by_id[cid]["system"],
                                  "dF": info["dF"], "dM": info["dM"]})
    audit["max_deviations"] = dev.as_dict()
    res = {}
    for system in ("h2", "h3"):
        rows = [r for r in residual_rows if r["system"] == system]
        res[system] = None if not rows else {
            "count": len(rows),
            **{name: {"median": float(np.median([r[name] for r in rows])),
                      "max": max(r[name] for r in rows),
                      "id_max": max(rows, key=lambda r: r[name])["id"]} for name in ("dF", "dM")}}
    audit["residuals"] = res

    # --- slope of the grid (informative)
    h2_recs = [acc_by_id[c] for c in acc_ids if c in acc_by_id and plan_by_id[c]["system"] == "h2"]
    # A missing or malformed array must not abort the report of a blocking anomaly.
    h2_ids = {r["id"] for r in h2_recs}
    can_read_grid = len(h2_recs) >= 2 and not any(
        a["severity"] == "blocking" and a["id"] in h2_ids for a in anomalies)
    grid = grid_slope_diagnostics(h2_recs) if can_read_grid else []
    audit["grid_slopes"] = grid
    for g in grid:
        if g["grid_class"] == "ambiguous":
            anomalies.append(anomaly(
                "grid_slope_ambiguous", "alert",
                "the two secants around the centre have opposite signs: the slope of the grid is "
                "ambiguous; the force comes from the two displaced energies, it is not modified",
                id=g["id"], key="p_prime", observed=g["p_prime_ev_ang"],
                expected="sign of -F2 along the bond", unit="eV/A"))
        elif g["force_vs_grid"] == "disagree":
            anomalies.append(anomaly(
                "grid_slope_sign", "alert", "the force and the grid slope have the same sign",
                id=g["id"], key="p_prime", observed=g["p_prime_ev_ang"],
                expected=f"opposite to {g['f2_along_bond_ev_ang']!r}", unit="eV/A"))
    finish()
    audit["records_checked"] = len(infos)
    return audit, {cid: acc_by_id[cid] for cid in acc_ids if cid in acc_by_id}


# ---------------------------------------------------------------- symmetries
def sorted_distances(X):
    """Sorted interatomic distances: ``[d12]`` for H2, ``sorted(d12, d13, d23)`` for H3."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] != 3 or X.shape[0] not in (2, 3):
        raise ValueError(f"expected 2 or 3 nuclei, got shape {X.shape}")
    if not np.all(np.isfinite(X)):
        raise ValueError("non-finite coordinates")
    d = [float(np.linalg.norm(X[i] - X[j])) for i, j in combinations(range(X.shape[0]), 2)]
    return sorted(d)


def geometry_distance(dx, dy):
    """``dgeom``: max norm of the difference of two sorted distance vectors."""
    if len(dx) != len(dy):
        raise ValueError("dgeom compares centres of the same system only")
    return float(max(abs(a - b) for a, b in zip(dx, dy)))


def radius_family_bound(r=0.740, d_max=3.370, r_small=1.2, r_next=1.0):
    """Lower bound on dgeom between two H3 centres with different radii (page 8).

    ``2 abs(R^2 - R'^2) <= 6 D dgeom`` and the smallest gap of squares in the plan is
    ``1.2^2 - 1.0^2 = 0.44`` A^2, so ``dgeom >= 0.88 / (6 D)``.
    """
    return 2.0 * (r_small ** 2 - r_next ** 2) / (6.0 * d_max)


# ----------------------------------------------------------------- groups
def build_groups(centres, tau=TAU_GEOM, numeric_tol=NUMERIC_TOL):
    """Connected components of the graph of close pairs (breadth-first search).

    ``centres``: list of dicts ``id``, ``system``, ``params`` (``r_mA``, ``R_mA``) and
    ``distances`` (sorted), in plan order. Edges: ``geometry`` (``dgeom <= tau``, inclusive),
    ``numerical_equivalence`` (``dgeom <= numeric_tol``, to examine) and, for trimers,
    ``same_radius_family`` (same integer ``(r_mA, R_mA)``, any angle). A pair of different
    systems is never compared. A group is named by its smallest identifier (lexicographic).
    Returns ``(groups, membership, edges)``.
    """
    ids = [c["id"] for c in centres]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate identifiers")
    edges, adj = [], defaultdict(set)
    for a, b in combinations(centres, 2):
        if a["system"] != b["system"]:
            continue
        d = geometry_distance(a["distances"], b["distances"])
        reasons = []
        if d <= numeric_tol:
            reasons.append("numerical_equivalence")
        if d <= tau:
            reasons.append("geometry")
        if a["system"] == "h3":
            pa, pb = a["params"], b["params"]
            if (pa["r_mA"], pa["R_mA"]) == (pb["r_mA"], pb["R_mA"]):
                reasons.append("same_radius_family")
        if reasons:
            edges.append({"a": a["id"], "b": b["id"], "reasons": reasons, "dgeom_ang": d})
            adj[a["id"]].add(b["id"])
            adj[b["id"]].add(a["id"])
    seen, groups = set(), []
    order = {cid: k for k, cid in enumerate(ids)}
    for cid in ids:
        if cid in seen:
            continue
        comp, queue = [], deque([cid])
        seen.add(cid)
        while queue:
            u = queue.popleft()
            comp.append(u)
            for v in sorted(adj[u]):
                if v not in seen:
                    seen.add(v)
                    queue.append(v)
        comp.sort(key=order.get)
        groups.append({"group_id": min(comp), "members": comp,
                       "system": next(c["system"] for c in centres if c["id"] == comp[0])})
    groups.sort(key=lambda g: order[g["members"][0]])
    membership = {m: g["group_id"] for g in groups for m in g["members"]}
    return groups, membership, edges


def duplicate_conflicts(centres, energies_ev, numeric_tol=NUMERIC_TOL, tol_ev=ENERGY_EQUIV_TOL_EV):
    """Equivalent centres (``dgeom <= numeric_tol``) whose energies are not compatible."""
    out = []
    for a, b in combinations(centres, 2):
        if a["system"] != b["system"]:
            continue
        if geometry_distance(a["distances"], b["distances"]) <= numeric_tol:
            d = abs(energies_ev[a["id"]] - energies_ev[b["id"]])
            if not d <= tol_ev:
                out.append({"a": a["id"], "b": b["id"], "energy_difference_ev": d})
    return out


# -------------------------------------------------------------- the partition
def centre_split(system, params):
    """Destination of a centre from its integer parameters (page 7), whatever its energies."""
    rule = SPLIT_RULE[system]
    value = params[rule["parameter"]]
    if value in rule["validation"]:
        return "validation"
    if value in rule["test"]:
        return "test"
    return "train"


def check_partition(ids, split_of, group_of):
    """Coverage, repetitions and shared groups. Returns a list of anomalies."""
    an = []
    lists = {s: [i for i in ids if split_of.get(i) == s] for s in SPLITS}
    flat = [i for s in SPLITS for i in lists[s]]
    if sorted(flat) != sorted(ids) or len(set(flat)) != len(flat):
        an.append(anomaly("partition_coverage", "blocking",
                          "the three lists do not form a partition of the retained centres",
                          observed=len(flat), expected=len(ids), unit="centres"))
    for s, t in combinations(SPLITS, 2):
        shared = sorted({group_of[i] for i in lists[s]} & {group_of[j] for j in lists[t]})
        if shared:
            an.append(anomaly("shared_group", "blocking", "a group appears in two sets",
                              key=f"{s}/{t}", observed=shared, expected=[]))
    return an


def separation_minima(centres, split_of):
    """The six ``rho_N(S, T)``: smallest ``dgeom`` between two sets for each system.

    Returns a list of dicts ``system``, ``sets`` (letters), ``value`` and ``pair``; the value
    is ``None`` when one of the subsets is empty.
    """
    out = []
    for system, label in (("h2", "H2"), ("h3", "H3")):
        for s, t in (("train", "validation"), ("train", "test"), ("validation", "test")):
            best = (None, None)
            for a in centres:
                if a["system"] != system or split_of[a["id"]] != s:
                    continue
                for b in centres:
                    if b["system"] != system or split_of[b["id"]] != t:
                        continue
                    d = geometry_distance(a["distances"], b["distances"])
                    if best[0] is None or d < best[0]:
                        best = (d, [a["id"], b["id"]])
            out.append({"system": label, "sets": [SPLIT_LETTER[s], SPLIT_LETTER[t]],
                        "value_ang": best[0], "pair": best[1]})
    return out


def composition(centres, split_of_group, membership):
    """Number of groups, centres per system and force components in each set."""
    table = {s: {"groups": 0, "h2": 0, "h3": 0, "centres": 0, "components": 0} for s in SPLITS}
    for g in set(membership.values()):
        table[split_of_group[g]]["groups"] += 1
    for c in centres:
        row = table[split_of_group[membership[c["id"]]]]
        row[c["system"]] += 1
        row["centres"] += 1
        row["components"] += 3 * (2 if c["system"] == "h2" else 3)
    return table


def build_partition(centres, energies_ev, tau=TAU_GEOM, numeric_tol=NUMERIC_TOL):
    """Groups, assignment and separation of the retained centres.

    ``centres``: dicts ``id``, ``system``, ``params``, ``distances`` in plan order;
    ``energies_ev``: id -> energy. Returns a dict with ``groups``, ``membership``, ``edges``,
    ``split_of`` (per centre), ``split_of_group``, ``lists``, ``rho``, ``composition`` and
    ``anomalies`` (blocking: conflict inside a group, duplicate with incompatible energies,
    shared group, separation not above ``tau``; alerts: numerical equivalences and a
    composition different from the document).
    """
    an = []
    groups, membership, edges = build_groups(centres, tau, numeric_tol)
    by_id = {c["id"]: c for c in centres}
    split_of_group, split_of = {}, {}
    for g in groups:
        member_split = {m: centre_split(by_id[m]["system"], by_id[m]["params"]) for m in g["members"]}
        if len(set(member_split.values())) > 1:
            an.append(anomaly("group_conflict", "blocking",
                              "members of one group have different destinations; export blocked",
                              key=g["group_id"], observed=member_split,
                              expected="one destination"))
            continue
        split_of_group[g["group_id"]] = next(iter(member_split.values()))
        for m in g["members"]:
            split_of[m] = split_of_group[g["group_id"]]
    result = {"groups": groups, "membership": membership, "edges": edges, "anomalies": an,
              "split_of": split_of, "split_of_group": split_of_group}
    if any(a["kind"] == "group_conflict" for a in an):
        return result
    for e in edges:
        if "numerical_equivalence" in e["reasons"]:
            an.append(anomaly("numerical_equivalence", "alert",
                              "two centres are equivalent to 1e-8 A: examine them",
                              key=f"{e['a']}/{e['b']}", observed=e["dgeom_ang"],
                              expected="> 1e-8", unit="A"))
    for c in duplicate_conflicts(centres, energies_ev, numeric_tol):
        an.append(anomaly("duplicate_energy_conflict", "blocking",
                          "equivalent centres with incompatible energies; forces are not averaged",
                          key=f"{c['a']}/{c['b']}", observed=c["energy_difference_ev"],
                          expected=f"<= {ENERGY_EQUIV_TOL_EV:g}", unit="eV"))
    ids = [c["id"] for c in centres]
    an += check_partition(ids, split_of, membership)
    rho = separation_minima(centres, split_of)
    for r in rho:
        if r["value_ang"] is None:
            an.append(anomaly("separation", "blocking", "minimum unavailable (empty subset)",
                              key=f"{r['system']} {r['sets'][0]}-{r['sets'][1]}"))
        elif not r["value_ang"] > tau:
            an.append(anomaly("separation", "blocking", "sets closer than the proximity threshold",
                              key=f"{r['system']} {r['sets'][0]}-{r['sets'][1]}",
                              observed=r["value_ang"], expected=f"> {tau:g}", unit="A"))
    comp = composition(centres, split_of_group, membership)
    if comp != DOC_COMPOSITION or len(groups) != 16:
        an.append(anomaly("composition", "alert",
                          "composition different from the one announced for the B.5 grid",
                          observed={"groups": len(groups), "table": comp},
                          expected={"groups": 16, "table": DOC_COMPOSITION}))
    result.update({"rho": rho, "composition": comp,
                   "lists": {s: [i for i in ids if split_of.get(i) == s] for s in SPLITS}})
    return result
