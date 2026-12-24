"""B.5 - First FCI data set: 12 dimers and 18 trimers in STO-3G, energies and forces.

Run from the repository root (environment of B.4, with Matplotlib):

    python -m experiments.b5_dataset --pilot
    python -m experiments.b5_dataset --resume

* ``--pilot`` builds the whole plan (30 centres), writes the manifest of a new series in
  ``results/b5/`` and processes the two pilot centres ``h2_r0740`` and
  ``h3_r0740_a045_R1600`` with a timer. It prints the forecast ``11 t2 + 17 t3`` for the
  28 other centres. ``--sensitivity`` (optional) repeats the two pilot centres with h/2.
* ``--resume`` compares the plan, the code and the scientific parameters with the
  manifest. If nothing changed, it processes the centres without final decision, in the
  order of the plan. If something changed, the first series is kept and a new directory
  ``results/b5_<UTC stamp>`` is created for a new series.

Files of a series (``results/b5/``): ``manifest.json``, ``history.jsonl`` (journal of
every evaluation, link and decision; one JSON object per line), ``accepted.jsonl`` and
``rejected.jsonl`` (rebuilt from the journal by identifier, in the order of the plan; the
second file exists even if it is empty), ``attempt.json`` (current attempt, replaced
atomically after every event), ``timing.json``, ``summary.json``,
``triangle_example.json`` (the commented equilateral triangle of page 1, outside the
batch of forces), ``sensitivity.jsonl`` (optional) and ``b5_dataset.png``.

Electronic-structure code is in ``mlip/quantum.py``; plan, acceptance rules and forces
are in ``mlip/dataset.py``. This script only handles options, files, timing, resume, the
report and the figure.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from mlip import dataset as ds
from mlip.h3_rules import P_WEAK, TAU_E

FORMAT_VERSION = "b5-1"
REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
DEFAULT_ROOT = RESULTS_DIR / "b5"
B3_CSV = RESULTS_DIR / "b3_dissociation.csv"
B4_CSV = RESULTS_DIR / "b4_h3.csv"
CODE_FILES = ("mlip/quantum.py", "mlip/dataset.py", "mlip/h3_rules.py",
              "experiments/b5_dataset.py")
R_DIMER_ANG = 0.740
B4_CONSISTENCY_TOL = 1e-6        # eV, E3 of this series against W0 + E2 of B.4
B3_ATOM_TOL = 1e-10              # Eh, E_H of this run against the value of B.3
FORCE_SIGN_MIN = 0.05            # eV/A, below this the sign check of panel A is ambiguous


# ------------------------------------------------------------------ JSON
def jsonable(obj):
    """Convert NumPy objects to Python types; non-finite floats become ``None``.

    Missing quantities are ``null`` in the journal and come with a reason. Accepted
    records never contain a missing energy or force (see :func:`check_accepted`).
    """
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        x = float(obj)
        return x if math.isfinite(x) else None
    if isinstance(obj, np.ndarray):
        return jsonable(obj.tolist())
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"cannot serialise {type(obj).__name__}")


def dumps(obj, **kwargs):
    """One-line JSON text with ``allow_nan=False`` (UTF-8 friendly)."""
    return json.dumps(jsonable(obj), allow_nan=False, ensure_ascii=False,
                      separators=(",", ":"), **kwargs)


def atomic_write_text(path, text):
    """Write a temporary file in the same directory, close it, then ``os.replace``."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def append_line(path, line):
    """Append one line (UTF-8, ``\\n``) and force it to disk."""
    with open(path, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(line + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def read_jsonl(path):
    """Read a JSON Lines file. A truncated last line (interrupted write) is ignored."""
    path = Path(path)
    if not path.exists():
        return []
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    out = []
    for k, line in enumerate(lines):
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError as exc:
            if k == len(lines) - 1:
                break
            raise ValueError(f"{path}: invalid JSON on line {k + 1}") from exc
    return out


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def utc_stamp():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


# -------------------------------------------------------- manifest, resume
def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def code_digests(root=REPO_ROOT, files=CODE_FILES):
    """SHA-256 of each source file (``None`` if the file is missing) and a combined one."""
    per_file = {}
    for rel in files:
        p = Path(root) / rel
        per_file[rel] = hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None
    return per_file, sha256_text(json.dumps(per_file, sort_keys=True))


def git_revision(root=REPO_ROOT):
    """Current git revision, or ``None`` if git or the repository is not available."""
    try:
        res = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(root), capture_output=True,
                             text=True, timeout=5, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    out = res.stdout.strip()
    return out if res.returncode == 0 and out else None


def library_versions():
    versions = {"python": platform.python_version(), "platform": platform.platform(),
                "numpy": np.__version__}
    try:
        import pyscf
        versions["pyscf"] = pyscf.__version__
    except ImportError:
        versions["pyscf"] = None
    try:
        import matplotlib
        versions["matplotlib"] = matplotlib.__version__
    except ImportError:
        versions["matplotlib"] = None
    return versions


def scientific_params(h_ang):
    """Constants, step, thresholds, methods and units that define the physical series."""
    return {
        "h_ang": float(h_ang),
        "constants": {"ce_ev_per_ha": ds.CE},
        "thresholds": {
            "tau_e_ev": TAU_E, "p_weak": P_WEAK, "spin_tol": ds.SPIN_TOL,
            "ortho_tol": ds.ORTHO_TOL, "range_tol": ds.RANGE_TOL,
        },
        "methods": {
            "h2": {"method": "FCI", "function": "h2_rhf_fci", "basis": ds.BASIS,
                   "charge": 0, "pyscf_spin": 0, "n_alpha_minus_beta": 0,
                   "state": "lowest FCI singlet", "energy_field": "e_fci_ha"},
            "h3": {"method": "FCI", "function": "h3_fci_spectrum", "basis": ds.BASIS,
                   "charge": 0, "pyscf_spin": 1, "n_alpha_minus_beta": 1,
                   "state": "D0, lowest doublet after identification with <S^2>",
                   "energy_field": "energies_ha[doublet_idx[0]]"},
            "reference_atom": {"method": "ROHF", "function": "h_atom_energy_ha",
                               "basis": ds.BASIS, "charge": 0, "pyscf_spin": 1},
        },
        "force": "F = -C_E (U(X+h e) - U(X-h e)) / (2 h), U the raw FCI energy in Eh",
        "units": {"positions": "angstrom", "u_ha": "hartree", "energy_ev": "eV",
                  "forces_ev_ang": "eV/angstrom", "h_ang": "angstrom",
                  "residual_force_sum_ev_ang": "eV/angstrom", "residual_moment_ev": "eV"},
    }


def build_manifest(run_id, plan, params, e_h_ha, created_utc, root=REPO_ROOT):
    files, code_digest = code_digests(root)
    return {
        "format_version": FORMAT_VERSION,
        "run_id": run_id,
        "created_utc": created_utc,
        "plan": plan,
        "h_ang": params["h_ang"],
        "constants": params["constants"],
        "thresholds": params["thresholds"],
        "methods": params["methods"],
        "force": params["force"],
        "units": params["units"],
        "e_h_ha": float(e_h_ha),
        "versions": library_versions(),
        "code": {"revision": git_revision(root), "files": files, "digest": code_digest},
        "fingerprints": {
            "plan": ds.plan_digest(plan),
            "params": sha256_text(json.dumps(params, sort_keys=True, allow_nan=False)),
            "code": code_digest,
        },
    }


def compare_manifests(old, new):
    """Names of what differs between two manifests: ``plan``, ``params``, ``code``, ``e_h``.

    The reference energy is compared with a tolerance (1e-10 Eh), the rest by digest.
    An empty list means that the stored series can be resumed.
    """
    diffs = []
    for key in ("plan", "params", "code"):
        if old["fingerprints"].get(key) != new["fingerprints"].get(key):
            diffs.append(key)
    if not abs(float(old["e_h_ha"]) - float(new["e_h_ha"])) <= 1e-10:
        diffs.append("e_h")
    if old.get("format_version") != new.get("format_version"):
        diffs.append("format_version")
    return diffs


def check_accepted(record):
    """Raise ``ValueError`` if an accepted record misses a required finite quantity."""
    n = len(record["species"])
    required = ("run_id", "id", "species", "positions_ang", "method", "basis", "state",
                "u_ha", "energy_ev", "forces_ev_ang", "h_ang", "diagnostics")
    for key in required:
        if record.get(key) is None:
            raise ValueError(f"accepted record {record.get('id')} misses {key}")
    F = np.asarray(record["forces_ev_ang"], dtype=np.float64)
    X = np.asarray(record["positions_ang"], dtype=np.float64)
    if F.shape != (n, 3) or X.shape != (n, 3):
        raise ValueError(f"accepted record {record['id']}: bad shape")
    if not (np.all(np.isfinite(F)) and np.all(np.isfinite(X))
            and math.isfinite(record["u_ha"]) and math.isfinite(record["energy_ev"])):
        raise ValueError(f"accepted record {record['id']}: non-finite energy, force or position")


# ------------------------------------------------------------------ series
def final_decisions(events):
    """Last decision (highest attempt) of each identifier, main series only."""
    last = {}
    for e in events:
        if e.get("event") == "decision" and e.get("series", "main") == "main":
            old = last.get(e["id"])
            if old is None or e["attempt"] >= old["attempt"]:
                last[e["id"]] = e
    return last


class Series:
    """One directory of results: manifest, journal, exports, current attempt."""

    def __init__(self, directory, manifest, events=None):
        self.dir = Path(directory)
        self.manifest = manifest
        self.run_id = manifest["run_id"]
        self.manifest_path = self.dir / "manifest.json"
        self.history_path = self.dir / "history.jsonl"
        self.accepted_path = self.dir / "accepted.jsonl"
        self.rejected_path = self.dir / "rejected.jsonl"
        self.attempt_path = self.dir / "attempt.json"
        self.timing_path = self.dir / "timing.json"
        self.summary_path = self.dir / "summary.json"
        self.sensitivity_path = self.dir / "sensitivity.jsonl"
        self.triangle_path = self.dir / "triangle_example.json"
        self.figure_path = self.dir / "b5_dataset.png"
        self.events = read_jsonl(self.history_path) if events is None else events
        self._attempts = {}
        for e in self.events:
            if e.get("series", "main") == "main" and e.get("attempt"):
                self._attempts[e["id"]] = max(self._attempts.get(e["id"], 0), e["attempt"])

    def next_attempt(self, cid):
        """Number of the next attempt for ``cid`` (the earlier ones keep their trace)."""
        self._attempts[cid] = self._attempts.get(cid, 0) + 1
        return self._attempts[cid]

    def append_event(self, event):
        append_line(self.history_path, dumps(event))
        self.events.append(jsonable(event))

    def write_attempt(self, info):
        atomic_write_text(self.attempt_path, dumps(info) + "\n")

    def decisions(self):
        return final_decisions(self.events)

    def rebuild_exports(self, plan):
        """Rewrite ``accepted.jsonl`` and ``rejected.jsonl`` by identifier, in plan order."""
        last = self.decisions()
        accepted, rejected = [], []
        for entry in plan:
            d = last.get(entry["id"])
            if d is None:
                continue
            if d["decision"] == "accepted":
                accepted.append(dumps(d["record"]))
            else:
                item = dict(d["reject"])
                item["run_id"] = self.run_id
                item["attempt"] = d["attempt"]
                rejected.append(dumps(item))
        atomic_write_text(self.accepted_path, "".join(line + "\n" for line in accepted))
        atomic_write_text(self.rejected_path, "".join(line + "\n" for line in rejected))
        return len(accepted), len(rejected)


def open_series(root, plan, params, e_h_ha, mode, stamp=None, clock_utc=utc_now):
    """Create, reuse or replace the series in ``root``.

    Returns ``(series, status, diffs)``. ``status`` is ``created``, ``reused`` or
    ``new_series`` (something changed: the first series is untouched and a new directory
    ``<root>_<stamp>`` is created). ``mode='resume'`` without an existing series raises
    ``FileNotFoundError``.
    """
    root = Path(root)
    stamp = stamp or utc_stamp()
    params_digest = sha256_text(json.dumps(params, sort_keys=True, allow_nan=False))
    run_id = f"b5-{stamp}-{params_digest[:8]}"
    manifest_path = root / "manifest.json"
    new = build_manifest(run_id, plan, params, e_h_ha, clock_utc())
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        diffs = compare_manifests(old, new)
        if not diffs:
            return Series(root, old), "reused", []
        target = root.with_name(f"{root.name}_{stamp}")
        n = 1
        while target.exists():
            n += 1
            target = root.with_name(f"{root.name}_{stamp}_{n}")
        target.mkdir(parents=True)
        atomic_write_text(target / "manifest.json", json.dumps(jsonable(new), indent=2,
                                                               allow_nan=False) + "\n")
        return Series(target, new, events=[]), "new_series", diffs
    if mode == "resume":
        raise FileNotFoundError(f"no series to resume in {root}: run --pilot first")
    root.mkdir(parents=True, exist_ok=True)
    atomic_write_text(manifest_path, json.dumps(jsonable(new), indent=2, allow_nan=False) + "\n")
    return Series(root, new, events=[]), "created", []


class Recorder:
    """Writes the events of one attempt to the journal and refreshes ``attempt.json``."""

    def __init__(self, series, cid, attempt, tag="main", track=True, now=utc_now):
        self.series, self.cid, self.attempt, self.tag = series, cid, attempt, tag
        self.track, self.now, self.n = track, now, 0

    def __call__(self, event):
        self.n += 1
        full = {"run_id": self.series.run_id, "id": self.cid, "attempt": self.attempt,
                "series": self.tag, "seq": self.n, "utc": self.now()}
        full.update(event)
        self.series.append_event(full)
        if self.track:
            self.write_state("running", event)
        return self.n

    def write_state(self, status, last=None):
        info = {"run_id": self.series.run_id, "id": self.cid, "attempt": self.attempt,
                "status": status, "events": self.n, "updated_utc": self.now()}
        if last is not None:
            info["last_event"] = {k: last.get(k) for k in ("event", "role", "key", "pair")
                                  if k in last}
        self.series.write_attempt(info)


def process_and_record(series, entry, plan, quantum, e_h_ha, h_ang, clock=time.perf_counter,
                       keep_center=False, now=utc_now):
    """One attempt on one centre: journal, decision event, exports. Returns the outcome."""
    attempt = series.next_attempt(entry["id"])
    rec = Recorder(series, entry["id"], attempt, now=now)
    rec({"event": "attempt_start", "system": entry["system"], "h_ang": h_ang})
    ctx = ds.Context(quantum=quantum, e_h_ha=e_h_ha, h_ang=h_ang, run_id=series.run_id,
                     record=rec, clock=clock, keep_center=keep_center)
    decided = False
    try:
        outcome = ds.process_centre(entry, ctx)
        decision = {
            "event": "decision", "decision": outcome["decision"],
            "n_evaluations": outcome["n_evaluations"],
            "n_evaluations_ok": outcome["n_evaluations_ok"],
            "n_links": outcome["n_links"], "n_links_ok": outcome["n_links_ok"],
            "duration_s": outcome["duration_s"],
        }
        if outcome["decision"] == "accepted":
            check_accepted(outcome["record"])
            decision["record"] = outcome["record"]
        else:
            decision["reject"] = outcome["reject"]
        rec(decision)
        decided = True
        rec.write_state("completed", decision)
        series.rebuild_exports(plan)
    finally:
        if not decided:
            try:
                rec.write_state("interrupted")
            except OSError:
                pass
    outcome["attempt"] = attempt
    return outcome


def run_sensitivity(series, entry, outcome, quantum, e_h_ha, h_ang, clock, now=utc_now):
    """Optional: the same centre with h/2, reusing the central state (page 6, item 3).

    The events are written in the journal with ``series = "sensitivity"`` so they are
    not counted in the main batch; the result goes to ``sensitivity.jsonl``.
    """
    if outcome["decision"] != "accepted":
        return None
    half = h_ang / 2.0
    rec = Recorder(series, entry["id"], outcome["attempt"], tag="sensitivity", track=False,
                   now=now)
    ctx = ds.Context(quantum=quantum, e_h_ha=e_h_ha, h_ang=half, run_id=series.run_id,
                     record=rec, clock=clock, keep_center=False)
    out2 = ds.process_centre(entry, ctx, center_ev=outcome.get("center_ev"))
    item = {"run_id": series.run_id, "id": entry["id"], "h_ang": h_ang, "h_half_ang": half,
            "decision_half": out2["decision"], "n_evaluations": out2["n_evaluations"],
            "n_links": out2["n_links"], "forces_h_ev_ang": outcome["forces_ev_ang"].tolist()}
    if out2["decision"] == "accepted":
        item["forces_half_ev_ang"] = out2["forces_ev_ang"].tolist()
        item.update(ds.sensitivity_estimates(outcome["forces_ev_ang"], out2["forces_ev_ang"]))
    else:
        item["reject"] = out2["reject"]
    append_line(series.sensitivity_path, dumps(item))
    return item


# ------------------------------------------------------------------ reports
def residual_stats(records, key):
    """Median, maximum and identifier of the maximum of a diagnostic over accepted records."""
    vals = [(r["id"], r["diagnostics"][key]) for r in records]
    if not vals:
        return None
    arr = np.array([v for _, v in vals], dtype=np.float64)
    return {"count": len(vals), "median": float(np.median(arr)), "max": float(arr.max()),
            "id_max": vals[int(np.argmax(arr))][0]}


def h2_sign_checks(records):
    """Sign of F2x against the slope of E2(r) (F2x = -dE2/dr for the second nucleus)."""
    h2 = [r for r in records if r["id"].startswith("h2_")]
    h2.sort(key=lambda r: r["positions_ang"][1][0] - r["positions_ang"][0][0])
    rs = [r["positions_ang"][1][0] - r["positions_ang"][0][0] for r in h2]
    es = [r["energy_ev"] for r in h2]
    out = []
    for k, r in enumerate(h2):
        lo, hi = max(k - 1, 0), min(k + 1, len(h2) - 1)
        if hi == lo:
            continue
        slope = (es[hi] - es[lo]) / (rs[hi] - rs[lo])
        f2x = r["forces_ev_ang"][1][0]
        ambiguous = abs(f2x) < FORCE_SIGN_MIN or abs(slope) < FORCE_SIGN_MIN
        out.append({"id": r["id"], "r_ang": rs[k], "f2x_ev_ang": f2x, "slope_ev_ang": slope,
                    "agree": bool((f2x > 0) == (slope < 0)), "ambiguous": bool(ambiguous)})
    return out


def read_csv_rows(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return {row["id"]: row for row in csv.DictReader(fh)}


def b4_consistency(records, plan_by_id, b4_rows, e2_ref_ev):
    """``E3`` of the axial (0 deg) and lateral (90 deg) centres against ``W0 + E2(0.740)``."""
    prefix = {0: "ax_R", 90: "lat_R"}
    out = []
    for r in records:
        entry = plan_by_id[r["id"]]
        theta = entry["params"]["theta_deg"]
        if entry["system"] != "h3" or theta not in prefix:
            continue
        key = f"{prefix[theta]}{entry['params']['R_mA'] / 1000.0:.4f}"
        row = b4_rows.get(key)
        if row is None or not row.get("w0_ev"):
            continue
        ref = float(row["w0_ev"]) + e2_ref_ev
        out.append({"id": r["id"], "b4_id": key, "e3_ev": r["energy_ev"], "b4_ev": ref,
                    "diff_ev": r["energy_ev"] - ref})
    return out


def triangle_example(b4_rows, delta=1e-4):
    """Secant slopes of W0 at the three B.4 rows nearest the equilateral triangle (page 1)."""
    ids = ("lat_d-0.0001", "lat_d+0.0000", "lat_d+0.0001")
    if not all(i in b4_rows and b4_rows[i].get("w0_ev") for i in ids):
        return None
    w = [float(b4_rows[i]["w0_ev"]) for i in ids]
    out = ds.triangle_slopes(w[0], w[1], w[2], delta)
    out.update({"ids": list(ids), "w0_ev": w, "delta_ang": delta,
                "note": ("A centred difference averages the two distinct one-sided slopes "
                         "s_minus and s_plus: at the vertex of the cone the force is not "
                         "uniquely defined, so this triangle is kept as a commented example "
                         "and is not part of the batch of forces.")})
    return out


def build_summary(series, plan, now=utc_now):
    """Counts, calls, timing and diagnostics of the series, from the journal."""
    events = [e for e in series.events if e.get("series", "main") == "main"]
    decided_attempts = {(e["id"], e["attempt"]) for e in events if e.get("event") == "decision"}
    final = series.decisions()
    done = {"evaluations": 0, "evaluations_ok": 0, "links": 0, "links_ok": 0}
    lost = {"evaluations": 0, "links": 0, "attempts": 0}
    lost_ids = set()
    for e in events:
        kind = e.get("event")
        if kind not in ("evaluation", "link"):
            continue
        complete = (e["id"], e["attempt"]) in decided_attempts
        if kind == "evaluation":
            if complete:
                done["evaluations"] += 1
                done["evaluations_ok"] += int(bool(e.get("ok")))
            else:
                lost["evaluations"] += 1
                lost_ids.add((e["id"], e["attempt"]))
        else:
            if complete:
                done["links"] += 1
                done["links_ok"] += int(bool(e.get("ok")))
            else:
                lost["links"] += 1
                lost_ids.add((e["id"], e["attempt"]))
    lost["attempts"] = len(lost_ids)
    n_reference = sum(1 for e in events if e.get("event") == "reference")
    accepted = [d["id"] for d in final.values() if d["decision"] == "accepted"]
    rejected = [d["id"] for d in final.values() if d["decision"] == "rejected"]
    undecided = [e["id"] for e in plan if e["id"] not in final]
    planned = ds.planned_counts(plan)
    durations = {i: d["duration_s"] for i, d in final.items()}
    pilots = ds.PILOT_IDS
    timing = {"pilot_ids": list(pilots)}
    if all(p in durations for p in pilots):
        t2, t3 = durations[pilots[0]], durations[pilots[1]]
        timing.update({"t2_s": t2, "t3_s": t3, "forecast_other_28_s": 11 * t2 + 17 * t3})
    others = [i for i in durations if i not in pilots]
    timing["observed_other_s"] = float(sum(durations[i] for i in others))
    timing["n_other_decided"] = len(others)
    timing["observed_total_s"] = float(sum(durations.values()))
    records = [final[i]["record"] for i in accepted]
    return {
        "run_id": series.run_id, "utc": now(),
        "centres": {"planned": len(plan), "accepted": len(accepted),
                    "rejected": len(rejected), "interrupted_or_pending": len(undecided),
                    "accepted_ids": accepted, "rejected_ids": rejected,
                    "pending_ids": undecided},
        "planned": planned,
        "calls_completed_attempts": done,
        "calls_interrupted_attempts": lost,
        "reference_calls": n_reference,
        "timing": timing,
        "residuals": {
            "h2": {k: residual_stats([r for r in records if r["id"].startswith("h2_")], key)
                   for k, key in (("dF", "residual_force_sum_ev_ang"),
                                  ("dM", "residual_moment_ev"))},
            "h3": {k: residual_stats([r for r in records if r["id"].startswith("h3_")], key)
                   for k, key in (("dF", "residual_force_sum_ev_ang"),
                                  ("dM", "residual_moment_ev"))},
        },
    }


# ------------------------------------------------------------------ figure
def make_figure(plan, records, rejected, b4_overlay, e2_at_740, path):
    """Panel A: E2(r) with tangents -F2x; panel B: E3(R, theta) with the B.4 values."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.0), constrained_layout=True)
    by_id = {r["id"]: r for r in records}
    rej_ids = {r["id"] for r in rejected}

    # ---- panel A
    h2_plan = [e for e in plan if e["system"] == "h2"]
    acc = sorted((e for e in h2_plan if e["id"] in by_id), key=lambda e: e["params"]["r_mA"])
    rs = [e["params"]["r_mA"] / 1000.0 for e in acc]
    es = [by_id[e["id"]]["energy_ev"] for e in acc]
    ax1.plot(rs, es, "o-", color="#1f77b4", ms=4, label="E2(r), FCI/STO-3G")
    for e, r, en in zip(acc, rs, es):
        f2x = by_id[e["id"]]["forces_ev_ang"][1][0]
        dx = 0.04
        ax1.plot([r - dx, r + dx], [en + f2x * dx, en - f2x * dx], "-", color="#d95f02",
                 lw=1.4)       # slope -F2x = dE2/dr
    if acc:
        big = max(acc, key=lambda e: abs(by_id[e["id"]]["forces_ev_ang"][1][0]))
        f2x = by_id[big["id"]]["forces_ev_ang"][1][0]
        r = big["params"]["r_mA"] / 1000.0
        sense = "E2 decreases when r increases" if f2x > 0 else "E2 increases when r increases"
        ax1.annotate(f"{big['id']}: F2x = {f2x:+.3f} eV/A\n({'+' if f2x > 0 else '-'} sign: {sense})",
                     (r, by_id[big["id"]]["energy_ev"]), xytext=(0.45, 0.80),
                     textcoords="axes fraction", fontsize=8,
                     arrowprops={"arrowstyle": "->", "lw": 0.8})
    ax1.axvline(R_DIMER_ANG, color="grey", lw=0.8, ls=":")
    ax1.plot([], [], "-", color="#d95f02", label="tangent of slope -F2x")
    rej_h2 = [e["params"]["r_mA"] / 1000.0 for e in h2_plan if e["id"] in rej_ids]
    if rej_h2:
        ax1.plot(rej_h2, [0.0] * len(rej_h2), "rx", transform=ax1.get_xaxis_transform(),
                 clip_on=False, label="rejected")
    ax1.set(xlabel="r (A)", ylabel="E2 (eV)", title="H2: E2 = C_E (U2 - 2 E_H)")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.3)

    # ---- panel B
    colours = {0: "#1f77b4", 45: "#2a9d3f", 90: "#d95f02"}
    for theta in ds.H3_THETAS_DEG:
        entries = [e for e in plan if e["system"] == "h3" and e["params"]["theta_deg"] == theta]
        entries.sort(key=lambda e: e["params"]["R_mA"])
        x = [e["params"]["R_mA"] / 1000.0 for e in entries]
        y = [by_id[e["id"]]["energy_ev"] if e["id"] in by_id else float("nan") for e in entries]
        ax2.plot(x, y, "o-", color=colours[theta], ms=4, label=f"theta = {theta} deg")
        bad = [xi for xi, e in zip(x, entries) if e["id"] in rej_ids]
        if bad:
            ax2.plot(bad, [0.0] * len(bad), "x", color=colours[theta], ms=8,
                     transform=ax2.get_xaxis_transform(), clip_on=False)
    for label, marker, theta in (("B.4 axial: W0 + E2(0.740 A)", "o", 0),
                                 ("B.4 lateral: W0 + E2(0.740 A)", "s", 90)):
        pts = b4_overlay.get(theta, [])
        if pts:
            ax2.plot([p[0] for p in pts], [p[1] for p in pts], marker, mfc="none",
                     mec="black", ms=9, ls="none", label=label)
    ax2.set(xlabel="R (A)", ylabel="E3 (eV)",
            title="H3: E3 = C_E (U3 - 3 E_H), common origin")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# -------------------------------------------------------------------- run
def _fmt(x, spec=".3e"):
    return "-" if x is None else format(x, spec)


def run(mode, root=DEFAULT_ROOT, h_ang=ds.H_STEP_ANG, quantum=None, sensitivity=False,
        make_figure_file=True, clock=time.perf_counter, now=utc_now, out=print,
        b3_csv=B3_CSV, b4_csv=B4_CSV):
    """Run ``pilot`` or ``resume``. Returns 0 if every control passed, 1 otherwise."""
    if mode not in ("pilot", "resume"):
        raise ValueError("mode must be 'pilot' or 'resume'")
    if sensitivity and mode != "pilot":
        raise ValueError("the sensitivity option belongs to the pilot")
    if quantum is None:
        from pyscf import lib

        from mlip import quantum as quantum_module

        lib.num_threads(1)
        quantum = quantum_module

    out("B.5 - FCI data set, STO-3G")
    versions = library_versions()
    out(f"  Python {versions['python']}, NumPy {versions['numpy']}, PySCF {versions['pyscf']}, "
        f"matplotlib {versions['matplotlib']}")

    plan = ds.build_plan()
    plan_by_id = {e["id"]: e for e in plan}
    planned = ds.planned_counts(plan)
    out(f"  plan: {planned['centres']} centres, {planned['fci_calls']} FCI calls and "
        f"{planned['links']} comparisons if every component is computed (+ 1 atomic ROHF)")

    t0 = clock()
    e_h = float(quantum.h_atom_energy_ha(basis=ds.BASIS))
    t_ref = clock() - t0
    out(f"  E_H = {e_h!r} Eh")

    params = scientific_params(h_ang)
    try:
        series, status, diffs = open_series(root, plan, params, e_h, mode)
    except FileNotFoundError as exc:
        out(str(exc))
        return 2
    out(f"  series {series.run_id} in {series.dir} ({status})")
    if status == "new_series":
        out(f"  the stored series differs ({', '.join(diffs)}): it is kept, a new series is "
            f"created")
    rec_ref = Recorder(series, "_reference", 0, track=False, now=now)
    rec_ref({"event": "reference", "what": "H atom ROHF", "e_h_ha": e_h, "duration_s": t_ref,
             "mode": mode})

    decided = series.decisions()
    if mode == "pilot":
        wanted = [plan_by_id[i] for i in ds.PILOT_IDS]
    else:
        wanted = list(plan)
    targets = [e for e in wanted if e["id"] not in decided]
    out(f"  {len(targets)} centre(s) to process, {len(wanted) - len(targets)} already decided")

    for entry in targets:
        keep = bool(sensitivity and entry["id"] in ds.PILOT_IDS)
        outcome = process_and_record(series, entry, plan, quantum, e_h, h_ang, clock=clock,
                                     keep_center=keep, now=now)
        line = (f"  {entry['id']:24s} {outcome['decision']:9s} attempt {outcome['attempt']} "
                f"evaluations {outcome['n_evaluations']:3d}, links {outcome['n_links']:3d}, "
                f"{outcome['duration_s']:.2f} s")
        if outcome["decision"] == "rejected":
            line += f"  reasons: {';'.join(outcome['reject']['reasons'])}"
        out(line)
        if keep:
            item = run_sensitivity(series, entry, outcome, quantum, e_h, h_ang, clock, now)
            if item is not None and "d_ev_ang" in item:
                out(f"    h/2: d = {item['d_ev_ang']:.3e} eV/A, estimated error of F_h "
                    f"{item['err_h_ev_ang']:.3e}, of F_h/2 {item['err_half_ev_ang']:.3e} "
                    f"(+{item['n_evaluations']} FCI calls, {item['n_links']} comparisons)")
            outcome.pop("center_ev", None)

    return finalize(series, plan, plan_by_id, e_h, make_figure_file, now, out, b3_csv, b4_csv,
                    quantum_e_h_b3=True)


def finalize(series, plan, plan_by_id, e_h, make_figure_file, now, out, b3_csv, b4_csv,
             quantum_e_h_b3=True):
    """Exports, summary, controls, triangle example and figure. Returns the exit code."""
    n_acc, n_rej = series.rebuild_exports(plan)
    summary = build_summary(series, plan, now)
    atomic_write_text(series.summary_path, dumps(summary, indent=None) + "\n")
    final = series.decisions()
    records = [final[e["id"]]["record"] for e in plan
               if e["id"] in final and final[e["id"]]["decision"] == "accepted"]
    rejected = [dict(final[e["id"]]["reject"]) for e in plan
                if e["id"] in final and final[e["id"]]["decision"] == "rejected"]

    c = summary["centres"]
    out("")
    out(f"Centres: {c['accepted']} accepted, {c['rejected']} rejected, "
        f"{c['interrupted_or_pending']} interrupted or pending (of {c['planned']})")
    for r in rejected:
        out(f"  rejected {r['id']}: {';'.join(r['reasons'])} at {r['event']['kind']} "
            f"{r['event']['key']} (event {r['event']['event_id']})")
    if not rejected:
        out("  no rejected centre (rejected.jsonl is empty)")
    done, lost = summary["calls_completed_attempts"], summary["calls_interrupted_attempts"]
    out(f"Calls: {done['evaluations']} FCI evaluations ({done['evaluations_ok']} admissible) "
        f"and {done['links']} comparisons ({done['links_ok']} admissible) in decided attempts; "
        f"{lost['evaluations']} evaluations and {lost['links']} comparisons in "
        f"{lost['attempts']} interrupted attempt(s), counted separately; "
        f"{summary['reference_calls']} atomic ROHF call(s) in the journal")
    out(f"  planned: {summary['planned']['fci_calls']} FCI calls and "
        f"{summary['planned']['links']} comparisons for the full plan")
    tm = summary["timing"]
    if "t2_s" in tm:
        out(f"Timing: t2 = {tm['t2_s']:.2f} s (h2_r0740), t3 = {tm['t3_s']:.2f} s "
            f"(h3_r0740_a045_R1600); forecast 11 t2 + 17 t3 = {tm['forecast_other_28_s']:.1f} s "
            f"for the other 28 centres")
    out(f"  observed for the {tm['n_other_decided']} other decided centre(s): "
        f"{tm['observed_other_s']:.1f} s")

    controls = []
    controls.append(("plan has 12 H2 and 18 H3 centres with unique identifiers",
                     f"{len(plan)} centres", "30", len(plan) == 30))
    for system, label in (("h2", "dimers"), ("h3", "trimers")):
        res = summary["residuals"][system]
        if res["dF"] is None:
            continue
        out(f"Residuals, {label} ({res['dF']['count']} accepted):")
        out(f"  dF  median {res['dF']['median']:.3e}, max {res['dF']['max']:.3e} eV/A "
            f"({res['dF']['id_max']})")
        out(f"  dM  median {res['dM']['median']:.3e}, max {res['dM']['max']:.3e} eV "
            f"({res['dM']['id_max']})")

    # check of the sign of F2x against the E2(r) curve
    checks = h2_sign_checks(records)
    if checks:
        out("Sign of F2x against the slope of E2(r) (F2x = -dE2/dr):")
        for ch in checks:
            tag = "ambiguous" if ch["ambiguous"] else ("agree" if ch["agree"] else "DISAGREE")
            out(f"  {ch['id']}: F2x = {ch['f2x_ev_ang']:+.4f} eV/A, slope = "
                f"{ch['slope_ev_ang']:+.4f} eV/A  [{tag}]")
        bad = [ch["id"] for ch in checks if not ch["ambiguous"] and not ch["agree"]]
        controls.append(("sign of F2x against E2(r)", "agree" if not bad else ",".join(bad),
                         "agree", not bad))
    sums = [abs(r["forces_ev_ang"][0][0] + r["forces_ev_ang"][1][0]) for r in records
            if r["id"].startswith("h2_")]
    if sums:
        out(f"  max abs(F1x + F2x) over the dimers: {max(sums):.3e} eV/A")

    # B.3 and B.4 data
    e2_ref = None
    try:
        from experiments.b4_h3 import read_threshold

        e_atom_b3, e_fci_b3, _ = read_threshold(b3_csv)
        e2_ref = ds.e2_reference_ev(e_atom_b3, e_fci_b3)
        controls.append(("E_H against the value of B.3", abs(e_h - e_atom_b3),
                         f"< {B3_ATOM_TOL:g} Eh", abs(e_h - e_atom_b3) < B3_ATOM_TOL))
        out(f"E2(0.740 A) from B.3 = {e2_ref:.9f} eV")
    except (OSError, SystemExit):
        out("B.3 CSV not available: the B.3 and B.4 comparisons are skipped")
    overlay = {0: [], 90: []}
    b4_rows = None
    if e2_ref is not None and Path(b4_csv).is_file():
        b4_rows = read_csv_rows(b4_csv)
        cons = b4_consistency(records, plan_by_id, b4_rows, e2_ref)
        for item in cons:
            theta = plan_by_id[item["id"]]["params"]["theta_deg"]
            overlay[theta].append((plan_by_id[item["id"]]["params"]["R_mA"] / 1000.0,
                                   item["b4_ev"]))
        for theta in overlay:
            overlay[theta].sort()
        if cons:
            worst = max(abs(i["diff_ev"]) for i in cons)
            out(f"E3 against W0 + E2(0.740 A) of B.4 ({len(cons)} common centres): "
                f"max abs difference {worst:.3e} eV")
            controls.append(("E3 against W0 + E2 of B.4", worst, f"< {B4_CONSISTENCY_TOL:g} eV",
                             worst < B4_CONSISTENCY_TOL))
        ex = triangle_example(b4_rows)
        if ex is not None:
            atomic_write_text(series.triangle_path, dumps(ex) + "\n")
            out("Equilateral triangle (commented example, outside the batch):")
            out(f"  s_minus = {ex['s_minus']:+.3f}, s_plus = {ex['s_plus']:+.3f}, "
                f"centred = {ex['s_centered']:+.3f} eV/A; m = {ex['m']:+.2f}, "
                f"kappa = {ex['kappa']:.2f} eV/A; a centred difference would give "
                f"F3y = {ex['force_if_centered']:+.2f} eV/A, an average of two distinct slopes")

    # smallest gaps and overlaps that led to acceptance
    h3 = [r for r in records if r["id"].startswith("h3_")]
    if h3:
        keys = (("delta01_min_ev", min), ("delta12_min_ev", min), ("p00_min", min),
                ("sigma2_min_min", min), ("p01_max", max))
        out("Smallest margins over the accepted trimers:")
        for key, fn in keys:
            best = fn(h3, key=lambda r: r["diagnostics"][key])
            out(f"  {key}: {best['diagnostics'][key]:.6g} ({best['id']})")

    out("")
    out("Controls")
    failed = []
    for name, measured, threshold, passed in controls:
        shown = f"{measured:.3e}" if isinstance(measured, float) else str(measured)
        out(f"  {'PASS' if passed else 'FAIL'}  {name}: {shown}   (threshold {threshold})")
        if not passed:
            failed.append(name)

    if make_figure_file:
        try:
            make_figure(plan, records, rejected, overlay, e2_ref, series.figure_path)
            out(f"Wrote {series.figure_path}")
        except ImportError:
            out("matplotlib is not installed: the figure was not written")
    return 1 if failed else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="B.5 FCI data set (H2 and H3, STO-3G)")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--pilot", action="store_true",
                       help="build the plan and process the two pilot centres")
    group.add_argument("--resume", action="store_true",
                       help="process the centres without final decision")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT,
                        help="series directory (default results/b5)")
    parser.add_argument("--h", type=float, default=ds.H_STEP_ANG,
                        help="step in angstrom (default 5e-5)")
    parser.add_argument("--sensitivity", action="store_true",
                        help="with --pilot: repeat the pilot centres with h/2")
    parser.add_argument("--no-figure", action="store_true")
    args = parser.parse_args(argv)
    if args.sensitivity and not args.pilot:
        parser.error("--sensitivity can only be used with --pilot")
    if not (args.h > 0 and math.isfinite(args.h)):
        parser.error("--h must be positive and finite")
    return run("pilot" if args.pilot else "resume", root=args.root, h_ang=args.h,
               sensitivity=args.sensitivity, make_figure_file=not args.no_figure)


if __name__ == "__main__":
    sys.exit(main())
