"""B.6 - Audit of the B.5 series and common train / validation / test partition.

Run from the repository root (environment of B.5; PySCF is not used):

    python -m experiments.b6_partition --source results/b5 --out results/b6

The series ``results/b5`` is only read. The outputs are written in ``results/b6``:

* ``audit.json``: source series, thresholds and units, number of events by type,
  interrupted attempts, largest deviations with their identifiers, alerts and blocking
  anomalies, close pairs and their reasons. A missing field is ``null``, a measured zero
  is ``0.0``.
* ``groups.csv``: one row per retained centre (identifier, system, sorted distances in
  angstrom, group, group size, destination). The two distances that do not exist for a
  dimer are empty.
* ``split.json``: protocol version, ``run_id`` of B.5, thresholds, assignment rule, ordered
  lists ``train``, ``validation`` and ``test`` and the six separation minima with their
  pairs. Part C reads these lists and draws nothing.
* ``b6_partition.png``: dimers on the r axis with a zoom near the minimum, trimers in
  the (R, theta) plane.

If a blocking anomaly appears, the detailed audit is written, the stale ``split.json``,
``groups.csv`` and ``b6_partition.png`` of an earlier run are removed (an old partition must
not pass for the result of this run) and the exit code is 1. Alerts alone do not block.
No electronic calculation is done: only the numbers already recorded are used.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np

from experiments.b5_dataset import atomic_write_text, jsonable
from mlip import partition as pt

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = REPO_ROOT / "results" / "b5"
DEFAULT_OUT = REPO_ROOT / "results" / "b6"
OUTPUT_FILES = ("audit.json", "groups.csv", "split.json", "b6_partition.png")
STALE_FILES = ("groups.csv", "split.json", "b6_partition.png")


# ------------------------------------------------------------------ reading
def file_info(path):
    """Presence, size and SHA-256 of a file (``present`` is False for a missing one)."""
    path = Path(path)
    if not path.is_file():
        return {"present": False, "bytes": None, "sha256": None, "lines": None}
    data = path.read_bytes()
    return {"present": True, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
            "lines": data.count(b"\n") + (0 if data.endswith(b"\n") or not data else 1)}


def read_json(path):
    path = Path(path)
    if not path.is_file():
        return None, []
    try:
        return json.loads(path.read_text(encoding="utf-8")), []
    except json.JSONDecodeError as exc:
        return None, [f"{path.name}: {exc}"]


def read_jsonl_strict(path, tag_lines=False):
    """Read a JSON Lines file. Returns ``(rows or None, parse_errors)``.

    A missing file gives ``None`` (never an empty list). A line that is not valid JSON is
    reported (it is not silently dropped). ``tag_lines`` adds ``_line`` (1-based) to each
    object.
    """
    path = Path(path)
    if not path.is_file():
        return None, []
    rows, errors = [], []
    for k, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"{path.name} line {k}: {exc.msg}")
            continue
        if not isinstance(obj, dict):
            errors.append(f"{path.name} line {k}: not a JSON object")
            continue
        if tag_lines:
            obj["_line"] = k
        rows.append(obj)
    return rows, errors


def read_source(source):
    """Read the five files of a B.5 series (read-only)."""
    source = Path(source)
    files = {name: file_info(source / name) for name in
             ("manifest.json", "history.jsonl", "accepted.jsonl", "rejected.jsonl", "summary.json")}
    errors = []
    manifest, e = read_json(source / "manifest.json")
    errors += e
    summary, e = read_json(source / "summary.json")
    errors += e
    history, e = read_jsonl_strict(source / "history.jsonl", tag_lines=True)
    errors += e
    accepted, e = read_jsonl_strict(source / "accepted.jsonl")
    errors += e
    rejected, e = read_jsonl_strict(source / "rejected.jsonl")
    errors += e
    if (source / "sensitivity.jsonl").is_file():
        files["sensitivity.jsonl"] = file_info(source / "sensitivity.jsonl")
    return {"files": files, "manifest": manifest, "summary": summary, "history": history,
            "accepted": accepted, "rejected": rejected, "parse_errors": errors}


# ------------------------------------------------------------------ outputs
def write_json(path, obj):
    atomic_write_text(path, json.dumps(jsonable(obj), indent=2, allow_nan=False,
                                       ensure_ascii=False) + "\n")


def fmt(v):
    return "" if v is None else repr(float(v)) if isinstance(v, float) else v


def groups_csv_text(rows):
    fields = ["id", "system", "d1_ang", "d2_ang", "d3_ang", "group_id", "group_size", "split"]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
    w.writeheader()
    for r in rows:
        d = list(r["distances"]) + [None] * (3 - len(r["distances"]))
        w.writerow({"id": r["id"], "system": r["system"], "d1_ang": fmt(d[0]),
                    "d2_ang": fmt(d[1]), "d3_ang": fmt(d[2]), "group_id": r["group_id"],
                    "group_size": r["group_size"], "split": r["split"]})
    return buf.getvalue()


def refresh_lists(audit, extra):
    audit["anomalies"] = audit["anomalies"] + extra
    audit["blocking"] = [a for a in audit["anomalies"] if a["severity"] == "blocking"]
    audit["alerts"] = [a for a in audit["anomalies"] if a["severity"] == "alert"]
    audit["info"] = [a for a in audit["anomalies"] if a["severity"] == "info"]
    audit["status"] = "blocked" if audit["blocking"] else "ok"


def remove_stale(out):
    removed = []
    for name in STALE_FILES:
        p = Path(out) / name
        if p.exists():
            p.unlink()
            removed.append(name)
    return removed


# ------------------------------------------------------------------- figure
def make_figure(rows, path):
    """Dimers on the r axis with a zoom near the minimum; trimers in the (R, theta) plane."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style = {"train": ("#1f77b4", "o", "train"), "validation": ("#d95f02", "s", "validation"),
             "test": ("#2a9d3f", "^", "test")}
    h2 = [r for r in rows if r["system"] == "h2"]
    h3 = [r for r in rows if r["system"] == "h3"]
    counts = {s: (sum(1 for r in h2 if r["split"] == s), sum(1 for r in h3 if r["split"] == s))
              for s in style}
    fig = plt.figure(figsize=(13.2, 5.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1.0])
    a_top, a_zoom, a_h3 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[:, 1])

    def dimers(ax, x_lo, x_hi, annotate):
        for s, (c, m, label) in style.items():
            pts = [r for r in h2 if r["split"] == s and x_lo <= r["distances"][0] <= x_hi]
            ax.plot([r["distances"][0] for r in pts], [0] * len(pts), m, color=c, ms=8,
                    ls="none", label=f"{label}: {counts[s][0]} H2")
        sizes, names = {}, {}
        for r in h2:
            sizes.setdefault(r["group_id"], []).append(r["distances"][0])
            names.setdefault(r["group_id"], []).append(r["id"].replace("h2_r", ""))
        for gid, xs in sizes.items():
            if len(xs) > 1 and max(xs) >= x_lo and min(xs) <= x_hi:
                ax.plot([min(xs), max(xs)], [-0.012, -0.012], "-", color="black", lw=2.5)
                label = f"group of {len(xs)}"
                if annotate == "sparse":            # the three labels would overlap
                    label += ": " + ", ".join(names[gid])
                ax.text(0.5 * (min(xs) + max(xs)), -0.03, label, ha="center",
                        va="top", fontsize=8)
        if annotate:
            for r in h2:
                if annotate == "sparse" and len(sizes[r["group_id"]]) > 1:
                    continue
                if x_lo <= r["distances"][0] <= x_hi:
                    ax.annotate(r["id"].replace("h2_r", ""), (r["distances"][0], 0),
                                xytext=(0, 9), textcoords="offset points", ha="center",
                                fontsize=7, rotation=90)
        ax.set_xlim(x_lo - 0.01 * (x_hi - x_lo), x_hi + 0.01 * (x_hi - x_lo))
        ax.set_ylim(-0.08, 0.1)
        ax.set_yticks([])
        ax.grid(alpha=0.3, axis="x")

    dimers(a_top, 0.5, 2.05, "sparse")
    a_top.set_title("H2: centres on the r axis (label: r in milli-angstrom)", loc="left", fontsize=11)
    a_top.set_xlabel("r (A)")
    a_top.legend(fontsize=8, loc="upper right", ncols=3)
    dimers(a_zoom, 0.725, 0.76, True)
    a_zoom.set_title("Zoom near the minimum: 0.735, 0.740 and 0.750 A form one group",
                     loc="left", fontsize=11)
    a_zoom.set_xlabel("r (A)")

    for s, (c, m, label) in style.items():
        pts = [r for r in h3 if r["split"] == s]
        a_h3.plot([r["params"]["R_mA"] / 1000 for r in pts],
                  [r["params"]["theta_deg"] for r in pts], m, color=c, ms=10, ls="none",
                  label=f"{label}: {counts[s][1]} H3")
    families = {}
    for r in h3:
        families.setdefault(r["params"]["R_mA"], []).append(r["params"]["theta_deg"])
    for R, thetas in families.items():
        a_h3.plot([R / 1000] * 2, [min(thetas), max(thetas)], "-", color="grey", lw=1, zorder=0)
    a_h3.set_xlabel("R (A)")
    a_h3.set_ylabel("theta (degrees)")
    a_h3.set_yticks([0, 45, 90])
    a_h3.set_title("H3: one group per radius R (r = 0.740 A fixed)", loc="left", fontsize=11)
    a_h3.grid(alpha=0.3)
    a_h3.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.10), ncols=3,
                frameon=False)           # below the axes: nothing is hidden
    total = len(rows)
    fig.suptitle(f"B.6 partition of {total} centres into {len(set(r['group_id'] for r in rows))} "
                 "groups (units: angstrom, degrees)", fontsize=12)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------- main
def run(source, out, figure=True, printer=print):
    """Audit, group, assign and write. Returns the exit code (0 ok, 1 blocked)."""
    source, out = Path(source), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    data = read_source(source)
    audit, records = pt.audit_series(data["manifest"], data["history"], data["accepted"],
                                     data["rejected"], data["summary"], files=data["files"],
                                     source=source)
    refresh_lists(audit, [pt.anomaly("parse_error", "blocking", "journal or export line that is not "
                                     "valid JSON", key=msg) for msg in data["parse_errors"]])
    partition = None
    if audit["status"] == "ok":
        plan = data["manifest"]["plan"]
        plan_by_id = {e["id"]: e for e in plan}
        centres, energies = [], {}
        for e in plan:
            r = records.get(e["id"])
            if r is None:
                continue
            centres.append({"id": e["id"], "system": e["system"], "params": e["params"],
                            "distances": pt.sorted_distances(r["positions_ang"])})
            energies[e["id"]] = float(r["energy_ev"])
        partition = pt.build_partition(centres, energies)
        refresh_lists(audit, partition["anomalies"])
        audit["groups"] = {"count": len(partition["groups"]),
                           "list": [{"group_id": g["group_id"], "system": g["system"],
                                     "members": g["members"]} for g in partition["groups"]],
                           "close_pairs": partition["edges"]}
        if "composition" in partition:
            audit["composition"] = partition["composition"]
            audit["rho"] = partition["rho"]
    audit["bound_dgeom_between_radius_families_ang"] = pt.radius_family_bound()
    audit["outputs"] = {"directory": str(out)}

    ok = audit["status"] == "ok" and partition is not None and "lists" in partition
    if not ok:
        audit["status"] = "blocked"
        audit["outputs"]["stale_files_removed"] = remove_stale(out)
        write_json(out / "audit.json", audit)
        report(audit, printer)
        printer(f"BLOCKED: {len(audit['blocking'])} blocking anomaly(ies); no partition written. "
                f"Details in {out / 'audit.json'}")
        return 1

    rows = []
    group_size = {g["group_id"]: len(g["members"]) for g in partition["groups"]}
    for c in centres:
        gid = partition["membership"][c["id"]]
        rows.append({**c, "group_id": gid, "group_size": group_size[gid],
                     "split": partition["split_of"][c["id"]]})
    atomic_write_text(out / "groups.csv", groups_csv_text(rows))
    split = {
        "protocol_version": pt.PROTOCOL_VERSION,
        "b5_run_id": data["manifest"]["run_id"],
        "thresholds": {"tau_geom_ang": pt.TAU_GEOM, "numeric_equivalence_ang": pt.NUMERIC_TOL},
        "assignment_rule": {
            "unit": "milli-angstrom (integer parameters of the B.5 plan)",
            "rule": pt.SPLIT_RULE,
            "groups": "Connect centres of the same system if dgeom <= tau_geom or if both "
                      "are H3 with equal (r_mA, R_mA). Assign each connected component "
                      "to a single set.",
            "independent_of": "energies and forces"},
        "train": partition["lists"]["train"],
        "validation": partition["lists"]["validation"],
        "test": partition["lists"]["test"],
        "rho": partition["rho"],
        "composition": partition["composition"],
        "source_digests": {k: data["files"][k]["sha256"] for k in
                           ("manifest.json", "history.jsonl", "accepted.jsonl")},
    }
    audit["outputs"]["stale_files_removed"] = []
    audit["outputs"]["files"] = [n for n in OUTPUT_FILES if figure or n != "b6_partition.png"]
    write_json(out / "split.json", split)
    if figure:
        try:
            make_figure(rows, out / "b6_partition.png")
        except ImportError:
            audit["outputs"]["files"].remove("b6_partition.png")
            refresh_lists(audit, [pt.anomaly("figure", "info", "matplotlib is not installed: no figure")])
    write_json(out / "audit.json", audit)
    report(audit, printer)
    printer(f"Wrote {', '.join(audit['outputs']['files'])} in {out}")
    return 0


def report(audit, printer):
    src = audit["source"]
    man = src.get("manifest") or {}
    printer("B.6 - audit and partition")
    printer(f"  series {man.get('run_id')} ({src['directory']})")
    ev = audit.get("events")
    if ev:
        printer(f"  journal: {ev['decomposition']}")
        refs = ", ".join(f"line {r['line']} mode {r['mode']}" for r in ev["references"])
        printer(f"  atomic references: {refs}")
        printer(f"  interrupted attempts: {sum(len(v) for v in ev['interrupted_attempts'].values())}; "
                f"other series lines: {ev['other_series']}")
    dec = audit.get("decisions")
    if dec:
        printer(f"  decisions: {len(dec['accepted'])} accepted, {len(dec['rejected'])} rejected, "
                f"{len(dec['undecided'])} without decision")
    for name, rec in (audit.get("max_deviations") or {}).items():
        mx = "non-finite" if rec["max"] is None else f"{rec['max']:.3e}"
        printer(f"  max deviation {name}: {mx} {rec['unit']} (tolerance {rec['tolerance']:g}, "
                f"{rec['id']} {rec['key']}, {rec['n']} comparisons)")
    for system, res in (audit.get("residuals") or {}).items():
        if res:
            printer(f"  residuals {system}: dF median {res['dF']['median']:.3e}, max "
                    f"{res['dF']['max']:.3e} eV/A ({res['dF']['id_max']}); dM median "
                    f"{res['dM']['median']:.3e}, max {res['dM']['max']:.3e} eV ({res['dM']['id_max']})")
    if audit.get("groups"):
        printer(f"  groups: {audit['groups']['count']}")
        for s, row in (audit.get("composition") or {}).items():
            printer(f"    {s:10s} groups {row['groups']:2d}, H2 {row['h2']:2d}, H3 {row['h3']:2d}, "
                    f"centres {row['centres']:2d}, force components {row['components']:3d}")
        for r in audit.get("rho") or []:
            v = "unavailable" if r["value_ang"] is None else f"{r['value_ang']:.6f} A"
            printer(f"    rho {r['system']} {r['sets'][0]}-{r['sets'][1]}: {v}  {r['pair']}")
    for a in audit["alerts"]:
        printer(f"  ALERT {a['kind']} [{a['id']}] {a['key'] or ''}: {a['message']}")
    for a in audit["blocking"]:
        printer(f"  BLOCKING {a['kind']} [{a['id']}] {a['key'] or ''}: observed {a['observed']!r}, "
                f"expected {a['expected']!r} {a['unit'] or ''}: {a['message']}")
    printer(f"  status: {audit['status']}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="B.6 audit and partition of the B.5 series")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE,
                        help="B.5 series (read-only), default results/b5")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT,
                        help="output directory, default results/b6")
    parser.add_argument("--no-figure", action="store_true")
    args = parser.parse_args(argv)
    return run(args.source, args.out, figure=not args.no_figure)


if __name__ == "__main__":
    sys.exit(main())
