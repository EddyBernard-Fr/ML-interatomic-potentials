"""Tests of B.6: audit of a B.5 series, symmetry groups and partition.

No electronic calculation: the series audited here is produced by the B.5 machinery with
the stand-in engine of ``tests/test_dataset.py`` (``FakeQuantum``), so PySCF is not needed.

Run from the repository root:  python -m pytest tests/test_partition.py -q
"""

from __future__ import annotations

import copy
import json
import math
import shutil

import numpy as np
import pytest

from experiments import b5_dataset as b5
from experiments import b6_partition as b6
from mlip import dataset as ds
from mlip import partition as pt
from test_dataset import FakeQuantum


# ------------------------------------------------------------------- helpers
def plan_centres(plan=None):
    """Centres of the B.5 plan as the grouping functions expect them."""
    plan = plan or ds.build_plan()
    return [{"id": e["id"], "system": e["system"], "params": e["params"],
             "distances": pt.sorted_distances(e["positions_ang"])} for e in plan]


def fake_energies(centres):
    return {c["id"]: float(k) for k, c in enumerate(centres)}


@pytest.fixture(scope="module")
def series_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("series") / "b5"
    kw = dict(root=root, quantum=FakeQuantum(), make_figure_file=False, out=lambda s: None,
              b3_csv=root.parent / "none3.csv", b4_csv=root.parent / "none4.csv")
    assert b5.run("pilot", **kw) == 0
    assert b5.run("resume", **kw) == 0
    return root


@pytest.fixture
def data(series_dir):
    return b6.read_source(series_dir)


def audit_of(d):
    return pt.audit_series(d["manifest"], d["history"], d["accepted"], d["rejected"],
                           d["summary"], files=d["files"], source="x")


def kinds(audit, severity="blocking"):
    return {a["kind"] for a in audit["anomalies"] if a["severity"] == severity}


# ------------------------------------------------------------------ formulas
class TestFormulas:
    def test_force_of_the_document_example(self):
        f = pt.force_from_energies(-1.5807979552850195, -1.5807935150617407, 5e-5,
                                   27.211386245981)
        assert f == pytest.approx(1.20824631, abs=1e-8)

    def test_relative_energy(self):
        e = pt.relative_energy_ev(-1.0, 2, -0.4665818495572753, 27.211386245981)
        assert e == pytest.approx(27.211386245981 * (-1.0 + 2 * 0.4665818495572753))

    def test_quadratic_slope_is_exact_on_a_parabola(self):
        def E(x):
            return 3.0 + 2.0 * (x - 0.735) + 5.0 * (x - 0.735) ** 2
        a, b = 0.035, 0.005
        p, sm, sp = pt.quadratic_slope(a, b, E(0.700), E(0.735), E(0.740))
        assert p == pytest.approx(2.0, abs=1e-9)
        assert sm == pytest.approx(2.0 - 5.0 * a) and sp == pytest.approx(2.0 + 5.0 * b)

    def test_residuals_vanish_for_pair_forces(self):
        X = np.array([[-0.37, 0, 0], [0.37, 0, 0]])
        F = np.array([[3.0, 0, 0], [-3.0, 0, 0]])
        assert pt.residuals(X, F) == (0.0, 0.0)
        F[1, 0] = -2.0
        assert pt.residuals(X, F)[0] == pytest.approx(1.0)


# ------------------------------------------------------- grid slope diagnostics
class TestGridSlope:
    def _records(self, energies, rs, forces):
        out = []
        for k, (e, r, f) in enumerate(zip(energies, rs, forces)):
            out.append({"id": f"h2_{k}", "positions_ang": [[-r / 2, 0, 0], [r / 2, 0, 0]],
                        "energy_ev": e, "forces_ev_ang": [[-f, 0, 0], [f, 0, 0]]})
        return out

    def test_ambiguous_when_the_two_secants_have_opposite_signs(self):
        # the minimum lies between the first and the second neighbour of the middle centre
        rs = [0.700, 0.735, 0.740]
        es = [-5.50, -5.5600, -5.5590]
        recs = self._records(es, rs, [1.8, -0.006, -0.23])
        rows = pt.grid_slope_diagnostics(recs)
        mid = rows[1]
        assert mid["grid_class"] == "ambiguous" and mid["force_vs_grid"] == "ambiguous"
        assert rows[0]["grid_class"] == "no_stencil" and rows[2]["grid_class"] == "no_stencil"

    def test_agree_and_disagree(self):
        rs = [0.8, 1.0, 1.2]
        es = [-5.0, -4.0, -3.5]                       # increasing: dE/dr > 0, force < 0
        rows = pt.grid_slope_diagnostics(self._records(es, rs, [-4.0, -3.0, -2.0]))
        assert rows[1]["force_vs_grid"] == "agree"
        rows = pt.grid_slope_diagnostics(self._records(es, rs, [-4.0, +3.0, -2.0]))
        assert rows[1]["force_vs_grid"] == "disagree"

    def test_force_is_not_modified(self):
        recs = self._records([-5.0, -4.0, -3.5], [0.8, 1.0, 1.2], [-4.0, 3.0, -2.0])
        before = copy.deepcopy(recs)
        pt.grid_slope_diagnostics(recs)
        assert recs == before


# ------------------------------------------------------------------- symmetry
class TestSymmetry:
    def test_sorted_distances_invariant_under_the_group(self):
        rng = np.random.default_rng(3)
        X = rng.normal(size=(3, 3))
        Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        for perm in ((0, 1, 2), (1, 2, 0), (2, 1, 0)):
            Y = (X[list(perm)] @ Q.T) + np.array([0.3, -1.2, 4.0])
            assert pt.geometry_distance(pt.sorted_distances(X), pt.sorted_distances(Y)) < 1e-12
        # a reflection is in O(3)
        R = np.diag([1.0, -1.0, 1.0])
        assert pt.geometry_distance(pt.sorted_distances(X), pt.sorted_distances(X @ R)) < 1e-12

    def test_shapes(self):
        assert pt.sorted_distances([[0, 0, 0], [0, 0, 1.5]]) == [1.5]
        d = pt.sorted_distances([[0, 0, 0], [1, 0, 0], [3, 0, 0]])     # collinear
        assert d == [1.0, 2.0, 3.0] and d[2] == d[0] + d[1]
        with pytest.raises(ValueError):
            pt.sorted_distances(np.zeros((4, 3)))
        with pytest.raises(ValueError):
            pt.sorted_distances([[0, 0, 0], [np.nan, 0, 0]])

    def test_dgeom_is_a_max_norm_and_refuses_different_systems(self):
        assert pt.geometry_distance([1.0, 2.0, 3.0], [1.1, 2.0, 2.7]) == pytest.approx(0.3)
        with pytest.raises(ValueError):
            pt.geometry_distance([0.74], [0.74, 1.0, 1.5])

    def test_the_two_plan_cuts_are_not_equivalent(self):
        a, b = ds.h3_positions(740, 0, 1600), ds.h3_positions(740, 90, 1600)
        assert pt.geometry_distance(pt.sorted_distances(a), pt.sorted_distances(b)) > 0.1


# --------------------------------------------------------------------- groups
class TestGroups:
    def _dimers(self, values):
        return [{"id": f"d{k}", "system": "h2", "params": {"r_mA": int(v * 1000)},
                 "distances": [v]} for k, v in enumerate(values)]

    def test_transitive_closure_of_the_fictional_example(self):
        groups, member, edges = pt.build_groups(self._dimers([0.720, 0.735, 0.750]))
        assert len(groups) == 1 and groups[0]["members"] == ["d0", "d1", "d2"]
        assert len(edges) == 2                      # A-C (0.030) is not an edge
        assert groups[0]["group_id"] == "d0"

    def test_threshold_is_inclusive_and_separated_centres_stay_alone(self):
        groups, _, _ = pt.build_groups(self._dimers([0.0, 0.020, 0.0401]))
        assert [g["members"] for g in groups] == [["d0", "d1"], ["d2"]]

    def test_systems_are_never_compared(self):
        centres = [{"id": "a", "system": "h2", "params": {}, "distances": [0.74]},
                   {"id": "b", "system": "h3", "params": {"r_mA": 740, "R_mA": 1000},
                    "distances": [0.74, 1.0, 1.2]}]
        groups, _, edges = pt.build_groups(centres)
        assert len(groups) == 2 and edges == []

    def test_group_name_is_the_smallest_identifier(self):
        centres = [{"id": i, "system": "h2", "params": {}, "distances": [0.7]}
                   for i in ("h2_b", "h2_a", "h2_c")]
        groups, _, edges = pt.build_groups(centres)
        assert groups[0]["group_id"] == "h2_a"
        assert all("numerical_equivalence" in e["reasons"] for e in edges)

    def test_duplicate_identifiers_are_refused(self):
        c = self._dimers([0.7, 0.8])
        c[1]["id"] = c[0]["id"]
        with pytest.raises(ValueError):
            pt.build_groups(c)

    def test_expected_groups_of_the_b5_grid(self):
        centres = plan_centres()
        groups, member, edges = pt.build_groups(centres)
        assert len(groups) == 16
        h2 = [g for g in groups if g["system"] == "h2"]
        h3 = [g for g in groups if g["system"] == "h3"]
        assert len(h2) == 10 and len(h3) == 6
        big = [g for g in h2 if len(g["members"]) > 1]
        assert [g["members"] for g in big] == [["h2_r0735", "h2_r0740", "h2_r0750"]]
        assert big[0]["group_id"] == "h2_r0735"
        assert all(len(g["members"]) == 3 for g in h3)
        for g in h3:
            assert len({m.split("_")[-1] for m in g["members"]}) == 1        # same R
        fam = [e for e in edges if "same_radius_family" in e["reasons"]]
        assert len(fam) == 6 * 3 and all(e["a"].startswith("h3_") for e in fam)

    def test_family_rule_alone_joins_trimers_at_different_angles(self):
        centres = plan_centres()
        a = next(c for c in centres if c["id"] == "h3_r0740_a000_R1600")
        b = next(c for c in centres if c["id"] == "h3_r0740_a090_R1600")
        _, _, edges = pt.build_groups([a, b])
        assert len(edges) == 1 and edges[0]["reasons"] == ["same_radius_family"]

    def test_radius_families_are_far_apart(self):
        centres = [c for c in plan_centres() if c["system"] == "h3"]
        for a in centres:
            for b in centres:
                if a["params"]["R_mA"] != b["params"]["R_mA"]:
                    assert pt.geometry_distance(a["distances"], b["distances"]) > \
                        pt.radius_family_bound()
        assert pt.radius_family_bound() == pytest.approx(0.88 / (6 * 3.37))
        assert pt.radius_family_bound() > 0.043

    def test_incompatible_energies_of_equivalent_centres(self):
        centres = [{"id": i, "system": "h2", "params": {}, "distances": [0.7]} for i in "ab"]
        assert pt.duplicate_conflicts(centres, {"a": 1.0, "b": 1.0 + 1e-9}) == []
        out = pt.duplicate_conflicts(centres, {"a": 1.0, "b": 1.1})
        assert len(out) == 1 and out[0]["energy_difference_ev"] == pytest.approx(0.1)


# -------------------------------------------------------------- the partition
class TestPartition:
    def test_rule_on_the_plan_parameters(self):
        assert pt.centre_split("h2", {"r_mA": 650}) == "validation"
        assert pt.centre_split("h2", {"r_mA": 1000}) == "validation"
        assert pt.centre_split("h2", {"r_mA": 800}) == "test"
        assert pt.centre_split("h2", {"r_mA": 1500}) == "test"
        assert pt.centre_split("h2", {"r_mA": 740}) == "train"
        assert pt.centre_split("h3", {"R_mA": 1200}) == "validation"
        assert pt.centre_split("h3", {"R_mA": 2000}) == "test"
        assert pt.centre_split("h3", {"R_mA": 1000}) == "train"

    def test_composition_of_the_document(self):
        centres = plan_centres()
        res = pt.build_partition(centres, fake_energies(centres))
        assert res["anomalies"] == []
        assert res["composition"] == pt.DOC_COMPOSITION
        assert res["composition"]["train"] == {"groups": 10, "h2": 8, "h3": 12, "centres": 20,
                                               "components": 156}
        lists = res["lists"]
        assert (len(lists["train"]), len(lists["validation"]), len(lists["test"])) == (20, 5, 5)
        assert sorted(lists["train"] + lists["validation"] + lists["test"]) == sorted(
            c["id"] for c in centres)
        assert {"h2_r0735", "h2_r0740", "h2_r0750"} <= set(lists["train"])
        assert [i for i in lists["validation"] if i.startswith("h2_")] == ["h2_r0650", "h2_r1000"]

    def test_lists_follow_the_plan_order(self):
        centres = plan_centres()
        res = pt.build_partition(centres, fake_energies(centres))
        order = [c["id"] for c in centres]
        for s in pt.SPLITS:
            assert res["lists"][s] == sorted(res["lists"][s], key=order.index)

    def test_six_separation_minima_exist_and_exceed_the_threshold(self):
        centres = plan_centres()
        res = pt.build_partition(centres, fake_energies(centres))
        rho = res["rho"]
        assert len(rho) == 6
        assert all(r["value_ang"] is not None and r["value_ang"] > pt.TAU_GEOM for r in rho)
        h2_av = next(r for r in rho if r["system"] == "H2" and r["sets"] == ["A", "V"])
        assert h2_av["value_ang"] == pytest.approx(0.05) and h2_av["pair"] == ["h2_r0700", "h2_r0650"]

    def test_group_split_across_two_destinations_blocks(self):
        # 0.700 would be train and 0.650 validation, but they are made close here
        centres = [
            {"id": "h2_r0650", "system": "h2", "params": {"r_mA": 650}, "distances": [0.650]},
            {"id": "h2_r0660", "system": "h2", "params": {"r_mA": 660}, "distances": [0.660]},
        ]
        res = pt.build_partition(centres, {"h2_r0650": 0.0, "h2_r0660": 0.1})
        assert [a["kind"] for a in res["anomalies"]] == ["group_conflict"]
        assert res["anomalies"][0]["observed"] == {"h2_r0650": "validation", "h2_r0660": "train"}
        assert "lists" not in res

    def test_empty_subset_gives_an_unavailable_minimum_and_blocks(self):
        centres = [c for c in plan_centres() if c["system"] == "h3"
                   and c["params"]["R_mA"] in (1000, 1600)]
        res = pt.build_partition(centres, fake_energies(centres))
        assert any(r["value_ang"] is None for r in res["rho"])
        assert "separation" in {a["kind"] for a in res["anomalies"]}

    def test_shared_group_and_missing_centre_are_detected(self):
        an = pt.check_partition(["a", "b"], {"a": "train", "b": "test"}, {"a": "g", "b": "g"})
        assert [x["kind"] for x in an] == ["shared_group"]
        an = pt.check_partition(["a", "b"], {"a": "train"}, {"a": "g1", "b": "g2"})
        assert "partition_coverage" in {x["kind"] for x in an}

    def test_equivalent_centres_with_conflicting_energies_block(self):
        centres = [{"id": "h2_r0740", "system": "h2", "params": {"r_mA": 740}, "distances": [0.74]},
                   {"id": "h2_r0741", "system": "h2", "params": {"r_mA": 741},
                    "distances": [0.74 + 1e-10]}]
        res = pt.build_partition(centres, {"h2_r0740": 0.0, "h2_r0741": 0.5})
        kinds_ = {a["kind"]: a["severity"] for a in res["anomalies"]}
        assert kinds_["duplicate_energy_conflict"] == "blocking"
        assert kinds_["numerical_equivalence"] == "alert"


# ----------------------------------------------------------- the audit itself
class TestAudit:
    def test_clean_series(self, data):
        audit, records = audit_of(data)
        assert audit["status"] == "ok" and audit["blocking"] == []
        assert len(records) == 30 and audit["records_checked"] == 30
        ev = audit["events"]
        assert ev["lines_total"] == 1046
        assert ev["by_type"] == {"reference": 2, "attempt_start": 30, "evaluation": 498,
                                 "link": 486, "decision": 30}
        assert ev["interrupted_attempts"] == {}
        assert audit["decisions"]["rejected"] == [] and audit["decisions"]["undecided"] == []
        assert audit["exports"]["rejected_lines"] == 0
        assert all(c["summary"] == c["journal"] for c in audit["summary_check"])
        assert "reference_labels" in kinds(audit, "info")
        assert [r["mode"] for r in ev["references"]] == ["pilot", "resume"]
        assert [r["line"] for r in ev["references"]][0] < [r["line"] for r in ev["references"]][1]

    def test_deviations_are_zero_not_missing(self, data):
        audit, _ = audit_of(data)
        dev = audit["max_deviations"]
        for name in ("positions_ang", "energy_raw_ha", "energy_rel_ev", "force_ev_ang",
                     "diagnostic", "step_ang"):
            assert dev[name]["max"] is not None and dev[name]["max"] <= dev[name]["tolerance"]
            assert dev[name]["id"] is not None and dev[name]["n"] > 0
        assert dev["force_ev_ang"]["n"] > 234                       # components + exports

    def test_residual_statistics(self, data):
        audit, _ = audit_of(data)
        for system in ("h2", "h3"):
            r = audit["residuals"][system]
            assert r["dF"]["max"] < 1e-6 and r["dM"]["max"] < 1e-6
        assert audit["residuals"]["h2"]["dF"]["id_max"].startswith("h2_")
        assert audit["residuals"]["h3"]["count"] == 18

    def test_pilot_force_is_rebuilt_from_the_journal(self, data):
        audit, records = audit_of(data)
        rec = records["h2_r0740"]
        h = data["manifest"]["h_ang"]
        evs = [e for e in data["history"] if e.get("id") == "h2_r0740" and e.get("key") in ("1x-", "1x+")]
        um = next(e["u_ha"] for e in evs if e["key"] == "1x-")
        up = next(e["u_ha"] for e in evs if e["key"] == "1x+")
        f = pt.force_from_energies(up, um, h, data["manifest"]["constants"]["ce_ev_per_ha"])
        assert f == pytest.approx(rec["forces_ev_ang"][0][0], abs=1e-8)

    def test_missing_rejected_file_is_rebuilt_only_for_an_all_accepted_series(self, data):
        data["rejected"] = None
        audit, _ = audit_of(data)
        assert audit["status"] == "ok"
        assert audit["exports"].get("rejected_reconstructed_empty") is True
        assert "missing_file" in kinds(audit, "info")

    def test_missing_history_is_not_an_empty_history(self, data):
        data["history"] = None
        audit, records = audit_of(data)
        assert audit["status"] == "blocked" and records == {}
        assert any(a["key"] == "history.jsonl" for a in audit["blocking"])

    def test_force_changed_in_the_export_is_blocking(self, data):
        data["accepted"][5]["forces_ev_ang"][0][0] += 1.0
        audit, _ = audit_of(data)
        assert audit["status"] == "blocked"
        assert {"force_vs_export", "export_differs"} <= kinds(audit)
        bad = next(a for a in audit["blocking"] if a["kind"] == "force_vs_export")
        assert bad["id"] == data["accepted"][5]["id"] and bad["unit"] == "eV/A"

    def test_raw_energy_changed_in_the_components_is_blocking(self, data):
        data["accepted"][0]["components"][0]["u_plus_ha"] += 1e-6
        assert "energy_raw_vs_components" in kinds(audit_of(data)[0])

    def test_missing_displacement_event_is_blocking(self, data):
        cid = data["accepted"][3]["id"]
        k = next(k for k, e in enumerate(data["history"])
                 if e.get("id") == cid and e.get("key") == "1x-")
        del data["history"][k]
        audit, _ = audit_of(data)
        assert "displacement_key" in kinds(audit)
        bad = next(a for a in audit["blocking"] if a["kind"] == "displacement_key")
        assert bad["key"] == "1x-" and bad["observed"] == 0 and bad["expected"] == 1

    def test_missing_link_is_blocking(self, data):
        cid = next(r["id"] for r in data["accepted"] if r["id"].startswith("h3_"))
        k = next(k for k, e in enumerate(data["history"])
                 if e.get("id") == cid and e.get("event") == "link")
        del data["history"][k]
        assert "link_pair" in kinds(audit_of(data)[0])

    def test_link_below_the_threshold_is_blocking(self, data):
        cid = next(r["id"] for r in data["accepted"] if r["id"].startswith("h3_"))
        ev = next(e for e in data["history"] if e.get("id") == cid and e.get("event") == "link")
        ev["p00"] = 0.5
        assert "link_p00_weak" in kinds(audit_of(data)[0])

    def test_repeated_seq_unknown_id_and_contradictory_decision(self, data):
        cid = data["accepted"][2]["id"]
        evs = [e for e in data["history"] if e.get("id") == cid]
        evs[1]["seq"] = evs[0]["seq"]
        dec = copy.deepcopy(next(e for e in evs if e.get("event") == "decision"))
        dec["decision"] = "rejected"
        dec["seq"] = 10_000
        data["history"].append(dec)
        data["history"].append({"run_id": data["manifest"]["run_id"], "id": "zzz", "attempt": 1,
                                "series": "main", "seq": 1, "event": "attempt_start"})
        audit, _ = audit_of(data)
        assert {"repeated_seq", "contradictory_decision", "unknown_centre"} <= kinds(audit)

    def test_interrupted_attempt_is_reported_but_does_not_block(self, data):
        cid = data["accepted"][1]["id"]
        data["history"].append({"run_id": data["manifest"]["run_id"], "id": cid, "attempt": 2,
                                "series": "main", "seq": 1, "event": "attempt_start"})
        audit, _ = audit_of(data)
        assert audit["status"] == "ok"
        assert audit["events"]["interrupted_attempts"] == {cid: [2]}
        assert "interrupted_attempt" in kinds(audit, "info")

    def test_sensitivity_series_is_kept_apart(self, data):
        rid = data["manifest"]["run_id"]
        data["history"].append({"run_id": rid, "id": "h2_r0740", "attempt": 1,
                                "series": "sensitivity", "seq": 1, "event": "evaluation"})
        audit, _ = audit_of(data)
        assert audit["status"] == "ok" and audit["events"]["other_series"] == 1

    def test_reference_differing_from_the_manifest_is_blocking(self, data):
        ref = next(e for e in data["history"] if e.get("event") == "reference")
        ref["e_h_ha"] += 1e-6
        assert "reference" in kinds(audit_of(data)[0])

    def test_duplicate_line_in_accepted_export_is_blocking(self, data):
        data["accepted"].append(copy.deepcopy(data["accepted"][0]))
        assert "export_duplicate" in kinds(audit_of(data)[0])

    def test_summary_mismatch_is_an_alert(self, data):
        data["summary"]["calls_completed_attempts"]["evaluations"] += 1
        audit, _ = audit_of(data)
        assert audit["status"] == "ok" and "summary" in kinds(audit, "alert")

    def test_residual_alert_threshold(self, data):
        # a force that breaks the sum rule but stays consistent with the journal would need a
        # new journal; here only the reading of the threshold is checked
        assert pt.RESIDUAL_ALERT == 1e-6


# ----------------------------------------------------------------- the command
class TestCommand:
    def test_reading_helpers(self, tmp_path):
        assert b6.read_jsonl_strict(tmp_path / "none.jsonl") == (None, [])
        p = tmp_path / "x.jsonl"
        p.write_text('{"a":1}\n{"a":', encoding="utf-8")
        rows, errors = b6.read_jsonl_strict(p, tag_lines=True)
        assert rows == [{"a": 1, "_line": 1}] and len(errors) == 1
        p.write_text("", encoding="utf-8")
        assert b6.read_jsonl_strict(p) == ([], [])

    def test_successful_run_writes_the_four_files(self, series_dir, tmp_path):
        out = tmp_path / "b6"
        lines = []
        assert b6.run(series_dir, out, figure=False, printer=lines.append) == 0
        split = json.loads((out / "split.json").read_text(encoding="utf-8"))
        assert split["protocol_version"] == pt.PROTOCOL_VERSION
        assert split["b5_run_id"] == json.loads((series_dir / "manifest.json").read_text())["run_id"]
        assert (len(split["train"]), len(split["validation"]), len(split["test"])) == (20, 5, 5)
        assert len(split["rho"]) == 6 and split["thresholds"]["tau_geom_ang"] == 0.02
        rows = (out / "groups.csv").read_text(encoding="utf-8").splitlines()
        assert rows[0] == "id,system,d1_ang,d2_ang,d3_ang,group_id,group_size,split"
        assert len(rows) == 31
        dimer = next(r for r in rows if r.startswith("h2_r0740,"))
        f = dimer.split(",")
        assert f[3] == "" and f[4] == "" and f[2] != "" and f[5] == "h2_r0735" and f[6] == "3"
        trimer = next(r for r in rows if r.startswith("h3_r0740_a045_R1600,")).split(",")
        assert all(trimer[2:5]) and trimer[6] == "3"
        audit = json.loads((out / "audit.json").read_text(encoding="utf-8"))
        assert audit["status"] == "ok" and audit["groups"]["count"] == 16
        assert audit["events"]["lines_total"] == 1046
        assert any("status: ok" in ln for ln in lines)

    def test_the_run_is_deterministic(self, series_dir, tmp_path):
        for name in ("one", "two"):
            assert b6.run(series_dir, tmp_path / name, figure=False, printer=lambda s: None) == 0
        a = (tmp_path / "one" / "split.json").read_text(encoding="utf-8")
        b = (tmp_path / "two" / "split.json").read_text(encoding="utf-8")
        assert a == b
        assert (tmp_path / "one" / "groups.csv").read_text() == (tmp_path / "two" / "groups.csv").read_text()

    def test_the_source_is_not_modified(self, series_dir, tmp_path):
        before = {p.name: p.read_bytes() for p in series_dir.iterdir() if p.is_file()}
        b6.run(series_dir, tmp_path / "o", figure=False, printer=lambda s: None)
        assert {p.name: p.read_bytes() for p in series_dir.iterdir() if p.is_file()} == before

    def test_blocking_anomaly_gives_exit_1_and_removes_the_stale_partition(self, series_dir, tmp_path):
        out = tmp_path / "b6"
        assert b6.run(series_dir, out, figure=False, printer=lambda s: None) == 0
        assert (out / "split.json").exists()
        broken = tmp_path / "b5_broken"
        shutil.copytree(series_dir, broken)
        path = broken / "accepted.jsonl"
        lines = path.read_text(encoding="utf-8").splitlines()
        rec = json.loads(lines[0])
        rec["forces_ev_ang"][0][0] += 1.0
        lines[0] = json.dumps(rec)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        printed = []
        assert b6.run(broken, out, figure=False, printer=printed.append) == 1
        assert not (out / "split.json").exists() and not (out / "groups.csv").exists()
        audit = json.loads((out / "audit.json").read_text(encoding="utf-8"))
        assert audit["status"] == "blocked" and audit["blocking"]
        assert any("BLOCKED" in ln for ln in printed)

    def test_missing_files_block(self, series_dir, tmp_path):
        broken = tmp_path / "b5_nohistory"
        shutil.copytree(series_dir, broken)
        (broken / "history.jsonl").unlink()
        assert b6.run(broken, tmp_path / "o", figure=False, printer=lambda s: None) == 1
        audit = json.loads((tmp_path / "o" / "audit.json").read_text(encoding="utf-8"))
        assert audit["source"]["files"]["history.jsonl"]["present"] is False

    def test_missing_rejected_file_is_recorded_and_does_not_block(self, series_dir, tmp_path):
        part = tmp_path / "b5_norejected"
        shutil.copytree(series_dir, part)
        (part / "rejected.jsonl").unlink()
        assert b6.run(part, tmp_path / "o", figure=False, printer=lambda s: None) == 0
        audit = json.loads((tmp_path / "o" / "audit.json").read_text(encoding="utf-8"))
        assert audit["source"]["files"]["rejected.jsonl"]["present"] is False
        assert audit["exports"]["rejected_reconstructed_empty"] is True

    def test_figure_is_written(self, series_dir, tmp_path):
        pytest.importorskip("matplotlib")
        assert b6.run(series_dir, tmp_path / "o", figure=True, printer=lambda s: None) == 0
        assert (tmp_path / "o" / "b6_partition.png").stat().st_size > 1000

    def test_cli_arguments(self, series_dir, tmp_path):
        assert b6.main(["--source", str(series_dir), "--out", str(tmp_path / "cli"),
                        "--no-figure"]) == 0
        assert (tmp_path / "cli" / "audit.json").is_file()
