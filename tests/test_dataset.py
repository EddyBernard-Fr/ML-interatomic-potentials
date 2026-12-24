"""Tests of B.5: plan, acceptance rules, forces, journal, resume.

Most tests use a stand-in for ``mlip.quantum`` (pair potentials with analytic forces),
so they do not need PySCF. The last class compares with real FCI and is skipped if PySCF
is not installed.

Run from the repository root:  python -m pytest tests/test_dataset.py -q
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from experiments import b5_dataset as b5
from mlip import dataset as ds

E_H = -0.4665818495572753


# ------------------------------------------------------------- stand-in engine
def pair_energy(X):
    """U = sum over pairs of 0.5 (d - 0.74)^2 - 1.0 (Eh), a smooth stand-in for FCI."""
    X = np.asarray(X, dtype=float)
    u = 0.0
    for i in range(len(X)):
        for j in range(i + 1, len(X)):
            d = float(np.linalg.norm(X[i] - X[j]))
            u += 0.5 * (d - 0.74) ** 2 - 1.0
    return u


def pair_gradient(X):
    X = np.asarray(X, dtype=float)
    g = np.zeros_like(X)
    for i in range(len(X)):
        for j in range(i + 1, len(X)):
            v = X[i] - X[j]
            d = float(np.linalg.norm(v))
            g[i] += (d - 0.74) * v / d
            g[j] -= (d - 0.74) * v / d
    return g


class FakeQuantum:
    """Stand-in with the three functions used by B.5; knobs are plain attributes."""

    def __init__(self):
        self.calls = {"h2": 0, "h3": 0, "link": 0, "atom": 0}
        self.gap01 = lambda X: 0.5          # eV
        self.gap12 = lambda X: 0.5          # eV
        self.p = (0.99, 0.01, 0.01, 0.99)
        self.sigma2 = 0.99
        self.h2_override = {}
        self.h3_override = {}
        self.raise_in = None                # (function name, exception)
        self.interrupt_after = None         # number of h2/h3 calls before KeyboardInterrupt

    def _maybe_fail(self, name):
        n = self.calls["h2"] + self.calls["h3"]
        if self.interrupt_after is not None and n > self.interrupt_after:
            raise KeyboardInterrupt
        if self.raise_in and self.raise_in[0] == name:
            raise self.raise_in[1]

    def h_atom_energy_ha(self, basis="sto-3g"):
        self.calls["atom"] += 1
        return E_H

    def h2_rhf_fci(self, X, basis="sto-3g"):
        self.calls["h2"] += 1
        self._maybe_fail("h2")
        rec = {"e_fci_ha": pair_energy(X), "rhf_converged": True, "fci_converged": True,
               "s2": 0.0}
        rec.update(self.h2_override)
        return rec

    def h3_fci_spectrum(self, X):
        self.calls["h3"] += 1
        self._maybe_fail("h3")
        u0 = pair_energy(X)
        g01, g12 = self.gap01(X) / ds.CE, self.gap12(X) / ds.CE
        energies = [u0, u0 + g01, u0 + g01 + g12] + [u0 + 0.3 + 0.01 * k for k in range(5)] \
            + [u0 + 0.2]
        order = np.argsort(energies)
        energies = np.array(energies)[order]
        doublets = [int(k) for k, o in enumerate(order) if o != 8]
        spec = {"status": "ok", "cause": "", "energies_ha": energies,
                "doublet_idx": doublets, "quartet_idx": [int(list(order).index(8))],
                "converged": True, "spin_dev_max": 1e-12, "ortho_err": 1e-14,
                "positions": np.array(X, dtype=float)}
        spec.update(self.h3_override)
        return spec

    def h3_state_overlap(self, sx, sy, ranks=(0, 1)):
        self.calls["link"] += 1
        self._maybe_fail("link")
        p00, p01, p10, p11 = self.p
        return {"P": np.array([[p00, p01], [p10, p11]]), "sigma2_min": self.sigma2,
                "O": np.eye(2), "sigma": np.ones(2), "T": np.eye(3), "ranks": ranks}


def make_ctx(q, h=ds.H_STEP_ANG, record=None):
    events = []

    def rec(e):
        events.append(e)
        return len(events)

    return ds.Context(quantum=q, e_h_ha=E_H, h_ang=h, run_id="test",
                      record=record or rec), events


def entry_by_id(cid):
    return next(e for e in ds.build_plan() if e["id"] == cid)


# --------------------------------------------------------------------- the plan
class TestPlan:
    def test_counts_and_order(self):
        plan = ds.build_plan()
        assert len(plan) == 30
        assert [e["system"] for e in plan] == ["h2"] * 12 + ["h3"] * 18
        assert [e["order"] for e in plan] == list(range(30))
        assert len({e["id"] for e in plan}) == 30

    def test_identifiers(self):
        assert ds.h2_id(740) == "h2_r0740"
        assert ds.h2_id(550) == "h2_r0550"
        assert ds.h3_id(740, 45, 1600) == "h3_r0740_a045_R1600"
        assert ds.h3_id(740, 0, 1000) == "h3_r0740_a000_R1000"
        with pytest.raises(ValueError):
            ds.h2_id(7.4)
        with pytest.raises(ValueError):
            ds.h2_id(True)

    def test_h3_order_is_theta_outer_R_inner(self):
        h3 = [e for e in ds.build_plan() if e["system"] == "h3"]
        keys = [(e["params"]["theta_deg"], e["params"]["R_mA"]) for e in h3]
        assert keys == [(t, R) for t in (0, 45, 90) for R in (1000, 1200, 1600, 2000, 2600, 3000)]

    def test_h2_positions(self):
        X = ds.h2_positions(740)
        assert X.dtype == np.float64
        assert X[0].tolist() == [-0.37, 0.0, 0.0] and X[1].tolist() == [0.37, 0.0, 0.0]
        assert np.linalg.norm(X[1] - X[0]) == pytest.approx(0.74, abs=1e-15)

    def test_h3_positions_exact_zeros_on_axes(self):
        axial = ds.h3_positions(740, 0, 2000)
        lateral = ds.h3_positions(740, 90, 2000)
        assert axial[2].tolist() == [2.0, 0.0, 0.0]
        assert lateral[2].tolist() == [0.0, 2.0, 0.0]
        diag = ds.h3_positions(740, 45, 1600)
        assert diag[2][0] == pytest.approx(1.6 * math.sqrt(0.5), abs=1e-15)
        assert diag[2][1] == pytest.approx(1.6 * math.sqrt(0.5), abs=1e-15)
        assert diag[2][2] == 0.0
        assert diag[:2].tolist() == ds.h2_positions(740).tolist()

    def test_validate_plan_rejects_a_modified_plan(self):
        plan = ds.build_plan()
        plan[3]["positions_ang"][0][0] = float("nan")
        with pytest.raises(ValueError):
            ds.validate_plan(plan)
        with pytest.raises(ValueError):
            ds.validate_plan(ds.build_plan()[:-1])

    def test_digest_is_stable_and_sensitive(self):
        a, b = ds.build_plan(), ds.build_plan()
        assert ds.plan_digest(a) == ds.plan_digest(b)
        b[5]["positions_ang"][1][0] += 1e-12
        assert ds.plan_digest(a) != ds.plan_digest(b)

    def test_planned_counts(self):
        counts = ds.planned_counts(ds.build_plan())
        assert counts == {"centres": 30, "fci_calls": 12 * 13 + 18 * 19, "links": 18 * 27}
        assert counts["fci_calls"] == 498 and counts["links"] == 486

    def test_pilots_in_plan(self):
        ids = {e["id"] for e in ds.build_plan()}
        assert set(ds.PILOT_IDS) <= ids


# ------------------------------------------------------------ displacements, forces
class TestForces:
    def test_displaced_geometry_moves_one_coordinate_on_a_copy(self):
        X = ds.h3_positions(740, 45, 1600)
        X0 = X.copy()
        Y = ds.displaced_geometry(X, 2, 1, -1, 5e-5)
        assert np.array_equal(X, X0)
        diff = Y - X
        # Y - X loses precision (coordinate ~1.1 A, spacing ~2e-16): the tolerance is 1e-14.
        assert diff[2, 1] == pytest.approx(-5e-5, abs=1e-14)
        diff[2, 1] = 0.0
        assert not diff.any()

    def test_displaced_geometry_rejects_bad_arguments(self):
        X = ds.h2_positions(740)
        for args in ((X, 0, 0, 0, 5e-5), (X, 0, 0, 1, 0.0), (X, 5, 0, 1, 5e-5),
                     (X, 0, 3, 1, 5e-5), (X, 0, 0, 1, float("nan"))):
            with pytest.raises(ValueError):
                ds.displaced_geometry(*args)

    def test_keys(self):
        assert ds.displacement_key(2, 1, -1) == "3y-"
        assert ds.displacement_key(0, 0, 1) == "1x+"
        assert ds.component_key(1, 2) == "2z"

    def test_energy_and_force_formulae(self):
        assert ds.relative_energy_ev(E_H * 2 + 0.1, 2, E_H) == pytest.approx(0.1 * ds.CE)
        # F = -dE/dx: energy higher at +h means negative force
        assert ds.central_difference_force(0.002, 0.001, 0.5) == pytest.approx(-0.001 * ds.CE)
        assert ds.central_difference_force(0.001, 0.002, 0.5) > 0

    def test_residuals_of_free_forces(self):
        X = ds.h3_positions(740, 45, 1600)
        # pair forces: sum of forces and torque vanish
        F = -ds.CE * pair_gradient(X)
        dF, dM = ds.force_residuals(X, F)
        assert dF < 1e-12 and dM < 1e-12
        F2 = F.copy()
        F2[0, 0] += 0.3
        assert ds.force_residuals(X, F2)[0] == pytest.approx(0.3)

    def test_sensitivity_estimates(self):
        est = ds.sensitivity_estimates(np.array([1.0, 2.0]), np.array([1.0, 2.3]))
        assert est["d_ev_ang"] == pytest.approx(0.3)
        assert est["err_h_ev_ang"] == pytest.approx(0.4)
        assert est["err_half_ev_ang"] == pytest.approx(0.1)

    def test_triangle_slopes_from_b4(self):
        delta = 1e-4
        w0 = 12.042207
        res = ds.triangle_slopes(w0 + 4.645 * delta, w0, w0 - 38.982 * delta, delta)
        assert res["s_minus"] == pytest.approx(-4.645, abs=1e-6)
        assert res["s_plus"] == pytest.approx(-38.982, abs=1e-6)
        assert res["s_centered"] == pytest.approx(-21.8135, abs=1e-6)
        assert res["m"] == pytest.approx(res["s_centered"], abs=1e-9)
        assert res["kappa"] == pytest.approx(17.1685, abs=1e-6)
        assert res["force_if_centered"] == pytest.approx(21.8135, abs=1e-6)
        with pytest.raises(ValueError):
            ds.triangle_slopes(0, 0, 0, 0.0)


# ---------------------------------------------------------------- evaluation rules
class TestEvaluate:
    def test_h2_ok(self):
        ev = ds.evaluate_h2(ds.h2_positions(740), FakeQuantum())
        assert ev["ok"] and ev["reasons"] == [] and ev["u_ha"] == pytest.approx(-1.0)

    @pytest.mark.parametrize("override,reason", [
        ({"rhf_converged": False}, "not_converged"),
        ({"fci_converged": False}, "not_converged"),
        ({"s2": 1e-6}, "spin_not_singlet"),
        ({"s2": float("nan")}, "spin_not_singlet"),
        ({"e_fci_ha": float("nan")}, "non_finite_energy"),
        ({"e_fci_ha": float("inf")}, "non_finite_energy"),
    ])
    def test_h2_rejections(self, override, reason):
        q = FakeQuantum()
        q.h2_override = override
        ev = ds.evaluate_h2(ds.h2_positions(740), q)
        assert not ev["ok"] and reason in ev["reasons"]

    def test_h2_bad_geometry_never_calls_the_engine(self):
        q = FakeQuantum()
        X = np.zeros((2, 3))
        ev = ds.evaluate_h2(X, q)
        assert not ev["ok"] and ev["reasons"] == ["coincident_nuclei"] and q.calls["h2"] == 0
        X = ds.h2_positions(740)
        X[0, 0] = np.nan
        assert ds.evaluate_h2(X, q)["reasons"] == ["non_finite_coordinates"]

    def test_h2_calc_error_is_recorded_other_errors_propagate(self):
        q = FakeQuantum()
        q.raise_in = ("h2", RuntimeError("SCF failed"))
        ev = ds.evaluate_h2(ds.h2_positions(740), q)
        assert ev["reasons"] == ["calc_error"] and "RuntimeError" in ev["error"]
        q.raise_in = ("h2", TypeError("bug"))
        with pytest.raises(TypeError):
            ds.evaluate_h2(ds.h2_positions(740), q)

    def test_h3_ok_has_gaps_in_ev_and_state(self):
        ev = ds.evaluate_h3(ds.h3_positions(740, 45, 1600), FakeQuantum())
        assert ev["ok"] and ev["state"] is not None
        assert ev["delta01_ev"] == pytest.approx(0.5) and ev["delta12_ev"] == pytest.approx(0.5)

    def test_h3_gap_thresholds(self):
        q = FakeQuantum()
        X = ds.h3_positions(740, 45, 1600)
        q.gap01 = lambda X: 0.010          # equal to tau_E: rejected (needs strictly more)
        ev = ds.evaluate_h3(X, q)
        assert not ev["ok"] and "low_gap" in ev["reasons"] and ev["state"] is None
        q.gap01 = lambda X: 0.5
        q.gap12 = lambda X: 0.005
        ev = ds.evaluate_h3(X, q)
        assert not ev["ok"] and "third_close" in ev["reasons"]

    @pytest.mark.parametrize("override,reason", [
        ({"converged": False}, "not_converged"),
        ({"status": "spin_unresolved"}, "state_spin_unresolved"),
        ({"ortho_err": 1e-9}, "bad_orthonormality"),
        ({"spin_dev_max": 1e-6}, "spin_tolerance"),
    ])
    def test_h3_rejections(self, override, reason):
        q = FakeQuantum()
        q.h3_override = override
        ev = ds.evaluate_h3(ds.h3_positions(740, 45, 1600), q)
        assert not ev["ok"] and reason in ev["reasons"]

    def test_h3_never_substitutes_an_excited_root(self):
        q = FakeQuantum()
        q.gap01 = lambda X: 0.001
        ev = ds.evaluate_h3(ds.h3_positions(740, 45, 1600), q)
        assert not ev["ok"] and ev["u_ha"] == pytest.approx(pair_energy(ds.h3_positions(740, 45, 1600)))


class TestCompareStates:
    def _evs(self, low=False, third=False):
        return {"delta01_ev": 0.005 if low else 0.5, "delta12_ev": 0.005 if third else 0.5}

    def test_accepts_a_good_link(self):
        q = FakeQuantum()
        link = ds.compare_states({}, {}, q, self._evs(), self._evs())
        assert link["ok"] and link["domain"] == "state_and_plane"

    @pytest.mark.parametrize("p,s2,reason", [
        ((0.79, 0.01, 0.01, 0.79), 0.99, "weak_link"),
        ((0.90, 0.95, 0.95, 0.90), 0.99, "switch"),
        ((0.99, 0.01, 0.01, 0.99), 0.79, "weak_plane"),
        ((1.1, 0.0, 0.0, 1.0), 0.99, "link_range"),
        ((0.99, 0.01, 0.01, 0.99), float("nan"), "link_range"),
    ])
    def test_rejections(self, p, s2, reason):
        q = FakeQuantum()
        q.p, q.sigma2 = p, s2
        link = ds.compare_states({}, {}, q, self._evs(), self._evs())
        assert not link["ok"] and reason in link["reasons"]

    def test_boundary_values_are_accepted(self):
        q = FakeQuantum()
        q.p, q.sigma2 = (0.80, 0.80, 0.0, 1.0), 0.80
        assert ds.compare_states({}, {}, q, self._evs(), self._evs())["ok"]
        q.p, q.sigma2 = (1.0 + 5e-9, 0.0, 0.0, 1.0), 1.0
        assert ds.compare_states({}, {}, q, self._evs(), self._evs())["ok"]

    def test_domain_must_be_state_and_plane(self):
        q = FakeQuantum()
        link = ds.compare_states({}, {}, q, self._evs(low=True), self._evs())
        assert not link["ok"] and "link_domain_plane_only" in link["reasons"]
        link = ds.compare_states({}, {}, q, self._evs(third=True), self._evs())
        assert "link_domain_raw_only" in link["reasons"]


# ----------------------------------------------------------------- process_centre
class TestProcessCentre:
    def test_h2_centre_accepted_with_correct_forces(self):
        q = FakeQuantum()
        ctx, events = make_ctx(q)
        out = ds.process_centre(entry_by_id("h2_r0900"), ctx)
        assert out["decision"] == "accepted"
        X = ds.h2_positions(900)
        expected = -ds.CE * pair_gradient(X)
        assert np.allclose(out["forces_ev_ang"], expected, atol=1e-6)
        assert out["n_evaluations"] == 13 and out["n_links"] == 0
        assert len(events) == 13 and q.calls["h2"] == 13
        rec = out["record"]
        assert rec["energy_ev"] == pytest.approx(ds.CE * (pair_energy(X) - 2 * E_H))
        assert rec["state"] == "singlet" and rec["method"] == "FCI" and rec["basis"] == "STO-3G"
        assert len(rec["components"]) == 6
        c = rec["components"][1]                      # nucleus 1, y
        assert (c["nucleus"], c["axis"]) == (1, "y")

    def test_sign_convention_force_pushes_stretched_bond_inward(self):
        out = ds.process_centre(entry_by_id("h2_r1200"), make_ctx(FakeQuantum())[0])
        F = out["forces_ev_ang"]
        assert F[1][0] < 0 < F[0][0]               # energy rises with r: nuclei attracted

    def test_h3_centre_accepted_counts_and_event_order(self):
        q = FakeQuantum()
        ctx, events = make_ctx(q)
        out = ds.process_centre(entry_by_id("h3_r0740_a045_R1600"), ctx)
        assert out["decision"] == "accepted"
        assert out["n_evaluations"] == 19 and out["n_links"] == 27
        assert q.calls["h3"] == 19 and q.calls["link"] == 27
        X = ds.h3_positions(740, 45, 1600)
        assert np.allclose(out["forces_ev_ang"], -ds.CE * pair_gradient(X), atol=1e-6)
        kinds = [(e["event"], e.get("key") or tuple(e.get("pair", ()))) for e in events]
        assert kinds[0] == ("evaluation", "center")
        assert kinds[1:3] == [("evaluation", "1x-"), ("evaluation", "1x+")]
        assert kinds[3:6] == [("link", ("1x-", "center")), ("link", ("center", "1x+")),
                              ("link", ("1x-", "1x+"))]
        rec = out["record"]
        d = rec["diagnostics"]
        assert d["delta01_min_ev"] == pytest.approx(0.5) and d["p00_min"] == pytest.approx(0.99)
        assert d["residual_force_sum_ev_ang"] < 1e-6 and d["residual_moment_ev"] < 1e-6
        assert rec["state"] == "D0" and rec["h_ang"] == ds.H_STEP_ANG

    def test_input_geometry_is_not_modified(self):
        entry = entry_by_id("h3_r0740_a045_R1600")
        before = json.dumps(entry)
        ds.process_centre(entry, make_ctx(FakeQuantum())[0])
        assert json.dumps(entry) == before

    def test_rejected_at_centre_stops_immediately(self):
        q = FakeQuantum()
        q.gap01 = lambda X: 0.001
        ctx, events = make_ctx(q)
        out = ds.process_centre(entry_by_id("h3_r0740_a000_R1000"), ctx)
        assert out["decision"] == "rejected" and q.calls["h3"] == 1 and out["record"] is None
        rj = out["reject"]
        assert rj["reasons"] == ["low_gap"] and rj["event"] == {"kind": "evaluation",
                                                              "key": "center", "event_id": 1}
        assert out["forces_ev_ang"] is None
        assert np.allclose(rj["geometry"], ds.h3_positions(740, 0, 1000))

    def test_rejected_on_a_displaced_spectrum(self):
        q = FakeQuantum()
        X0 = ds.h3_positions(740, 45, 1600)

        def gap(X):
            # small gap only when nucleus 1 is displaced along x towards -h
            return 0.001 if abs(X[0, 0] - (X0[0, 0] - ds.H_STEP_ANG)) < 1e-12 else 0.5

        q.gap01 = gap
        ctx, events = make_ctx(q)
        out = ds.process_centre(entry_by_id("h3_r0740_a045_R1600"), ctx)
        assert out["decision"] == "rejected"
        assert out["reject"]["event"]["key"] == "1x-" and out["reject"]["reasons"] == ["low_gap"]
        assert out["n_links"] == 0 and q.calls["h3"] == 3          # centre, 1x-, 1x+

    def test_rejected_on_a_link_keeps_the_event(self):
        q = FakeQuantum()
        q.p = (0.70, 0.01, 0.01, 0.99)
        ctx, events = make_ctx(q)
        out = ds.process_centre(entry_by_id("h3_r0740_a045_R1600"), ctx)
        assert out["decision"] == "rejected"
        assert out["reject"]["reasons"] == ["weak_link"]
        assert out["reject"]["event"]["kind"] == "link"
        assert out["reject"]["event"]["key"] == "1x-/center"
        assert out["n_links"] == 1 and out["n_links_ok"] == 0
        assert events[out["reject"]["event"]["event_id"] - 1]["event"] == "link"

    def test_calc_error_on_a_displaced_point_rejects_without_a_zero_force(self):
        q = FakeQuantum()
        ctx, _ = make_ctx(q)
        first = {"n": 0}
        orig = q.h2_rhf_fci

        def flaky(X, basis="sto-3g"):
            first["n"] += 1
            if first["n"] == 4:
                raise np.linalg.LinAlgError("singular")
            return orig(X, basis)

        q.h2_rhf_fci = flaky
        out = ds.process_centre(entry_by_id("h2_r0740"), ctx)
        assert out["decision"] == "rejected" and out["reject"]["reasons"] == ["calc_error"]
        assert "LinAlgError" in out["reject"]["detail"] and out["forces_ev_ang"] is None

    def test_programming_errors_propagate(self):
        q = FakeQuantum()
        q.raise_in = ("h2", AttributeError("bug"))
        with pytest.raises(AttributeError):
            ds.process_centre(entry_by_id("h2_r0740"), make_ctx(q)[0])

    def test_center_is_reused_when_given(self):
        q = FakeQuantum()
        ctx, events = make_ctx(q, h=ds.H_STEP_ANG)
        out1 = ds.process_centre(entry_by_id("h3_r0740_a045_R1600"), ctx)
        ctx.keep_center = True
        out2 = ds.process_centre(entry_by_id("h3_r0740_a045_R1600"), ctx)
        assert "center_ev" in out2
        before = q.calls["h3"]
        ctx2, _ = make_ctx(q, h=ds.H_STEP_ANG / 2)
        out3 = ds.process_centre(entry_by_id("h3_r0740_a045_R1600"), ctx2,
                                 center_ev=out2["center_ev"])
        assert q.calls["h3"] - before == 18 and out3["n_evaluations"] == 18
        est = ds.sensitivity_estimates(out1["forces_ev_ang"], out3["forces_ev_ang"])
        assert est["d_ev_ang"] < 1e-6

    def test_unknown_system_raises(self):
        entry = dict(entry_by_id("h2_r0740"), system="h4")
        with pytest.raises(ValueError):
            ds.process_centre(entry, make_ctx(FakeQuantum())[0])


# ------------------------------------------------------------------- JSON and files
class TestFiles:
    def test_jsonable_and_dumps(self):
        obj = {"a": np.float64(1.5), "b": np.array([1, 2]), "c": np.int64(3),
               "d": float("nan"), "e": np.bool_(True), "f": (1, 2)}
        text = b5.dumps(obj)
        assert json.loads(text) == {"a": 1.5, "b": [1, 2], "c": 3, "d": None, "e": True,
                                    "f": [1, 2]}
        assert "NaN" not in text and "\n" not in text
        with pytest.raises(TypeError):
            b5.jsonable({"x": object()})

    def test_atomic_write_replaces_and_leaves_no_temp(self, tmp_path):
        p = tmp_path / "f.json"
        b5.atomic_write_text(p, "one\n")
        b5.atomic_write_text(p, "two\n")
        assert p.read_text(encoding="utf-8") == "two\n"
        assert [x.name for x in tmp_path.iterdir()] == ["f.json"]

    def test_read_jsonl_ignores_only_a_truncated_last_line(self, tmp_path):
        p = tmp_path / "h.jsonl"
        p.write_text('{"a":1}\n{"a":2}\n{"a":', encoding="utf-8")
        assert b5.read_jsonl(p) == [{"a": 1}, {"a": 2}]
        p.write_text('{"a":1}\n{bad\n{"a":3}\n', encoding="utf-8")
        with pytest.raises(ValueError):
            b5.read_jsonl(p)
        assert b5.read_jsonl(tmp_path / "missing.jsonl") == []

    def test_check_accepted(self):
        out = ds.process_centre(entry_by_id("h2_r0740"), make_ctx(FakeQuantum())[0])
        rec = out["record"]
        b5.check_accepted(rec)
        bad = json.loads(json.dumps(rec))
        bad["forces_ev_ang"][0][0] = None
        with pytest.raises(Exception):
            b5.check_accepted(bad)


class TestSeries:
    def _open(self, tmp_path, h=ds.H_STEP_ANG, mode="pilot", stamp="20260101T000000Z"):
        plan = ds.build_plan()
        return plan, b5.open_series(tmp_path / "b5", plan, b5.scientific_params(h), E_H, mode,
                                    stamp=stamp)

    def test_create_then_reuse(self, tmp_path):
        plan, (s1, st1, d1) = self._open(tmp_path)
        assert st1 == "created" and d1 == []
        man = json.loads((tmp_path / "b5" / "manifest.json").read_text(encoding="utf-8"))
        assert len(man["plan"]) == 30 and man["h_ang"] == ds.H_STEP_ANG
        assert man["e_h_ha"] == E_H and man["format_version"] == b5.FORMAT_VERSION
        assert man["methods"]["h3"]["n_alpha_minus_beta"] == 1
        plan, (s2, st2, d2) = self._open(tmp_path, mode="resume", stamp="20260102T000000Z")
        assert st2 == "reused" and s2.run_id == s1.run_id

    def test_changed_step_creates_a_new_series_and_keeps_the_old_one(self, tmp_path):
        self._open(tmp_path)
        old = (tmp_path / "b5" / "manifest.json").read_text(encoding="utf-8")
        plan, (s, st, diffs) = self._open(tmp_path, h=1e-4, mode="resume",
                                          stamp="20260102T000000Z")
        assert st == "new_series" and "params" in diffs
        assert s.dir != tmp_path / "b5" and (s.dir / "manifest.json").is_file()
        assert (tmp_path / "b5" / "manifest.json").read_text(encoding="utf-8") == old

    def test_changed_reference_energy_is_detected(self, tmp_path):
        plan, _ = self._open(tmp_path)
        s, st, diffs = b5.open_series(tmp_path / "b5", plan, b5.scientific_params(ds.H_STEP_ANG),
                                      E_H + 1e-6, "resume", stamp="20260103T000000Z")
        assert st == "new_series" and diffs == ["e_h"]

    def test_resume_without_series_fails(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            b5.open_series(tmp_path / "none", ds.build_plan(), b5.scientific_params(5e-5), E_H,
                           "resume")

    def test_process_and_record_writes_journal_and_exports(self, tmp_path):
        plan, (series, _, _) = self._open(tmp_path)
        q = FakeQuantum()
        entry = plan[4]                                          # h2_r0740
        out = b5.process_and_record(series, entry, plan, q, E_H, ds.H_STEP_ANG)
        assert out["decision"] == "accepted" and out["attempt"] == 1
        events = b5.read_jsonl(series.history_path)
        assert events[0]["event"] == "attempt_start"
        assert events[-1]["event"] == "decision" and events[-1]["decision"] == "accepted"
        assert all(e["run_id"] == series.run_id and e["attempt"] == 1 for e in events)
        assert [e["seq"] for e in events] == list(range(1, len(events) + 1))
        accepted = b5.read_jsonl(series.accepted_path)
        assert [r["id"] for r in accepted] == ["h2_r0740"]
        assert series.rejected_path.read_text(encoding="utf-8") == ""   # empty file kept
        att = json.loads(series.attempt_path.read_text(encoding="utf-8"))
        assert att["status"] == "completed" and att["id"] == "h2_r0740"

    def test_rejection_goes_to_rejected_jsonl_with_the_event(self, tmp_path):
        plan, (series, _, _) = self._open(tmp_path)
        q = FakeQuantum()
        q.gap01 = lambda X: 0.001
        entry = next(e for e in plan if e["id"] == "h3_r0740_a000_R1000")
        out = b5.process_and_record(series, entry, plan, q, E_H, ds.H_STEP_ANG)
        assert out["decision"] == "rejected"
        rej = b5.read_jsonl(series.rejected_path)
        assert len(rej) == 1 and rej[0]["id"] == entry["id"]
        assert rej[0]["reasons"] == ["low_gap"] and rej[0]["event"]["kind"] == "evaluation"
        assert b5.read_jsonl(series.accepted_path) == []

    def test_interrupted_attempt_keeps_its_trace_and_is_recomputed(self, tmp_path):
        plan, (series, _, _) = self._open(tmp_path)
        entry = plan[4]
        q = FakeQuantum()
        q.interrupt_after = 5
        with pytest.raises(KeyboardInterrupt):
            b5.process_and_record(series, entry, plan, q, E_H, ds.H_STEP_ANG)
        att = json.loads(series.attempt_path.read_text(encoding="utf-8"))
        assert att["status"] == "interrupted" and att["attempt"] == 1
        assert series.decisions() == {}
        # a new process reopens the series and recomputes the centre as attempt 2
        _, (s2, status, _) = self._open(tmp_path, mode="resume", stamp="20260102T000000Z")
        assert status == "reused" and s2.decisions() == {}
        out = b5.process_and_record(s2, entry, plan, FakeQuantum(), E_H, ds.H_STEP_ANG)
        assert out["attempt"] == 2
        summary = b5.build_summary(s2, plan)
        assert summary["centres"]["accepted"] == 1
        assert summary["calls_completed_attempts"]["evaluations"] == 13
        assert summary["calls_interrupted_attempts"]["evaluations"] == 5
        assert summary["calls_interrupted_attempts"]["attempts"] == 1

    def test_exports_follow_plan_order_whatever_the_processing_order(self, tmp_path):
        plan, (series, _, _) = self._open(tmp_path)
        q = FakeQuantum()
        for idx in (6, 2, 4):
            b5.process_and_record(series, plan[idx], plan, q, E_H, ds.H_STEP_ANG)
        ids = [r["id"] for r in b5.read_jsonl(series.accepted_path)]
        assert ids == [plan[2]["id"], plan[4]["id"], plan[6]["id"]]


class TestSensitivity:
    def test_pilot_sensitivity_adds_calls_outside_the_main_count(self, tmp_path):
        plan = ds.build_plan()
        series, _, _ = b5.open_series(tmp_path / "b5", plan, b5.scientific_params(5e-5), E_H,
                                      "pilot", stamp="20260101T000000Z")
        q = FakeQuantum()
        entry = next(e for e in plan if e["id"] == "h3_r0740_a045_R1600")
        out = b5.process_and_record(series, entry, plan, q, E_H, ds.H_STEP_ANG,
                                    keep_center=True)
        item = b5.run_sensitivity(series, entry, out, q, E_H, ds.H_STEP_ANG, b5.time.perf_counter)
        assert item["n_evaluations"] == 18 and item["n_links"] == 27
        assert item["d_ev_ang"] < 1e-6
        assert item["err_h_ev_ang"] == pytest.approx(4 * item["d_ev_ang"] / 3)
        assert len(b5.read_jsonl(series.sensitivity_path)) == 1
        summary = b5.build_summary(series, plan)
        assert summary["calls_completed_attempts"]["evaluations"] == 19    # main series only


# ------------------------------------------------------------------- full run
class TestRun:
    def test_pilot_then_resume_with_the_stand_in(self, tmp_path):
        lines = []
        q = FakeQuantum()
        root = tmp_path / "b5"
        kw = dict(root=root, quantum=q, make_figure_file=False, out=lines.append,
                  b3_csv=tmp_path / "none.csv", b4_csv=tmp_path / "none4.csv")
        assert b5.run("pilot", **kw) == 0
        accepted = b5.read_jsonl(root / "accepted.jsonl")
        assert [r["id"] for r in accepted] == ["h2_r0740", "h3_r0740_a045_R1600"]
        assert q.calls["atom"] == 1
        # resume treats only the 28 other centres
        before = (q.calls["h2"], q.calls["h3"])
        assert b5.run("resume", **kw) == 0
        assert q.calls["h2"] - before[0] == 11 * 13 and q.calls["h3"] - before[1] == 17 * 19
        accepted = b5.read_jsonl(root / "accepted.jsonl")
        assert [r["id"] for r in accepted] == [e["id"] for e in ds.build_plan()]
        assert (root / "rejected.jsonl").read_text(encoding="utf-8") == ""
        summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
        assert summary["centres"]["accepted"] == 30
        assert summary["calls_completed_attempts"]["evaluations"] == 498
        assert summary["calls_completed_attempts"]["links"] == 486
        assert "forecast_other_28_s" in summary["timing"]
        # a third run does nothing
        before = (q.calls["h2"], q.calls["h3"])
        b5.run("resume", **kw)
        assert (q.calls["h2"], q.calls["h3"]) == before
        text = "\n".join(lines)
        assert "30 accepted, 0 rejected, 0 interrupted or pending" in text

    def test_resume_without_pilot_returns_2(self, tmp_path):
        code = b5.run("resume", root=tmp_path / "x", quantum=FakeQuantum(),
                      make_figure_file=False, out=lambda s: None)
        assert code == 2

    def test_mode_and_option_validation(self):
        with pytest.raises(ValueError):
            b5.run("other", quantum=FakeQuantum())
        with pytest.raises(ValueError):
            b5.run("resume", quantum=FakeQuantum(), sensitivity=True)

    def test_residual_statistics(self, tmp_path):
        recs = [{"id": "h2_a", "diagnostics": {"residual_force_sum_ev_ang": 1e-9}},
                {"id": "h2_b", "diagnostics": {"residual_force_sum_ev_ang": 5e-9}},
                {"id": "h2_c", "diagnostics": {"residual_force_sum_ev_ang": 3e-9}}]
        s = b5.residual_stats(recs, "residual_force_sum_ev_ang")
        assert s == {"count": 3, "median": 3e-9, "max": 5e-9, "id_max": "h2_b"}
        assert b5.residual_stats([], "residual_force_sum_ev_ang") is None


# ------------------------------------------------------------ real FCI (optional)
try:
    import pyscf  # noqa: F401
    HAVE_PYSCF = True
except ImportError:
    HAVE_PYSCF = False


@pytest.mark.skipif(not HAVE_PYSCF, reason="PySCF is not installed")
class TestWithPySCF:
    @pytest.fixture
    def quantum(self):
        from mlip import quantum as qm
        return qm

    def test_h2_pilot_energy_and_force_sum(self, quantum):
        e_h = quantum.h_atom_energy_ha(basis="sto-3g")
        ctx, _ = make_ctx(quantum)
        ctx.e_h_ha = e_h
        out = ds.process_centre(entry_by_id("h2_r0740"), ctx)
        assert out["decision"] == "accepted"
        assert out["record"]["energy_ev"] == pytest.approx(-5.554391844, abs=1e-6)
        F = np.asarray(out["forces_ev_ang"])
        assert abs(F[0, 0] + F[1, 0]) < 1e-5
        assert np.abs(F[:, 1:]).max() < 1e-5

    def test_h3_pilot_residuals_are_small(self, quantum):
        e_h = quantum.h_atom_energy_ha(basis="sto-3g")
        ctx, _ = make_ctx(quantum)
        ctx.e_h_ha = e_h
        out = ds.process_centre(entry_by_id("h3_r0740_a045_R1600"), ctx)
        assert out["decision"] == "accepted"
        d = out["record"]["diagnostics"]
        assert d["residual_force_sum_ev_ang"] < 1e-3 and d["residual_moment_ev"] < 1e-3
