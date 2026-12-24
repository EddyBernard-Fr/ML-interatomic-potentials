"""Tests for B.4: H3 spectrum, overlaps, geometries and decisions.

Run from the repository root, in the environment that has PySCF:

    python -m pytest -q tests/test_quantum_h3.py

Sections:

* geometry, lists of points, flags, CSV helpers and the record logic of
  ``experiments/b4_h3.py``: they use a stub in place of PySCF and run anywhere;
* ``mlip.quantum.h3_fci_spectrum`` and ``h3_state_overlap``: skipped when PySCF is
  not installed.
"""

import csv
import math

import numpy as np
import pytest

from experiments import b4_h3 as b4

CE = b4.HARTREE_EV
R = 0.740


# =========================================================== geometry (no PySCF)
def test_geometry_axial_values_and_type():
    X = b4.geometry(R, 1.0, "axial")
    assert X.shape == (3, 3) and X.dtype == np.float64
    np.testing.assert_array_equal(X, [[-0.37, 0, 0], [0.37, 0, 0], [1.0, 0, 0]])
    d12, d13, d23 = b4.distances(X)
    assert d12 == pytest.approx(0.74) and d13 == pytest.approx(1.37)
    assert d23 == pytest.approx(0.63)       # the nearest neighbour at R = 1 A


def test_geometry_lateral_values():
    X = b4.geometry(R, 0.9, "lateral")
    np.testing.assert_array_equal(X[2], [0.0, 0.9, 0.0])
    d12, d13, d23 = b4.distances(X)
    assert d13 == pytest.approx(d23, rel=1e-15)
    assert d13 == pytest.approx(math.sqrt(0.9**2 + 0.37**2))


def test_r_triangle_and_equilateral():
    r_tri = b4.r_triangle(R)
    assert r_tri == pytest.approx(0.640859, abs=1e-6)
    assert r_tri == math.sqrt(3.0) / 2.0 * R            # not rounded
    d = b4.distances(b4.geometry(R, r_tri, "lateral"))
    assert max(d) - min(d) < 1e-15
    assert d[0] == R


@pytest.mark.parametrize("args", [
    (R, 1.0, "diagonal"), (R, 1.0, None), (R, 0.37, "axial"), (R, 0.2, "axial"),
    (R, 0.0, "lateral"), (R, -1.0, "lateral"), (R, float("nan"), "lateral"),
    (R, float("inf"), "axial"), (0.0, 1.0, "axial"), (-R, 1.0, "axial"),
    (R, True, "lateral"), (R, "1.0", "lateral"), (R, 1.0 + 0j, "lateral"),
])
def test_geometry_rejects_bad_input(args):
    with pytest.raises(ValueError):
        b4.geometry(*args)


def test_geometry_axial_accepts_just_above_half_r():
    assert b4.geometry(R, 0.37 + 1e-9, "axial")[2, 0] == pytest.approx(0.37 + 1e-9)


# ============================================================ lists (no PySCF)
def test_cut_sizes_and_total():
    axial, lateral = b4.build_cut("axial"), b4.build_cut("lateral")
    assert (len(axial), len(lateral)) == (21, 39)
    assert len(axial) - 1 + len(lateral) - 1 == 58          # neighbouring pairs
    assert len(axial) + len(lateral) == 60


@pytest.mark.parametrize("cut", ["axial", "lateral"])
def test_cuts_sorted_by_decreasing_R_with_unique_ids(cut):
    pts = b4.build_cut(cut)
    Rs = [p["R"] for p in pts]
    assert Rs == sorted(Rs, reverse=True)
    assert len(set(Rs)) == len(Rs)
    ids = [p["id"] for p in pts]
    assert len(set(ids)) == len(ids)
    assert all(p["cut"] == cut for p in pts)


def test_grid_values():
    assert len(b4.GRID_R) == 21
    assert b4.GRID_R[0] == 5.0 and b4.GRID_R[-1] == 1.0
    np.testing.assert_allclose(np.diff(b4.GRID_R), -0.2, atol=1e-12)
    axial = b4.build_cut("axial")
    assert [p["R"] for p in axial] == b4.GRID_R
    assert all(p["delta"] is None and p["source"] == "grid" for p in axial)
    assert all(p["R"] > R / 2 for p in axial)


def test_lateral_extra_and_delta_points():
    pts = b4.build_cut("lateral")
    by_src = {s: [p for p in pts if p["source"] == s] for s in ("grid", "extra", "delta")}
    assert [len(by_src[s]) for s in ("grid", "extra", "delta")] == [21, 3, 15]
    assert sorted(p["R"] for p in by_src["extra"]) == [0.75, 0.8, 0.9]
    deltas = sorted(p["delta"] for p in by_src["delta"])
    expected = sorted([0.0] + [s * d for d in (0.08, 0.04, 0.02, 0.01, 0.005, 0.001, 0.0001)
                               for s in (1, -1)])
    assert deltas == expected
    r_tri = b4.r_triangle(R)
    for p in by_src["delta"]:
        assert p["R"] == r_tri + p["delta"]
    zero = [p for p in by_src["delta"] if p["delta"] == 0.0]
    assert len(zero) == 1 and zero[0]["R"] == r_tri and zero[0]["id"] == "lat_d+0.0000"
    assert all(p["delta"] == p["R"] - r_tri for p in by_src["grid"] + by_src["extra"])


def test_delta_points_sit_between_075_and_072():
    ids = [p["id"] for p in b4.build_cut("lateral")]
    i = ids.index("lat_R0.7500")
    assert ids[i + 1] == "lat_d+0.0800" and ids[i - 1] == "lat_R0.8000"
    assert ids[-1] == "lat_d-0.0800"


def test_build_cut_rejects_unknown_cut():
    with pytest.raises(ValueError):
        b4.build_cut("diagonal")


def test_geometries_of_the_lists_are_valid():
    for cut in ("axial", "lateral"):
        for p in b4.build_cut(cut):
            d = b4.distances(b4.geometry(R, p["R"], cut))
            assert all(math.isfinite(x) and x > 0 for x in d)


# ============================================================ flags (no PySCF)
def test_point_flags_thresholds_are_inclusive():
    assert b4.point_flags(0.010, 0.5) == {"low_gap": True, "third_close": False}
    assert b4.point_flags(0.0100001, 0.010) == {"low_gap": False, "third_close": True}
    assert b4.point_flags(0.5, 0.5) == {"low_gap": False, "third_close": False}
    assert b4.TAU_E == 0.010 and b4.P_WEAK == 0.80


def test_link_decision_full_domain():
    d = b4.link_decision(False, False, False, False, p00=0.9, p01=0.1, sigma2_min=0.95)
    assert d == {"domain": "state_and_plane", "switch": False, "weak_link": False,
                 "weak_plane": False, "cause": ""}
    d = b4.link_decision(False, False, False, False, p00=0.1, p01=0.9, sigma2_min=0.5)
    assert (d["switch"], d["weak_link"], d["weak_plane"]) == (True, True, True)


def test_link_decision_strict_inequalities():
    d = b4.link_decision(False, False, False, False, p00=0.5, p01=0.5, sigma2_min=0.8)
    assert d["switch"] is False                    # P01 > P00 is strict
    d = b4.link_decision(False, False, False, False, p00=0.8, p01=0.0, sigma2_min=0.8)
    assert d["weak_link"] is False and d["weak_plane"] is False   # strict "< 0.80"
    d = b4.link_decision(False, False, False, False, p00=0.7999, p01=0.0, sigma2_min=0.7999)
    assert d["weak_link"] is True and d["weak_plane"] is True


def test_link_decision_low_gap_leaves_state_flags_undetermined():
    for low_x, low_y in [(True, False), (False, True), (True, True)]:
        d = b4.link_decision(low_x, low_y, False, False, p00=0.1, p01=0.9, sigma2_min=0.5)
        assert d["domain"] == "plane_only"
        assert d["switch"] is None and d["weak_link"] is None
        assert d["weak_plane"] is True               # the plane is still isolated
        assert "low_gap" in d["cause"]


def test_link_decision_third_close_keeps_raw_values_only():
    for tx, ty in [(True, False), (False, True)]:
        d = b4.link_decision(False, False, tx, ty, p00=0.1, p01=0.9, sigma2_min=0.5)
        assert d["domain"] == "raw_only"
        assert d["switch"] is None and d["weak_link"] is None and d["weak_plane"] is None
    d = b4.link_decision(True, False, True, False, 0.1, 0.9, 0.5)
    assert d["domain"] == "raw_only"                 # third_close takes priority


def test_a_pure_permutation_changes_the_state_flags_not_the_plane():
    d = b4.link_decision(False, False, False, False, p00=0.0, p01=1.0, sigma2_min=1.0)
    assert d["switch"] is True and d["weak_link"] is True and d["weak_plane"] is False


# ========================================================= CSV helpers (no PySCF)
def test_fmt():
    assert b4.fmt(None) == "" and b4.fmt(float("nan")) == "" and b4.fmt(float("inf")) == ""
    assert b4.fmt(True) == "true" and b4.fmt(False) == "false"
    assert b4.fmt(np.bool_(True)) == "true"
    assert b4.fmt(0.1) == "0.1" and float(b4.fmt(1 / 3)) == 1 / 3
    assert b4.fmt(3) == 3 and b4.fmt("a;b") == "a;b"


def test_write_csv_round_trip_and_empty_fields(tmp_path):
    path = tmp_path / "out" / "x.csv"
    rows = [{"a": 1.5, "b": None, "c": True}, {"a": float("nan"), "b": "t", "c": None}]
    b4.write_csv(rows, ["a", "b", "c", "d"], path)
    got = list(csv.DictReader(path.open(newline="")))
    assert got == [{"a": "1.5", "b": "", "c": "true", "d": ""},
                   {"a": "", "b": "t", "c": "", "d": ""}]


def test_csv_field_names_carry_units():
    for name in b4.POINT_FIELDS:
        if name.startswith(("e_", "w", "delta0", "delta1", "R_", "d1", "d2")):
            assert name.endswith(("_ha", "_ev", "_ang")), name
    assert {"id", "cut", "status", "reasons", "converged"} <= set(b4.POINT_FIELDS)
    assert {"id_x", "id_y", "p00", "p01", "p10", "p11", "sigma2_min", "domain"} <= set(
        b4.LINK_FIELDS)


def _b3_csv(path, rows):
    cols = ["basis", "r_ang", "is_r_star", "e_atom_ha", "e_fci_ha"]
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        w.writerows(rows)


def test_read_threshold_selects_the_right_row(tmp_path):
    path = tmp_path / "b3.csv"
    _b3_csv(path, [
        ["sto-3g", "0.74", "1", "-9.0", "-9.0"],            # is_r_star row: ignored
        ["cc-pvdz", "0.74", "0", "-8.0", "-8.0"],           # other basis: ignored
        ["sto-3g", "0.75", "0", "-7.0", "-7.0"],            # other distance: ignored
        ["sto-3g", "0.74", "0", "-0.4665818495572753", "-1.1372838344885023"],
    ])
    e_atom, e_fci, e_sep = b4.read_threshold(path)
    assert e_atom == -0.4665818495572753 and e_fci == -1.1372838344885023   # not rounded
    assert e_sep == e_atom + e_fci
    assert e_sep == pytest.approx(b4.E_SEP_DOC, abs=1e-12)


@pytest.mark.parametrize("rows", [
    [],
    [["sto-3g", "0.74", "1", "-1", "-1"]],
    [["sto-3g", "0.74", "0", "-1", "-1"], ["sto-3g", "0.74", "0", "-2", "-2"]],
])
def test_read_threshold_needs_exactly_one_row(tmp_path, rows):
    path = tmp_path / "b3.csv"
    _b3_csv(path, rows)
    with pytest.raises(SystemExit):
        b4.read_threshold(path)


# ================================================ record logic with a stub quantum
def _state(status="ok", cause="", energies=None, quartet=1, ortho=1e-15, s2=None):
    en = np.array(energies if energies is not None else
                  [-1.60, -1.55, -1.50, -1.40, -1.30, -1.20, -1.10, -1.00, -0.90])
    labels = ["doublet"] * 9
    labels[quartet] = "quartet"
    s2v = np.array([3.75 if k == quartet else 0.75 for k in range(9)]) if s2 is None else s2
    doublets = [k for k in range(9) if k != quartet]
    return {
        "status": status, "cause": cause, "energies_ha": en, "s2": s2v,
        "labels": labels, "doublet_idx": doublets, "quartet_idx": [quartet],
        "overlap_eigenvalues": np.array([0.2, 0.9, 1.9]), "ortho_err": ortho,
        "spin_dev_max": 0.0, "ci_orth_err": 1e-12, "converged": True,
    }


class _StubQuantum:
    def __init__(self, state=None, error=None):
        self.state, self.error = state, error

    def h3_fci_spectrum(self, X):
        if self.error is not None:
            raise self.error
        return self.state


PT = {"id": "lat_R0.9000", "cut": "lateral", "source": "extra", "R": 0.9, "delta": 0.9 - 0.64}
E_SEP = -1.65


def test_compute_point_ok_record():
    rec, st = b4.compute_point(PT, R, E_SEP, _StubQuantum(_state()))
    assert rec["status"] == "ok" and st is not None
    assert rec["e_d0_ha"] == -1.60 and rec["e_d1_ha"] == -1.50 and rec["e_d2_ha"] == -1.40
    assert rec["e_quartet_ha"] == -1.55
    assert rec["quartet_rank"] == 2 and rec["doublets_below_quartet"] == 1
    assert rec["w0_ev"] == pytest.approx(CE * (-1.60 - E_SEP), rel=1e-14)
    assert rec["w1_ev"] == pytest.approx(CE * (-1.50 - E_SEP), rel=1e-14)
    assert rec["delta01_ev"] == pytest.approx(CE * 0.10, rel=1e-12)
    assert rec["delta12_ev"] == pytest.approx(CE * 0.10, rel=1e-12)
    assert rec["s2_d0"] == 0.75 and rec["s2_quartet"] == 3.75
    assert rec["reasons"] == "" and rec["cause"] == ""
    assert rec["d12_ang"] == pytest.approx(R)
    assert len(rec["e_all_ha"].split(";")) == 9 and len(rec["s2_all"].split(";")) == 9


def test_compute_point_u0_is_the_lowest_doublet_whatever_the_quartet_rank():
    # the quartet is the lowest state: U0 is still the lowest doublet
    en = [-1.70, -1.60, -1.50, -1.40, -1.30, -1.20, -1.10, -1.00, -0.90]
    rec, _ = b4.compute_point(PT, R, E_SEP, _StubQuantum(_state(energies=en, quartet=0)))
    assert rec["e_d0_ha"] == -1.60 and rec["quartet_rank"] == 1
    assert rec["doublets_below_quartet"] == 0


def test_compute_point_flags_low_gap_and_third_close():
    en = [-1.60, -1.55, -1.5999, -1.5998, -1.30, -1.20, -1.10, -1.00, -0.90]
    rec, _ = b4.compute_point(PT, R, E_SEP, _StubQuantum(_state(energies=en)))
    assert rec["status"] == "ok"
    assert rec["delta01_ev"] < 0.010 and rec["delta12_ev"] < 0.010
    assert rec["reasons"].split(";") == ["low_gap", "third_close"]


def test_compute_point_equilateral_gap_control():
    pt = {"id": "lat_d+0.0000", "cut": "lateral", "source": "delta",
          "R": b4.r_triangle(R), "delta": 0.0}
    split = _state(energies=[-1.60, -1.55, -1.5999, -1.50, -1.30, -1.2, -1.1, -1.0, -0.9])
    rec, _ = b4.compute_point(pt, R, E_SEP, _StubQuantum(split))
    assert "control_failed:equilateral_gap" in rec["reasons"].split(";")
    degenerate = _state(energies=[-1.60, -1.55, -1.60, -1.50, -1.30, -1.2, -1.1, -1.0, -0.9])
    rec, _ = b4.compute_point(pt, R, E_SEP, _StubQuantum(degenerate))
    assert "control_failed:equilateral_gap" not in rec["reasons"].split(";")


def test_compute_point_records_an_exception_and_does_not_raise():
    rec, st = b4.compute_point(PT, R, E_SEP, _StubQuantum(error=ValueError("ill-conditioned AO overlap")))
    assert st is None and rec["status"] == "invalid"
    assert "ill-conditioned AO overlap" in rec["cause"] and "ValueError" in rec["cause"]
    assert rec["id"] == PT["id"] and rec["R_ang"] == PT["R"]
    assert math.isfinite(rec["d13_ang"])             # the distances stay available
    assert rec.get("w0_ev") is None


def test_compute_point_keeps_diagnostics_of_failed_states():
    for status, cause in [("invalid", "not_converged"), ("spin_unresolved", "spin_unresolved"),
                          ("invalid", "bad_spin_count")]:
        rec, st = b4.compute_point(PT, R, E_SEP, _StubQuantum(_state(status=status, cause=cause)))
        assert rec["status"] == status and rec["cause"] == cause and st is not None
        assert rec.get("w0_ev") is None and rec.get("e_d0_ha") is None
        assert rec["e_all_ha"] != "" and rec["ortho_err"] == 1e-15


def test_compute_point_rejects_bad_orthonormality():
    rec, _ = b4.compute_point(PT, R, E_SEP, _StubQuantum(_state(ortho=1e-6)))
    assert rec["status"] == "invalid" and rec["cause"] == "bad_orthonormality"
    assert rec.get("w0_ev") is None


class _StubOverlap:
    def __init__(self, P, s2min, error=None):
        self.P, self.s2min, self.error = np.array(P), s2min, error

    def h3_state_overlap(self, sx, sy):
        if self.error is not None:
            raise self.error
        return {"P": self.P, "O": np.sqrt(self.P), "sigma2_min": self.s2min,
                "T": np.eye(3), "ranks": (0, 1)}


def _ok_point(pid, R_, reasons="", d01=0.5, d12=0.5, delta=None):
    return {"id": pid, "status": "ok", "R_ang": R_, "delta_ang": delta, "reasons": reasons,
            "delta01_ev": d01, "delta12_ev": d12}


def test_make_link_full_domain_and_values():
    px, py = _ok_point("a", 1.0, delta=0.36), _ok_point("b", 0.9, delta=0.26)
    q = _StubOverlap([[0.1, 0.8], [0.8, 0.1]], 0.9)
    rec = b4.make_link(px, py, {}, {}, "lateral", q)
    assert (rec["p00"], rec["p01"], rec["p10"], rec["p11"]) == (0.1, 0.8, 0.8, 0.1)
    assert rec["domain"] == "state_and_plane"
    assert rec["switch"] is True and rec["weak_link"] is True and rec["weak_plane"] is False
    assert rec["reasons"] == "switch;weak_link" and rec["controls_ok"] is True
    assert rec["R_mid_ang"] == pytest.approx(0.95) and rec["delta_mid_ang"] == pytest.approx(0.31)


def test_make_link_low_gap_endpoint_leaves_flags_empty():
    px = _ok_point("a", 0.7, reasons="low_gap", d01=0.001)
    py = _ok_point("b", 0.6)
    rec = b4.make_link(px, py, {}, {}, "lateral", _StubOverlap([[0.0, 1.0], [1.0, 0.0]], 1.0))
    assert rec["domain"] == "plane_only"
    assert rec["switch"] is None and rec["weak_link"] is None and rec["weak_plane"] is False
    assert rec["reasons"] == "endpoint_low_gap" and rec["p00"] == 0.0     # raw value kept
    assert b4.fmt(rec["switch"]) == ""


def test_make_link_third_close_endpoint_is_raw_only():
    px, py = _ok_point("a", 0.7), _ok_point("b", 0.6, reasons="third_close", d12=0.001)
    rec = b4.make_link(px, py, {}, {}, "lateral", _StubOverlap([[0.9, 0.0], [0.0, 0.9]], 0.5))
    assert rec["domain"] == "raw_only" and rec["weak_plane"] is None
    assert rec["sigma2_min"] == 0.5 and "endpoint_third_close" in rec["reasons"]


def test_make_link_unavailable_when_an_endpoint_failed():
    px = _ok_point("a", 1.0)
    py = {"id": "b", "status": "invalid", "R_ang": 0.9, "delta_ang": None, "reasons": "",
          "cause": "not_converged"}
    rec = b4.make_link(px, py, {}, {}, "axial", _StubOverlap([[1, 0], [0, 1]], 1.0))
    assert rec["domain"] == "unavailable" and "b (invalid)" in rec["cause"]
    assert rec.get("p00") is None and rec.get("switch") is None


def test_make_link_records_overlap_errors_and_range_violations():
    px, py = _ok_point("a", 1.0), _ok_point("b", 0.9)
    rec = b4.make_link(px, py, {}, {}, "axial", _StubOverlap([[1, 0], [0, 1]], 1.0,
                                                           error=RuntimeError("boom")))
    assert rec["domain"] == "unavailable" and "boom" in rec["cause"]
    rec = b4.make_link(px, py, {}, {}, "axial", _StubOverlap([[1.1, 0], [0, 1]], 1.0))
    assert rec["controls_ok"] is False and "control_failed:overlap_range" in rec["reasons"]


# ============================================================ PySCF part
@pytest.fixture(scope="module")
def q():
    pytest.importorskip("pyscf")
    from mlip import quantum
    return quantum


def _spectrum(q, R_, cut="axial"):
    return q.h3_fci_spectrum(b4.geometry(R, R_, cut))


@pytest.fixture(scope="module")
def spectra(q):
    return {
        "ax5": _spectrum(q, 5.0),
        "ax15": _spectrum(q, 1.5),
        "ax10": _spectrum(q, 1.0),
        "ax098": _spectrum(q, 0.98 + 0.0),
        "lat_tri": _spectrum(q, b4.r_triangle(R), "lateral"),
        "lat09": _spectrum(q, 0.9, "lateral"),
    }


def test_new_names_are_public(q):
    assert {"h3_fci_spectrum", "h3_state_overlap"} <= set(q.__all__)
    assert {"h2_rhf", "h2_rhf_energy_and_forces", "h2_rhf_fci", "h_atom_energy_ha"} <= set(q.__all__)


# ---------------------------------------------------------------- inputs
@pytest.mark.parametrize("bad", [
    np.zeros((2, 3)), np.zeros((3, 2)), np.zeros(9), np.zeros((3, 3, 1)),
    np.zeros((3, 3), dtype=complex), np.zeros((3, 3), dtype=bool),
    np.array([[0, 0, 0], [0, 0, 1], [0, 0, np.nan]]),
    np.array([[0, 0, 0], [0, 0, 1], [0, 0, np.inf]]),
    np.array([[0, 0, 0], [0, 0, 0], [0, 0, 1]], dtype=float),     # nuclei 1 and 2 coincide
    np.array([[0, 0, 0], [0, 0, 1], [0, 0, 1]], dtype=float),     # nuclei 2 and 3 coincide
    np.array([[0, 0, 0], [0, 0, 1], [0, 0, 0]], dtype=float),     # nuclei 1 and 3 coincide
])
def test_h3_spectrum_rejects_bad_positions(q, bad):
    with pytest.raises(ValueError):
        q.h3_fci_spectrum(bad)


def test_h3_spectrum_accepts_integers_and_does_not_modify_input(q):
    X = np.array([[0, 0, 0], [1, 0, 0], [0, 2, 0]])
    before = X.copy()
    res = q.h3_fci_spectrum(X)
    np.testing.assert_array_equal(X, before)
    assert res["positions_ang"].dtype == np.float64 and res["status"] == "ok"
    assert res["positions_ang"] is not X


def test_h3_spectrum_rejects_an_ill_conditioned_overlap(q):
    X = np.array([[0.0, 0, 0], [1e-5, 0, 0], [2e-5, 0, 0]])
    with pytest.raises(ValueError, match="ill-conditioned"):
        q.h3_fci_spectrum(X)


# ------------------------------------------------------------ structure
def test_spectrum_structure(spectra):
    res = spectra["ax15"]
    assert res["status"] == "ok" and res["cause"] == "" and res["converged"] is True
    assert res["energies_ha"].shape == (9,) and np.all(np.isfinite(res["energies_ha"]))
    assert np.all(np.diff(res["energies_ha"]) >= -1e-12)          # ascending
    assert len(res["vectors"]) == 9
    for v in res["vectors"]:
        assert v.shape == (3, 3) and v.dtype == np.float64
    assert len(res["labels"]) == 9
    assert len(res["doublet_idx"]) == 8 and len(res["quartet_idx"]) == 1
    assert res["mol"].spin == 1 and res["mol"].charge == 0 and tuple(res["mol"].nelec) == (2, 1)
    assert res["C"].shape == (3, 3) and res["S"].shape == (3, 3)
    assert res["distances_ang"] == pytest.approx((0.74, 1.5 + 0.37, 1.5 - 0.37))


def test_spectrum_spin_values(spectra):
    for res in spectra.values():
        s2 = res["s2"]
        for k in res["doublet_idx"]:
            assert s2[k] == pytest.approx(0.75, abs=1e-7)
        for k in res["quartet_idx"]:
            assert s2[k] == pytest.approx(3.75, abs=1e-7)
        assert res["spin_dev_max"] < 1e-7
        assert sorted(res["doublet_idx"] + res["quartet_idx"]) == list(range(9))
        e = res["energies_ha"]
        d = res["doublet_idx"]
        assert [e[k] for k in d] == sorted(e[k] for k in d)       # D0 <= D1 <= ...


def test_loewdin_orbitals_are_orthonormal(spectra):
    for res in spectra.values():
        C, S = res["C"], res["S"]
        assert res["ortho_err"] < 1e-10
        np.testing.assert_allclose(C.T @ S @ C, np.eye(3), atol=1e-10)
        np.testing.assert_allclose(C, C.T, atol=1e-12)            # S^(-1/2) is symmetric
        assert res["overlap_eigenvalues"].min() > 1e-10


def test_ci_vectors_are_orthonormal(spectra):
    for res in spectra.values():
        flat = np.array([v.ravel() for v in res["vectors"]])
        np.testing.assert_allclose(flat @ flat.T, np.eye(9), atol=1e-6)
        assert res["ci_orth_err"] < 1e-6


def test_energies_include_the_nuclear_repulsion(spectra):
    # far from the compact region, U0 is of the order of E(H2) + E(H): not of an
    # electronic energy without V_NN (which would be several Eh lower or higher)
    assert -1.8 < spectra["ax5"]["energies_ha"][0] < -1.4


# ---------------------------------------------------------- physics
def test_fragmentation_threshold_at_5_angstrom(q, spectra):
    e_atom = q.h_atom_energy_ha()
    e_h2 = q.h2_rhf_fci(b4.geometry(R, 5.0, "axial")[:2])["e_fci_ha"]
    e_sep = e_atom + e_h2
    w0 = CE * (spectra["ax5"]["energies_ha"][spectra["ax5"]["doublet_idx"][0]] - e_sep)
    assert abs(w0) < 0.05                       # eV: H + H2 at 5 A, no equality imposed
    w0_near = CE * (spectra["ax15"]["energies_ha"][spectra["ax15"]["doublet_idx"][0]] - e_sep)
    assert abs(w0) < abs(w0_near)


def test_ground_state_is_a_doublet(spectra):
    for res in spectra.values():
        assert res["labels"][0] == "doublet"


def test_equilateral_triangle_has_degenerate_lowest_doublets(spectra):
    res = spectra["lat_tri"]
    d = res["doublet_idx"]
    e = res["energies_ha"]
    assert CE * (e[d[1]] - e[d[0]]) < 1e-7                  # eV
    assert CE * (e[d[2]] - e[d[1]]) > 0.1                   # the third doublet is far
    dist = res["distances_ang"]
    assert max(dist) - min(dist) < 1e-14


def test_axial_cut_has_no_degeneracy_at_1_angstrom(spectra):
    res = spectra["ax10"]
    d, e = res["doublet_idx"], res["energies_ha"]
    assert CE * (e[d[1]] - e[d[0]]) > 0.01


def test_quartet_energy_matches_a_pure_high_spin_determinant(q, spectra):
    # M_S = 3/2: the three orbitals carry one alpha electron each; the energy is
    # tr(gamma h) + (J - K) / 2 with gamma = S^-1, computed with NumPy
    for key in ("ax15", "lat09"):
        res = spectra[key]
        mol = res["mol"]
        h = mol.intor("int1e_kin") + mol.intor("int1e_nuc")
        eri = mol.intor("int2e")
        gamma = np.linalg.inv(res["S"])
        e = (np.einsum("mn,mn->", gamma, h)
             + 0.5 * (np.einsum("mn,ls,mnls->", gamma, gamma, eri)
                      - np.einsum("mn,ls,msln->", gamma, gamma, eri))
             + mol.energy_nuc())
        assert res["energies_ha"][res["quartet_idx"][0]] == pytest.approx(e, abs=1e-8)


def test_spectrum_is_invariant_under_rigid_motion_and_relabelling(q):
    X = b4.geometry(R, 0.9, "lateral")
    ref = q.h3_fci_spectrum(X)["energies_ha"]
    rng = np.random.default_rng(3)
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    moved = X @ Q.T + np.array([0.3, -1.2, 2.0])
    np.testing.assert_allclose(q.h3_fci_spectrum(moved)["energies_ha"], ref, atol=1e-8)
    np.testing.assert_allclose(q.h3_fci_spectrum(X[[2, 0, 1]])["energies_ha"], ref, atol=1e-8)


def test_spectrum_does_not_depend_on_the_orthonormal_basis(q, spectra):
    from pyscf import fci

    res = spectra["lat09"]
    rng = np.random.default_rng(5)
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    solver = fci.FCI(res["mol"], res["C"] @ Q, singlet=False)
    solver.nroots, solver.pspace_size, solver.davidson_only = 9, 9, False
    energies, _ = solver.kernel()
    np.testing.assert_allclose(np.sort(energies), res["energies_ha"], atol=1e-8)


# ----------------------------------------------------------- failure paths
class _Proxy:
    """Wraps the PySCF solver and alters what the code under test reads from it."""

    def __init__(self, real, converged=True, drop=0, nan=False, s2=None):
        object.__setattr__(self, "_real", real)
        object.__setattr__(self, "_opts", (converged, drop, nan, s2 or {}))
        object.__setattr__(self, "_calls", 0)

    def __getattr__(self, name):
        return getattr(self._real, name)

    def __setattr__(self, name, value):
        setattr(self._real, name, value)

    @property
    def converged(self):
        return self._opts[0]

    def kernel(self, *args, **kwargs):
        e, v = self._real.kernel(*args, **kwargs)
        e = np.array(e, dtype=float)
        if self._opts[2]:
            e[0] = np.nan
        if self._opts[1]:
            return e[: -self._opts[1]], list(v)[: -self._opts[1]]
        return e, list(v)

    def spin_square(self, v, norb, nelec):
        k = self._calls
        object.__setattr__(self, "_calls", k + 1)
        ss, mult = self._real.spin_square(v, norb, nelec)
        return self._opts[3].get(k, ss), mult


def _patched(q, monkeypatch, **opts):
    real_fci = q.fci.FCI
    monkeypatch.setattr(q.fci, "FCI", lambda *a, **k: _Proxy(real_fci(*a, **k), **opts))
    return q.h3_fci_spectrum(b4.geometry(R, 1.5, "axial"))


def test_not_converged_is_reported_with_diagnostics(q, monkeypatch):
    res = _patched(q, monkeypatch, converged=False)
    assert res["status"] == "invalid" and res["cause"] == "not_converged"
    assert res["converged"] is False and res["energies_ha"].shape == (9,)
    assert res["ortho_err"] < 1e-10


def test_incomplete_spectrum_is_reported(q, monkeypatch):
    res = _patched(q, monkeypatch, drop=1)
    assert res["status"] == "invalid" and res["cause"] == "incomplete_spectrum"
    assert res["energies_ha"].shape == (8,)


def test_non_finite_energy_is_reported(q, monkeypatch):
    res = _patched(q, monkeypatch, nan=True)
    assert res["status"] == "invalid" and res["cause"] == "non_finite"


def test_mixed_spin_is_reported_as_spin_unresolved(q, monkeypatch):
    res = _patched(q, monkeypatch, s2={3: 2.0})
    assert res["status"] == "spin_unresolved" and res["cause"] == "spin_unresolved"
    assert res["labels"][3] == "unresolved" and res["s2"][3] == 2.0
    assert len(res["doublet_idx"]) + len(res["quartet_idx"]) == 8      # the rest is kept
    assert res["spin_dev_max"] < 1e-7


def test_wrong_spin_count_is_reported(q, monkeypatch):
    res = _patched(q, monkeypatch, s2={k: 0.75 for k in range(9)})
    assert res["status"] == "invalid" and res["cause"] == "bad_spin_count"
    assert len(res["doublet_idx"]) == 9 and res["quartet_idx"] == []


# ------------------------------------------------------------- overlaps
def test_overlap_of_a_state_with_itself(q, spectra):
    res = spectra["ax10"]
    ov = q.h3_state_overlap(res, res)
    np.testing.assert_allclose(np.abs(np.diag(ov["O"])), [1.0, 1.0], atol=1e-6)
    np.testing.assert_allclose(ov["O"] - np.diag(np.diag(ov["O"])), 0.0, atol=1e-6)
    np.testing.assert_allclose(ov["P"], np.eye(2), atol=1e-6)
    assert ov["sigma2_min"] == pytest.approx(1.0, abs=1e-6)
    np.testing.assert_allclose(ov["T"], np.eye(3), atol=1e-10)
    assert ov["ranks"] == (0, 1)


def test_overlap_structure_and_ranges(q, spectra):
    ov = q.h3_state_overlap(spectra["ax10"], spectra["ax098"])
    assert ov["O"].shape == (2, 2) and ov["P"].shape == (2, 2) and ov["sigma"].shape == (2,)
    np.testing.assert_allclose(ov["P"], np.abs(ov["O"]) ** 2)
    assert np.all(ov["P"] >= 0) and np.all(ov["P"] <= 1 + 1e-8)
    assert 0.0 <= ov["sigma2_min"] <= 1 + 1e-8
    assert ov["sigma"][0] >= ov["sigma"][1]
    assert ov["sigma2_min"] == pytest.approx(ov["sigma"][1] ** 2)
    # the geometries are close: the states are the same up to a small rotation
    assert ov["P"][0, 0] > 0.9 and ov["P"][1, 1] > 0.9


def test_overlap_swapping_the_geometries_transposes_the_matrix(q, spectra):
    a, b = spectra["ax10"], spectra["ax098"]
    ab, ba = q.h3_state_overlap(a, b), q.h3_state_overlap(b, a)
    np.testing.assert_allclose(ab["O"], ba["O"].T, atol=1e-8)
    assert ab["sigma2_min"] == pytest.approx(ba["sigma2_min"], abs=1e-8)


def test_overlap_agrees_with_the_sum_over_minors(q, spectra):
    a, b = spectra["ax10"], spectra["ax098"]
    ov = q.h3_state_overlap(a, b)
    for i, ki in enumerate(ov["ranks"]):
        for j, kj in enumerate(ov["ranks"]):
            vx = a["vectors"][a["doublet_idx"][ki]]
            vy = b["vectors"][b["doublet_idx"][kj]]
            assert q._overlap_by_minors(vx, vy, ov["T"]) == pytest.approx(ov["O"][i, j], abs=1e-9)


def test_orbital_overlap_is_not_the_identity_between_displaced_geometries(q, spectra):
    ov = q.h3_state_overlap(spectra["ax10"], spectra["ax098"])
    assert np.max(np.abs(ov["T"] - np.eye(3))) > 1e-4        # a direct dot product would be wrong


def test_overlap_of_ranks_and_sign_independence(q, spectra):
    a, b = spectra["ax10"], spectra["ax098"]
    base = q.h3_state_overlap(a, b)
    # reversing the sign of an eigenvector changes the sign of O, not that of P
    flipped = dict(a)
    flipped["vectors"] = [-v if k == a["doublet_idx"][0] else v for k, v in enumerate(a["vectors"])]
    ov = q.h3_state_overlap(flipped, b)
    np.testing.assert_allclose(ov["O"][0], -base["O"][0], atol=1e-12)
    np.testing.assert_allclose(ov["P"], base["P"], atol=1e-12)
    assert ov["sigma2_min"] == pytest.approx(base["sigma2_min"], abs=1e-12)
    three = q.h3_state_overlap(a, b, ranks=(0, 1, 2))
    assert three["O"].shape == (3, 3)
    np.testing.assert_allclose(three["O"][:2, :2], base["O"], atol=1e-12)
    single = q.h3_state_overlap(a, b, ranks=(0,))
    assert single["O"].shape == (1, 1) and single["O"][0, 0] == pytest.approx(base["O"][0, 0])


def test_permutation_of_two_states_changes_p_but_not_the_plane(q, spectra):
    a, b = spectra["ax10"], spectra["ax098"]
    straight = q.h3_state_overlap(a, b)
    d = list(b["doublet_idx"])
    swapped = dict(b)
    swapped["doublet_idx"] = [d[1], d[0]] + d[2:]
    crossed = q.h3_state_overlap(a, swapped)
    np.testing.assert_allclose(crossed["P"], straight["P"][:, ::-1], atol=1e-12)
    assert crossed["P"][0, 0] < 0.1 and crossed["P"][0, 1] > 0.9      # "switch"
    assert crossed["sigma2_min"] == pytest.approx(straight["sigma2_min"], abs=1e-12)


@pytest.mark.parametrize("ranks", [(), (0, 0), (-1, 0), (0, 8), (0, 1, 1)])
def test_overlap_rejects_bad_ranks(q, spectra, ranks):
    with pytest.raises(ValueError):
        q.h3_state_overlap(spectra["ax10"], spectra["ax098"], ranks=ranks)


def test_overlap_refuses_an_unusable_spectrum(q, spectra):
    bad = dict(spectra["ax10"], status="invalid", cause="not_converged")
    with pytest.raises(RuntimeError, match="not_converged"):
        q.h3_state_overlap(bad, spectra["ax098"])
    with pytest.raises(RuntimeError):
        q.h3_state_overlap(spectra["ax10"], bad)


# --------------------------------------------- the experiment with real PySCF
def test_compute_point_and_link_with_pyscf(q):
    e_sep = q.h_atom_energy_ha() + q.h2_rhf_fci(b4.geometry(R, 5.0, "axial")[:2])["e_fci_ha"]
    pts = {p["id"]: p for p in b4.build_cut("lateral")}
    r1, s1 = b4.compute_point(pts["lat_d+0.0400"], R, e_sep, q)
    r2, s2 = b4.compute_point(pts["lat_d+0.0200"], R, e_sep, q)
    assert r1["status"] == r2["status"] == "ok"
    assert r1["w0_ev"] == pytest.approx(CE * (r1["e_d0_ha"] - e_sep), rel=1e-14)
    assert r1["delta01_ev"] == pytest.approx(CE * (r1["e_d1_ha"] - r1["e_d0_ha"]), rel=1e-12)
    link = b4.make_link(r1, r2, s1, s2, "lateral", q)
    assert link["domain"] in {"state_and_plane", "plane_only", "raw_only"}
    for key in ("p00", "p01", "p10", "p11", "sigma2_min"):
        assert -1e-8 <= link[key] <= 1 + 1e-8
    assert link["controls_ok"] is True
    assert link["minors_err"] < 1e-9


def test_threshold_of_the_experiment_matches_quantum_constant(q):
    assert b4.HARTREE_EV == q.HARTREE_EV
