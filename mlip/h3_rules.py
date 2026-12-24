"""Decision rules shared by B.4 and B.5 for the two lowest doublets of H3.

The rules do not depend on PySCF: they take numbers and return decisions.

* ``point_flags``: point-level motifs ``low_gap`` and ``third_close`` (page 7 of B.4).
* ``link_decision``: the domain of validity of the overlap diagnostics between two
  neighbouring geometries and the flags ``switch``, ``weak_link``, ``weak_plane``.

Thresholds: ``TAU_E`` (eV) for the gaps, ``P_WEAK`` for ``P00`` and ``sigma_min^2``.
"""

from __future__ import annotations

__all__ = ["P_WEAK", "TAU_E", "link_decision", "point_flags"]

TAU_E = 0.010   # eV, threshold on the gaps (low_gap, third_close)
P_WEAK = 0.80   # threshold on P00 and sigma_min^2


def point_flags(delta01_ev, delta12_ev, tau=TAU_E):
    """Point-level motifs: ``low_gap`` (Delta01 <= tau) and ``third_close`` (Delta12 <= tau)."""
    return {"low_gap": bool(delta01_ev <= tau), "third_close": bool(delta12_ev <= tau)}


def link_decision(low_x, low_y, third_x, third_y, p00, p01, sigma2_min, p_weak=P_WEAK):
    """Apply the decision table of page 7 of B.4 to one pair of neighbours.

    Returns a dict ``domain``, ``switch``, ``weak_link``, ``weak_plane`` (True, False
    or None when the diagnostic is not valid) and ``cause`` (why a flag is None).

    * a third doublet is close at one end (``third_close``): ``raw_only``, the raw
      values are kept and no flag is evaluated (the plane itself is ambiguous);
    * else Delta01 is small at one end: ``plane_only``, ``switch`` and ``weak_link``
      are left undetermined, ``weak_plane`` is evaluated (the plane is isolated);
    * else ``state_and_plane``: the three flags are evaluated.
    """
    if third_x or third_y:
        return {"domain": "raw_only", "switch": None, "weak_link": None, "weak_plane": None,
                "cause": "third_close at an endpoint: the plane of the two lowest doublets "
                         "is ambiguous, raw values only"}
    weak_plane = bool(sigma2_min < p_weak)
    if low_x or low_y:
        return {"domain": "plane_only", "switch": None, "weak_link": None,
                "weak_plane": weak_plane,
                "cause": "low_gap at an endpoint: switch and weak_link undetermined"}
    return {"domain": "state_and_plane", "switch": bool(p01 > p00),
            "weak_link": bool(p00 < p_weak), "weak_plane": weak_plane, "cause": ""}
