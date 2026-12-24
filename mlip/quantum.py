"""RHF energy, forces and FCI energy of H2, and the FCI spectrum of H3, with PySCF.

Within the mlip package, this module owns the PySCF dependency.
The Morse modules in part A can run independently.

Conventions
-----------
* Positions are in angstrom, one row per nucleus (N, 3).
* Total energies U include nuclear repulsion. The zero corresponds to N bare
  protons and N electrons infinitely far apart and at rest.
* Forces use eV/angstrom and the same length conversion as the PySCF input.
* CODATA 2022: a0 = 0.529 177 210 544 angstrom and
  Eh = 27.211 386 245 981 eV. PySCF uses its own internal constants, which may
  differ in the last digits.
"""

from __future__ import annotations

import math

import numpy as np
from pyscf import fci, gto, scf
from pyscf.lib import param

__all__ = [
    "BOHR_ANG",
    "HARTREE_EV",
    "h2_rhf",
    "h2_rhf_energy_and_forces",
    "h2_rhf_fci",
    "h3_fci_spectrum",
    "h3_state_overlap",
    "h_atom_energy_ha",
]

BOHR_ANG = 0.529177210544      # angstrom per bohr (CODATA 2022)
HARTREE_EV = 27.211386245981   # eV per hartree (CODATA 2022)

BASIS = "sto-3g"
CONV_TOL = 1e-10               # SCF energy threshold, in Eh
MAX_CYCLE = 50
FCI_CONV_TOL = 1e-10          # FCI convergence threshold, in Eh

# B.4 (H3, doublets and quartet in the sector M_S = 1/2)
H3_NSTATES = 9                 # dim H_{2,1} = C(3,2) * C(3,1)
H3_MIN_OVERLAP_EIGENVALUE = 1e-10   # smallest eigenvalue of the AO overlap accepted
H3_SPIN_TOL = 1e-7             # tolerance on <S^2> - S(S+1)
H3_S2_DOUBLET = 0.75           # S(S+1) for S = 1/2
H3_S2_QUARTET = 3.75           # S(S+1) for S = 3/2


def _check_positions(positions_ang):
    """Return ``(X, r)``: a float64 copy of shape (2, 3) and the distance in angstrom.

    Complex and boolean arrays are rejected before any conversion.
    """
    arr = np.asarray(positions_ang)
    if arr.dtype.kind not in "iuf":  # signed / unsigned integer or real float
        raise ValueError(
            f"positions must contain real integers or floats, got dtype {arr.dtype}"
        )
    if arr.shape != (2, 3):
        raise ValueError(f"positions must have shape (2, 3), got {arr.shape}")
    X = np.array(arr, dtype=np.float64, copy=True)
    if not np.all(np.isfinite(X)):
        raise ValueError("positions must contain only finite values")
    r = math.dist(X[0], X[1])
    if not math.isfinite(r):
        raise ValueError("the internuclear distance must be finite")
    if r == 0.0:
        raise ValueError("the two nuclei coincide: the distance is zero")
    return X, r


def _check_basis(basis):
    """Return ``basis`` if it is a non-empty string, else raise ``ValueError``."""
    if not isinstance(basis, str) or not basis.strip():
        raise ValueError(f"basis must be a non-empty string, got {basis!r}")
    return basis


def _solve_h2_rhf(positions_ang, *, basis=BASIS):
    """Validate the geometry once and return (converged mf, input distance in Å).

    ``basis`` is the atomic basis passed to PySCF (default ``BASIS``, STO-3G).
    """
    basis = _check_basis(basis)
    X, r = _check_positions(positions_ang)
    mol = gto.M(
        atom=[("H", tuple(float(v) for v in X[0])), ("H", tuple(float(v) for v in X[1]))],
        unit="Angstrom",
        basis=basis,
        charge=0,
        spin=0,
        verbose=0,
    )
    mf = scf.RHF(mol)
    mf.conv_tol = CONV_TOL
    mf.max_cycle = MAX_CYCLE
    mf.kernel()
    # mf.e_tot may hold a value even if the SCF failed: always check the status.
    if not bool(mf.converged):
        raise RuntimeError(f"H2 RHF/{basis} did not converge at r = {r:.6f} angstrom")
    if not np.isfinite(mf.e_tot):
        raise RuntimeError(
            f"H2 RHF/{basis} gave a non-finite energy at r = {r:.6f} angstrom"
        )
    return mf, r


def h2_rhf(positions_ang):
    """RHF/STO-3G energy of H2 for two nuclei given in angstrom.

    Parameters
    ----------
    positions_ang : array_like of shape (2, 3)
        Real (integer or float) Cartesian coordinates in angstrom, one row per
        nucleus. The input is not modified (a float64 copy is used).

    Returns
    -------
    dict
        ``r_ang``      distance ``||X[1] - X[0]||`` in angstrom;
        ``e_el_ha``    electronic energy ``E_el`` in Eh (``mf.energy_elec()[0]``);
        ``e_nn_ha``    nuclear repulsion ``V_NN`` in Eh (``mol.energy_nuc()``);
        ``e_tot_ha``   total energy ``U`` in Eh (``mf.e_tot``, which already
                       includes ``V_NN``);
        ``e_tot_ev``   ``U`` in eV;
        ``converged``  SCF status (always True on return).

    Raises
    ------
    ValueError
        If the shape is not (2, 3), the dtype is not a real number type
        (complex and boolean arrays are rejected), a coordinate or the distance
        is non-finite, or the two nuclei coincide.
    RuntimeError
        If the SCF does not converge or an energy is not finite; the message
        states the distance.
    """
    mf, r = _solve_h2_rhf(positions_ang)
    return _energy_record(mf, r)


def h2_rhf_energy_and_forces(positions_ang):
    """RHF/STO-3G energy (eV) and nuclear forces (eV/angstrom) of H2, from one SCF.

    The energy is ``mf.e_tot`` and the gradient comes from the same converged
    object: ``mf.nuc_grad_method().kernel()``, in Eh/bohr, which already
    includes the derivative of the nuclear repulsion. With ``b_P`` the number of
    angstrom per bohr used by PySCF (``pyscf.lib.param.BOHR``) and ``C_E`` =
    ``HARTREE_EV``, a position ``X`` in angstrom corresponds to ``X / b_P`` bohr
    and the forces are ``F = -(C_E / b_P) * G``. The CODATA constant
    ``BOHR_ANG`` is kept for independent checks and is not used here.

    Parameters
    ----------
    positions_ang : array_like of shape (2, 3)
        Same input rules as :func:`h2_rhf`. The input is not modified.

    Returns
    -------
    energy_ev : float
        Total energy ``U`` in eV (``mf.e_tot * HARTREE_EV``, not rounded).
    forces_ev_ang : numpy.ndarray of shape (2, 3), dtype float64
        Forces in eV/angstrom, one row per nucleus, in the order of the input.
        ``F1 = -p n`` and ``F2 = +p n`` with ``n = (R2 - R1) / r``.

    Raises
    ------
    ValueError
        As in :func:`h2_rhf`.
    RuntimeError
        If the SCF does not converge, if the gradient is not a real array of
        shape (2, 3), or if the energy, the gradient or the forces are not finite;
        the message states the distance.
    """
    mf, r = _solve_h2_rhf(positions_ang)
    energy_ev = float(mf.e_tot) * HARTREE_EV
    if not math.isfinite(energy_ev):
        raise RuntimeError(f"H2 RHF gave a non-finite energy at r = {r:.6f} angstrom")

    # Inspect before casting so a complex gradient cannot lose its imaginary part.
    raw = np.asarray(mf.nuc_grad_method().kernel())
    if raw.shape != (2, 3):
        raise RuntimeError(
            f"unexpected gradient shape {raw.shape} (expected (2, 3)) "
            f"at r = {r:.6f} angstrom"
        )
    if raw.dtype.kind not in "iuf":
        raise RuntimeError(f"unexpected gradient dtype {raw.dtype} at r = {r:.6f} angstrom")
    gradient_au = raw.astype(np.float64, copy=False)
    if not np.all(np.isfinite(gradient_au)):
        raise RuntimeError(f"H2 RHF gave a non-finite gradient at r = {r:.6f} angstrom")

    forces = -(HARTREE_EV / float(param.BOHR)) * gradient_au
    if not np.all(np.isfinite(forces)):
        raise RuntimeError(f"H2 RHF gave non-finite forces at r = {r:.6f} angstrom")
    return energy_ev, forces


def h_atom_energy_ha(basis=BASIS):
    """Energy of an isolated H atom (Eh) in the atomic basis ``basis``, with ROHF.

    The atom sits at the origin with ``charge=0`` and ``spin=1`` (one electron).
    The one-electron problem is solved directly by PySCF
    (``scf.ROHF(mol).kernel()``), with the SCF settings of B.1. By the variational
    principle the result is at least -1/2 Eh, the energy of the hydrogen atom
    with a fixed nucleus in the complete basis.

    Parameters
    ----------
    basis : str, default ``BASIS``
        PySCF basis name.

    Returns
    -------
    float
        Total energy in Eh.

    Raises
    ------
    ValueError
        If ``basis`` is not a non-empty string.
    RuntimeError
        If the SCF does not converge or the energy is not finite; the message
        states the basis and the method.
    """
    basis = _check_basis(basis)
    mol = gto.M(
        atom=[("H", (0.0, 0.0, 0.0))],
        unit="Angstrom",
        basis=basis,
        charge=0,
        spin=1,
        verbose=0,
    )
    mf = scf.ROHF(mol)
    mf.conv_tol = CONV_TOL
    mf.max_cycle = MAX_CYCLE
    mf.kernel()
    if not bool(mf.converged):
        raise RuntimeError(f"H atom ROHF/{basis} did not converge")
    energy = float(mf.e_tot)
    if not math.isfinite(energy):
        raise RuntimeError(f"H atom ROHF/{basis} gave a non-finite energy")
    return energy


def _solve_h2_rhf_fci(positions_ang, *, basis=BASIS):
    """One RHF calculation followed by a singlet FCI on the same orbitals.

    Returns a dict with the converged RHF object (``mf``), the FCI solver and
    its CI vector (``solver``, ``ci``), the FCI total energy in Eh including the
    nuclear repulsion (``e_fci``), the distance in angstrom (``r``) and the
    basis. Raises ``ValueError`` for invalid inputs and ``RuntimeError`` (stating
    the distance, the basis and the method) if RHF or FCI fails.
    """
    basis = _check_basis(basis)
    mf, r = _solve_h2_rhf(positions_ang, basis=basis)
    solver = fci.FCI(mf, singlet=True)
    solver.conv_tol = FCI_CONV_TOL
    solver.max_cycle = MAX_CYCLE
    solver.nroots = 1
    e_fci, ci = solver.kernel()
    if not bool(np.all(solver.converged)):
        raise RuntimeError(f"H2 FCI/{basis} did not converge at r = {r:.6f} angstrom")
    e_fci = float(e_fci)
    if not math.isfinite(e_fci):
        raise RuntimeError(
            f"H2 FCI/{basis} gave a non-finite energy at r = {r:.6f} angstrom"
        )
    return {"mf": mf, "solver": solver, "ci": ci, "e_fci": e_fci, "r": r, "basis": basis}


def _fci_record(state):
    """Build the result dict of :func:`h2_rhf_fci` from ``_solve_h2_rhf_fci``."""
    mf, solver, ci = state["mf"], state["solver"], state["ci"]
    r, basis = state["r"], state["basis"]
    norb = int(mf.mo_coeff.shape[1])
    nelec = mf.mol.nelec
    s2, _ = solver.spin_square(ci, norb, nelec)
    # This RHF/FCI pipeline uses real orbitals. Do not discard imaginary parts
    # or pass a malformed matrix to LAPACK, which reads only one triangle.
    context = f"H2 FCI/{basis} at r = {r:.6f} angstrom"
    raw = np.asarray(solver.make_rdm1(ci, norb, nelec))
    if raw.shape != (norb, norb) or raw.dtype.kind not in "iuf":
        raise RuntimeError(
            f"unexpected density matrix (shape {raw.shape}, dtype {raw.dtype}) for {context}"
        )
    gamma = raw.astype(np.float64, copy=False)
    if not np.all(np.isfinite(gamma)):
        raise RuntimeError(f"non-finite density matrix for {context}")
    asymmetry = float(np.max(np.abs(gamma - gamma.T)))
    if asymmetry > 1e-10:
        raise RuntimeError(
            f"density matrix asymmetry {asymmetry:.3e} exceeds 1e-10 for {context}"
        )
    try:
        occupations = np.linalg.eigvalsh(gamma)[::-1].copy()
    except np.linalg.LinAlgError as exc:
        raise RuntimeError(f"density matrix diagonalisation failed for {context}") from exc
    e_rhf = float(mf.e_tot)
    e_fci = float(state["e_fci"])
    record = {
        "basis": basis,
        "r_ang": r,
        "norb": norb,
        "e_rhf_ha": e_rhf,
        "e_fci_ha": e_fci,
        "e_corr_ha": e_fci - e_rhf,
        "s2": float(s2),
        "occupations": occupations,
        "trace_gamma": float(np.trace(gamma)),
        "rhf_converged": bool(mf.converged),
        "fci_converged": bool(np.all(solver.converged)),
    }
    numbers = [record[k] for k in ("e_rhf_ha", "e_fci_ha", "e_corr_ha", "s2", "trace_gamma")]
    if not (all(math.isfinite(v) for v in numbers) and np.all(np.isfinite(occupations))):
        raise RuntimeError(f"H2 FCI/{basis} gave non-finite results at r = {r:.6f} angstrom")
    return record


def h2_rhf_fci(positions_ang, *, basis=BASIS):
    """RHF and full-CI singlet energies of H2 for two nuclei given in angstrom.

    One RHF calculation, then ``fci.FCI(mf, singlet=True)`` with one root on the
    same orbitals. The FCI energy returned by PySCF already contains the nuclear
    repulsion, which is therefore not added again. All the orbitals of the basis
    are active, so the FCI is the exact solution of the problem projected in
    ``basis``.

    Parameters
    ----------
    positions_ang : array_like of shape (2, 3)
        Same input rules as :func:`h2_rhf`. The input is not modified.
    basis : str, default ``BASIS``
        PySCF basis name, used for both methods.

    Returns
    -------
    dict
        ``basis``          the basis name;
        ``r_ang``          distance in angstrom;
        ``norb``           number of molecular orbitals;
        ``e_rhf_ha``       RHF total energy in Eh (nuclear repulsion included);
        ``e_fci_ha``       FCI total energy in Eh (nuclear repulsion included);
        ``e_corr_ha``      ``e_fci_ha - e_rhf_ha`` (<= 0 up to numerical precision);
        ``s2``             ``<S^2>`` of the FCI state (expected 0);
        ``occupations``    natural occupations (eigenvalues of the spin-summed
                           one-electron density matrix), decreasing, float64 array;
        ``trace_gamma``    trace of that matrix (expected 2);
        ``rhf_converged``, ``fci_converged``  convergence statuses.

    Raises
    ------
    ValueError
        As in :func:`h2_rhf`, and if ``basis`` is not a non-empty string.
    RuntimeError
        If RHF or FCI fails, a value is non-finite, or the real density
        matrix is invalid or cannot be diagonalised. The message includes
        the distance, the basis and the method.
    """
    return _fci_record(_solve_h2_rhf_fci(positions_ang, basis=basis))


def _converged_rhf(positions_ang):
    """Return only the converged PySCF object, e.g. for integral checks."""
    mf, _ = _solve_h2_rhf(positions_ang)
    return mf


def _energy_record(mf, r):
    """Extract the energy fields from a converged state and its distance in Å."""
    # Read each energy separately to check the decomposition in the experiment.
    e_el = float(mf.energy_elec()[0])
    e_nn = float(mf.mol.energy_nuc())
    e_tot = float(mf.e_tot)
    e_ev = e_tot * HARTREE_EV
    if not all(math.isfinite(v) for v in (e_el, e_nn, e_tot, e_ev)):
        raise RuntimeError(f"H2 RHF gave a non-finite energy at r = {r:.6f} angstrom")
    return {
        "r_ang": r,
        "e_el_ha": e_el,
        "e_nn_ha": e_nn,
        "e_tot_ha": e_tot,
        "e_tot_ev": e_ev,
        "converged": bool(mf.converged),
    }


# ---------------------------------------------------------------- B.4: H3
def _check_positions3(positions_ang):
    """Return ``(X, (d12, d13, d23))`` for three nuclei, X float64 of shape (3, 3), in Å.

    Same rules as :func:`_check_positions` (complex and boolean arrays are
    rejected, coordinates must be finite) and the three nuclei must be pairwise
    distinct. The three distances are finite and positive.
    """
    arr = np.asarray(positions_ang)
    if arr.dtype.kind not in "iuf":
        raise ValueError(
            f"positions must contain real integers or floats, got dtype {arr.dtype}"
        )
    if arr.shape != (3, 3):
        raise ValueError(f"positions must have shape (3, 3), got {arr.shape}")
    X = np.array(arr, dtype=np.float64, copy=True)
    if not np.all(np.isfinite(X)):
        raise ValueError("positions must contain only finite values")
    d12, d13, d23 = math.dist(X[0], X[1]), math.dist(X[0], X[2]), math.dist(X[1], X[2])
    for name, d in (("1-2", d12), ("1-3", d13), ("2-3", d23)):
        if not math.isfinite(d):
            raise ValueError(f"the distance {name} must be finite")
        if d == 0.0:
            raise ValueError(f"nuclei {name} coincide: the distance is zero")
    return X, (d12, d13, d23)


def _spin_label(s2):
    """Return ``"doublet"``, ``"quartet"`` or ``"unresolved"`` from ``<S^2>``."""
    if abs(s2 - H3_S2_DOUBLET) < H3_SPIN_TOL:
        return "doublet"
    if abs(s2 - H3_S2_QUARTET) < H3_SPIN_TOL:
        return "quartet"
    return "unresolved"


def h3_fci_spectrum(positions_ang):
    """Complete FCI/STO-3G spectrum of neutral H3 in the sector ``M_S = 1/2``.

    Three H atoms (``charge=0``, ``spin=1``, so ``N_alpha = 2`` and ``N_beta = 1``),
    one STO-3G function each. The three orbitals are the Löwdin orbitals of the
    atomic overlap ``S``: ``C = S^(-1/2)``, so that ``C^T S C = I``. No ROHF
    calculation is needed: the full FCI spectrum does not depend on the choice of
    the orthonormal basis. The nine roots of the 9-dimensional space are computed
    with ``fci.FCI(mol, C, singlet=False)``.

    Parameters
    ----------
    positions_ang : array_like of shape (3, 3)
        Real Cartesian coordinates in angstrom, one row per nucleus. The input
        is not modified. The nuclei must be pairwise distinct.

    Returns
    -------
    dict
        ``positions_ang``   float64 copy, shape (3, 3);
        ``distances_ang``   ``(d12, d13, d23)``;
        ``mol``, ``C``, ``S``  the PySCF molecule, the Löwdin orbitals and the AO overlap;
        ``overlap_eigenvalues``  eigenvalues of ``S`` (ascending);
        ``ortho_err``       ``max abs(C^T S C - I)``;
        ``energies_ha``     the roots in Eh (nuclear repulsion included), ascending;
        ``vectors``         list of float64 CI arrays of shape (3, 3) (alpha strings x
                            beta strings), in the order of ``energies_ha``;
        ``s2``, ``multiplicity``  ``<S^2>`` and PySCF's multiplicity of each root;
        ``labels``          ``"doublet"``, ``"quartet"`` or ``"unresolved"`` per root,
                            with tolerance ``H3_SPIN_TOL`` on ``<S^2> - S(S+1)``;
        ``doublet_idx``     indices of the doublets, sorted by energy (D0, D1, ...);
        ``quartet_idx``     indices of the quartets;
        ``spin_dev_max``    largest ``abs(<S^2> - S(S+1))`` over the identified states;
        ``ci_orth_err``     ``max abs(<v_i|v_j> - delta_ij)`` over the CI vectors;
        ``converged``       True if every root converged;
        ``status``          ``"ok"``, ``"invalid"`` or ``"spin_unresolved"``;
        ``cause``           empty if ``status == "ok"``, otherwise the reason
                            (``not_converged``, ``incomplete_spectrum``,
                            ``non_finite``, ``bad_ci_vector``, ``spin_unresolved``,
                            ``bad_spin_count``).

    The status ``"ok"`` means: nine converged finite roots, every root identified as
    doublet or quartet, and exactly eight doublets and one quartet. The diagnostics
    that could be computed are kept for the other statuses.

    Raises
    ------
    ValueError
        If the shape is not (3, 3), the dtype is not real, a coordinate or a
        distance is non-finite, two nuclei coincide, or the AO overlap is
        non-finite or ill-conditioned (smallest eigenvalue at most
        ``H3_MIN_OVERLAP_EIGENVALUE``), or the returned energies are not a
        one-dimensional real array.
    """
    X, distances = _check_positions3(positions_ang)
    mol = gto.M(
        atom=[("H", tuple(float(v) for v in row)) for row in X],
        unit="Angstrom",
        basis=BASIS,
        charge=0,
        spin=1,
        symmetry=False,
        verbose=0,
    )
    S = mol.intor("int1e_ovlp")
    if not np.isfinite(S).all():
        raise ValueError("non-finite AO overlap")
    s, V = np.linalg.eigh(S)
    if not np.isfinite(s).all() or s.min() <= H3_MIN_OVERLAP_EIGENVALUE:
        raise ValueError("ill-conditioned AO overlap")
    C = (V * (1.0 / np.sqrt(s))) @ V.T
    norb = int(C.shape[1])
    nelec = mol.nelec
    ortho_err = float(np.max(np.abs(C.T @ S @ C - np.eye(norb))))

    solver = fci.FCI(mol, C, singlet=False)
    solver.nroots = H3_NSTATES
    solver.pspace_size = H3_NSTATES
    solver.davidson_only = False
    solver.conv_tol = FCI_CONV_TOL
    solver.max_cycle = MAX_CYCLE
    energies, vectors = solver.kernel()

    raw_energies = np.atleast_1d(np.asarray(energies))
    if raw_energies.ndim != 1 or raw_energies.dtype.kind not in "iuf":
        raise ValueError("expected a one-dimensional array of real FCI energies")
    energies = raw_energies.astype(np.float64, copy=True)
    if isinstance(vectors, np.ndarray) and vectors.ndim == 3:
        vectors = list(vectors)
    elif not isinstance(vectors, (list, tuple)):
        vectors = [vectors]
    flags = np.asarray(solver.converged)
    converged = bool(
        flags.dtype.kind == "b" and flags.shape in ((), (H3_NSTATES,)) and flags.all()
    )
    result = {
        "positions_ang": X,
        "distances_ang": distances,
        "mol": mol,
        "C": C,
        "S": S,
        "overlap_eigenvalues": s,
        "ortho_err": ortho_err,
        "energies_ha": energies,
        "vectors": [],
        "s2": np.full(energies.shape, np.nan),
        "multiplicity": np.full(energies.shape, np.nan),
        "labels": [],
        "doublet_idx": [],
        "quartet_idx": [],
        "spin_dev_max": float("nan"),
        "ci_orth_err": float("nan"),
        "converged": converged,
        "status": "invalid",
        "cause": "",
    }
    # The checks follow the order of the failure modes: each one keeps the
    # diagnostics already available.
    if energies.size != H3_NSTATES or len(vectors) != H3_NSTATES:
        result["cause"] = "incomplete_spectrum"
        return result
    if not converged:
        result["cause"] = "not_converged"
        return result
    if not np.all(np.isfinite(energies)):
        result["cause"] = "non_finite"
        return result
    # Always apply the same permutation to roots and vectors.
    perm = np.argsort(energies, kind="stable")
    result["energies_ha"] = energies[perm]
    vectors = [vectors[k] for k in perm]
    ci = []
    for v in vectors:
        raw = np.asarray(v)
        if raw.dtype.kind not in "iuf" or raw.size != 9:
            result["cause"] = "bad_ci_vector"
            return result
        arr = np.array(raw, dtype=np.float64, copy=True).reshape(3, 3)
        if not np.all(np.isfinite(arr)):
            result["cause"] = "non_finite"
            return result
        ci.append(arr)
    result["vectors"] = ci
    flat = np.array([c.ravel() for c in ci])
    result["ci_orth_err"] = float(np.max(np.abs(flat @ flat.T - np.eye(H3_NSTATES))))

    s2 = np.empty(H3_NSTATES)
    mult = np.empty(H3_NSTATES)
    for k, v in enumerate(ci):
        s2k, multk = solver.spin_square(v, norb, nelec)
        s2[k], mult[k] = float(s2k), float(multk)
    result["s2"], result["multiplicity"] = s2, mult
    if not (np.all(np.isfinite(s2)) and np.all(np.isfinite(mult))):
        result["cause"] = "non_finite"
        return result

    labels = [_spin_label(x) for x in s2]
    result["labels"] = labels
    order = range(H3_NSTATES)
    result["doublet_idx"] = [int(k) for k in order if labels[k] == "doublet"]
    result["quartet_idx"] = [int(k) for k in order if labels[k] == "quartet"]
    ident = [k for k in range(H3_NSTATES) if labels[k] != "unresolved"]
    targets = {"doublet": H3_S2_DOUBLET, "quartet": H3_S2_QUARTET}
    if ident:
        result["spin_dev_max"] = float(max(abs(s2[k] - targets[labels[k]]) for k in ident))
    if "unresolved" in labels:
        result["status"], result["cause"] = "spin_unresolved", "spin_unresolved"
        return result
    if len(result["doublet_idx"]) != 8 or len(result["quartet_idx"]) != 1:
        result["cause"] = "bad_spin_count"
        return result
    result["status"] = "ok"
    return result


def h3_state_overlap(state_x, state_y, ranks=(0, 1)):
    """Overlap matrix between the doublets of two neighbouring H3 geometries.

    ``state_x`` and ``state_y`` are results of :func:`h3_fci_spectrum` with
    ``status == "ok"``, computed in the same Cartesian frame (the atoms in the same
    order). ``ranks`` gives the ranks of the doublets, 0 for D0 (the lowest one), 1
    for D1, and so on; the same ranks are used at both geometries.

    The atomic functions move with the nuclei, so the orbitals of X and Y are not
    the same. The one-electron overlap of the orthonormal orbitals is
    ``T = C_X^T S_XY C_Y`` with ``S_XY = <chi(X) | chi(Y)>``. The overlap between two
    CI vectors is computed by ``fci.addons.overlap(v, w, 3, (2, 1), s=T)``, orbitals
    of X first, in the order of the CI vectors.

    Returns
    -------
    dict
        ``O``        ``O[i, j] = <Psi_i(X) | Psi_j(Y)>`` (signed);
        ``P``        ``O**2`` (independent of the sign of each eigenvector);
        ``sigma``    singular values of ``O`` (descending);
        ``sigma2_min``  the square of the smallest one: the worst overlap of the
                     subspace of Y with the subspace of X;
        ``T``        the orbital overlap matrix, shape (3, 3);
        ``ranks``    the ranks used.
        ``P`` is not renormalised: the sums of its rows can be below 1.

    Raises
    ------
    RuntimeError
        If one of the two spectra is not ``"ok"``.
    ValueError
        If ``ranks`` is empty or contains non-integers, booleans, duplicates
        or a rank outside 0..7.
    """
    for name, st in (("state_x", state_x), ("state_y", state_y)):
        if st.get("status") != "ok":
            raise RuntimeError(
                f"{name} is not usable (status {st.get('status')!r}, cause {st.get('cause')!r})"
            )
    try:
        ranks = tuple(ranks)
    except TypeError as exc:
        raise ValueError("ranks must be an iterable of integers") from exc
    if any(isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer))
           for k in ranks):
        raise ValueError(f"ranks must be distinct integers in 0..7, got {ranks}")
    ranks = tuple(int(k) for k in ranks)
    if not ranks or len(set(ranks)) != len(ranks) or min(ranks) < 0 or max(ranks) > 7:
        raise ValueError(f"ranks must be distinct integers in 0..7, got {ranks}")
    Sxy = gto.intor_cross("int1e_ovlp", state_x["mol"], state_y["mol"])
    T = state_x["C"].T @ Sxy @ state_y["C"]
    if not np.isfinite(T).all():
        raise RuntimeError("non-finite orbital overlap")
    vx = [state_x["vectors"][state_x["doublet_idx"][k]] for k in ranks]
    vy = [state_y["vectors"][state_y["doublet_idx"][k]] for k in ranks]
    O = np.array(
        [[float(fci.addons.overlap(v, w, 3, (2, 1), s=T)) for w in vy] for v in vx],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(O)):
        raise RuntimeError("non-finite overlap between the two CI spaces")
    sigma = np.linalg.svd(O, compute_uv=False)
    return {
        "O": O,
        "P": np.abs(O) ** 2,
        "sigma": sigma,
        "sigma2_min": float(sigma[-1] ** 2),
        "T": T,
        "ranks": ranks,
    }


def _overlap_by_minors(vx, vy, T):
    """Independent form of the CI overlap: sum of products of minors of ``T``.

    ``<I_a I_b; X | J_a J_b; Y> = det T[I_a, J_a] * det T[I_b, J_b]`` for the
    determinants of 2 alpha and 1 beta electrons in 3 orbitals. The strings come from
    ``pyscf.fci.cistring`` in the order of the CI arrays. Used to check
    ``fci.addons.overlap``.
    """
    from pyscf.fci import cistring

    def orbitals(strings):
        return [[i for i in range(3) if (int(t) >> i) & 1] for t in strings]

    alpha = orbitals(cistring.make_strings(range(3), 2))
    beta = orbitals(cistring.make_strings(range(3), 1))
    total = 0.0
    for ia, Ia in enumerate(alpha):
        for ja, Ja in enumerate(alpha):
            da = np.linalg.det(T[np.ix_(Ia, Ja)])
            for ib, Ib in enumerate(beta):
                for jb, Jb in enumerate(beta):
                    db = np.linalg.det(T[np.ix_(Ib, Jb)])
                    total += vx[ia, ib] * vy[ja, jb] * da * db
    return float(total)
