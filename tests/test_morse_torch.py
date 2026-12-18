"""Tests for the PyTorch Morse implementation (A.5).

The whole module is skipped when PyTorch is not installed, so the NumPy tests
of A.1 to A.4 keep running without it.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from mlip.morse import morse_energy_and_forces, morse_hessian  # noqa: E402
from mlip.morse_torch import (  # noqa: E402
    morse_energy_and_forces_torch,
    morse_energy_torch,
    morse_hessian_torch,
)
from mlip.vibrations import mass_weighted_hessian  # noqa: E402

# torch.func.hessian calls torch.jit.script internally, which recent PyTorch
# versions flag as deprecated. This comes from PyTorch itself, not from mlip.
pytestmark = pytest.mark.filterwarnings(
    "ignore:`torch.jit.script` is deprecated:FutureWarning"
)

A, R_EQ, D_E = 2.0, 0.75, 4.0
PARAMS = dict(D_e=D_E, a=A, r_e=R_EQ)
N_STAR = np.array([2.0, -3.0, 6.0]) / 7.0

R_C = R_EQ - np.log(3.0 / 2.0) / A
R_E = R_EQ
R_S = R_EQ + np.log(2.0) / A
DISTANCES = {"compressed": R_C, "equilibrium": R_E, "stretched": R_S}

# Bounds on |NumPy - PyTorch| (float64): rounding-level differences.
E_TOL = 1e-12   # eV
F_TOL = 1e-11   # eV / angstrom
H_TOL = 1e-10   # eV / angstrom^2

EXPECTED = {  # (E, F1, F2) from A.2
    "compressed": (-3.0, np.array([-24, 36, -72]) / 7, np.array([24, -36, 72]) / 7),
    "equilibrium": (-4.0, np.zeros(3), np.zeros(3)),
    "stretched": (-3.0, np.array([8, -12, 24]) / 7, np.array([-8, 12, -24]) / 7),
}
EXPECTED_EIGENVALUES = {
    "compressed": np.sort([0.0, 0.0, 0.0, -24.0 / R_C, -24.0 / R_C, 192.0]),
    "equilibrium": np.sort([0.0, 0.0, 0.0, 0.0, 0.0, 64.0]),
    "stretched": np.sort([0.0, 0.0, 0.0, 0.0, 8.0 / R_S, 8.0 / R_S]),
}


def geometry_np(r):
    """First nucleus at the origin, second at r * n_star."""
    return np.vstack([np.zeros(3), r * N_STAR])


def make_tensor(array, requires_grad=False, dtype=torch.float64):
    return torch.tensor(array, dtype=dtype, requires_grad=requires_grad)


def to_np(t):
    return t.detach().cpu().numpy()


def val(t):
    """Python float of a tensor, detached first (no requires_grad warning)."""
    return float(t.detach())


# ------------------------------------------------ energy and forces vs NumPy
@pytest.mark.parametrize("distance_name", list(DISTANCES))
def test_energy_and_forces_match_numpy(distance_name):
    pos = geometry_np(DISTANCES[distance_name])
    e_np, f_np = morse_energy_and_forces(pos, **PARAMS)
    X = make_tensor(pos, requires_grad=True)
    e, f = morse_energy_and_forces_torch(X, **PARAMS)
    assert abs(val(e) - e_np) < E_TOL
    assert np.max(np.abs(to_np(f) - f_np)) < F_TOL


@pytest.mark.parametrize("distance_name", list(DISTANCES))
def test_exact_values_of_the_reference_table(distance_name):
    e_exact, f1, f2 = EXPECTED[distance_name]
    X = make_tensor(geometry_np(DISTANCES[distance_name]), requires_grad=True)
    e, f = morse_energy_and_forces_torch(X, **PARAMS)
    assert abs(val(e) - e_exact) < E_TOL
    np.testing.assert_allclose(to_np(f)[0], f1, atol=F_TOL, rtol=0)
    np.testing.assert_allclose(to_np(f)[1], f2, atol=F_TOL, rtol=0)


@pytest.mark.parametrize("distance_name, projection", [("compressed", 12.0), ("equilibrium", 0.0), ("stretched", -4.0)])
def test_signed_projection_on_the_bond(distance_name, projection):
    X = make_tensor(geometry_np(DISTANCES[distance_name]), requires_grad=True)
    _, f = morse_energy_and_forces_torch(X, **PARAMS)
    n = make_tensor(N_STAR)
    assert abs(val(f[1] @ n) - projection) < F_TOL
    assert abs(val(f[0] @ n) + projection) < F_TOL


@pytest.mark.parametrize("distance_name", list(DISTANCES))
def test_net_force_and_torque_vanish(distance_name):
    pos = geometry_np(DISTANCES[distance_name])
    X = make_tensor(pos, requires_grad=True)
    _, f = morse_energy_and_forces_torch(X, **PARAMS)
    f_np = to_np(f)
    np.testing.assert_allclose(f_np.sum(axis=0), np.zeros(3), atol=F_TOL, rtol=0)
    np.testing.assert_allclose(np.cross(pos, f_np).sum(axis=0), np.zeros(3), atol=F_TOL, rtol=0)


# ------------------------------------------ the hand-written backward pass
def test_manual_reverse_mode_values_on_the_stretched_bond():
    X = make_tensor(geometry_np(R_S), requires_grad=True)
    d = X[1] - X[0]
    d.retain_grad()
    r = torch.linalg.vector_norm(d)
    r.retain_grad()
    u = torch.exp(-A * (r - R_EQ))
    u.retain_grad()
    E = D_E * u * (u - 2.0)
    E.retain_grad()
    E.backward()

    n = make_tensor(N_STAR)
    assert val(E.grad) == pytest.approx(1.0, abs=1e-15, rel=0)
    assert val(u) == pytest.approx(0.5, abs=1e-12, rel=0)
    assert val(u.grad) == pytest.approx(-4.0, abs=1e-12, rel=0)     # 2 D_e (u - 1)
    assert val(r.grad) == pytest.approx(4.0, abs=1e-12, rel=0)      # -a u u_bar
    np.testing.assert_allclose(to_np(d.grad), 4.0 * N_STAR, atol=1e-12, rtol=0)  # r_bar d / r
    grad = to_np(X.grad)
    np.testing.assert_allclose(grad[0], -4.0 * N_STAR, atol=1e-12, rtol=0)
    np.testing.assert_allclose(grad[1], 4.0 * N_STAR, atol=1e-12, rtol=0)
    assert val((-X.grad[1]) @ n) == pytest.approx(-4.0, abs=1e-12, rel=0)  # F2 . n


# --------------------------------------------------- A.3 symmetry (torch)
SWAP = np.array([[0.0, 1.0], [1.0, 0.0]])
Q_COMP = np.array([[1.0, -2.0, 2.0], [2.0, 2.0, 1.0], [-2.0, 1.0, 2.0]]) / 3.0
T_VEC = np.array([1.0, -2.0, 0.5])


@pytest.mark.parametrize("distance_name", list(DISTANCES))
def test_energy_invariance_and_force_equivariance(distance_name):
    pos = geometry_np(DISTANCES[distance_name])
    P, Q, t = SWAP, Q_COMP, T_VEC
    Y = P @ pos @ Q.T + np.outer(np.ones(2), t)
    e, f = morse_energy_and_forces_torch(make_tensor(pos, True), **PARAMS)
    e2, f2 = morse_energy_and_forces_torch(make_tensor(Y, True), **PARAMS)
    assert abs(val(e2) - val(e)) < E_TOL
    assert np.max(np.abs(to_np(f2) - P @ to_np(f) @ Q.T)) < F_TOL


# ---------------------------------------------------------------- Hessian
@pytest.mark.parametrize("distance_name", list(DISTANCES))
def test_hessian_matches_numpy(distance_name):
    pos = geometry_np(DISTANCES[distance_name])
    H = morse_hessian_torch(make_tensor(pos), **PARAMS)
    assert H.shape == (6, 6) and H.dtype == torch.float64
    assert np.max(np.abs(to_np(H) - morse_hessian(pos, **PARAMS))) < H_TOL


@pytest.mark.parametrize("distance_name", list(DISTANCES))
def test_hessian_is_symmetric_and_has_the_expected_spectrum(distance_name):
    H = to_np(morse_hessian_torch(make_tensor(geometry_np(DISTANCES[distance_name])), **PARAMS))
    np.testing.assert_allclose(H, H.T, atol=H_TOL, rtol=0)
    np.testing.assert_allclose(
        np.linalg.eigvalsh(0.5 * (H + H.T)), EXPECTED_EIGENVALUES[distance_name], atol=H_TOL, rtol=0
    )


def test_hessian_index_order_matches_the_cartesian_convention():
    # H[3 i + alpha, 3 j + beta] = d2E / dX[i, alpha] dX[j, beta]: check against
    # a Hessian built by differentiating the energy twice by hand.
    pos = geometry_np(R_S)
    X = make_tensor(pos, requires_grad=True)
    E = morse_energy_torch(X, **PARAMS)
    (g,) = torch.autograd.grad(E, X, create_graph=True)
    H4 = torch.empty(2, 3, 2, 3, dtype=torch.float64)
    for i in range(2):
        for alpha in range(3):
            (row,) = torch.autograd.grad(g[i, alpha], X, retain_graph=True)
            H4[i, alpha] = row
    H = morse_hessian_torch(make_tensor(pos), **PARAMS)
    for i in range(2):
        for alpha in range(3):
            for j in range(2):
                for beta in range(3):
                    assert abs(val(H[3 * i + alpha, 3 * j + beta]) - val(H4[i, alpha, j, beta])) < H_TOL


@pytest.mark.parametrize("distance_name", list(DISTANCES))
def test_jacobian_of_the_forces_is_minus_the_hessian(distance_name):
    pos = geometry_np(DISTANCES[distance_name])
    X = make_tensor(pos, requires_grad=True)
    _, f = morse_energy_and_forces_torch(X, create_graph=True, **PARAMS)
    flat = f.reshape(-1)
    rows = []
    for k in range(6):
        (g,) = torch.autograd.grad(flat[k], X, retain_graph=True)
        rows.append(to_np(g).reshape(6))
    jacobian = np.array(rows)
    H = to_np(morse_hessian_torch(make_tensor(pos), **PARAMS))
    assert np.max(np.abs(jacobian + H)) < H_TOL


def test_hd_stretching_eigenvalue_from_the_torch_hessian():
    H = morse_hessian_torch(make_tensor(geometry_np(R_E)), **PARAMS).detach().cpu().numpy()
    D = mass_weighted_hessian(H, [1.0, 2.0])
    values = np.linalg.eigvalsh(D)
    assert np.sum(np.abs(values) < 1e-10) == 5
    assert values[-1] == pytest.approx(48.0, abs=1e-10, rel=0)


# ---------------------------------------------------- create_graph semantics
def test_scalar_example_of_the_course():
    s = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    g = s**4 / 4
    (dg,) = torch.autograd.grad(g, s, create_graph=True)
    (d2g,) = torch.autograd.grad(dg, s)
    assert (val(g), val(dg), val(d2g)) == (4.0, 8.0, 12.0)
    assert s.grad is None  # autograd.grad does not accumulate


def test_without_create_graph_forces_cannot_be_differentiated_again():
    X = make_tensor(geometry_np(R_S), requires_grad=True)
    e, f = morse_energy_and_forces_torch(X, **PARAMS)
    assert not f.requires_grad and not e.requires_grad
    with pytest.raises(RuntimeError):
        torch.autograd.grad(f.sum(), X)


def test_with_create_graph_forces_and_energy_keep_their_graph():
    X = make_tensor(geometry_np(R_S), requires_grad=True)
    e, f = morse_energy_and_forces_torch(X, create_graph=True, **PARAMS)
    assert f.requires_grad and e.requires_grad


# ------------------------------------- graph preservation and D_e gradient
def test_energy_is_attached_to_the_graph_of_X():
    X = make_tensor(geometry_np(R_S), requires_grad=True)
    E = morse_energy_torch(X, **PARAMS)
    assert E.ndim == 0 and E.requires_grad and E.grad_fn is not None
    E.backward()
    _, f = morse_energy_and_forces_torch(make_tensor(geometry_np(R_S), True), **PARAMS)
    np.testing.assert_allclose(to_np(X.grad), -to_np(f), atol=F_TOL, rtol=0)


def test_energy_derivative_with_respect_to_a_tensor_D_e():
    D = torch.tensor(3.0, dtype=torch.float64, requires_grad=True)
    X = make_tensor(geometry_np(R_S))
    E = morse_energy_torch(X, D_e=D, a=A, r_e=R_EQ)
    assert E.requires_grad
    (dE,) = torch.autograd.grad(E, D)
    assert val(dE) == pytest.approx(-0.75, abs=1e-12, rel=0)   # u (u - 2) with u = 1/2


def test_D_e_may_be_a_plain_number_or_a_scalar_tensor():
    X = make_tensor(geometry_np(R_S))
    e_float = morse_energy_torch(X, D_e=3.0, a=A, r_e=R_EQ)
    e_tensor = morse_energy_torch(X, D_e=torch.tensor(3.0, dtype=torch.float64), a=A, r_e=R_EQ)
    assert val(e_float) == pytest.approx(val(e_tensor), abs=1e-15, rel=0)


# ------------------------------------------- learning one parameter (page 3)
P_TARGET = -4.0   # eV / angstrom
S_F = 1.0         # eV / angstrom


def projected_force_and_loss(distance, D_value):
    D = torch.tensor(D_value, dtype=torch.float64, requires_grad=True)
    X = make_tensor(geometry_np(distance), requires_grad=True)
    _, f = morse_energy_and_forces_torch(X, D_e=D, a=A, r_e=R_EQ, create_graph=True)
    p = f[1] @ make_tensor(N_STAR)
    loss = 0.5 * ((p - P_TARGET) / S_F) ** 2
    return D, p, loss


def test_loss_derivative_with_respect_to_D_e_on_the_stretched_bond():
    D, p, loss = projected_force_and_loss(R_S, 3.0)
    assert val(p) == pytest.approx(-3.0, abs=1e-12, rel=0)
    assert val(loss) == pytest.approx(0.5, abs=1e-12, rel=0)
    (dL,) = torch.autograd.grad(loss, D)
    assert val(dL) == pytest.approx(-1.0, abs=1e-12, rel=0)          # eV^-1
    assert 3.0 - 0.1 * val(dL) == pytest.approx(3.1, abs=1e-12, rel=0)  # eta = 0.1 eV^2
    assert D.grad is None


@pytest.mark.parametrize(
    "distance_name, dp_dD",
    [("compressed", 3.0), ("equilibrium", 0.0), ("stretched", -1.0)],
)
def test_force_sensitivity_to_the_parameter(distance_name, dp_dD):
    # p(D_e) = 2 D_e a u (u - 1), so dp/dD_e = 2 a u (u - 1): 3, 0 and -a/2.
    D, p, _ = projected_force_and_loss(DISTANCES[distance_name], 3.0)
    (dp,) = torch.autograd.grad(p, D)
    assert val(dp) == pytest.approx(dp_dD, abs=1e-12, rel=0)


@pytest.mark.parametrize("D_value", [2.0, 3.0, 4.0])
def test_at_equilibrium_the_projected_force_does_not_depend_on_D_e(D_value):
    _, p, _ = projected_force_and_loss(R_E, D_value)
    assert val(p) == pytest.approx(0.0, abs=1e-12, rel=0)


def test_curvature_and_parameter_sensitivity_are_different_quantities():
    # At r_s the longitudinal curvature vanishes but dp/dD_e = -a/2 does not;
    # at r_e the curvature is 2 k = 64 but the sensitivity is zero.
    H_s = to_np(morse_hessian_torch(make_tensor(geometry_np(R_S)), **PARAMS))
    H_e = to_np(morse_hessian_torch(make_tensor(geometry_np(R_E)), **PARAMS))
    longitudinal = np.concatenate([-N_STAR, N_STAR])
    assert abs(longitudinal @ H_s @ longitudinal) < H_TOL
    assert longitudinal @ H_e @ longitudinal == pytest.approx(128.0, abs=H_TOL, rel=0)  # 64 * ||b||^2, ||b||^2 = 2
    D, p, _ = projected_force_and_loss(R_S, 3.0)
    (dp,) = torch.autograd.grad(p, D)
    assert abs(val(dp)) > 0.5


# ------------------------------------------------------------- interface
def test_float32_tensors_are_accepted_and_keep_their_dtype():
    X = make_tensor(geometry_np(R_S), requires_grad=True, dtype=torch.float32)
    e, f = morse_energy_and_forces_torch(X, **PARAMS)
    assert e.dtype == torch.float32 and f.dtype == torch.float32
    assert abs(val(e) + 3.0) < 1e-5


def test_inputs_are_not_modified_and_no_gradient_is_accumulated():
    pos = geometry_np(R_S)
    X = make_tensor(pos, requires_grad=True)
    D = torch.tensor(3.0, dtype=torch.float64, requires_grad=True)
    morse_energy_and_forces_torch(X, D_e=D, a=A, r_e=R_EQ, create_graph=True)
    morse_hessian_torch(X, D_e=D, a=A, r_e=R_EQ)
    np.testing.assert_array_equal(to_np(X), pos)
    assert X.requires_grad and X.grad is None
    assert val(D) == 3.0 and D.requires_grad and D.grad is None


FUNCTIONS = [morse_energy_torch, morse_energy_and_forces_torch, morse_hessian_torch]
FUNCTION_IDS = ["energy", "energy_and_forces", "hessian"]


def call(func, X, **overrides):
    return func(X, **{**PARAMS, **overrides})


@pytest.mark.parametrize("func", FUNCTIONS, ids=FUNCTION_IDS)
class TestInvalidInputs:
    @pytest.mark.parametrize("bad", [geometry_np(R_S), geometry_np(R_S).tolist()], ids=["numpy", "list"])
    def test_not_a_tensor(self, func, bad):
        with pytest.raises(ValueError):
            call(func, bad)

    @pytest.mark.parametrize("shape", [(3, 2), (6,), (2, 2), (1, 2, 3)])
    def test_wrong_shape(self, func, shape):
        with pytest.raises(ValueError):
            call(func, torch.ones(shape, dtype=torch.float64, requires_grad=True))

    @pytest.mark.parametrize(
        "dtype", [torch.int64, torch.bool, torch.complex128], ids=["int", "bool", "complex"]
    )
    def test_unsupported_dtype(self, func, dtype):
        X = torch.tensor(geometry_np(R_S)).to(dtype)
        with pytest.raises(ValueError):
            call(func, X)

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
    def test_non_finite_coordinate(self, func, bad):
        pos = geometry_np(R_S)
        pos[1, 2] = bad
        with pytest.raises(ValueError):
            call(func, make_tensor(pos, requires_grad=True))

    def test_coincident_nuclei(self, func):
        with pytest.raises(ValueError, match="coincide"):
            call(func, make_tensor(np.ones((2, 3)), requires_grad=True))

    @pytest.mark.parametrize("name", ["D_e", "a", "r_e"])
    @pytest.mark.parametrize("bad", [-1.0, 0.0, float("nan"), float("inf"), True, 1j, "1.0"])
    def test_invalid_number_parameter(self, func, name, bad):
        X = make_tensor(geometry_np(R_S), requires_grad=True)
        with pytest.raises(ValueError):
            call(func, X, **{name: bad})

    @pytest.mark.parametrize(
        "bad",
        [
            torch.tensor(-1.0, dtype=torch.float64),
            torch.tensor(float("nan"), dtype=torch.float64),
            torch.tensor([3.0, 3.0], dtype=torch.float64),
            torch.tensor(3, dtype=torch.int64),
        ],
        ids=["negative", "nan", "not_scalar", "int"],
    )
    def test_invalid_tensor_D_e(self, func, bad):
        X = make_tensor(geometry_np(R_S), requires_grad=True)
        with pytest.raises(ValueError):
            call(func, X, D_e=bad)


def test_forces_require_a_tensor_with_requires_grad():
    with pytest.raises(ValueError, match="requires_grad"):
        morse_energy_and_forces_torch(make_tensor(geometry_np(R_S)), **PARAMS)


def test_create_graph_must_be_a_bool():
    X = make_tensor(geometry_np(R_S), requires_grad=True)
    with pytest.raises(ValueError):
        morse_energy_and_forces_torch(X, create_graph=1, **PARAMS)
