# Machine Learning Interatomic Potentials

## Morse potential (A.1)

Analytical Morse potential for a diatomic molecule, used as a reference to
check machine-learning interatomic potentials later in the project.


## Contents

- `mlip/morse.py`: `morse_energy`, `morse_radial_force` (A.1),
  `morse_energy_and_forces` (A.2) and `morse_hessian` (A.4).
- `tests/test_morse.py`: radial tests (A.1).
- `tests/test_morse_cartesian.py`: Cartesian energy and force tests (A.2).
- `tests/test_morse_symmetries.py`: invariance and equivariance tests (A.3).
- `mlip/vibrations.py`: `mass_weighted_hessian` (A.4).
- `tests/test_morse_hessian.py`, `tests/test_vibrations.py`: Hessian and vibration tests (A.4).
- `mlip/morse_torch.py`: Morse energy, forces and Hessian with PyTorch automatic differentiation (A.5).
- `tests/test_morse_torch.py`: PyTorch tests (A.5).
- `experiments/a6_precision.py`: AD versus finite differences in float32 and float64 (A.6); outputs in results/.


## Model

With `u(r) = exp(-a (r - r_e))`:

```
V(r) = D_e (1 - u)^2 - D_e = D_e u (u - 2)
f(r) = -V'(r) = 2 D_e a u (u - 1)
```

The NumPy reference implementation evaluates the radial force analytically.

## Units and conventions

| Quantity | Unit |
|---|---|
| Distance `r`, `r_e` | angstrom (Å) |
| Width parameter `a` | 1/Å |
| Energy `V`, well depth `D_e` | eV |
| Radial force `f` | eV/Å |

- **Origin of energies:** the zero is the dissociation limit, so
  `V(r) -> 0` as `r -> +infinity` and `V(r_e) = -D_e`. `D_e` is measured from
  the bottom of the well (not from the vibrational ground state).
- **Sign of the force:** `f` is the signed radial component. With
  `n` pointing from nucleus 1 to nucleus 2, the force on nucleus 2 is `f n` and
  on nucleus 1 is `-f n`. So `f > 0` is repulsion (`r < r_e`) and `f < 0` is
  attraction (`r > r_e`). The force magnitude on each nucleus is `|f|`.
- **Domain:** distances and parameters must be finite and strictly positive,
  otherwise a `ValueError` is raised. Scalars and NumPy arrays are accepted;
  array shapes are preserved and inputs are never modified.

## Usage

```python
from mlip.morse import morse_energy, morse_radial_force

params = dict(D_e=4.0, a=2.0, r_e=0.75)   # pedagogical values, not a fit to H2
morse_energy(0.75, **params)         # -4.0 eV
morse_radial_force(0.95, **params)   # eV/Å
```

## Running the tests

From the repository root, with the interpreter that has NumPy and pytest:

```
python -m pytest -q
```

All test files are collected. The A.1 tests check exact energies and forces at three reference distances
(tolerance 1e-12), consistency between the force and a central finite
difference of the energy (`h = 1e-5` Å, tolerance 1e-7 eV/Å), the interface
and domain errors, and a second parameter set that detects hard-coded constants.

## Why do the two −3 eV points have forces of opposite sign?

For `D_e = 4 eV`, `a = 2 Å^-1`, `r_e = 0.75 Å`, the distances
`r_c = r_e - ln(3/2)/a` (u = 3/2) and `r_s = r_e + ln(2)/a` (u = 1/2) both give
`V = -3 eV`, one on each side of the minimum. The energy fixes only the height
of the curve; the force is the negative slope, `f = -V'(r)`.

- At `r_c < r_e` (compression) the curve is on the steep inner wall and
  decreases as `r` grows, so `V' < 0` and `f = +12 eV/Å`: the nuclei repel.
- At `r_s > r_e` (stretching) the curve rises towards the dissociation limit,
  so `V' > 0` and `f = -4 eV/Å`: the nuclei attract.

The sign changes because the slope changes sign across the minimum, where
`f(r_e) = 0`. The magnitudes also differ because the Morse well is asymmetric:
the inner wall is steeper than the outer side. This is why energies alone
cannot separate the two geometries, and why force data are informative.

## Cartesian forces (A.2)

`morse_energy_and_forces(positions, *, D_e, a, r_e)` returns `(energy, forces)`
for one diatomic molecule:

- `positions`: array of shape `(2, 3)`, one row per nucleus, in Å. Coordinates
  may be negative or zero. Only real integer and float dtypes are accepted.
  The input is not modified.
- `energy`: a `float` in eV (same zero as above).
- `forces`: a `(2, 3)` float64 array in eV/Å, in the order of the input nuclei.

With `d = R2 - R1`, `r = ||d||` and `n = d / r`:

```
F1 = -f(r) n,    F2 = +f(r) n,    so that  F2 . n = f(r)
```

A `ValueError` is raised for a wrong shape, a non-finite coordinate, an
unsupported dtype (complex, boolean, string, ...), coinciding nuclei (checked
before normalising the bond), or an invalid parameter. A single geometry is
expected per call.

### Example: a stretched bond in the xy plane

```python
import numpy as np
from mlip.morse import morse_energy_and_forces

params = dict(D_e=4.0, a=2.0, r_e=0.75)
r_s = params["r_e"] + np.log(2) / params["a"]    # stretched bond
n = np.array([4.0, 3.0, 0.0]) / 5.0

positions = np.array([[0.0, 0.0, 0.0], r_s * n])
energy, forces = morse_energy_and_forces(positions, **params)
# energy -> -3.0 eV
# forces -> [[ 3.2,  2.4, 0.],     F1, towards nucleus 2
#            [-3.2, -2.4, 0.]]     F2, towards nucleus 1 (eV/Å)
```

Both forces have norm 4 eV/Å. Since the bond is stretched, `F2 . n = f(r_s) = -4`
eV/Å: the nuclei attract each other.

### Why a zero net force does not guarantee the right sign

Equal and opposite forces along the bond always give `F1 + F2 = 0` and a zero
total torque, and both forces keep the same norm. Swapping the two rows of the
force array preserves all of these properties, yet it turns the stretched bond
into a repulsive one. Only the signed projection `F2 . n = f(r)` distinguishes
the two cases: it must be negative when `r > r_e` and positive when `r < r_e`.
The tests therefore check this projection explicitly (+12, 0 and -4 eV/Å for
the three reference distances).

## Symmetries (A.3)

For an isolated molecule, rigid motions and relabelling of the nuclei do not
change the physics. Write the geometry as `X` of shape `(2, 3)` (one row per
nucleus) and consider

```
Y = P X Q^T + 1 t^T
```

where `Q` is a 3×3 orthogonal matrix representing a proper rotation (`det Q = 1`) or an orientation-reversing transformation (`det Q = -1`), `t` a translation and `P` a permutation matrix that keeps or
swaps the two rows. Then:

```
E(Y) = E(X)            energy: invariant
F(Y) = P F(X) Q^T      forces: equivariant (the translation drops out)
```

The Morse energy is invariant because it depends only on the interatomic distance, which is preserved by these transformations. The forces are vectors: they rotate with the molecule, are unchanged by a common shift of the nuclei, and
swap rows when the nuclei are swapped. Equivariance follows from invariance by
differentiation: `F = -grad E`, and the chain rule gives `P^T grad E(Y) Q = grad E(X)`.
It also implies a zero net force (translations) and a zero total torque
(rotations).

### Example: a quarter turn about z

Take the stretched bond of the xy plane above, with `E = -3` eV and
`F2 = (-3.2, -2.4, 0)` eV/Å. Rotate the molecule by +90° about z,
`(x, y, z) -> (-y, x, z)`, i.e. `Q_z = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]`:

- the distance is unchanged, so the energy is still `-3` eV;
- the force on nucleus 2 turns with the bond:
  `F2' = Q_z F2 = (2.4, -3.2, 0)` eV/Å, pointing to the right and downwards,
  still towards nucleus 1.

```python
Q_z = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=float)
energy2, forces2 = morse_energy_and_forces(positions @ Q_z.T, **params)
# energy2 -> -3.0 ; forces2 -> forces @ Q_z.T
```

### What the tests check

`tests/test_morse_symmetries.py` compares `E(Y)` and `F(Y)` with `E(X)` and
`P F(X) Q^T` for 3 distances (compressed, equilibrium, stretched) and 6
transformations (translation, quarter turns about z and y, reflection
`x -> -x`, swap, and a composition with a non-trivial rotation), i.e. 18 cases,
with absolute tolerance 1e-12 and relative tolerance 0. It also checks that the
matrices `Q` are orthogonal with the expected determinant, and the exact
values `E' = -3` eV and `F2' = (80, 16, 20)/21` eV/Å for the composition on
the stretched bond.

### A defect that in-plane tests cannot see

The file also builds the fictitious model `E~ = E + lambda dz^2`
(`lambda = 0.1 eV/Å^2`, `dz = z2 - z1`). Translations, swaps and rotations about
z leave `dz` unchanged (or flip its sign), so these tests pass, and in the xy
plane (`dz = 0`) both models give identical energies and forces. A rotation
about y takes the bond out of the plane and reveals the defect: for a quarter
turn the energy gap is `lambda (4 r_s / 5)^2 = 0.07695831289` eV and the
z component of the force deviates by `8 lambda r_s / 5 ≈ 0.17545` eV/Å. The tests
succeed because they detect these differences.

### Symmetry tests do not replace the gradient test

A program returning the Morse energy with the *opposite* of the correct forces
still satisfies `E(Y) = E(X)` and `F(Y) = P F(X) Q^T`, because `-F` is
equivariant too. It is rejected by the finite-difference gradient test from A.2,
which compares the forces with the derivatives of the energy function alone,
without using the analytical formula of `f`. Both kinds of test are kept.


## Hessian and vibrations (A.4)

### Cartesian Hessian

`morse_hessian(positions, *, D_e, a, r_e)` returns the analytical Hessian of the
energy, a float64 array of shape `(6, 6)` in eV/Å², for the stacked coordinates
`(x1, y1, z1, x2, y2, z2)` (row-major reading of the `(2, 3)` array). It uses the
same input conventions and errors as `morse_energy_and_forces`.

With `d = R2 - R1`, `r = ||d||`, `n = d / r` and `u = exp(-a (r - r_e))`:

```
V'(r)  = -f(r) = -2 D_e a u (u - 1)
V''(r) = -f'(r) =  2 D_e a^2 u (2u - 1)

K = V''(r) n n^T + (V'(r) / r) (I - n n^T)
H = [[ K, -K],
     [-K,  K]]
```

The first term of `K` is the change of the bond length, the second one the
change of the bond direction. The transverse curvature `V'(r)/r = -f(r)/r`
vanishes at the minimum, so an implementation that forgets it is exact at
equilibrium but wrong along a trajectory. The tests compare `H` with finite
differences of the forces, check `H(Y) = U H(X) U^T` with `U = P ⊗ Q` for the
isometries of A.3, and check the eigenvalues below.

### Curvatures along the bond (eV/Å²)

Eigenvalues of `H` (before mass weighting) for `D_e = 4` eV, `a = 2` Å⁻¹,
`r_e = 0.75` Å. The three translations are always zero.

| Distance | Transverse (x2) | Longitudinal |
|---|---|---|
| `r_c = r_e - ln(3/2)/a ≈ 0.5473` Å | `-24/r_c ≈ -43.854` | `192` |
| `r_e = 0.75` Å | `0` | `64` |
| `r_s = r_e + ln(2)/a ≈ 1.0966` Å | `8/r_s ≈ 7.2955` | `0` |

At `r_s` the bond is at the inflection point of the potential: the force is
attractive but the longitudinal curvature is zero. Eigenvalues with modulus
below 1e-10 are treated as zero. Only the equilibrium geometry is interpreted
in terms of normal modes.

### Why the five null modes do not all persist in compression

At equilibrium the kernel of `H` has dimension five: three common translations
and two rotations of the bond. The translations hold at every geometry, because
the forces always sum to zero. The rotations do not. Differentiating the
invariance `E(R x) = E(x)` twice gives, for a rotation generator `W` acting on
the stacked coordinates,

```
H (W x) = -W^T grad E = W grad E.
```

If the rotation axis is parallel to the bond, the right-hand side vanishes
at every separation. For any other axis, it vanishes only at equilibrium.
The transverse eigenvalue `2 V'(r)/r` is negative in compression (`-24/r_c` here) and positive
when stretched, so only three null eigenvalues remain at `r_c` (four at `r_s`,
where the longitudinal curvature also vanishes). Along a straight tangential
displacement the energy changes at second order, `V'(r)/r`, whereas along the
circle it does not; the acceleration term `grad E . x''` makes up the
difference.

The perturbed model `E + lambda dz^2` of A.3 has the same energy and forces as
Morse for any bond in the xy plane, but a different Hessian: `K` gains
`2 lambda e_z e_z^T`. At equilibrium the relative displacement along z acquires
the eigenvalue `4 lambda = 0.4` eV/Å², so the kernel has dimension 4 instead
of 5 for the Morse Hessian: an artificial second vibration, a rotation of the
bond out of the plane.

### Mass weighting and isotopologues

`mlip/vibrations.py` provides `mass_weighted_hessian(hessian, masses)`. It
takes a real, finite, symmetric `(6, 6)` Hessian in eV/Å² and two strictly
positive masses `(m1, m2)` in u, and returns

```
D = M^(-1/2) H M^(-1/2),    M = diag(m1 I3, m2 I3)     (eV Å^-2 u^-1)
```

The inputs are not modified and invalid inputs raise `ValueError`. The harmonic
modes solve `D w = omega^2 w`; Cartesian displacements are `a = M^(-1/2) w`.

```python
import numpy as np
from mlip.morse import morse_hessian
from mlip.vibrations import mass_weighted_hessian

params = dict(D_e=4.0, a=2.0, r_e=0.75)
n = np.array([2.0, -3.0, 6.0]) / 7.0
positions = np.array([[0.0, 0.0, 0.0], 0.75 * n])        # equilibrium bond

H = morse_hessian(positions, **params)
D = mass_weighted_hessian(H, [1.0, 2.0])                  # HD: H first, D second
values, vectors = np.linalg.eigh(D)                       # values[-1] -> 48.0
a = vectors[:, -1] / np.repeat(np.sqrt([1.0, 2.0]), 3)    # Cartesian displacements
a_reduced = a / (a[:3] @ n)                               # sign- and scale-free
```

At equilibrium `D = k b b^T` with `b = (-n/sqrt(m1), n/sqrt(m2))` and
`k = V''(r_e) = 2 D_e a^2 = 32` eV/Å². It has rank one: the five null
eigenvalues are three translations and two rotations in mass-weighted
coordinates, and the only positive eigenvalue is

```
omega^2 = k (1/m1 + 1/m2) = k / mu,    mu = m1 m2 / (m1 + m2).
```

With the simplified masses `m_H = 1` u and `m_D = 2` u, the same potential gives:

| Molecule | `mu` (u) | `lambda_max(D)` (eV Å⁻² u⁻¹) | `omega / omega_H2` |
|---|---|---|---|
| H2 | 1/2 | 64 | 1 |
| HD | 2/3 | 48 | `sqrt(3)/2 ≈ 0.866` |
| D2 | 1 | 32 | `1/sqrt(2) ≈ 0.707` |

Within the Born–Oppenheimer model the surface is the same for the three
isotopologues; only the masses, hence the frequencies, change. These are
`omega^2` in the units above; converting to rad/s would require `k` in N/m and
`mu` in kg.

### Relative displacements of the HD stretching mode

The mode is the eigenvector of the largest eigenvalue of `D`, brought back to
Cartesian displacements and divided by `a1 . n*` for both nuclei, which removes
the sign and scale ambiguity. With H on the first row and D on the second:

```
a1 = n*,    a2 = -(m_H / m_D) n* = -n*/2 = (-1, 1.5, -3)/7
```

The hydrogen moves twice as far as the deuterium, in the opposite direction,
which is the centre-of-mass condition `m1 a1 + m2 a2 = 0`. For H2 and D2 the two
displacements are equal and opposite.


## PyTorch automatic differentiation (A.5)

`mlip/morse_torch.py` writes **only the energy formula** in PyTorch; forces and
Hessian come from automatic differentiation. The NumPy functions above stay as
independent analytical references. Install PyTorch (CPU is enough for a dimer)
with the selector on pytorch.org; the code works in `torch.float64` and keeps
eV and Å. Without PyTorch, `tests/test_morse_torch.py` is skipped and the other
tests run as before.

### Functions

All three take a tensor `X` of shape `(2, 3)` (one row per nucleus, in Å) and
keyword parameters `D_e` (eV), `a` (1/Å) and `r_e` (Å). `a` and `r_e` are fixed
real scalars; `D_e` is a real number or a scalar tensor, which may require
gradients.

| Function | Returns |
|---|---|
| `morse_energy_torch(X, *, D_e, a, r_e)` | scalar tensor, eV |
| `morse_energy_and_forces_torch(X, *, D_e, a, r_e, create_graph=False)` | scalar energy (eV) and forces of shape `(2, 3)` (eV/Å). `X` must have `requires_grad=True` |
| `morse_hessian_torch(X, *, D_e, a, r_e)` | tensor of shape `(6, 6)`, eV/Å², order `(x1, y1, z1, x2, y2, z2)` |

The energy calculation uses `d = R2 - R1`, `r = ||d||` (`torch.linalg.vector_norm`),
`u = exp(-a (r - r_e))` (`torch.exp`), `E = D_e u (u - 2)`. The call
`(gradient,) = torch.autograd.grad(E, X, create_graph=create_graph)`
extracts the gradient from the returned tuple. The forces are `F = -gradient`.
Applying `torch.func.hessian` to the energy as a function of `X` alone yields
a function. Its `(2, 3, 2, 3)` output is reshaped so that
`H[3i + alpha, 3j + beta] = d2E / dX[i, alpha] dX[j, beta]`, like `morse_hessian`.

- Inputs are checked **before** the differentiable computation (tensor type,
  float32/float64, shape `(2, 3)`, finite values, distinct nuclei, positive
  finite parameters); invalid inputs raise `ValueError`.
- The differentiable part is a separate internal function that does not modify
  its inputs and avoids `torch.tensor`, NumPy and `.item()`, so the graph is
  preserved.
- `torch.autograd.grad` returns the derivative without accumulating it in
  `X.grad`. With `create_graph=True`, the operations that produce the forces are
  recorded, so they can be differentiated again (with respect to `X` or a tensor
  `D_e`) and the returned energy keeps its graph. With the default `False`, the
  function explicitly detaches the energy after computing the forces.

### Backward pass by hand

For the stretched bond (`D_e = 4` eV, `a = 2` Å⁻¹, `u = 1/2`), the local rules
give `E_bar = 1`, `u_bar = 2 D_e (u - 1) = -4` eV,
`r_bar = -a u u_bar = +4` eV/Å and `d_bar = r_bar d / r`. Then
`grad_X E = (-d_bar, d_bar)` and `F = -grad_X E`, so `F2 . n = -r_bar = -4` eV/Å:
an attraction, as in A.2. The tests check these intermediate values with
`retain_grad()`.

### Experiment 1: geometry (NumPy versus PyTorch)

With `D_e = 4` eV, `a = 2` Å⁻¹, `r_e = 0.75` Å, the first nucleus at the origin and
the second at `r n*`, `n* = (2, -3, 6)/7`, for the three distances `r_c`, `r_e` and
`r_s` of A.4, this script prints the maximum absolute differences for the
energy (eV), the forces (eV/Å) and the Hessian (eV/Å²).

```python
import numpy as np
import torch
from mlip.morse import morse_energy_and_forces, morse_hessian
from mlip.morse_torch import morse_energy_and_forces_torch, morse_hessian_torch

params = dict(D_e=4.0, a=2.0, r_e=0.75)
n_star = np.array([2.0, -3.0, 6.0]) / 7.0
distances = {"r_c": 0.75 - np.log(1.5) / 2.0, "r_e": 0.75, "r_s": 0.75 + np.log(2.0) / 2.0}

print("| Geometry | Max abs. ΔE (eV) | Max abs. ΔF (eV/Å) | Max abs. ΔH (eV/Å²) |")
print("|---|---:|---:|---:|")
for name, r in distances.items():
    positions = np.vstack([np.zeros(3), r * n_star])
    E_np, F_np = morse_energy_and_forces(positions, **params)
    H_np = morse_hessian(positions, **params)
    X = torch.tensor(positions, dtype=torch.float64, requires_grad=True)
    E, F = morse_energy_and_forces_torch(X, **params)
    H = morse_hessian_torch(X.detach(), **params)
    dE = abs(E.item() - E_np)
    dF = np.max(np.abs(F.detach().cpu().numpy() - F_np))
    dH = np.max(np.abs(H.detach().cpu().numpy() - H_np))
    print(f"| {name} | {dE:.6e} | {dF:.6e} | {dH:.6e} |")
```

The tests require differences below `1e-12` eV, `1e-11` eV/Å and `1e-10` eV/Å²,
respectively. These are acceptance thresholds. The script prints the measured
differences for the local float64 calculation as a Markdown table.

At equilibrium, pass the Hessian to `mass_weighted_hessian` for HD
(`m_H = 1` u first, `m_D = 2` u second).

```python
from mlip.vibrations import mass_weighted_hessian

positions = np.vstack([np.zeros(3), 0.75 * n_star])
H = morse_hessian_torch(torch.tensor(positions, dtype=torch.float64), **params)
D = mass_weighted_hessian(H.detach().cpu().numpy(), [1.0, 2.0])
print(np.linalg.eigvalsh(D)[-1])    # expected: 48 eV Å^-2 u^-1
```

The largest eigenvalue is `k / mu = 32 x 3/2 = 48` eV Å⁻² u⁻¹, the other five
being zero within 1e-10.

### Experiment 2: learning `D_e` from one force

The stretched bond at `r_s` has `u = 1/2`, so the signed projection of the force
on the bond is `p(D_e) = F2 . n = 2 D_e a u (u - 1) = -a D_e / 2`. With the target
`p* = -4` eV/Å (from `D_e* = 4` eV), the scale `s_F = 1` eV/Å and the initial value
`D_e = 3` eV, compute the gradient of the loss.

```python
# Reuse the imports, distances and n_star from Experiment 1.
r_s = distances["r_s"]
D_e = torch.tensor(3.0, dtype=torch.float64, requires_grad=True)
X = torch.tensor(np.vstack([np.zeros(3), r_s * n_star]), dtype=torch.float64, requires_grad=True)
_, F = morse_energy_and_forces_torch(X, D_e=D_e, a=2.0, r_e=0.75, create_graph=True)
p = F[1] @ torch.tensor(n_star, dtype=torch.float64)
loss = 0.5 * ((p - (-4.0)) / 1.0) ** 2
(dloss,) = torch.autograd.grad(loss, D_e)
```

The expected values are `p = -3` eV/Å, `loss = 1/2` and `dloss = -1` eV⁻¹. A gradient-descent
step with `eta = 0.1` eV² gives `D_e - eta dloss = 3.1` eV.

**Sign of the derivative.** The residual `p - p* = +1` eV/Å is positive because
the model force (`-3`) is less attractive than the target (`-4`). The
sensitivity `p'(D_e) = -a/2 = -1` Å⁻¹ is negative. A deeper well strengthens
the attraction. Thus `dL/dD_e = (p - p*)/s_F^2 * p'(D_e)` is negative and
the descent step moves `D_e` from 3 to 3.1 eV, towards the reference 4 eV.
Using `create_graph=True` records the operations that produced the forces,
so PyTorch can differentiate the loss through those operations.

**Cartesian curvature and parameter sensitivity.** At fixed model parameters,
the Hessian `H = -dF/dX` describes how forces vary as the nuclei move.
At fixed geometry, `dp/dD_e` is a mixed derivative of the energy,
`-∂²V/(∂D_e ∂r)`. For Morse, `p` is linear in `D_e`,
so `dp/dD_e = p/D_e`.

At `r_s` the radial curvature `V''(r_s)` vanishes, but `dp/dD_e = -1` Å⁻¹.
At `r_e` the projected force is zero for every `D_e`, so that force alone
cannot identify the well depth. The nonzero eigenvalue of the Cartesian
Hessian at equilibrium is `2 V''(r_e) = 4 D_e a²`. It is 64 eV/Å² for the
reference well depth of 4 eV and 48 eV/Å² for the initial value of 3 eV.
The sensitivities `dp/dD_e` at `r_c`, `r_e` and `r_s` are 3, 0 and −1 Å⁻¹,
respectively.


## Precision of derivatives (A.6)

How does the choice of finite-difference step affect the accuracy of the force and
the radial curvature? For the same Morse potential, we compare automatic
differentiation (AD) with three centred finite-difference formulas in
`float32` and `float64`.

**Main result.** At the A.1 step of `1e-5` Å, the maximum force error in
`float64` is `7.939e-9` eV/Å. At the same step in `float32`, both displaced
geometries are distinguishable from the centre at all three distances, yet
the curvature computed from energies is zero at all three. The exact
curvature is 96 eV/Å² in compression and 32 eV/Å² at equilibrium.

### Reproducing the experiment

Run [the A.6 script](experiments/a6_precision.py) from the repository root
with NumPy, PyTorch and Matplotlib installed. A CPU is sufficient.

```bash
python -m experiments.a6_precision
```

The script writes three files under `results/`.

- [a6_precision.csv](results/a6_precision.csv) contains 270 rows, one for each
  combination of two dtypes, three distances and 45 steps. The 19 columns
  include the nominal distance and step in Å, the coordinate resolution flag,
  the two references, the central energy, five estimates and their absolute errors.
- `a6_precision.png` is the figure embedded below.
- `a6_precision.pdf` is a vector version of the same figure.

The recorded calculation used Python 3.13.1 (Windows, AMD64), NumPy 2.5.5,
PyTorch 2.15.0 (CPU) and Matplotlib 3.11.2. The script prints the versions
used for each run. Roundoff and the location of the smallest observed error
can vary with the hardware and software.

### Geometry and exact references

We use `D_e = 4` eV, `a = 2` Å⁻¹, `r_e = 0.75` Å and `n* = (2, -3, 6)/7`.
For stacked positions `x = (0, r n*)`, the displacement `s q` with `q = (0, n*)`
moves only the second nucleus. The new distance is `r + s` for the steps
considered here. The signed force is `p = F2 · n* = -V'(r)`, and the radial
curvature is `k = q^T H q = V''(r)`. The longitudinal eigenvalue of the full
Cartesian Hessian in A.4 is `2 k`.

| Geometry | Distance (Å) | `u` | `p` (eV/Å) | `k` (eV/Å²) |
|---|---|---:|---:|---:|
| Compressed | `r_c = r_e - ln(3/2)/a` | 3/2 | 12 | 96 |
| Equilibrium | `r_e` | 1 | 0 | 32 |
| Stretched | `r_s = r_e + ln(2)/a` | 1/2 | −4 | 0 |

The exact values follow from `p = 2 D_e a u (u - 1)` and
`k = 2 D_e a² u (2u - 1)`. They are the common error references for both
precisions. The script also compares them with the independent NumPy
projections from A.2 and A.4. It reports the two maximum discrepancies
separately, with tolerances of `1e-10` eV/Å for the force and `1e-10` eV/Å²
for the curvature.

### Estimators and choice of step

Let `E0 = E(x)`, `E± = E(x ± h q)` and `p± = F2(x ± h q) · n*`.
The forces at the centre and at the displaced geometries come from
differentiating the A.5 energy.

| Estimate | Calculation | Unit |
|---|---|---|
| `p_AD` | `F2(x) · n*` from `morse_energy_and_forces_torch` | eV/Å |
| `k_AD` | `q^T H(x) q` from `morse_hessian_torch` | eV/Å² |
| `p_E,h` | `-(E+ - E-) / (2h)` | eV/Å |
| `k_E,h` | `(E+ - 2 E0 + E-) / h²` | eV/Å² |
| `k_F,h` | `-(p+ - p-) / (2h)` | eV/Å² |

The 45 nominal steps are `h_j = 10^(-1 - j/4)` Å for `j = 0, ..., 44`.
Positions, displacements, energies, forces and quotients use the selected
dtype. Each final estimate is converted to a Python float before computing
its absolute error. Relative errors are undefined at `p = 0` or `k = 0`.

For each distance, `resolved = 1` means that **both** shifted coordinate
arrays differ from `x` in machine arithmetic. The CSV retains all rows,
including unresolved shifts and zero errors. For every estimator and step,
the plotted error is the largest absolute error across the three distances.
Only steps resolved at all three distances enter the finite-difference
curves and the selection of a grid minimum.

![Maximum absolute errors in force and radial curvature versus step, in single and double precision](results/a6_precision.png)

Rows correspond to precision and columns to observables. The four panels
share the same horizontal limits. Grey shading marks a step unresolved at
one or more distances. Stars show the smallest sampled maximum errors.
The dash-dotted guides indicate slope two, with arbitrary vertical offsets.
Dashed horizontal lines show nonzero AD errors. Zero errors have no
logarithmic ordinate.

### Coordinate resolution and cancellation

In `float32`, 17, 18 and 19 steps out of 45 are unresolved at `r_c`, `r_e`
and `r_s`, respectively. This leaves 26 steps resolved at all three distances,
down to `5.623e-8` Å. All 45 steps are resolved in `float64`.

**Coordinate resolution.** At `r_s` the largest coordinate is about 0.94 Å.
Its `float32` spacing is `2^-24` Å, about `6e-8` Å. A sufficiently small
displacement can round back to the original position. If both shifted
arrays coincide with the centre, all three centred estimates vanish.
This can give a misleading zero error for `k` at the inflection point.
Even at a resolved step the actual displacement can differ from `h q`.

**Cancellation in energy differences.** At `h = 1e-5` Å in `float32`, all
three coordinate shifts are resolved. The CSV gives the following
curvature estimates in eV/Å².

| Geometry | `resolved` | Exact `k` | `k_E,h` | `k_F,h` |
|---|---:|---:|---:|---:|
| `r_c` | 1 | 96 | 0 | 96.1304 |
| `r_e` | 1 | 32 | 0 | 32.0435 |
| `r_s` | 1 | 0 | 0 | 0 |

At `r_c`, the leading term of `E+ - 2 E0 + E-` is `k h² = 9.6e-9` eV.
Near `E0 = -3` eV, adjacent `float32` energies are separated by
`2^-22` eV, approximately `2.38e-7` eV. The desired signal is about
25 times smaller than that spacing. The computed second difference vanishes
even though the first difference still yields `p_E,h = 12.0163` eV/Å.
Thus the coordinate flag alone cannot establish that the curvature is
accurate. The agreement at `r_s` has to be interpreted in this context.

### Automatic differentiation

The two AD estimates are evaluated once per geometry and dtype.
The table reports their maximum absolute errors over the three geometries.

| Precision | `p_AD` (eV/Å) | `k_AD` (eV/Å²) |
|---|---:|---:|
| `float32` | 0 | 1.235e-7 |
| `float64` | 3.553e-15 | 2.842e-14 |

The `float32` projected forces match all three references exactly in this
run. The curvature agrees at `r_c` and `r_e`, with the entire maximum error
coming from `r_s`. These particular equalities give no general accuracy
guarantee for single precision.

AD avoids the step size and its associated truncation error. Rounding can
enter through the coordinates, the norm, the exponential, the derivative
operations and the final projections. For example, a change of `1e-16` Å
near `r_e` changes `k` to first order by about `192 × 1e-16` eV/Å² because
`V'''(r_e) = -192` eV/Å³. This gives a scale for one possible contribution.
The calculation does not isolate its share of the total error.

### Minimum errors on the sampled grid

For each formula, `h*` minimises the maximum absolute error over the three
distances among the eligible grid points.

| Precision | Formula | `h*` (Å) | Max error at `h*` | Unit |
|---|---|---:|---:|---|
| `float32` | `p_E,h` | 1.000e-3 | 8.297e-5 | eV/Å |
| `float32` | `k_E,h` | 5.623e-3 | 1.254e-2 | eV/Å² |
| `float32` | `k_F,h` | 1.778e-3 | 8.240e-4 | eV/Å² |
| `float64` | `p_E,h` | 1.000e-6 | 3.451e-10 | eV/Å |
| `float64` | `k_E,h` | 5.623e-5 | 1.178e-6 | eV/Å² |
| `float64` | `k_F,h` | 1.778e-6 | 1.555e-9 | eV/Å² |

Successive grid points differ by a factor of `10^(1/4) ≈ 1.78`. The minima
describe this grid and this run. Roundoff causes local fluctuations, so
the grid spacing alone cannot bound the location of a continuous optimum.

**Comparison with AD.** In double precision, the minimum force error on
the grid is about `9.7e4` times the AD error. For curvature the ratios are
`4.1e7` for `k_E,h` and `5.5e4` for `k_F,h`. In single precision the
curvature ratios are about `1.0e5` and `6.7e3`, respectively. The force
ratio is undefined because the sampled AD error is zero.

**Curvature from forces or energies.** In exact arithmetic, the leading
truncation errors are `h² V''''(r) / 12` for `k_E,h` and
`h² V''''(r) / 6` for `k_F,h`. The force-based formula has twice the
leading coefficient. At `h = 1e-3` Å in `float64`, the observed maximum
errors are approximately `1.76e-4` and `3.52e-4` eV/Å², respectively.

For smaller steps, errors of size at most `δE` in each energy can contribute
up to `4 δE / h²` to the curvature error. Errors of size at most `δp`
in each projected force contribute up to `δp / h`. At the respective
grid minima, the ratio of the energy-based to the force-based maximum
curvature error is **757 in float64** and **15.2 in float32**, computed
before rounding the table entries.

### Characteristic step sizes

Set `t = h/L` with `L = 1` Å. A model for the absolute error is
`A t² + B ε t^(-m)`, where `ε` is the spacing above 1 in the chosen dtype.
The exponent `m` is 1 for `p_E,h` and `k_F,h`, and 2 for `k_E,h`.
The positive constants `A` and `B` carry the units of the observable.

The model minimum occurs at `h = L [m B ε / (2 A)]^(1/(m+2))`.
Using only the power of `ε` defines the length scale
`h_scale = L ε^(1/(m+2))`. The ratio in the last column is dimensionless.

| Precision | Formula | `L ε^(1/(m+2))` (Å) | Observed `h*` (Å) | `h* / h_scale` |
|---|---|---:|---:|---:|
| `float32` | `p_E,h` | 4.92e-3 | 1.00e-3 | 0.20 |
| `float32` | `k_E,h` | 1.86e-2 | 5.62e-3 | 0.30 |
| `float32` | `k_F,h` | 4.92e-3 | 1.78e-3 | 0.36 |
| `float64` | `p_E,h` | 6.06e-6 | 1.00e-6 | 0.17 |
| `float64` | `k_E,h` | 1.22e-4 | 5.62e-5 | 0.46 |
| `float64` | `k_F,h` | 6.06e-6 | 1.78e-6 | 0.29 |

For both precisions, `k_E,h` favours a larger step than the two first
differences. The prefactor depends on the observable and geometry.
The finite grid and fluctuations from rounding also affect the observed
minima.

### Convergence of the force in float64

For `p_E,h`, the script fits a line to the logarithms of the positive
maximum errors and steps from `10 h*` to `1e-2` Å. The 13 resolved steps
from `1e-5` to `1e-2` Å give a least-squares slope of **2.0004** and an
endpoint slope of **2.0011**.

The leading error is `-h² V'''(r) / 6`. The largest magnitude among the
three third derivatives occurs at `r_c`, where `V'''(r_c) = -480` eV/Å³.
At `h = 1e-5` Å, the predicted force error is `8.0e-9` eV/Å and the observed
value is `7.939e-9` eV/Å. At `r_e` the corresponding values are `3.2e-9`
and `3.197e-9` eV/Å.

### Is the A.1 step suitable?

The table gives the maximum absolute errors at `h = 1e-5` Å.

| Precision | `p_E,h` (eV/Å) | `k_E,h` (eV/Å²) | `k_F,h` (eV/Å²) |
|---|---:|---:|---:|
| `float64` | 7.939e-9 | 9.820e-6 | 3.456e-8 |
| `float32` | 1.630e-2 | 96 | 0.1304 |

In `float64`, this step gives a force error well below the A.1 tolerance
of `1e-7` eV/Å. Its error is about 23 times the smallest observed value.
At the same step, the force-based curvature estimate is more accurate
than the energy-based one.

In `float32`, even the smallest maximum force error observed on this grid,
`8.297e-5` eV/Å at `h = 1e-3` Å, exceeds the A.1 tolerance. A useful step
and a realistic tolerance depend on the observable, the precision and
the geometries under study.

### Scope of the comparison

Finite differences of the same energy assess the internal consistency of
the derivatives. Here the exact Morse values also provide an independent
analytical reference. Assessing the physical accuracy of a learned
interatomic potential requires independent data, such as electronic
structure calculations.
