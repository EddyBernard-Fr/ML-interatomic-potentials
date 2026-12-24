# Machine Learning Interatomic Potentials

This project studies how to build and evaluate machine-learning interatomic
potentials from molecular energies and forces. Part A establishes an analytical
reference using the Morse potential. Part B generates and audits quantum
chemistry data for neutral H₂ and H₃ with PySCF.
- [Part B scientific report (French, PDF)](docs/MLIP-Partie-B.pdf)
- [H₂ dissociation data](results/b3_dissociation.csv)
- [H₃ electronic states](results/b4_h3.csv)
- [FCI/STO-3G reference dataset](results/b5/accepted.jsonl)
- [Data audit](results/b6/audit.json) and [fixed split](results/b6/split.json)
The dataset contains 30 geometries and 234 Cartesian force components.
The split keeps 16 geometry groups intact and assigns 20 / 5 / 5 geometries
to training, validation and testing. The held-out points assess radial
interpolation on the sampled molecular cuts.
![Grouped split for H₂ and H₃](results/b6/b6_partition.png)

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
- `mlip/quantum.py`: RHF/STO-3G energy of H2 with PySCF (B.1), nuclear forces (B.2),
  FCI energy and hydrogen atom energy (B.3), FCI spectrum of H3 and overlaps between
  neighbouring geometries (B.4).
- `experiments/b1_h2.py`: three H2 geometries and the reconstruction of the
  energy from integrals (B.1).
- `tests/test_quantum.py`: tests of B.1, skipped if PySCF is not installed.
- `experiments/b2_forces.py`: nuclear forces of H2, symmetries and finite-difference
  check (B.2); figure in `results/`.
- `tests/test_quantum_forces.py`: tests of `h2_rhf_energy_and_forces` (B.2), skipped
  if PySCF is not installed.
- `experiments/b3_dissociation.py`: RHF versus FCI along the dissociation of H2, in
  STO-3G and cc-pVDZ (B.3); data and figure in `results/`.
- `tests/test_quantum_fci.py`: tests of `h_atom_energy_ha` and `h2_rhf_fci` (B.3),
  skipped if PySCF is not installed.
- `experiments/b4_h3.py`: the two lowest doublets of H3 along an axial and a lateral
  approach, state tracking and decision flags (B.4); data and figure in `results/`.
- `tests/test_quantum_h3.py`: tests of the geometries, flags and records of B.4 (no PySCF
  needed) and of `h3_fci_spectrum` / `h3_state_overlap` (skipped without PySCF).
- `mlip/h3_rules.py`: the decision rules of B.4 (`point_flags`, `link_decision`, `TAU_E`,
  `P_WEAK`), shared with B.5 (`experiments/b4_h3.py` imports them).
- `mlip/dataset.py`: plan of the 30 centres, displaced geometries, state selection, acceptance
  rules and central-difference forces of the FCI data set (B.5).
- `experiments/b5_dataset.py`: manifest, journal, resume, summary and figure of the data set
  (B.5); outputs in `results/b5/`.
- `tests/test_dataset.py`: tests of B.5 with a stand-in engine (no PySCF needed) and two
  tests with PySCF (skipped without it).
- `mlip/partition.py`: audit of the B.5 series, symmetry groups and train / validation / test
  assignment (B.6); pure functions, no electronic calculation.
- `experiments/b6_partition.py`: reads `results/b5/` (read-only), writes `results/b6/` (B.6).
- `tests/test_partition.py`: tests of B.6 on a synthetic B.5 series (no PySCF needed).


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

From the repository root, use the part A environment for the Morse tests.
The B.1 section below gives a separate
command for the PySCF tests.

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


## Quantum chemistry: RHF/STO-3G energy of H2 (B.1)

Part B replaces the analytic formula by an electronic-structure calculation:
for fixed nuclei, the two electrons of H2 are described by restricted
Hartree-Fock (RHF) in the minimal STO-3G basis, with PySCF. The total energy is
`U = E_el + V_NN` (Eh), where `E_el` is the electronic energy and
`V_NN = 1/(r/a0)` the repulsion between the two protons. The zero of `U` is two
protons and two electrons infinitely far apart and at rest, which is not the zero
of the Morse potential of part A.

### Environment and command

PySCF lives in a separate environment, so that part A does not depend on it
(PowerShell, Python 3.13 64-bit, Windows x86-64):

```powershell
py -3.13 -m venv "$HOME\venvs\mlip-b"
$py = "$HOME\venvs\mlip-b\Scripts\python.exe"
& $py -m pip install --upgrade pip
& $py -m pip install --only-binary=:all: "pyscf==2.15.1" numpy pytest
```

Run from the repository root. The first line also works in a new PowerShell
session after the environment has been created.

```powershell
$py = "$HOME\venvs\mlip-b\Scripts\python.exe"
& $py -m experiments.b1_h2
& $py -m pytest -q tests/test_quantum.py
```

Versions used for the results below: Python 3.13.1 (Windows, AMD64), NumPy 2.5.5,
PySCF 2.15.1. Experiment settings: `basis="sto-3g"`, `charge=0`, `spin=0`, `conv_tol=1e-10` Eh,
`max_cycle=50`, one thread. [CODATA 2022](https://physics.nist.gov/cuu/pdf/all.pdf) constants include `a0 = 0.529 177 210 544` Å,
`Eh = 27.211 386 245 981` eV. `python -m pytest -q` at the root runs the tests of
part A in the environment of part A; `tests/test_quantum.py` is skipped when PySCF
is not installed.

### Code

`mlip.quantum.h2_rhf(positions_ang)` takes an array of shape `(2, 3)` in Å (one row
per nucleus, as in part A), works on a float64 copy, and returns a dictionary:

| Field | Meaning |
|---|---|
| `r_ang` | distance `norm(X2 - X1)`, Å |
| `e_el_ha` | `E_el`, `mf.energy_elec()[0]`, Eh |
| `e_nn_ha` | `V_NN`, `mol.energy_nuc()`, Eh |
| `e_tot_ha` | `U`, `mf.e_tot`, Eh |
| `e_tot_ev` | `U` in eV |
| `converged` | SCF status |

It raises `ValueError` for a wrong shape, non-finite values or distance, zero separation, or a
complex, boolean or non-numeric array. It raises `RuntimeError` with the distance if
the SCF does not converge or an energy is not finite. Reading the three fields
separately checks how the wrapper assembles the results. PySCF already includes
`V_NN` in `mf.e_tot`. The three values come from the same SCF calculation.

### Three geometries

`t = (-0.4, 0.2, 0.1)` Å, `n* = (2, -3, 6)/7`, `e_z = (0, 0, 1)`.

| Case | Nucleus 1 (Å) | Nucleus 2 (Å) | Role |
|---|---|---|---|
| G1 | `0` | `0.740 e_z` | reference energy and integrals |
| G2 | `t + 0.740 n*` | `t` | G1 rotated, translated and with the nuclei permuted |
| G3 | `0` | `0.750 e_z` | equilibrium distance of the Morse model |

| Case | `r` (Å) | `E_el` (Eh) | `V_NN` (Eh) | `U` (Eh) | `U` (eV) | Converged |
|---|---|---|---|---|---|---|
| G1 | 0.740 | -1.831863646478 | 0.715104339081 | -1.116759307396 | -30.388568857 | yes |
| G2 | 0.740 | -1.831863646478 | 0.715104339081 | -1.116759307396 | -30.388568857 | yes |
| G3 | 0.750 | -1.821721063499 | 0.705569614560 | -1.116151448939 | -30.372028186 | yes |

For G1, `r0/a0 = 1.39839733`, `V_NN = 0.71510434` Eh, `E_el = -1.83186365` Eh and
`U = -30.38857` eV, which are the orders of magnitude expected for RHF/STO-3G; `U`
matches the [RHF/STO-3G reference at 0.740 Å](https://docs.pyqed.org/en/latest/examples.html)
of `-1.116759307396` Eh. The table rounds the values for display. The checks
below use full precision.

### Numerical checks

| Check | Measured | Test threshold |
|---|---|---|
| `abs(U - E_el - V_NN)`, G1 / G2 / G3 | 0 / 1.1e-16 / 1.1e-16 Eh | 1e-9 Eh |
| `abs(V_NN - a0/r)`, G1 / G2 / G3 | 5.1e-10 / 5.1e-10 / 5.0e-10 Eh | 1e-8 Eh |
| `abs(U(G1) - U(G2))` | 2.2e-16 Eh | 1e-9 Eh |
| `abs(U(G1) + 1.116759307396)` | below 1e-12 Eh (printed digits) | 1e-7 Eh |
| `abs(U(G1)/eV + 30.388569)` | 1.4e-7 eV | 1e-5 eV |

- The offset of about `5e-10` Eh is consistent with the
  [PySCF Bohr radius](https://github.com/pyscf/pyscf/blob/master/pyscf/data/nist.py)
  of `0.52917721092` Å. The check uses the CODATA 2022 value. At G1, the
  difference in the two constants divided by `0.740` Å accounts for the offset.
- The total energies agree within `2.2e-16` Eh for the combined rotation,
  translation and exchange used to build G2. Separate transformations would
  be needed to isolate a failure of any one symmetry.

### Reconstruction from the integrals (G1)

The reconstruction uses the overlap to determine the coefficients by symmetry.
The inputs are the overlap
`S`, the core Hamiltonian `h` (`mf.get_hcore()`) and the two-electron integrals
`(mn|ls)` (`mol.intor("int2e", aosym="s1")`, shapes `(2, 2)`, `(2, 2)`,
`(2, 2, 2, 2)`). The nuclear term uses the interatomic distance in bohr from
`mol.atom_coords(unit="Bohr")`. This keeps the reconstruction consistent with
the length conversion in PySCF.

```
s = S_AB,  c = (1, 1) / sqrt(2 (1 + s)),  c^T S c = 1
h_gg = c^T h c,   J_gg = sum c_m c_n c_l c_s (mn|ls)
U_rec = 2 h_gg + J_gg + 1/(r/a0)
```

| Quantity | Value |
|---|---|
| `s` | 0.659873121773 |
| `c^T S c` | 1.000000000000000 (`abs(c^T S c - 1) = 0`) |
| `h_gg` | -1.253309786646 Eh |
| `J_gg` | 0.674755926814 Eh |
| `V_NN = 1/(r/a0)` | 0.715104339081 Eh |
| `U_rec` | -1.116759307396 Eh |
| `U` (PySCF) | -1.116759307396 Eh |
| `abs(U_rec - U)` | **2.2e-16 Eh** (threshold 1e-8 Eh) |

Here `2 h_gg + J_gg = -1.831863646478` Eh reproduces `E_el`. The orbital energy is
`eps_g = h_gg + J_gg = -0.578553859832` Eh; counting `2 eps_g = -1.15711` Eh would
include the repulsion of the electron pair twice, and `E_el = 2 eps_g - J_gg` is
the correct expression. Both routes use the same integrals. Their agreement
checks the energy assembly and the orbital normalisation. Physical accuracy
requires an independent reference.

### Comparison with the Morse model

With `D_e = 4` eV, `a = 2` Å⁻¹, `r_e = 0.750` Å:

| Quantity | Value |
|---|---|
| `Delta U = U(G3) - U(G1)` (RHF/STO-3G) | **+1.654067e-02 eV** |
| `Delta V = V_Morse(0.750 Å) - V_Morse(0.740 Å)` | **-1.632377e-03 eV** |

**Do the two energies change in the same direction?** The RHF/STO-3G
energy increases from G1 to G3, while the Morse energy decreases towards its
minimum at `0.750` Å. The secant slopes are approximately `+1.654067` and
`-0.163238` eV/Å, respectively. Their negatives estimate the radial forces
at `0.745` Å by a centred difference with half-step `0.005` Å.

The two RHF values rule out `0.750` Å as a global minimum because the energy at
`0.740` Å is lower. The minimum could still lie between the two sample points.
A strictly decreasing branch followed by a strictly increasing branch would
place the minimum below `0.750` Å. The samples alone do not establish that it
is below `0.740` Å.

**Why compare differences despite different energy origins?** The two models define
their zero differently (separated protons and electrons for `U`, dissociated bond
for Morse). Shifting a model by a constant changes every energy by the same amount
and cancels in a difference between two geometries, and forces are derivatives of
the energy and do not see the constant either. A difference therefore compares the
variation with the geometry, which is the quantity that matters for the dynamics of
the nuclei, once both are converted to eV.

**What is missing to locate the RHF minimum?** Two energies only give an average
slope. One needs the energy at more distances (a scan of `U(r)`), or better the
force `-dU/dr` and its zero, with the curvature to check that it is a minimum. The
forces come in B.2.

**What does SCF convergence tell us?** PySCF reports that its numerical
[SCF stopping criteria](https://pyscf.org/_modules/pyscf/scf/hf.html) were
met. The main iteration checks both the energy change and the orbital gradient.
The configured `conv_tol = 1e-10` Eh sets an energy-change threshold. It gives
no bound on the physical error, and the orbital gradient measures stationarity
with respect to orbital rotations. Nuclear forces involve a different derivative.

RHF uses a single determinant with a doubly occupied spatial orbital. STO-3G
provides just two basis functions for this molecule. Both approximations affect
the potential, especially as the bond stretches (B.3).

For context, [Pachucki, Phys. Rev. A 82, 032509 (2010)](https://doi.org/10.1103/PhysRevA.82.032509)
reports a nonrelativistic Born-Oppenheimer energy of about `-1.1744759314` Eh
at `r = 1.4011` bohr. This is roughly `0.058` Eh below the G1 result.
G1 is at `1.39839733` bohr, so the comparison only indicates the scale of
the discrepancy. A quantitative error at fixed geometry requires both methods
at the same separation.


## Nuclear forces of H2 with PySCF (B.2)

B.1 gave the RHF/STO-3G energy `U(r)`. B.2 adds the forces on the two nuclei from
the analytic RHF gradient of PySCF, checks their six components with the
symmetries of A.3, and compares them with finite differences of the energy.

### Environment and command

Use the B.1 environment with Matplotlib. From the repository root in PowerShell,

```powershell
$py = "$HOME\venvs\mlip-b\Scripts\python.exe"
& $py -m pip install matplotlib
& $py -m experiments.b2_forces
```

Versions: Python 3.13.1 (Windows, AMD64), NumPy 2.5.5, PySCF 2.15.1,
Matplotlib 3.11.2. Settings as in B.1 (`sto-3g`, `conv_tol=1e-10` Eh,
`max_cycle=50`, one thread). All the tests of the repository passed on this machine
(`& $py -m pytest -q`).

| Constant | Value | Use |
|---|---|---|
| `HARTREE_EV` (CODATA 2022) | 27.211 386 245 981 eV/Eh | energy conversion |
| `BOHR_ANG` (CODATA 2022) | 0.529 177 210 544 Å/a0 | independent checks of B.1 only |
| `pyscf.lib.param.BOHR` | 0.52917721092 Å/a0 | derivation of the forces in Å |

The force factor is `HARTREE_EV / param.BOHR = 51.422 067 475` eV/Å per Eh/a0. Using
the CODATA radius instead would change the forces by a relative `7.1e-10`, i.e.
`1.2e-9` eV/Å at 0.745 Å.

### Code

`mlip.quantum.h2_rhf_energy_and_forces(positions_ang)` returns
`(energy_ev, forces_ev_ang)`: a Python float and a float64 array of shape `(2, 3)`,
in the order of the input nuclei. It runs **one** SCF (`_solve_h2_rhf`), takes the
energy from `mf.e_tot` and the gradient `G` (Eh/a0, shape `(2, 3)`, derivative of
the nuclear repulsion included) from `mf.nuc_grad_method().kernel()` on the same
object. The [PySCF RHF gradient implementation](https://pyscf.org/_modules/pyscf/grad/rhf.html) adds the nuclear term internally. A position `X` in Å is `X / b_P` bohr for PySCF, so

```
U_eV(X) = C_E U(X / b_P),      F_eV/A(X) = -(C_E / b_P) G(X / b_P)
```

with `C_E = HARTREE_EV` and `b_P = param.BOHR`. Input rules and exceptions are
those of B.1, plus a `RuntimeError` stating the distance if the gradient does not
have shape `(2, 3)`, its dtype is not real, or a value is non-finite. `h2_rhf` is unchanged.

With `n = (R2 - R1) / r` and `p = F2 . n = -u'(r)`, the forces are
`F1 = -p n` and `F2 = +p n`; `n` is always recomputed from the rows of `X`.

### Geometries, energies and forces

`t = (-0.4, 0.2, 0.1)` Å, `n* = (2, -3, 6)/7`, `e_z = (0, 0, 1)`.

| Case | Nucleus 1 (Å) | Nucleus 2 (Å) | Direction `n` | Role |
|---|---|---|---|---|
| G1 | `0` | `0.740 e_z` | `e_z` | axial reference |
| G2 | `t + 0.740 n*` | `t` | `-n*` | G1 rotated, translated, permuted |
| M | `0` | `0.745 e_z` | `e_z` | centre of the finite differences |
| G3 | `0` | `0.750 e_z` | `e_z` | second distance of B.1 |

| Case | `r` (Å) | `U` (eV) | `F1` (eV/Å) | `F2` (eV/Å) | `p` (eV/Å) | `d_sum` (eV/Å) | `d_perp` (eV/Å) |
|---|---|---|---|---|---|---|---|
| G1 | 0.740 | -30.388568857 | (0, 0, +1.423342295) | (0, 0, -1.423342295) | -1.423342295 | 1.7e-14 | 0 |
| G2 | 0.740 | -30.388568857 | (-0.406669227, +0.610003841, -1.220007682) | (+0.406669227, -0.610003841, +1.220007682) | -1.423342295 | 1.2e-14 | 2.6e-15 |
| M | 0.745 | -30.380869550 | (0, 0, +1.655215048) | (0, 0, -1.655215048) | -1.655215048 | 2.9e-14 | 0 |
| G3 | 0.750 | -30.372028186 | (0, 0, +1.880200071) | (0, 0, -1.880200071) | -1.880200071 | 1.1e-14 | 0 |

`d_sum = ||F1 + F2||` and `d_perp = ||F2 - p n||` are computed on the raw forces:
they measure the loss of Newton's third law and of alignment with the bond. Both
are at rounding level.

### Transformation G1 to G2

`Q` has columns `(u, v, n*)` with `u = (3, 2, 0)/sqrt(13)` and `v = n* x u`:
`max|Q^T Q - I| = 2.2e-16`, `det Q = 1`, `Q e_z = n*` exactly, and
`P X_G1 Q^T + 1 t^T` reproduces `X_G2` exactly (`P` swaps the two rows).

| Quantity | Measured | Objective |
|---|---|---|
| `abs(U(G2) - U(G1))` | 7.1e-15 eV | 1e-8 eV |
| `max abs(F_G2 - P F_G1 Q^T)` (six components) | 4.8e-15 eV/Å | 1e-8 eV/Å |
| `abs(p(G2) - p(G1))` | 1.2e-14 eV/Å | |

For this combined transformation, the energy is invariant to rounding accuracy.
The forces rotate and follow the nuclei through the permutation. Translation
cancels from the interatomic displacement.

### Finite-difference check at M

With the first nucleus at the origin and the second moved by `±h e_z` from 0.745 Å,
`p_h = -(u(r_m + h) - u(r_m - h)) / (2h)` (energies in eV) is compared with the
analytic `p_an = -1.655215048` eV/Å, on the grid `h_k = 5 x 10^-k` Å, `k = 2..10`.
For `h = 0.005` Å the energies of G3 and G1 are reused. The observed order is
`alpha_k = log(e(h_k)/e(h_{k+1})) / log(h_k/h_{k+1})`.

| `k` | `h` (Å) | `p_h` (eV/Å) | `e(h)` (eV/Å) | `alpha_k` |
|---|---|---|---|---|
| 2 | 5e-2 | -1.539905686547 | 1.153094e-1 | 2.002 |
| 3 | 5e-3 | -1.654067127872 | 1.147920e-3 | 2.000 |
| 4 | 5e-4 | -1.655203569658 | 1.147868e-5 | 2.000 |
| 5 | 5e-5 | -1.655214933578 | 1.147594e-7 | 1.927 |
| 6 | 5e-6 | -1.655215046981 | 1.356824e-9 | -0.678 |
| 7 | 5e-7 | -1.655215054797 | 6.459146e-9 | -1.568 |
| 8 | 5e-8 | -1.655214809659 | 2.386781e-7 | -1.221 |
| 9 | 5e-9 | -1.655211079310 | 3.969027e-6 | -0.701 |
| 10 | 5e-10 | -1.655195092098 | 1.995624e-5 | undefined |

No error is exactly zero. At `h = 0.005` Å, `p_h = -1.654067` eV/Å (the estimate of
B.1) and `p_h / p_an = 0.999306`: the ratio is close to 1, so the unit conversion
is not off by the factors 1.89 or 0.529.

![Absolute error of the centred difference of the energy at 0.745 Å versus the step h](results/b2_forces.png)

The PNG bundled with this revision uses the nine errors printed above. Running
the experiment regenerates it from unrounded results.

The figure shows `e(h)` on log-log axes (units on the axes), a slope-2 guide
anchored at a non-zero point on the large steps, the threshold `1e-5` eV/Å, the
retained step and the step minimising the error.

- **Truncation.** Write `p = -u'(r_m)`. With exact function values the centred
  formula gives `p_h - p = -h² u'''(r_m)/6 + O(h⁴)`. The first three orders are
  close to 2. At `5e-3` and `5e-4` Å the positive signed errors give
  `u'''(r_m) ≈ -275.5` eV/Å³. The second difference of the three analytic forces
  gives a consistent value for `p″ ≈ 275.51` eV/Å³, i.e. a quadratic Taylor
  coefficient of about `137.75` eV/Å³. These estimates share the same RHF model.
- **Small steps.** The smallest sampled error is `1.36e-9` eV/Å at `5e-6` Å.
  For smaller steps the observed orders fluctuate around −1, consistent with
  cancellation. Let `η+` and `η−` be errors in the two energy evaluations, and
  `η_p` the error in the analytic force. Up to arithmetic rounding,

  ```
  p_h - p_an = -h² u'''(r_m)/6 + O(h⁴) - (η+ - η−)/(2h) - η_p.
  ```

  When the differenced energy noise dominates, `h e(h)` estimates
  `|η+ − η−| / 2`. On the last four steps the product is around `1e-14` eV.
  This magnitude is compatible with a few floating-point spacings at 30 eV.
  A common energy offset cancels exactly, so the data cannot bound the absolute
  error in either energy or separate SCF error from rounding.

- **Retained step.** The rule (largest `h` such that `e(h)` and `e(h/10)` are below
  `1e-5` eV/Å) retains **`h = 5e-5` Å**, with `e = 1.148e-7` eV/Å. The step `5e-4` Å
  just fails (`e = 1.148e-5`). The best sampled step is `5e-6` Å
  (`1.357e-9` eV/Å); the retained step is 10 times larger, with an error 85 times
  larger and still about 1/87 of the target. In the fixed-step
  regression check, `h = 5e-4` Å and the tolerance is `1e-4` eV/Å. Passing that
  check is consistent with failing the tighter experimental target at that step.

### Oblique component in G2

Only the `y` coordinate of nucleus 2 is moved by `±h` with `h = 5e-5` Å:

| Quantity | Value (eV/Å) |
|---|---|
| `F2y_diff = -(U(X+) - U(X-)) / (2h)` | -0.610003858 |
| `F2y` (analytic, G2) | -0.610003841 |
| `(3/7) p(G1)` | -0.610003841 |
| `abs(F2y_diff - F2y)` | 1.7e-8 (objective 1e-5) |
| `abs(F2y - (3/7) p(G1))` | 2.6e-15 |

The factor `+3/7`: in G2, `F2 = p n` with `n = -n*`, and the `y` component of `n*`
is `-3/7`, so `n_y = +3/7` and `F2y = (3/7) p`, with `p(G2) = p(G1)` since the
distance is the same.

### Objectives

All the numerical objectives of the experiment are met: `abs(U(G2) - U(G1))` 7.1e-15
eV (1e-8); `d_sum` and `d_perp` at most 2.9e-14 eV/Å on the four geometries (1e-8);
`max abs(F_G2 - P F_G1 Q^T)` 4.8e-15 eV/Å (1e-8); `abs(p_h - p_an)` 1.1e-7 eV/Å at
M with the retained step (1e-5); `abs(F2y_diff - F2y)` 1.7e-8 eV/Å (1e-5). The
experiment used 22 SCF calculations, 4 of them with gradient.

### Interpretation

**Force and local curvature.** At M, `p = -1.655215048` eV/Å implies a positive
local derivative of the RHF energy. The second nucleus is pulled towards the
first. The B.1 secant is consistent with this local result. At the same separation,
Morse predicts repulsion (about `+0.162` eV/Å).

With `d = 0.005` Å the three analytic forces around `r_m = 0.745` Å give

```
u″(r_m) ≈ −[p(r_m+d) − p(r_m−d)] / (2d) = 45.69 eV/Å².
```

For Morse, `q = exp(−a(r−r_e))` gives `V″(r) = 2 D_e a² (2q² − q)`.
This yields **32.97 eV/Å² at 0.745 Å** and **32.00 eV/Å² at 0.750 Å**.
The second value is the curvature at the Morse minimum.

One tangent extrapolation gives `r_m + p(r_m)/u″(r_m) ≈ 0.709` Å for the
RHF force zero. This lies outside the three-point interval. A scan around that
estimate is needed to locate and characterise a minimum.

**Moving basis.** The orbital is a combination of atomic functions centred on the
nuclei. Differentiating `U(x) = E(c(x), x)` with `c^T S c = 1` and the stationarity
`grad_c E = 4 eps_g S c` removes `c' = dc/dx`, and leaves

```
dU/dx = 2 c^T h' c + sum c c c c I' - 2 eps_g c^T S' c + V_NN'
```

Here `h'` and `I'` include derivatives of the atom-centred basis functions.
Stationarity and the derivative of the normalisation constraint eliminate `c'`.
At fixed coefficients, the partial derivative of `E(c, x)` gives the integral
derivatives and `V_NN'`. The additional term `−2 eps_g c^T S' c` comes from the
normalisation constraint. Equivalently, the **total** derivative at the stationary
point is the partial derivative of the constrained Lagrangian
`L = E − 2 eps_g (c^T S c − 1)` at fixed `c` and `eps_g`. This distinguishes the
basis response from the explicit nuclear dependence of the Hamiltonian.
The experiment checks the sum of all terms.

The repulsion `V_NN` contributes `+n / r_b^2` Eh/a0 to the force on nucleus 2 (`r_b = r/a0`)
and pushes the nuclei apart; the total force is attractive because the electronic
part dominates.

**What a sign error would not reveal.** A missing minus sign in `F = -grad U` flips
all the forces. The checks that rely only on symmetry keep passing: the invariance
of `U`, `d_sum`, `d_perp`, `F_G2 = P F_G1 Q^T`, `p(G2) = p(G1)`, and even the
relation `F2y = (3/7) p(G1)`. What fails is the comparison with the energy: the
sign of `p` against the slope of `U` (`p_h` has the opposite sign of `p_an`,
`e(h) ≈ 2 |p|`) and `F2y_diff` against `F2y`.

**Limits of the numerical checks.**

- The finite differences use the same energy. Their agreement supports the relation
  `F = −grad U` for the sampled displacements. The
  physical quality of RHF/STO-3G is the subject of B.3.
- The error of `p_h` is a trade-off between truncation (`h^2 |u'''| / 6`, with
  `u'''` depending on the geometry) and numerical noise (bounded by `delta / h` if each energy error is bounded by `delta`). The best sampled step
  (`5e-6` Å) holds for this geometry and this double-precision calculation;
  the SCF threshold gives no bound on `delta`.
- At the retained step the agreement is `7e-8` in relative value, and `1e-9` at the
  best step. The check therefore cannot distinguish `b_P` from the CODATA radius
  (`7.1e-10`); the choice of `b_P` rests on the derivation (`X / b_P`), not on
  this numerical comparison.
- Symmetry alone cannot detect an overall sign reversal. The energy differences
  directly check the axial force at M and one oblique component at G2. Rotational
  equivariance checks all six components for the combined G1-to-G2 transformation.
  Extending these checks to several independent bond directions requires a larger
  molecule.


## Dissociation of H2 with RHF and full CI (B.3)

In STO-3G, full configuration interaction (FCI) moves the estimated minimum
from **0.7122 to 0.7349 Å** and deepens the well by **0.539 eV** relative
to restricted Hartree–Fock (RHF). At 5 Å the FCI curve is within 2 micro-eV
of the energy of the two isolated atoms. The RHF curve is still 9.09 eV above it.

![H2 dissociation energies, a close-up of both wells and natural occupations](results/b3_dissociation.png)

- **A. Dissociation.** Both methods use the same zero in each basis.
  The six cc-pVDZ samples include two nearly coincident points at 0.740 Å and
  0.74143 Å. The lines connect the STO-3G samples.
- **B. Shape of the wells.** Only this panel subtracts each method's lowest
  sampled energy on the regular 0.680–0.780 Å grid. Open circles mark grid
  minima. Compare well depths in panel A or in the table below.
- **C. Natural occupations.** The STO-3G singlet FCI state evolves from one
  dominant configuration towards a combination of two configurations.
  The RHF occupations remain 2 and 0.

### Reproducing the calculation

Use the B.2 environment. Run the following commands in PowerShell from the
repository root.

```powershell
$py = "$HOME\venvs\mlip-b\Scripts\python.exe"
& $py -m experiments.b3_dissociation
& $py -m pytest -q tests/test_quantum_fci.py
```

The reported run used Python 3.13.1 (Windows, AMD64), NumPy 2.5.5,
PySCF 2.15.1 and Matplotlib 3.11.2. The calculation uses one PySCF thread,
neutral molecules, RHF and singlet FCI with `conv_tol=1e-10`. In the revised
code the iteration limit is explicitly set to 50 for both solvers. Small FCI
problems can be diagonalised directly.

The [CSV](results/b3_dissociation.csv) contains **43 basis–distance pairs
at 37 distinct distances**. There are 36 grid points in STO-3G from 0.4 to 5 Å,
five of them repeated in cc-pVDZ (0.740, 1.000, 1.500, 2.500 and 5.000 Å),
and one additional reference geometry in both bases. The computation used
43 RHF calculations, 43 FCI calculations and two atomic calculations.

The reference point `r* = 1.4011 a0` is converted with `param.BOHR` to
0.741430190220012 Å. [Pachucki (2010)](https://arxiv.org/abs/1007.0322)
reports the nonrelativistic, clamped-nuclei energy
`E_ref(r*) = -1.1744759314002167` Eh. The isolated-atom limit is
`2 E_H,exact = -1` Eh, giving `W_ref(r*) = -4.747732` eV. This is a fixed-geometry
Born–Oppenheimer reference. An experimental dissociation energy from the lowest
vibrational level would also involve nuclear motion.

### Method and data

- `mlip/quantum.py` provides `h_atom_energy_ha(basis)` for isolated H
  (`charge=0`, `spin=1`, ROHF) and `h2_rhf_fci(positions_ang, *, basis)`
  for singlet H2. The latter returns total energies, the spin diagnostic,
  all natural occupations, the trace of the density matrix and convergence flags.
  Both functions raise `RuntimeError` on non-convergence.
- `experiments/b3_dissociation.py` reuses the same RHF object for FCI and the
  matrix reconstruction. The [PySCF FCI interface](https://pyscf.org/_modules/pyscf/fci.html)
  includes the nuclear repulsion in the total energy for `fci.FCI(mf, singlet=True)`.
  Each H atom is computed once per basis in its own atomic basis.
- Each CSV row reports `basis`, `r_ang`, `is_r_star`, `norb`, `e_atom_ha`,
  `e_rhf_ha`, `e_fci_ha`, `e_corr_ha`, `w_rhf_ev`, `w_fci_ev`, `n1`, `n2`,
  `trace_gamma`, `s2`, `rhf_converged` and `fci_converged`. The two largest
  occupations are saved. The trace and occupation checks use all orbitals.

For method $M$ in basis $B$, the signed binding energy and correlation energy are

$$
W_M^B(r) = U_M^B(r)-2E_{\mathrm H}^B,\qquad
E_{\mathrm{corr}}^B(r) = U_{\mathrm{FCI}}^B(r)-U_{\mathrm{RHF}}^B(r)\leq 0 .
$$

Here $U$ is the total energy at fixed nuclei. The RHF determinant belongs
to the FCI variational space. The inequality holds in a common basis.

### Numerical checks

The original run met the following criteria. The
[published energies at 0.740 Å](https://publica-rest.fraunhofer.de/server/api/core/bitstreams/25af0564-9ded-4fb8-94c4-85d89cbae4f4/content)
are rounded to 12 decimal places. In STO-3G, the full two-electron,
two-orbital active space covers the entire orbital basis.

| Quantity | Reported value | Acceptance criterion in the script |
|---|---:|---:|
| Absolute RHF deviation at 0.740 Å | 4.254e-13 Eh | < 1e-7 Eh |
| Absolute FCI deviation at 0.740 Å | 4.976e-13 Eh | < 1e-7 Eh |
| Largest absolute deviation in the two-state reconstruction | about 4.4e-16 Eh | < 1e-8 Eh |
| Largest signed `U_FCI - U_RHF` | −9.788e-3 Eh | < 1e-8 Eh |
| Largest absolute `s2` for FCI | 0 | < 1e-7 |
| Largest absolute deviation of the sum of occupations from 2 | 1.3e-15 | < 1e-8 |
| Largest occupation excess outside [0, 2] | none at reported precision | < 1e-8 |
| Absolute deviations from the three rounded B.2 energies | 3.6e-10, 6.2e-12, 8.0e-11 eV | < 1e-9 eV each |

**Two-state reconstruction.** In STO-3G the even singlet sector is spanned
by the two doubly occupied configurations $g^2$ and $u^2$. The open-shell
singlet has odd parity. In atomic units, with real orbitals and chemists'
integral notation,

$$
H_+=\begin{pmatrix}A&K\\K&D\end{pmatrix},\qquad
A=2h_{gg}+(gg|gg)+V_{NN},\quad D=2h_{uu}+(uu|uu)+V_{NN},\quad K=(gu|gu).
$$

The RHF energy equals $A$. The lower eigenvalue
$(A+D)/2-\sqrt{(A-D)^2/4+K^2}$ gives the ground-state FCI energy.
The reconstruction uses the same PySCF integrals and a separate diagonalisation formula.

| Distance (Å) | AO overlap $s$ | $K$ (Eh) |
|---:|---:|---:|
| 0.740 | 0.659873122 | 0.1812104620 |
| 1.500 | 0.256786336 | 0.2295359361 |
| 5.000 | 0.000107834 | 0.3343852548 |

As the atoms separate, $A-D$ tends to zero while $K$ remains positive.
The two **diagonal elements** become equal in the limit. The two eigenvalues
of this matrix remain separated by $2K$ in that limit.

### Minima in STO-3G

The local parabola uses the three regular grid points around each sampled
minimum. The extra point `r*` is excluded. For $d=0.005$ Å and
$D_w=w_- -2w_0+w_+>0$, the estimated vertex is

$$
\widehat r_e=r_i+\frac{d(w_--w_+)}{2D_w},\qquad
\widehat W_{\min}=w_0-\frac{(w_+-w_-)^2}{8D_w}.
$$

| Method | Grid minimum (Å) | Grid energy (eV) | Interpolated distance (Å) | Interpolated energy (eV) |
|---|---:|---:|---:|---:|
| RHF | 0.710 | −5.016067388 | 0.712240 | −5.016208958 |
| FCI | 0.735 | −5.554995971 | 0.734892 | −5.554996243 |

The shift is +0.022652 Å. The gain of 0.539 eV compares the minima at two
different distances. At the single reference distance `r*`, the gain is
0.560 eV in STO-3G.

Extrapolating the three B.2 forces gave 0.7088 Å (linear approximation,
`k_m = 45.6858` eV/Å²) and 0.7120 Å (quadratic approximation). The latter
lies about 0.0002 Å from the interpolated RHF minimum. This agreement does
not establish the accuracy of the last decimal places. The grid was not
refined to quantify interpolation error. Six cc-pVDZ points are too sparse
for a comparable estimate.

### Molecular energy error at the reference geometry

The positive energy lowering $-E_{\mathrm{corr}}^B$ measures the correlation
recovered by FCI within basis $B$. The remaining molecular error measures
basis incompleteness under the same physical assumptions.

$$
U_{\mathrm{RHF}}^B-E_{\mathrm{ref}}=
(U_{\mathrm{RHF}}^B-U_{\mathrm{FCI}}^B)+(U_{\mathrm{FCI}}^B-E_{\mathrm{ref}}).
$$

| Basis | Total RHF error (mEh) | Correlation recovered (mEh) | Remaining FCI error (mEh) |
|---|---:|---:|---:|
| STO-3G | 57.7932 | 20.5871 | 37.2061 |
| cc-pVDZ | 45.7607 | 34.6995 | 11.0612 |

The identity holds to 1e-14 Eh in the reported run. The RHF error drops by
12.03 mEh. The residual FCI error drops by 26.14 mEh while the correlation
energy recovered increases by 14.11 mEh. RHF uses a single determinant in
either basis. A small difference between FCI and RHF in a limited orbital
space can underestimate the importance of correlation.

### Binding energy error at the same geometry

The calculated atomic energies are −0.466581849557 Eh in STO-3G and
−0.499278403420 Eh in cc-pVDZ. The errors relative to −0.5 Eh enter twice.

$$
W_{\mathrm{FCI}}^B-W_{\mathrm{ref}}=(U_{\mathrm{FCI}}^B-E_{\mathrm{ref}})
                -2(E_{\mathrm H}^B-E_{\mathrm H}^{\mathrm{exact}}).
$$

| Basis | RHF binding (eV) | FCI binding (eV) | Twice the atomic error (mEh) | FCI binding error (eV) |
|---|---:|---:|---:|---:|
| STO-3G | −4.993807 | −5.554011 | 66.8363 | −0.806279 |
| cc-pVDZ | −3.541792 | −4.486013 | 1.4432 | +0.261719 |

The STO-3G FCI result overbinds by 29.6302 mEh because the combined error
of the fragments exceeds the molecular error. The cc-pVDZ FCI result
underbinds by 9.6180 mEh. Each total energy obeys a variational bound.
The difference of those errors can have either sign. Error cancellation
explains why RHF/STO-3G happens to be closer to the reference binding
energy than FCI/STO-3G at this geometry.

### Dissociation and ionic character

At 5 Å a small interaction may remain. The isolated-atom reference preserves
the RHF dissociation error, which would disappear if each curve were shifted
to its own value at the last grid point.

| Quantity at 5 Å | STO-3G | cc-pVDZ |
|---|---:|---:|
| `W_RHF` (eV) | +9.092381 | +6.435830 |
| `W_FCI` (eV) | −1.7093e-6 | −8.3549e-5 |
| `E_corr` (mEh) | −334.1389 | −236.5155 |
| Largest two FCI occupations | 1.000737 / 0.999263 | 1.005681 / 0.994318 |

The cc-pVDZ occupations beyond the first two sum to about $4.28\times10^{-7}$
at 5 Å. The finite-distance residual alone does not identify its physical
or numerical contributions. The **magnitude** of the STO-3G correlation
energy grows from 20.6 mEh at `r*` to 334.1 mEh at 5 Å.

**Configuration weights in STO-3G.** In the even singlet sector write
$\Psi=c_g|g^2\rangle+c_u|u^2\rangle$ with real, normalised coefficients.
The one-electron density is diagonal in this basis. For the ground state
on this grid, $n_1=2c_g^2$ and $n_2=2c_u^2$. Thus $n_2/2$ is the weight
of the doubly occupied antibonding configuration.

**A local definition of ionic character.** At finite distance the original
atomic functions overlap. Define orthonormal local orbitals
$L=(g+u)/\sqrt{2}$ and $R=(g-u)/\sqrt{2}$. With a common singlet spin factor,
let $I=(LL+RR)/\sqrt{2}$ and $C=(LR+RL)/\sqrt{2}$. Then

$$
|g^2\rangle=\frac{I+C}{\sqrt{2}},\qquad
|u^2\rangle=\frac{I-C}{\sqrt{2}},\qquad
P_I=\frac{|c_g+c_u|^2}{2}.
$$

The RHF determinant has $P_I=1/2$ in this convention. For the lower eigenstate,
$K>0$ implies $c_gc_u<0$. Substituting the occupations gives
$P_I=(1-\sqrt{n_1 n_2})/2$. This formula uses the relative sign and the
two-configuration model. The occupations alone do not generally specify
ionic character.

| Distance (Å) | $n_1$ | $n_2$ | Weight of $u^2$ | FCI ionic weight in the local basis |
|---:|---:|---:|---:|---:|
| 0.740 | 1.974668 | 0.025332 | 0.012666 | 0.388171 |
| 1.500 | 1.747377 | 0.252623 | 0.126312 | 0.167800 |
| 5.000 | 1.000737 | 0.999263 | 0.499631 | 1.36e-7 |

The table uses unrounded occupations from the CSV. At dissociation the
opposite signs cancel the ionic contributions and the covalent state remains.
In fact, the combinations $(|g^2\rangle\pm|u^2\rangle)/\sqrt{2}$ both have
occupations $(1,1)$, yet one is ionic and the other covalent in this convention.

**Energy in the limit.** In STO-3G write $J_{aa}=(aa|aa)=0.774605944$ Eh.
At infinite separation each covalent product has energy $2E_{\mathrm H}^B$,
and each ionic product has the additional repulsion $J_{aa}$. It follows that
$W_{\mathrm{RHF}}\to J_{aa}/2=10.539051$ eV and $W_{\mathrm{FCI}}\to 0$.
Retaining the leading ionic attraction gives $(J_{aa}-1/r)/2$ in atomic
units with $r$ in bohr, about 9.099 eV at 5 Å. The full RHF calculation gives
9.092 eV at that finite distance.

### Implications for learning a potential

A model trained on RHF data can reproduce every energy accurately and still
inherit a large dissociation error. FCI/STO-3G gives the expected neutral
fragment limit for H2, with a binding error of about 0.81 eV near equilibrium.
It provides a consistent, inexpensive reference for the next numerical exercises.
Its quantitative accuracy remains limited by the orbital basis.


## H3: the two lowest doublets in FCI/STO-3G (B.4)

A third H atom approaches a rigid H2 molecule (`r = 0.740` Å). We follow the
two lowest doublets of neutral H3 along two cuts. The central question is whether
one can differentiate the energy of the lowest doublet through the equilateral
geometry. Even when all nine roots converge, this can fail.

**Main result.** All 60 spectra pass the spin and convergence checks.
Three of the 39 lateral geometries are flagged for single-state forces. Across
the triangle the lowest two doublets exchange character while their joint
subspace changes little. A centred difference at the triangle would hide a
sharp change in slope. Answer 5 quantifies this using the saved CSV.

The reference is the H + H2 threshold of B.3,
`E_sep = E_H + U_FCI(H2, 0.740 Å) = -1.6038656840457777` Eh.
We report `W_j = C_E (U_j - E_sep)` with `C_E = 27.211386245981` eV/Eh.

### Environment and command

Same environment as B.3 (PowerShell, `$py` defined as in B.1):

```
& $py -m experiments.b4_h3
& $py -m pytest -q tests/test_quantum_h3.py
```

The original run used Python 3.13.1 (Windows, AMD64), NumPy 2.5.5, PySCF 2.15.1
and Matplotlib 3.11.2. The tests passed locally for that run. The data below
come from those CSV files. The threshold is read from `results/b3_dissociation.csv` (row `sto-3g`, 0.740 Å,
`is_r_star=0`), without rounding: `E_H = -0.46658184955727533` Eh and
`U_FCI = -1.1372838344885023` Eh. Each geometry costs one complete FCI
(`lib.num_threads(1)`).

### Code

`mlip/quantum.py` gets two public functions (the interfaces of B.1 to B.3 are
unchanged):

- `h3_fci_spectrum(X)`: `mol` with `charge=0`, `spin=1`, `symmetry=False`; Löwdin orbitals
  `C = S^(-1/2)` from the atomic overlap (an error is raised if the smallest eigenvalue of
  `S` is at most `1e-10`); `fci.FCI(mol, C, singlet=False)` with 9 roots
  (`pspace_size=9`, `davidson_only=False`, `conv_tol=1e-10` Eh); `spin_square` of each
  root. The result holds the energies (nuclear repulsion included), the nine 3 x 3 CI
  arrays, `<S^2>`, the labels doublet / quartet / unresolved (tolerance `1e-7`), the
  doublet indices sorted by energy, `mol`, `C`, and a `status` (`ok`, `invalid` or
  `spin_unresolved`) with its `cause`. Diagnosed solver failures retain partial
  results. Invalid input raises `ValueError`. The experiment records exceptions
  separately so that the rest of the sweep can proceed.
- `h3_state_overlap(state_x, state_y, ranks=(0, 1))`: `S_XY = gto.intor_cross(...)`,
  `T = C_X^T S_XY C_Y` (orbitals of X first), `O_ij = fci.addons.overlap(v_i, w_j, 3, (2, 1), s=T)`,
  `P = O**2`, singular values of `O`, and `sigma2_min`. The rows of `P` are not renormalised.

`experiments/b4_h3.py` contains `geometry(r, R, cut)` (3 x 3 float64 array, `cut` is `axial`
or `lateral`), the lists of points, the decision rules and the output. An independent
form of the CI overlap, the sum over products of minors of `T`, is computed for every pair
and compared with PySCF. The revised report requires a valid equilateral
reference, 58 neighbouring pairs and one separate pair across the crossing.
It checks both the range of the overlaps and the completeness of the independent
comparisons. Missing values cannot count as successful comparisons.

### Geometries

`R1 = (-r/2, 0, 0)`, `R2 = (r/2, 0, 0)`, `R3 = (R, 0, 0)` (axial) or `(0, R, 0)` (lateral).
`R_tri = sqrt(3)/2 r = 0.6408587988004846` Å (not rounded) and `delta = R - R_tri`.

| Cut | Points | Count |
|---|---|---|
| axial | `R = (50 - 2k)/10`, k = 0..20 (5.0 to 1.0 Å) | 21 |
| lateral | the same 21 values, plus 0.900, 0.800, 0.750 Å, plus `R_tri + delta` with `delta` in {0, +-0.080, +-0.040, +-0.020, +-0.010, +-0.005, +-0.001, +-0.0001} | 39 |

Each list is sorted by decreasing `R`; there are 60 spectra and 20 + 38 = 58 neighbouring
pairs. Identifiers: `ax_R5.0000`, `lat_R0.9000`, `lat_d+0.0400`, `lat_d+0.0000`, ...

### Files in `results/`

- `b4_h3.csv`: one row per geometry; `id`, `cut`, `source`, `R_ang`, the three distances
  (`d12_ang`, `d13_ang`, `d23_ang`), `delta_ang` (lateral cut only), the energies of D0, D1, D2
  and of the quartet (`e_*_ha`), `s2_d0`, `s2_d1`, `s2_quartet`, `quartet_rank` (1 to 9, 1 is the
  lowest of the nine states), `doublets_below_quartet`, `w0_ev`, `w1_ev`, `delta01_ev`,
  `delta12_ev`, the checks (`ortho_err`, `s_min`, `spin_dev_max`, `ci_orth_err`),
  `converged`, `status`, `reasons`, `cause`, and `e_all_ha`, `s2_all` (the nine energies and
  `<S^2>` separated by `;`, retained when available).
- `b4_links.csv`: one row per neighbouring pair, `id_x` (larger `R`) and `id_y`; `p00`, `p01`, `p10`,
  `p11`, `sigma2_min`, the `domain` of validity (`state_and_plane`, `plane_only`, `raw_only`,
  `unavailable`), the flags `switch`, `weak_link`, `weak_plane` (empty when the diagnostic is not
  valid), `reasons`, `cause` (why a field is empty), `controls_ok` and `minors_err`.
- `b4_cross.csv`: the non-adjacent pair `lat_d+0.0400` to `lat_d-0.0400`, same columns, kept
  apart from the 58 pairs.
- `b4_h3.png`.

![W0 and W1, gap Delta01 near R_tri, overlaps between neighbours](results/b4_h3.png)

Panel A shows the interaction energies. The three flagged points overlap at
this scale. Panel B resolves them in the inset (mÅ and meV). Panels C and D
use the midpoint of each pair. The lateral coordinate uses a symmetric log
scale. Shading marks a flag or a restricted domain. Open symbols are raw
state overlaps on `plane_only` links. Only the subspace diagnostic is
interpreted there. Missing data interrupt the corresponding lines.

### Numerical checks

The following values refer to the original run.

| Control | Measured | Threshold |
|---|---|---|
| `E_H`, `U_FCI(H2)`, `E_sep` against the document | 5.6e-17, 0, 2.2e-16 Eh | 1e-9 Eh |
| three distances positive and finite | 60 / 60 | all |
| `max abs(C^T S C - I)` | 2.665e-15 | `< 1e-10` |
| nine converged states | 60 / 60 | 60 |
| `max abs(<S^2> - S(S+1))` (identified states) | 2.665e-15 | `< 1e-7` |
| eight doublets and one quartet | 60 / 60 | 60 |
| `Delta01` at the equilateral triangle | 4.834e-14 eV | `< 1e-7` eV |
| `P_ij` and `sigma2_min` | between 5.0e-36 and 0.99999997844 | `[0, 1 + 1e-8]` |
| `fci.addons.overlap` against the sum over minors of `T` | 1.1e-15 | `< 1e-9` |

The CI vectors are orthonormal to 4.5e-14 (information only). The status is `ok` at the 60
geometries: no point is invalid or has an unresolved spin, so no failure had to be recorded.
The lateral point `lat_d+0.0000` has three equal distances (max minus min is exactly 0).

### First points

| Point | `d12`, `d13`, `d23` (Å) | `U0 - E_sep` (Eh) | `W0` (eV) | `W1` (eV) | `Delta01` (eV) | Quartet rank |
|---|---|---|---|---|---|---|
| axial, R = 5 | 0.740, 5.370, 4.630 | -2.082e-8 | -5.665e-7 | +16.503953 | 16.503953 | 3 |
| lateral, R = 5 | 0.740, 5.014, 5.014 | +9.56e-9 | +2.601e-7 | +16.503990 | 16.503989 | 3 |
| lateral, `R_tri + 0.040` | 0.740, 0.774899, 0.774899 | +0.389083 | +10.587501 | +11.901996 | 1.314496 | 3 |
| lateral, `R_tri` | 0.740, 0.740, 0.740 | +0.442543 | +12.042207 | +12.042207 | 4.8e-14 | 3 |

`<S^2>` of D0 and D1 is 0.75 at all four points. These points are reused in the sweep.
The three distances of the equilateral point are equal, which was checked before reading
`W0 = W1 = 12.042` eV at the symmetry point. Along the lateral cut the lowest doublet goes
from the fragment threshold to 12.04 eV above it at the triangle (`W0` of the rigid dimer,
not a barrier of a relaxed path: see the limits). `W1` goes through a shallow minimum near
11.84 eV around `R = 0.72` to 0.75 Å before it meets `W0`.

### Answers

**1. Distance to the fragmentation threshold at 5 Å.** `W0 = -5.665e-7` eV on the axial cut
and `+2.601e-7` eV on the lateral cut (`-2.08e-8` and `+9.6e-9` Eh): the ground doublet is
within a microelectronvolt of the H + H2 threshold on both cuts. At finite distance
the sign need not be the same on the two cuts. These numbers alone do not separate
a physical interaction from finite-basis effects. With nine roots in a nine-dimensional
space, direct diagonalisation is available. The configured `conv_tol` is not an
error bound on an interaction energy. The first excited doublet is about 16.50 eV
above the reference on both cuts.

**2. Rank of the quartet; why `spin=1` is not enough.** With 1 for the lowest of the nine states,
the quartet has rank 3 at 58 of the 60 geometries: all 39 lateral points and the axial points
from `R = 5.0` to 1.4 Å (19 points). It has rank 4 at the axial points `R = 1.2` and 1.0 Å,
where D2 falls below it. It is never one of the two lowest states, but it is only just above
D1 far away: the gap `U_quartet - U_D1` at 5 Å is `+4.4e-5` eV on the axial cut and `+1.6e-6` eV
on the lateral cut (my arithmetic from `b4_h3.csv`; D1 and the quartet differ by `1.6e-6` Eh
and `5.7e-8` Eh). This near-degeneracy is what one expects when the third atom is far from an H2
fragment which has a triplet-like partner, but I did not test this interpretation.
In this calculation `spin=1` sets `N_alpha - N_beta = 2 M_S = 1`, hence `M_S = 1/2`.
There are `C(3,2) C(3,1) = 9` determinants in this sector. The unique determinant
with `M_S = 3/2` implies a single quartet, which contributes one component to the
`M_S = 1/2` sector. The eight remaining components are doublets. We assign the
spin using `<S^2>/hbar^2` (0.75 or 3.75), then rank the doublets by energy.
At 58 points a naive assignment of the third energy to D2 would select the quartet.

**3. What the overlaps show near `R_tri`.**

*Gap.* Near the triangle, the data support a leading term proportional to
`abs(delta)`. Energies are in eV, distances in Å and ratios to distance in eV/Å.

| `abs(delta)` | `Delta01` at `-delta` | `Delta01` at `+delta` | ratio at `-delta` | ratio at `+delta` | `Delta01(+)/Delta01(-)` |
|---|---|---|---|---|---|
| 0.0001 | 3.435081e-3 | 3.434307e-3 | 34.350806 | 34.343073 | 0.999775 |
| 0.001 | 3.438564e-2 | 3.430831e-2 | 34.385644 | 34.308315 | 0.997751 |
| 0.005 | 0.172706 | 0.170773 | 34.541272 | 34.154618 | 0.988806 |
| 0.010 | 0.347376 | 0.339643 | 34.737644 | 33.964279 | 0.977737 |
| 0.020 | 0.702733 | 0.671789 | 35.136625 | 33.589441 | 0.955967 |
| 0.040 | 1.438416 | 1.314496 | 35.960400 | 32.862392 | 0.913849 |
| 0.080 | 3.017509 | 2.519465 | 37.718858 | 31.493315 | 0.834949 |

The two innermost ratios give an opening rate of about 34.35 eV/Å.
Half this rate is `kappa ≈ 17.17` eV/Å. If the coefficient `a` of the two-level
Hamiltonian is in Eh/Å, then `kappa = C_E abs(a)`. The asymmetry at larger
distances shows the limits of this linear approximation. At the triangle
`Delta01 = 4.8e-14` eV. The local estimate `0.010/34.35 ≈ 0.00029` Å for the
half-width of the flagged region is consistent with the three flagged points.
One cut is insufficient to establish the two-dimensional shape of a cone.

*Neighbours.* For the 54 pairs with a valid state diagnostic, no pair has `switch`, `weak_link` or
`weak_plane`. `sigma2_min` is never below 0.911 on the axial cut and 0.928 on the lateral cut. The
four pairs touching a point with `low_gap` are in the next table.

| Pair | `P00` | `P01` | `sigma2_min` | Domain |
|---|---|---|---|---|
| `lat_d+0.0010` to `lat_d+0.0001` | 0.999998 | 4.7e-27 | 0.999998 | plane only |
| `lat_d+0.0001` to `lat_d+0.0000` | 0.232564 | 0.767436 | 0.99999998 | plane only |
| `lat_d+0.0000` to `lat_d-0.0001` | 0.767436 | 0.232564 | 0.99999998 | plane only |
| `lat_d-0.0001` to `lat_d-0.0010` | 0.999999 | 7.3e-24 | 0.999998 | plane only |

At exact degeneracy an orthogonal change of basis within the eigenspace
changes the individual entries of `P`, including the values 0.23 and 0.77
above. Under independent changes of basis, `O` becomes `Q_X^T O Q_Y`,
which preserves its singular values. On both central links `sigma2_min` is
about 0.99999998. This indicates nearly coincident planes. The values
`switch` and `weak_link` are left empty for all four links.

*Across the crossing.* The pair `lat_d+0.0400` to `lat_d-0.0400` (`b4_cross.csv`) has
`P = [[9.5e-29, 0.986339], [0.995568, 8.6e-29]]` and `sigma2_min = 0.986339`. The domain is
`state_and_plane` (`delta01` is 1.31 and 1.44 eV, `delta12` is 23.9 and 25.0 eV): `switch` and
`weak_link` are true and `weak_plane` is false. D0 on each side projects
predominantly onto D1 on the opposite side. Following the lowest energy and
following electronic character give different assignments. Both endpoints
pass the gap criterion, yet the segment between them contains the triangle.

The row sums of `P` are approximately 0.986 and 0.996. The missing squared norm
is outside the retained two-dimensional subspace at the other geometry. We
keep these sums as measured. The minimum `Delta12` is about 2.03 eV on the
lateral cut and 3.75 eV on the axial cut, well above the 0.010 eV threshold.

*Step dependence.* Between 5.0 and 4.8 Å, `P00` is about 0.9314 on both cuts.
For steps of 0.1 and 0.05 Å along the lateral cut, values near 0.981 and
0.995 are observed. The atomic basis moves with the nuclei. In particular
`T_33` is the overlap of two Löwdin orbitals, generally different from
`(S_XY)_33` for the raw atomic functions. A displaced hydrogenic 1s orbital
suggests the right order of magnitude at large separation, but the overlap
also depends on the electronic state and geometry. Interpret the 0.80
criterion together with the actual step.

**4. Points to discard or to review.**

| Identifier | Reason | Value |
|---|---|---|
| `lat_d+0.0001` | `low_gap`: remove from the single-state batch | `Delta01 = 3.434e-3` eV |
| `lat_d+0.0000` | `low_gap` (equilateral triangle) | `Delta01 = 4.8e-14` eV |
| `lat_d-0.0001` | `low_gap` | `Delta01 = 3.435e-3` eV |

The four pairs of the previous table are in the `plane_only` domain (`endpoint_low_gap`). No point
has `third_close`, `invalid` or `spin_unresolved`. None of the 54 fully
interpretable neighbouring links is flagged. The separate pair across the
crossing does have `switch` and `weak_link`. The two points at `delta = ±0.0010` Å
have gaps near 0.0343 eV. They pass the point threshold only. Their use for
forces still depends on the displaced geometries.

**5. Why a centred difference can be misleading.**

Write $\bar W=(W_0+W_1)/2$ and $\Delta_{01}=W_1-W_0$. The exact identity
$W_0=\bar W-\Delta_{01}/2$ separates two effects. The mean level can have
a nonzero slope $m$ even where the gap closes. In the notation of B.4, page 5,
$m=C_E\,\partial_1 t(0,0)$ along this cut. A local first-order model is

$$
W_0(\delta)=W_*+m\delta-\kappa\lvert\delta\rvert+O(\delta^2).
$$

The limiting slopes in this model are $m+\kappa$ on the left and
$m-\kappa$ on the right. The half-opening fixes half the slope change. Three entries from `results/b4_h3.csv` illustrate why.

| Displacement (Å) | $W_0$ (eV) |
|---:|---:|
| -0.0001 | 12.042671114149 |
| 0 | 12.042206612118 |
| +0.0001 | 12.038308404926 |

For $h=10^{-4}$ Å, the left and right secants are
$(W_0(0)-W_0(-h))/h=-4.645$ eV/Å and
$(W_0(h)-W_0(0))/h=-38.982$ eV/Å. These are finite-step estimates.
Their arithmetic mean is the centred slope, $-21.814$ eV/Å.
Changing its sign would give a plausible-looking force of $+21.814$ eV/Å
on atom 3 along the lateral direction, although the model has no unique
derivative at the triangle.

On this cut a step with $h>\lvert\delta\rvert$ straddles the triangle.
A small positive gap alone does not prove a singularity. For a conservative
dataset, check the centre, both displaced spectra and their overlaps for
each coordinate. A failed component excludes the configuration from the
joint energy-and-force dataset. Keep its diagnostics.

### Limits

- The dimer is rigid at 0.740 Å. Two cuts do not give an optimal reaction path or a relaxed
  exchange barrier; `W0 = 12.04` eV at the triangle is the energy of this rigid geometry in a
  minimal basis, not a barrier.
- The basis is STO-3G, the one evaluated in B.3. The FCI is exact in this basis only.
- The thresholds (`tau_E = 0.010` eV, 0.80, `1e-7` for the spin) are choices of this mission and
  select cases to inspect; they do not guarantee the accuracy of the forces.
- Reported secants, the gap opening and the width of the flagged region are
  finite-grid estimates. No mixed-spin root was observed. Spin purification
  was therefore unnecessary for this run and remains unimplemented.

### Implementation references

- [PySCF molecular inputs and spin convention](https://pyscf.org/user/gto.html)
- [FCI factory and nuclear energy](https://pyscf.org/_modules/pyscf/fci.html)
- [Full-space diagonalisation](https://pyscf.org/_modules/pyscf/fci/direct_spin1.html)
- [CI overlap for non-orthogonal orbital sets](https://pyscf.org/_modules/pyscf/fci/addons.html)


## B.5 — FCI energies and Cartesian forces for H₂ and H₃

**The first batch contains 30 geometries, 30 energies and 234 Cartesian force
components.** The generator retains the two displaced energies behind every
force component, together with the corresponding electronic-state diagnostics.
The 468 displacements belong to their centres. They are never additional
training examples.

![Energies relative to isolated atoms, dimer force tangents and independent B.4 overlays](results/b5/b5_dataset.png)

### Physical convention

All molecules are neutral. We solve the full configuration interaction (FCI)
problem in STO-3G. For H₂ we retain the lowest singlet. For H₃ we identify the
eight doublets and the quartet in the $M_S=1/2$ sector before selecting the
lowest doublet $D_0$. The total energy $U_N$ in hartree includes nuclear
repulsion. The common atomic reference is
$E_{\mathrm H}=-0.46658184955727533$ hartree, obtained with ROHF for one electron
in the same basis. With $C_E=27.211386245981$ eV per hartree,

$$
E_N=C_E(U_N-N E_{\mathrm H}),\qquad
F_{i\alpha}^{(h)}=-C_E
\frac{U_N(X+h e_{i\alpha})-U_N(X-h e_{i\alpha})}{2h}.
$$

Here $h=5\times10^{-5}$ Å and $e_{i\alpha}$ changes one Cartesian coordinate
of one nucleus. All force components are evaluated separately, including those
expected to vanish by symmetry. The FCI energy is used on both sides. All
positions are in Å, energies for learning in eV and forces in eV/Å.

| System | Configuration parameters | Centres | FCI calls | Overlap matrices |
|---|---|---:|---:|---:|
| H₂ | 12 bond lengths from 0.550 to 2.000 Å | 12 | 156 | 0 |
| H₃ | $r=0.740$ Å, $\theta=0°,45°,90°$, $R=1.0,1.2,1.6,2.0,2.6,3.0$ Å | 18 | 342 | 486 |
| Total | | **30** | **498** | **486** |

The 12 bond lengths and 18 trimer positions are specified in
[the series manifest](results/b5/manifest.json). For H₃ the first two
nuclei are at $(\pm r/2,0,0)$ and the third is at
$(R\cos\theta,R\sin\theta,0)$. The dimer length is fixed only at each
trimer centre. Displaced structures are unconstrained.

### Electronic selection

For H₂, require converged RHF and singlet FCI and an absolute spin deviation
below $10^{-7}$. For H₃ require the nine converged roots, the B.4 spin
assignment, a maximum orbital orthonormality error below $10^{-10}$ and
$\Delta_{01},\Delta_{12}>0.010$ eV. These conditions apply to the centre and
all displacements. Each trimer force component uses the three comparisons
$(X_-,X)$, $(X,X_+)$ and $(X_-,X_+)$, using the orbital overlap between the
two geometries. Require a valid state and plane, $P_{00}\ge 0.80$,
$P_{01}\le P_{00}$ and $\sigma_{\min}^2\ge 0.80$. If any required label
fails, exclude the entire centre and retain the cause.

The smallest observed $\Delta_{01}$ and $\Delta_{12}$ are 8.72717 and
2.03065 eV, respectively. The minima of $P_{00}$ and $\sigma_{\min}^2$ are
0.999999964467 and 0.999999896551. Rounding to six significant digits
hides the small deviations from unity. These margins are consistent with
well-separated doublets over the sampled displacements.

### A force reconstructed from the stored energies

For `h3_r0740_a045_R1600`, component `3y`, the records give

| Key | Raw FCI energy (hartree) |
|---|---:|
| `3y-` | −1.5807935150617407 |
| `center` | −1.580795735227122 |
| `3y+` | −1.5807979552850195 |

$$
 F_{3y}^{(h)}=
 -27.211386245981\,
 \frac{(-1.5807979552850195)-(-1.5807935150617407)}{0.0001}
 \simeq +1.20824631\ \mathrm{eV/\mathring A}.
$$

Moving the third nucleus towards positive $y$ lowers the energy near this
centre. Across its 19 geometries, the smallest gaps are 12.644235 and
7.117453 eV. Across the 27 overlap matrices, the minimum $P_{00}$ is
0.999999980693 and the minimum $\sigma_{\min}^2$ is 0.999999960131.
Each accepted record includes the raw energies under `components`. The
full sequence is in [the journal](results/b5/history.jsonl).

### Numerical observations

In the original run, 30 centres were accepted, none rejected and none left
pending. The 12 axial and lateral trimer energies agree with the change of
reference $E_3=W_0+E_2(0.740\,\mathrm{\mathring A})$ to within
$8.882\times10^{-16}$ eV in the supplied report. This demonstrates consistent
bookkeeping across B.4 and B.5. Both use the same finite basis and method.

The residuals are $d_F=\lVert\sum_i F_i\rVert_2$ and
$d_M=\lVert\sum_i(R_i-\overline R)\times F_i\rVert_2$.

| System | Median $d_F$ (eV/Å) | Max $d_F$ (eV/Å) | Median $d_M$ (eV) | Max $d_M$ (eV) |
|---|---:|---:|---:|---:|
| H₂ | 0 | 0 | 0 | 0 |
| H₃ | 7.758e−9 | 1.213e−7 | 2.250e−10 | 1.934e−8 |

For H₂ all centres tie at the recorded precision. For H₃ both maxima
occur at $R=1.0$ Å, respectively at $90°$ and $45°$. These are measures of
translational and rotational consistency. They cannot bound the absolute
error on each force component.

**Interpreting the minimum.** For `h2_r0735` the force on nucleus 2 is
−0.00624543 eV/Å. The secant between 0.700 and 0.740 Å spans a minimum and
is centred at 0.720 Å. Its slope is a poor proxy for the local derivative
at 0.735 Å. The actual force uses energies at 0.73495 and 0.73505 Å. The
coarse sign diagnostic is inconclusive here. The label is retained. The
other 11 signs agree in the original report.

**Excluded example.** At the equilateral triangle of B.4 the energy is
defined, but the left and right secants of the lowest doublet are −4.645
and −38.982 eV/Å at a step of 0.0001 Å. A centred force of +21.814 eV/Å
would mask the cusp. This example is outside the 30-centre plan and is
[documented separately](results/b5/triangle_example.json).

### Provenance and reproduction

The archived run `b5-20261223T101327Z-e3d7bd4f` used Python 3.13.1 on
Windows, NumPy 2.5.5, PySCF 2.15.1 and Matplotlib 3.11.2 with one PySCF
thread. The pilot centres took 0.794 s and 0.533 s. The forecast for the
other 28 was 17.79 s and the observed sum was 15.55 s. All 30 centre
timers totalled 16.88 s, excluding time between commands and final exports.
Two atomic ROHF calls are recorded in the original series, one per invocation.
No half-step results are claimed for this series.

The [manifest](results/b5/manifest.json) records the source fingerprints
**at the time of generation**. B.6 uses the regenerated series
`b5-20261223T124614Z-e3d7bd4f`. Its journal records one H reference for
`pilot` and another for `resume`. The timings above refer to the earlier run.
To reproduce the calculation under a new name, run both commands from the
repository root in the B.4 environment and use the same new output directory.

```powershell
python -m experiments.b5_dataset --pilot  --root results/b5_v2
python -m experiments.b5_dataset --resume --root results/b5_v2
```

Keep the B.5 files named by the B.6 source digests together. For a fresh optional step-size
study, add `--sensitivity` to the first pilot invocation only. The additional
30 FCI calls and 27 comparisons then use the two in-memory central states.
Keep these results separate from the main labels.

The minimal basis and fixed trimer bond length limit the scope of any fitted
model. This small batch supports a controlled interpolation exercise for
isolated molecules. It contains no surface, condensed phase or general
reaction-path data.


The B.5 timings refer to the archived run b5-20261223T101327Z-e3d7bd4f.
The files published under results/b5/ belong to b5-20261223T124614Z-e3d7bd4f,
the run audited and partitioned in B.6. The split records the SHA-256 digests
of the manifest, journal and accepted records of that run.


## Data quality and a common partition (B.6)

B.6 prepares the 30 centres of B.5 for learning: it checks that every energy and every force can
be traced back to its recorded raw energies, groups the equivalent or close geometries, and
assigns whole groups to training, validation and test. No electronic calculation is made.

### Command and files

Same environment as B.5 (PowerShell, `$py` defined as in B.1; PySCF is not used):

```
& $py -m pytest -q tests/test_partition.py
& $py -m experiments.b6_partition --source results/b5 --out results/b6
```

`results/b5/` is only read. `results/b6/` gets `audit.json` (series, thresholds, event counts,
largest deviations with their identifiers, alerts, blocking anomalies, groups and close pairs with
their reasons), `groups.csv` (one row per centre: sorted distances in angstrom, group, group size,
destination; the two unused distances of a dimer are empty), `split.json` (protocol version, `run_id`
of B.5, thresholds, assignment rule, ordered lists `train`, `validation`, `test`, the six separation
minima, and the SHA-256 of the three source files) and `b6_partition.png`. If a blocking anomaly
appears the audit is written, the stale partition files of an earlier run are removed and the exit
code is 1. Versions: Python 3.13.1, NumPy 2.5.5, Matplotlib 3.11.2.

The audited series is `b5-20261223T124614Z-e3d7bd4f` (created on 23 December 2026, code revision
`59b1eb4e976fcda1d53cdca2ba1fcc5b52a1d05c`, step `h = 5e-05` Å, `E_H = -0.46658184955727533` Eh). It is
a regeneration of the batch of B.5 with the final code: the residuals below are the ones of the B.5
section.

### Why 498 evaluations give only 30 examples

An example is the quadruplet `(Z, X, E, F)` of an accepted centre: species, positions (Å), relative
energy (eV) and forces (eV/Å). The 498 FCI evaluations are

```
30 centres + 2 x 234 displaced geometries = 498,    234 = 12 x 6 + 18 x 9 force components.
```

The 468 displaced geometries supply the two energies needed for each force component.
The 486 comparisons between H3 spectra reuse states already computed and add no geometry.
Splitting the journal line by line could put the displaced energy of a test centre among the
training calculations. Each centre supplies one example. A group is the indivisible unit of
assignment. This grouping alone gives no guarantee of statistical independence.

### Provenance

The journal of 1 046 lines decomposes as `2 + 30 + 498 + 486 + 30 = 1 046` (atomic references, attempt
starts, evaluations, links, decisions). The two references have the same identifier, attempt 0 and
`seq` 1; they are told apart by their line (1 and 65) and their mode (`pilot`, `resume`), and their
values are equal to the manifest. There are no interrupted attempts, no lines of another series or
run, no repeated `seq`, no contradictory decision and no unknown centre. The 30 decisions are
acceptances, the same 30 identifiers are in `accepted.jsonl`, `rejected.jsonl` is present and empty,
and the records of the decisions equal the lines of the export. The counts of `summary.json`
(30 accepted, 0 rejected, 498, 486, 2 references) match the journal.

### Energies and forces rebuilt from the recorded numbers

For each centre the plan entry, the shapes, the finiteness, the positive distances, the unique
central evaluation and the unique occurrence of each of the `6N` expected displacement keys were
checked. Energies and forces were rebuilt from the raw energies of the journal,
`E = C_E (U - N E_H)` and `F = -C_E (U+ - U-) / (2h)` with the constants of the manifest, and
compared with the exports. For `h3_r0740_a045_R1600` the keys `3y-` and `3y+` give the
`F3y = +1.20824631` eV/Å expected by the mission.

| Comparison | Number | Largest deviation | Tolerance |
|---|---|---|---|
| Positions, plan against export | 30 | 0 | `1e-12` Å |
| Step of the events and the exports against the manifest | 498 | 0 | `1e-15` Å |
| Raw energies, journal against exports and components | 264 | 0 | `1e-12` Eh |
| Relative energy, rebuilt against exported | 30 | 0 | `1e-10` eV |
| Forces, rebuilt against components and exports | 264 | 0 | `1e-8` eV/Å |
| Extrema and residuals, rebuilt against exported | 168 | 0 | `1e-12` |

Each comparison counts once, including a comparison of two arrays. The 264 raw-energy
comparisons cover 30 centre energies and 234 pairs of displaced energies. The 264 force
comparisons cover 234 components and 30 complete arrays. The 168 diagnostic comparisons
use each quantity's own units.

All reported maximum absolute differences are zero after conversion to `float64`. This
confirms numerical consistency. The audit does not measure finite-difference truncation
error or basis-set error. For the trimers the gaps `Delta01` and
`Delta12` are above 0.010 eV, the three pairs of each of the 162 trimer components (27 per centre,
486 in total) are in the domain `state_and_plane` with `P01 <= P00`, `P00 >= 0.80` and
`sigma_min^2 >= 0.80`, and the extrema agree with the exported diagnostics. The journal keeps the
overlaps and the gaps but not the CI vectors, so the decisions are retrieved, not recomputed from
wave functions.

The residuals `dF` and `dM` are those of B.5: 0 for the 12 dimers; for the 18 trimers `dF` has median
`7.8e-9` eV/Å and maximum `1.21e-7` eV/Å (`h3_r0740_a090_R1000`), and `dM` median `2.2e-10` eV and
maximum `1.93e-8` eV (`h3_r0740_a045_R1000`). None exceeds the reading mark of `1e-6`. These marks
are not error estimates of each force.

### The grid-slope alert at `h2_r0735`

The grid neighbours at 0.700 and 0.740 Å give a secant of slope −0.74449 eV/Å.
The interval is centred at 0.720 Å and spans 0.040 Å, which is 400 times the
full width `2h = 0.00010` Å used for the force. The left and right secants at
0.735 Å have opposite signs (−0.86811 and +0.12083 eV/Å). The quadratic
interpolant gives a slope of −0.002791 eV/Å. The grid alone is inconclusive.

The two displacements at 0.73495 and 0.73505 Å give a local energy slope of
+0.00624543 eV/Å and therefore a force of −0.00624543 eV/Å on nucleus 2 along
the bond. The label is retained with the dimers at 0.740 and 0.750 Å.

The forces at 0.735 and 0.740 Å are both negative. A local linear **extrapolation**
of these two values places the force zero near 0.734863 Å, just outside that
interval. Its estimated offset of 0.137 mÅ from the centre depends on the linear
approximation. It provides no rigorous bound on the equilibrium distance.
At the other nine interior grid points the force and the estimated energy slope
have opposite signs, as expected from `F2x = -dE2/dr`. Each endpoint has only
one neighbouring secant.

### Groups

Two centres are in one group if their sorted distances differ by at most 0.020 Å in max norm, or,
for trimers, if they have the same integer pair `(r_mA, R_mA)`; the groups are the connected
components of this graph and are named by their smallest identifier. No pair is equivalent to
`1e-8` Å. There are 16 groups:

- 10 dimer groups: 0.550, 0.650, 0.700, 0.800, 0.900, 1.000, 1.200, 1.500 and 2.000 Å alone, and
  `h2_r0735` with `h2_r0740` and `h2_r0750` (pairs at 0.005, 0.010 and 0.015 Å, all below the
  threshold; 0.700 Å is 0.035 Å from 0.735 Å and 0.800 Å is 0.050 Å from 0.750 Å, so the group stops there);
- 6 trimer groups, one per radius `R = 1.0, 1.2, 1.6, 2.0, 2.6, 3.0` Å, each with the angles 0, 45
  and 90 degrees. Inside a family the distances differ by 0.11 to 0.43 Å, far above the threshold:
  it is the radius rule that keeps them together. Two different radii cannot be fused by the
  threshold, since `dgeom >= 0.88 / (6 x 3.37) ≈ 0.04352` Å for them.

### Partition

The rule uses the integer parameters of the plan and no energy or force: dimers at 650 and 1 000 mÅ
for validation, 800 and 1 500 mÅ for the test; trimers with `R = 1 200` mÅ for validation and
`R = 2 000` mÅ for the test; the other values train.

| Set | Groups | H2 | H3 | Centres | Force components |
|---|---|---|---|---|---|
| Train | 10 | 8 | 12 | 20 | 156 |
| Validation | 3 | 2 | 3 | 5 | 39 |
| Test | 3 | 2 | 3 | 5 | 39 |
| Total | 16 | 12 | 18 | 30 | 234 |

Every centre appears once, the three lists form a partition, and no group is shared. The smallest
distance `rho_N(S, T)` between two sets, with a pair that reaches it:

| System | Sets | `rho` (Å) | Pair |
|---|---|---|---|
| H2 | train-validation | 0.050 | `h2_r0700`, `h2_r0650` |
| H2 | train-test | 0.050 | `h2_r0750`, `h2_r0800` |
| H2 | validation-test | 0.150 | `h2_r0650`, `h2_r0800` |
| H3 | train-validation | 0.189 | `h3_r0740_a090_R1000`, `h3_r0740_a090_R1200` |
| H3 | train-test | 0.392 | `h3_r0740_a090_R1600`, `h3_r0740_a090_R2000` |
| H3 | validation-test | 0.778 | `h3_r0740_a090_R1200`, `h3_r0740_a090_R2000` |

The six values exist and exceed 0.020 Å. The two models of part C (with and without the forces) use
these same lists, without any new draw. Anything estimated on the data (means, scales) must be
computed on the training set only; augmented geometries inherit the group of their centre.

![Partition of the 30 centres: dimers on the r axis with a zoom near the minimum, trimers in the (R, theta) plane](results/b6/b6_partition.png)

### What the test measures

The test set holds the dimers at 0.800 and 1.500 Å and the three trimers at `R = 2.000` Å. Each
lies inside the sampled domain, between training centres (0.750 and 0.900 Å, 1.200 and 2.000 Å,
`R = 1.600` and 2.600 Å), so it measures an interpolation of the energies and forces at geometries
that are not in the training set: 5 centres and 39 force components. The hyper-parameters are chosen
on the validation set (5 centres, 39 components) and the test is kept for the final evaluation.

### Limits

- The test is small and internal. It has five centres, no extrapolation (nothing below 0.550 Å or
  above 2.000 Å for the dimer, no `R` outside 1 to 3 Å, no other dimer distance for H3), and the angles
  0, 45 and 90 degrees are present in training, so the angular interpolation is not tested separately.
  The test geometries were already seen in the physical controls of B.5, so this is not a measure of
  a wider generalisation; new configurations are needed for that.
- The sets are separated but not independent. All the H3 geometries share a bond of 0.740 Å, and the
  groups only guarantee a distance above 0.020 Å: for the dimers the nearest centres of two sets are
  0.050 Å apart, where the curve is smooth, so the test checks a very local interpolation. The
  rule is a single deterministic split chosen on the geometry; the validation and the test results
  have a large statistical uncertainty with so few centres.
