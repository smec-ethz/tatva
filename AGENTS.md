# `tatva` Agent Guide: Development & Simulation Rules

This guide covers working on **`tatva`** (v0.11+) and writing finite-element simulations with it. It is organized into **Part I: Developing `tatva`** (environment, tests, linting/typing, layout), **Part II: Tatva Simulation Rules** (discretization, fields, BCs, physics, global AD, and sparse assembly), and **Part III: Solver Rules** (`petsc4py`).

---

# Part I: Developing `tatva`

- **Supported versions & style:** Python >= 3.12 (use PEP 695 generics and `type` aliases), JAX >= 0.11.0, `ruff` line length 88.
- **Install for development:**
  ```bash
  uv pip install -e ".[dev]"
  # Optional extras:
  uv pip install -e ".[dev,plotting,mpi]"
  ```
- **Run tests:**
  ```bash
  pytest
  pytest tests/test_operator.py::test_name
  # MPI tests:
  mpirun -n 4 python -m pytest tests/test_compound_mpi.py tests/test_periodic_mpi.py
  ```
  Tests must call `jax.config.update("jax_enable_x64", True)` at the top of the file.
- **Formatting & type-checking (run before finishing changes):**
  ```bash
  ruff format --check tatva tests
  ruff check tatva tests
  ty check
  ```
- **Package layout:**
  - `tatva/mesh.py` — `Mesh`, structured factories (`Mesh.rectangle`, `Mesh.unit_square`), `extract_local_mesh`
  - `tatva/element/` — `Element` ABC and concrete elements (`Line2`, `Line3`, `Tri3`, `Tri6`, `Quad4`, `Quad8`, `Tetrahedron4`, `Hexahedron8`)
  - `tatva/operator.py` — `Operator` (`eval`, `grad`, `hess`, `integrate`, `map`, optional `batch_size` and MPI `comm`)
  - `tatva/compound/` — `Compound` multi-field layouts (`field`, `FieldSize`, `FieldType`)
  - `tatva/lifter/` — `Lifter`, `Fixed`, `Periodic`, `PeriodicMPI`, `RuntimeValue`, `@lifted`
  - `tatva/sparse/` — `ColoredMatrix`, `jacfwd`, `linearized_jacfwd`, `pattern_from_energy`, `pattern_from_virtual_work`, `pattern_from_mesh`, `pattern_from_compound`, `register_elementwise_ffi`
  - `tatva/linalg.py` — fusible small-tensor ops (`einsum`, `contract`, `inv`, `det`)
  - `tatva/mpi.py` — MPI communication helpers
  - `tatva/utils.py` — `virtual_work_to_residual`, `make_project_function`, `create_g2l`

---

# Part II: Tatva Simulation Rules

## 1. JAX Configuration & Imports

Always enable 64-bit floating-point precision **before** creating any JAX arrays or `tatva` objects. FEM stiffness matrices are often ill-conditioned, and Newton solvers routinely require tolerances around `1e-10` that `float32` cannot reach.

```python
import jax

jax.config.update("jax_enable_x64", True)
# jax.config.update("jax_platforms", "cpu")  # uncomment to force CPU

import jax.numpy as jnp
from jax import Array
from jax_autovmap import autovmap

from tatva import Mesh, Operator, compound, element, lifter, linalg, sparse
from tatva.utils import virtual_work_to_residual
```

- **Why:** Setting `jax_enable_x64` late leaves previously created arrays in `float32`, causing silent precision loss or dtype mismatches.
- **Tip:** For repeated runs during development, `jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)` caches compiled XLA artifacts across runs.
- **Direct `@jax.jit(...)` decorator (no `functools.partial`):** Modern JAX supports `@jax.jit(static_argnames=[...])` directly as a decorator, so avoid `@partial(jax.jit, static_argnames=[...])`.
  ```python
  @jax.jit(static_argnames=["gradient", "compute_tangent"])
  def newton_krylov_solver(u, gradient, compute_tangent):
      ...
  ```
- **Closing over `Operator` / `Mesh` in modern JAX (v0.12+):** Non-scalar closed-over JAX arrays (such as `op.mesh.coords` and `op.mesh.elements`) are automatically hoisted by JAX to runtime HLO `parameter(...)` inputs rather than inlined as compile-time constants. You do **not** need to pass a static `op` as an explicit argument to avoid XLA constant-folding blowup. *(By contrast, objects whose values change between steps — such as `lifter_` with `RuntimeValue`, history arrays, or `dt` — must still be passed as explicit arguments to avoid retracing.)*

---

## 2. Geometry (`Mesh`) & Discretization (`Operator`)

Wrap nodal coordinates `(n_nodes, n_dim)` and element connectivity `(n_elements, nodes_per_element)` in `tatva.Mesh`, then pair the mesh with an element instance in `Operator`.

```python
# Built-in structured mesh or custom (coords, elements) from NumPy / gmsh
mesh = Mesh.rectangle((0.0, width), (0.0, height), Nx, Ny, type="triangle")
# or: mesh = Mesh(coords, elements=elements)

op = Operator(mesh, element.Tri3())
nb_quads_per_element = len(op.element.quad_points)
```

- **Available elements:** `Line2`, `Line3`, `Tri3`, `Tri6`, `Quad4`, `Quad8`, `Tetrahedron4`, `Hexahedron8` (or subclass `element.Element` for manifolds/custom elements).
- **Core operator methods:**
  - `op.eval(u)` — interpolate nodal field `u` to quadrature points: shape `(n_elems, n_quads, ...)`.
  - `op.grad(u)` — compute spatial gradient $\nabla u$ at quadrature points.
  - `op.hess(u)` — compute spatial Hessian at quadrature points.
  - `op.integrate(density)` — integrate a quadrature-point field over the domain: $\int_\Omega f \, d\Omega$.
  - `op.map(fn)` — map a custom quadrature-point function over `(n_elems, n_quads)`.
- **Mesh metrics:** Use `mesh.hmin()` and `mesh.hmax()` for characteristic element sizes (e.g., CFL checks or Nitsche penalty scaling).
- **Performance options:** Pass `batch_size=...` to `Operator(...)` to bound peak memory on very large meshes.

---

## 3. Solution Field Layout (`compound.Compound`)

Define the unknown field(s) as a `Compound` subclass bound to `mesh`, using `FieldSize.AUTO` for nodal fields.

```python
class Solution(compound.Compound, mesh=mesh):
    u = compound.field(
        shape=(compound.FieldSize.AUTO, gdim),
        field_type=compound.FieldType.NODAL,
    )
```

For multi-field problems (e.g., displacement + pressure, or multiple species):

```python
class MixedState(compound.Compound, mesh=mesh):
    u = compound.field(shape=(compound.FieldSize.AUTO, gdim))
    p = compound.field(shape=(compound.FieldSize.AUTO,))
```

- **Why:**
  - Eliminates error-prone manual DOF offset/striding arithmetic (`2 * node + comp`).
  - Gives clean global DOF indexing for boundary conditions: `Solution.u[top_nodes, 1]`.
  - Unpacks flat solver vectors into shaped fields: `(u, p) = MixedState(z_full)` or `u = Solution(z_full).u`.
  - Automatically interleaves (stacks) multiple full-nodal fields per node to keep sparse matrix bandwidth small. Pass `stack_data=False` only when you explicitly want contiguous field blocks.
  - Supports functional updates inside JAX transforms via `state.at("u").set(new_u)`.

---

## 4. Boundary Conditions & Constraints (`lifter.Lifter`)

Use `Lifter` with `Fixed` (Dirichlet) and `Periodic` constraints to separate free DOFs from constrained DOFs. Never manage `free_dofs` / `fixed_dofs` arrays manually or use the deprecated `DirichletBC` / `PeriodicMap` names.

```python
lifter_ = lifter.Lifter(
    Solution.size,
    lifter.Fixed(Solution.u[left_nodes, 0], 0.0),
    lifter.Fixed(Solution.u[bottom_nodes, 1], 0.0),
    lifter.Fixed(Solution.u[top_nodes, 1], lifter.RuntimeValue(key="disp", default=0.0)),
)
```

For periodic boundaries:

```python
lifter_ = lifter.Lifter(
    Solution.size,
    lifter.Fixed(Solution.u[corner_0], 0.0),
    lifter.Periodic(Solution.u[right_nodes, :], Solution.u[left_nodes, :]),
)
```

- **Dynamic / time-varying Dirichlet BCs:** Always use `lifter.RuntimeValue(key="...", default=0.0)` and update each step with:
  ```python
  lifter_ = lifter_.at["disp"].set(disp_i)
  ```
  `Lifter` is a JAX pytree whose `_runtime_values` are dynamic leaves. Passing `lifter_` as an argument to JIT-compiled functions updates BC values **without triggering recompilation**.
- **Lifting & reducing:**
  - `u_full = lifter_.lift_from_zeros(u_free)` — map reduced free DOFs to full vector (applying Dirichlet & periodic constraints).
  - `u_free = lifter_.reduce(u_full)` — restrict a **primal** vector (solution) to free DOFs.
  - `r_free = lifter_.reduce_adjoint(r_full)` — restrict a **dual** vector (residual/gradient) to free DOFs (applies constraint transposes in reverse order; required for `Periodic` constraints).
  - Alternatively, use the `@lifter.lifted(argnums=0, output="dual")` decorator to wrap full-space functions.
- **Neumann (flux/traction) BCs:** Neumann conditions are **not** `Lifter` constraints. Add them as boundary work terms ($\int_\Gamma \bar{t} \cdot u \, d\Gamma$ or $\int_\Gamma \bar{g} \, v \, d\Gamma$) in the energy or virtual work functional.

---

## 5. Parameters, `@autovmap`, & `tatva.linalg`

### Parameters
Store material and physics parameters in an immutable `NamedTuple` (a native JAX pytree) with helper constructors for engineering constants:

```python
class Material(NamedTuple):
    mu: float
    lmbda: float

    @classmethod
    def from_youngs_poisson_2d(cls, E: float, nu: float, plane_stress: bool = False) -> "Material":
        mu = E / (2 * (1 + nu))
        lmbda = 2 * nu * mu / (1 - nu) if plane_stress else E * nu / ((1 + nu) * (1 - 2 * nu))
        return cls(mu=mu, lmbda=lmbda)
```

### Point-level physics with `@autovmap`
Write constitutive laws for a **single quadrature point** and decorate with `@autovmap(...)`, specifying the tensor rank of each array argument (`0` scalar, `1` vector, `2` 2nd-order tensor, `3` e.g. `(M, gdim, gdim)` branches, `None` non-batched pytree):

```python
@autovmap(grad_u=2)
def compute_strain(grad_u: Array) -> Array:
    return 0.5 * (grad_u + grad_u.T)


@autovmap(eps=2, mat=None)
def strain_energy_density(eps: Array, mat: Material) -> Array:
    tr_eps = jnp.trace(eps)
    return mat.mu * linalg.einsum("ij,ij->", eps, eps) + 0.5 * mat.lmbda * tr_eps**2
```

- **Why:** Keeps physics readable at the point level and automatically vectorizes over `(n_elems, n_quads, ...)`.
- **Gotcha (1D scalar fields):** For 1D `Line2` elements with a scalar field, `op.grad(c)` has shape `(n_elems, n_quads)` (no trailing spatial-dim axis). Declare `grad_c=0` in `@autovmap` so the quadrature axis is not consumed.

### Small tensor operations (`tatva.linalg`)
Prefer `tatva.linalg.einsum`, `tatva.linalg.contract`, `tatva.linalg.inv`, and `tatva.linalg.det` inside element/quadrature-point kernels instead of `jnp.einsum`, `jnp.linalg.inv`, or `jnp.linalg.det`:

```python
from tatva import linalg

J = linalg.det(F)
C_inv = linalg.inv(C)
psi = mat.mu * linalg.einsum("ij,ij->", eps, eps) + 0.5 * mat.lmbda * tr_eps**2
```

- **Why:** On tiny matrices (`2x2`, `3x3`) vmapped over many elements, `jnp.linalg.inv` triggers LU factorization and `jnp.einsum` / `@` lowers to XLA `dot_general` / cuBLAS calls that block kernel fusion. `tatva.linalg` keeps arithmetic fusible on both CPU and GPU.

---

## 6. Physics Formulation via Global AD

### Option A: Variational (Energy-Based) Problems — Preferred When Available
Formulate only the scalar potential energy $\Pi(u)$, lift inside a reduced-space wrapper, and let `jax.grad` (or `jax.jacrev`) compute the internal force / residual:

```python
def internal_potential_energy(u_full: Array, mat: Material) -> Array:
    (u,) = Solution(u_full)
    grad_u = op.grad(u)
    eps = compute_strain(grad_u)
    return op.integrate(strain_energy_density(eps, mat))


@jax.jit
def total_energy_free(u_free: Array, lifter_obj: lifter.Lifter, mat: Material) -> Array:
    u_full = lifter_obj.lift_from_zeros(u_free)
    return internal_potential_energy(u_full, mat)


compute_internal_free = jax.grad(total_energy_free, argnums=0)
```

- **Why:** Automatically guarantees a symmetric, consistent tangent stiffness and mirrors the exact variational principle without hand-derived element vectors or matrices.
- **Include external work directly in $\Pi(u)$:** For conservative body forces or boundary tractions, write $\Pi(u) = \Pi_\text{int}(u) - \Pi_\text{ext}(u)$ (e.g., `op.integrate(psi) - op_line.integrate(traction * op_line.eval(u))`). Differentiating $\Pi(u)$ then yields $r(u) = f_\text{int}(u) - f_\text{ext}$ with a symmetric **positive-definite** Hessian $+K$, preventing sign mistakes that break SPD solvers like CG.
- **Reaction forces:** Differentiate the **unreduced** internal energy `compute_internal_full = jax.jit(jax.grad(internal_potential_energy, argnums=0))` and evaluate at the lifted full solution `u_full` to extract nodal reaction forces on constrained DOFs.

### Option B: Non-Variational (Virtual Work / Weak Form) Problems
When no scalar potential exists (e.g., diffusion, advection, non-conservative loads), write the virtual work $\mathcal{W}(v, u)$ **linear in its first argument** (the test function `v`) and convert it to a residual with `virtual_work_to_residual`:

```python
def total_virtual_work(v_flat: Array, c_flat: Array, c_old_flat: Array, dt: float) -> Array:
    c_q, v_q, c_old_q = jax.vmap(op.eval)(jnp.stack([c_flat, v_flat, c_old_flat]))
    grad_c, grad_v = jax.vmap(op.grad)(jnp.stack([c_flat, v_flat]))
    integrand = compute_diffusion_density(grad_c, grad_v, D) + compute_mass_density(c_q - c_old_q, v_q) / dt
    return op.integrate(integrand) - jnp.dot(v_flat, flux_vec)


residual_full = virtual_work_to_residual(
    total_virtual_work, test_size=Concentration.size, jit=True
)


@jax.jit
def residual_free(c_free: Array, lifter_obj: lifter.Lifter, c_old: Array, dt: float) -> Array:
    c_full = lifter_obj.lift_from_zeros(c_free)
    return lifter_obj.reduce_adjoint(residual_full(c_full, c_old, dt))
```

---

## 7. Automatic Sparsity, Coloring Sanity Check, & Colored Sparse Jacobian (`tatva.sparse`)

Never construct sparsity patterns manually or call removed functions (`create_sparsity_pattern`, `reduce_sparsity_pattern`, `create_sparsity_pattern_KKT`, `create_sparsity_pattern_master_slave`, `get_bc_indices`). Trace the **reduced** energy (where `lifter_obj.lift_from_zeros(u_free)` happens inside) with `sparse.pattern_from_energy` — this directly returns the reduced CSR sparsity pattern (already accounting for `Fixed` and `Periodic` constraints) without needing a separate reduction step:

```python
# Preferred: trace directly on the reduced energy (with lifting inside)
sparsity_pattern = sparse.pattern_from_energy(
    total_energy_free, lifter_.size_reduced, lifter_, *dummy_args
)

colored_mat = sparse.ColoredMatrix.from_csr(sparsity_pattern)
hessian_fn = jax.jit(sparse.jacfwd(fn=residual_fn, colored_matrix=colored_mat, color_batch_size=50))
```

- **Always `jax.jit` `sparse.jacfwd` / `sparse.linearized_jacfwd`:** Always wrap the colored Jacobian function in `jax.jit(...)` (e.g., `hessian_fn = jax.jit(sparse.jacfwd(...))`), even when called inside a JIT-compiled solver.
- **When to use `lifter_.adapt_sparsity(full_pattern)`:** Only when starting from a full-space pattern — e.g., `sparse.pattern_from_virtual_work` traced in full space, or structural patterns from `sparse.pattern_from_mesh(mesh, n_dofs_per_node)` / `sparse.pattern_from_compound(Solution)`.
- **Shared primal + Jacobian:** Use `sparse.linearized_jacfwd` when both residual and Jacobian are needed in one linearized pass.
- **Memory control:** Set `color_batch_size` (e.g., `50`) on large 3D problems to cap peak memory during JVP sweeps; omit (or `None`) to evaluate all colors in one vectorized pass.

### Mandatory Sparsity & Color Sanity Check
Whenever you assemble a sparse matrix via `pattern_from_energy` / `pattern_from_virtual_work`, **always inspect the number of colors and sparsity density**:

```python
n_dofs = sparsity_pattern.shape[0]
n_colors = int(colored_mat.colors.max()) + 1
density = sparsity_pattern.nnz / (n_dofs * n_dofs)
print(f"DOFs: {n_dofs}, NNZ: {sparsity_pattern.nnz}, Colors: {n_colors}, Density: {density:.4%}")
```

- **What to expect:** For local FEM problems, `n_colors` is small and independent of mesh refinement (typically ~10–60 in 2D, ~30–150 in 3D), and `density` is very small.
- **If the pattern is dense (or `n_colors` approaches `n_dofs`):**
  1. **Check your formulation first** — you may have introduced unintended all-to-all coupling (e.g., feeding a global `jnp.mean`/`jnp.sum` back into local constitutive terms, or coupling a global scalar variable to every node).
  2. **Check for tracer fallbacks** — opaque primitives (unregistered `jax.ffi.ffi_call`, `custom_vjp`/`custom_jvp`, or host callbacks) cause the tracer to conservatively emit a dense block. Fix by registering elementwise FFI targets (`sparse.register_elementwise_ffi`), or fall back to `pattern_from_mesh` / `pattern_from_compound` + `lifter_.adapt_sparsity`.
  3. **If the physics genuinely has dense/long-range coupling:** Do not force colored sparse assembly — switch to a **matrix-free solver** (`jax.jvp`, e.g., via a PETSc Python shell matrix `PETSc.Mat().createPython(...)`), optionally paired with a sparse preconditioner.

---

## 8. Time / Load Stepping & History Variables

- Keep internal/history state variables (e.g., viscous/plastic strains `eps0`, `epsv0` of shape `(n_elems, n_quads, ...)`) **outside** the unknown vector `u_free`.
- Pass `lifter_`, history arrays, external loads, and `dt` as explicit arguments to the solve step so XLA compiles **once** and reuses the binary across all increments.
- Commit updated history variables **only after** convergence is verified.

```python
for step, (t_i, disp_i) in enumerate(zip(time_domain, disp_history)):
    lifter_ = lifter_.at["disp"].set(disp_i)
    prob.res = lambda u: residual_fn(u, lifter_, fext_free, eps0, epsv0, dt)
    prob.jac = lambda u: hessian_fn(u, lifter_, fext_free, eps0, epsv0, dt)

    snes.solve(None, x_sol)
    reason = snes.getConvergedReason()
    assert reason > 0, f"Step {step} failed to converge (SNES reason={reason})"
    u_free = jnp.array(x_sol.array_r)

    # Commit converged history state for the next increment
    u_full = Solution(lifter_.lift_from_zeros(u_free)).u
    eps = compute_strain(op.grad(u_full))
    _, epsv = update_internal_state(eps, eps0, epsv0, dt)
    eps0, epsv0 = eps, epsv
```

---


# Part III: Solver Rules

`tatva` forms the residual and (optionally) the colored sparse tangent matrix `ColoredMatrix`. Solving the resulting linear or nonlinear system is handled by **`petsc4py`**.


## `petsc4py` (`PETSc.SNES` + Sparse `ColoredMatrix`)

When using PETSc, define a lightweight `Problem` class holding two callables (`res`, `jac`) and the PETSc callbacks `petsc_res_cb` and `petsc_jac_cb`.

- Preallocate the AIJ matrix once from `sparsity_pattern.indptr` and `sparsity_pattern.indices`.
- In `petsc_jac_cb`, evaluate `K = self.jac(u_free)` (returning a `tatva.sparse.ColoredMatrix`), populate via `J.setValuesCSR(K.indptr, K.indices, np.array(K.data))`, assemble, and return `PETSc.Mat.Structure.SAME_NONZERO_PATTERN`.
- At each increment, rebind `prob.res` and `prob.jac` (capturing the updated `lifter_` / history state) and call `snes.solve(None, x_sol)`.
- Always verify convergence after solving with `assert snes.getConvergedReason() > 0`.

```python
import numpy as np
from petsc4py import PETSc

class Problem:
    def __init__(self, res=None, jac=None):
        self.res = res
        self.jac = jac

    def petsc_res_cb(self, snes, x, f):
        f.array = np.array(self.res(jnp.array(x.array_r)))

    def petsc_jac_cb(self, snes, x, J, P):
        K = self.jac(jnp.array(x.array_r))
        J.setValuesCSR(K.indptr, K.indices, np.array(K.data))
        J.assemblyBegin()
        J.assemblyEnd()
        return PETSc.Mat.Structure.SAME_NONZERO_PATTERN


J = PETSc.Mat().createAIJ((lifter_.size_reduced, lifter_.size_reduced))
J.setPreallocationCSR((sparsity_pattern.indptr, sparsity_pattern.indices))
J.setUp()

prob = Problem()
snes = PETSc.SNES().create()
f, x_sol = J.createVecs()
snes.setFunction(prob.petsc_res_cb, f)
snes.setJacobian(prob.petsc_jac_cb, J, J)
snes.setType("newtonls")
snes.setTolerances(atol=1e-10, rtol=1e-10, max_it=20)
snes.getKSP().setType("cg")
snes.getKSP().getPC().setType("jacobi")  # or "ilu", "gamg", "lu"
```

---
