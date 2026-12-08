<div align="center">

<img src="assets/logo-small.png" alt="drawing" width="400"/>

<h3 align="center">Tatva (तत्त्व) : Lego-like building blocks for differentiable FEM</h3>

`tatva` is a Sanskrit word meaning principle or elements of reality. True to its name, `tatva` provides fundamental Lego-like building blocks (elements) which can be used to construct complex finite element method (FEM) simulations. `tatva` is a pure-Python library for FEM simulations built on top of the JAX ecosystem, making it easy to use FEM in a differentiable way.

</div>

<div align="center">

[![Documentation](https://github.com/smec-ethz/tatva-docs/actions/workflows/pages/pages-build-deployment/badge.svg)](https://github.com/smec-ethz/tatva-docs/actions/workflows/pages/pages-build-deployment)
[![Tests](https://github.com/smec-ethz/tatva/actions/workflows/run_tests.yml/badge.svg)](https://github.com/smec-ethz/tatva/actions/workflows/run_tests.yml)
[![PyPI](https://img.shields.io/pypi/v/tatva)](https://pypi.org/project/tatva/)
[![Paper](https://img.shields.io/badge/Paper-10.1016%2Fj.cma.2026.119118-blue)](https://doi.org/10.1016/j.cma.2026.119118)
[![Ask DeepWiki](https://img.shields.io/badge/Ask-DeepWiki-blue)](https://deepwiki.com/smec-ethz/tatva)

</div>


<div align="center">

[**Documentation**](https://smec-ethz.github.io/tatva-docs/)
| [**Usage & Examples**](https://smec-ethz.github.io/tatva-docs/examples/linear_elasticity/)
| [**Paper**](https://doi.org/10.1016/j.cma.2026.119118)
| [**Contributing**](CONTRIBUTING.md)

</div>


## Features

- Energy-based formulation of FEM operators with automatic differentiation via JAX.
- Capability to handle coupled-PDE systems with multi-field variables, KKT conditions, and constraints. 
- Sparse differentiation and matrix-free operators for large-scale problems.
- Element library covering line, surface, and volume primitives (`Line2`, `Line3`, `Tri3`, `Tri6`, `Quad4`, `Quad8`, `Tetrahedron4`, `Hexahedron8`) with consistent JAX-compatible APIs.
- Mesh and Operator abstractions that map, integrate, differentiate, and interpolate fields on arbitrary meshes.
- Automatic handling of stacked multi-field variables through the `tatva.compound` utilities while preserving sparsity patterns.
- MPI parallelism support via `mpi4jax` for distributed computing on large-scale problems.

## Installation

`tatva` requires Python >= 3.12. Install the current release from PyPI:

```bash
pip install tatva
```

For GPU acceleration on NVIDIA GPUs (CUDA 13), install the CUDA-enabled JAX wheels:

```bash
pip install "jax[cuda13]"
```

(See the [JAX installation guide](https://docs.jax.dev/en/latest/installation.html) for other CUDA versions or accelerators.)

For MPI parallelism support, install with the `mpi` extra:

```bash
pip install "tatva[mpi]"
```

For development work, clone the repository and install it in editable mode (use your preferred virtual environment tool such as `uv` or `venv`):

```bash
git clone https://github.com/smec-ethz/tatva.git
cd tatva
pip install -e .
```

## Documentation

Available at [**tatva-docs**](https://smec-ethz.github.io/tatva-docs/). The documentation includes API references, tutorials, and examples to help you get started with `tatva`.

## Usage

Create a mesh, pick an element type, and let `Operator` perform the heavy lifting with JAX arrays:

```python
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
from tatva.element import Tri3
from tatva.mesh import Mesh
from tatva.operator import Operator

coords = jnp.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
elements = jnp.array([[0, 1, 2], [0, 2, 3]])

mesh = Mesh(coords, elements)

op = Operator(mesh, Tri3())
nodal_values = jnp.arange(coords.shape[0], dtype=jnp.float64)

# Integrate a nodal field over the mesh
total = op.integrate(nodal_values)

# Evaluate gradients at all quadrature points
gradients = op.grad(nodal_values)
```

For more examples, please check the [examples](https://smec-ethz.github.io/tatva-docs/examples/linear_elasticity/) section in the documentation.

## Dense vs Sparse vs Matrix-free

A unique aspect of `tatva` is that it can construct dense matrices, sparse matrices, and matrix-free operators. `tatva` uses matrix-coloring algorithm and sparse differentiation to construct a sparse matrix. We use our own coloring library [tatva-coloring](https://github.com/smec-ethz/tatva-coloring) to color a matrix based on sparsity pattern, one can use other coloring libraries such as [pysparsematrixcolorings](https://github.com/gdalle/pysparsematrixcolorings) for more advanced coloring algorithms. This significantly reduces the memory consumption. For large problems, we can also use matrix-free operators which do not require storing the matrix in memory. Since we have an energy functional, we can make use of `jax.jvp` to compute the matrix-vector product without explicitly forming the matrix. This is particularly useful for large problems where storing the matrix is not feasible.


## Paper

To know more about `tatva` and how it works, please check our paper published in *Computer Methods in Applied Mechanics and Engineering* ([CMAME](https://doi.org/10.1016/j.cma.2026.119118)).

## Citation

If you use `tatva` in your research, please cite the following paper:

```bibtex
@article{pundir2026versatile,
  title = {A versatile {FEM} framework with native {GPU} scalability via globally-applied {AD}},
  author = {Pundir, Mohit and Lorez, Flavio and Kammer, David S.},
  journal = {Computer Methods in Applied Mechanics and Engineering},
  volume = {460},
  pages = {119118},
  year = {2026},
  doi = {10.1016/j.cma.2026.119118},
  url = {https://doi.org/10.1016/j.cma.2026.119118}
}
```


## 👉 How to contribute

We welcome your help to improve tatva. To prevent wasted effort, you must discuss your idea with the team before you write any code. Please read our full [Contributing Guide](CONTRIBUTING.md) for complete details.

Follow this exact workflow to contribute:

1. **Discuss First:** Open an Issue to explain the problem and propose your numerical approach.
2. **Wait for Approval:** Do not start coding until a maintainer approves your Issue.
3. **Fork the Project:** Create a personal copy of the repository to test your ideas.
4. **Create a Branch:** (`git checkout -b feature/your-feature-name`)
5. **Commit your Changes:** (`git commit -m 'Add your feature'`)
6. **Push to the Branch:** (`git push origin feature/your-feature-name`)
7. **Open a Pull Request:** Submit your PR and link it to the approved Issue.

Don't forget to give the project a star. Thank you!

## License

`tatva` is distributed under the GNU Lesser General Public License v3.0 or later. See `COPYING` and `COPYING.LESSER` for the complete terms. © 2025 ETH Zurich (SMEC).
