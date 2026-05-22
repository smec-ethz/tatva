# Copyright (C) 2025 ETH Zurich (SMEC)
#
# This file is part of tatva.
#
# tatva is free software: you can redistribute it and/or modify
# it under the terms of the GNU Lesser General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# tatva is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Lesser General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public License
# along with tatva.  If not, see <https://www.gnu.org/licenses/>.

from __future__ import annotations

from collections.abc import Callable
from functools import wraps
from typing import TYPE_CHECKING, Concatenate, overload

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike
from numpy.typing import NDArray

if TYPE_CHECKING:
    from tatva.element import Element
    from tatva.lifter import Lifter
    from tatva.mesh import Mesh
    from tatva.operator import Operator
    from tatva.sparse import ColoredMatrix


@overload
def virtual_work_to_residual[**P](
    fn: Callable[Concatenate[Array, P], Array],
    /,
    *,
    test_arr: ArrayLike | None = None,
    test_shape: tuple[int, ...] | None = None,
    test_size: int | None = None,
    jit: bool = False,
) -> Callable[P, Array]: ...


@overload
def virtual_work_to_residual[**P](
    *,
    test_arr: ArrayLike | None = None,
    test_shape: tuple[int, ...] | None = None,
    test_size: int | None = None,
    jit: bool = False,
) -> Callable[[Callable[Concatenate[Array, P], Array]], Callable[P, Array]]: ...


def virtual_work_to_residual[**P](
    fn=None,
    /,
    *,
    test_arr: ArrayLike | None = None,
    test_shape: tuple[int, ...] | None = None,
    test_size: int | None = None,
    jit: bool = False,
) -> Callable:
    """Convert a virtual-work function that is linear wrt. the test function
    (first argument) into a residual function.

    The returned callable evaluates the Jacobian of ``fn`` with respect to its first
    argument at ``test_arr``. This utility can be used directly or as a decorator.
    Only one of the arguments ``test_arr``, ``test_shape``, or ``test_size`` should be
    provided.

    Args:
        fn: Function whose first argument is the test array. If ``None``, the function
            returns a decorator.
        test_arr: Test array to use for the Jacobian evaluation.
        test_shape: Shape of the test array to use for the Jacobian evaluation. Will use
            `jnp.zeros(test_shape)` as the test array.
        test_size: Size of the test array to use for the Jacobian evaluation. Will use
            `jnp.zeros(test_size)` as the test array.
        jit: Whether to JIT-compile the generated residual function (Default: False).

    Returns:
        Callable: A residual function with the same remaining signature as ``fn``.
    """
    if test_arr is not None:
        test_arr = jnp.asarray(test_arr)
    elif test_shape is not None:
        test_arr = jnp.zeros(test_shape)
    elif test_size is not None:
        test_arr = jnp.zeros(test_size)
    else:
        raise ValueError(
            "One of 'test_arr', 'test_shape', or 'test_size' must be provided."
        )

    if fn is None:
        return lambda fn: virtual_work_to_residual(
            fn, test_arr=test_arr, test_shape=test_shape, test_size=test_size, jit=jit
        )

    dwork_dtest = jax.jacrev(fn, argnums=0)

    @wraps(fn)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> Array:
        return dwork_dtest(test_arr, *args, **kwargs)

    if jit:
        wrapper = jax.jit(wrapper)  # ty:ignore[invalid-assignment]

    return wrapper


def make_project_function(
    nnodes: int,
    colored_matrix: ColoredMatrix | None = None,
    elements: ArrayLike | None = None,
    lifter: Lifter | None = None,
) -> Callable[[Operator, Array], Array]:
    """Factory to create a projection function for a given mesh (defined by nnodes,
    elements/ColoredMatrix) and optional lifter. The returned function takes an Operator
    and a field to project, and returns the projected field on the nodes.

    Automatically batches the projection if the field has multiple components (e.g.,
    vector or tensor fields) and handles lifting if a lifter is provided.

    Args:
        nnodes: Number of nodes in the mesh.
        colored_matrix: Optional ColoredMatrix defining the sparsity pattern for the
            projection. If not provided, it will be created from the elements.
        elements: Optional array defining the mesh elements, used to create the
            ColoredMatrix if not provided.
        lifter: Optional Lifter object to handle lifting of the solution from the reduced
            system to the full system. If provided, the projection will be performed on
            the reduced system and then lifted back to the full system.
    """
    from tatva.sparse import ColoredMatrix
    from tatva.sparse._extraction import (
        _adapt_sparsity_with_lifter,
        _create_sparse_structure,
    )

    if colored_matrix is None:
        if elements is None:
            raise ValueError("Must provide elements if colored_matrix is not provided")
        # default to scalar projection (multiple RHS for vector/tensor fields)
        dim = 1
        n = nnodes * dim
        sp = _create_sparse_structure(elements, dim, (n, n))
        if lifter is not None:
            sp = _adapt_sparsity_with_lifter(sp, lifter)
        colored_matrix = ColoredMatrix.from_csr(sp)
    else:
        dim = colored_matrix.shape[0] // nnodes
        if lifter is not None and colored_matrix.shape[0] != lifter.size_reduced:
            raise ValueError(
                "Colored matrix size does not match lifter reduced size. "
                f"Expected {lifter.size_reduced}, got {colored_matrix.shape[0]}"
            )

    lhs, rhs = _make_projection(nnodes, dim, colored_matrix, lifter)
    n_solver = colored_matrix.shape[0]

    @jax.jit
    def _wrapped(op: Operator, field: Array) -> Array:
        value_shape = field.shape[2:]
        field_flat = field.reshape(field.shape[:2] + (-1,))

        M = lhs(jnp.zeros(n_solver), op)
        b = rhs(field_flat, op)

        solution_flat = _solve_projection(M, b, lifter)

        if field.ndim > 2:
            return solution_flat.reshape((nnodes,) + value_shape)
        else:
            return solution_flat

    return _wrapped


def _solve_projection(M: ColoredMatrix, b: Array, lifter: Lifter | None) -> Array:
    """Internal helper to solve the projection system and handle lifting."""
    from jax.experimental.sparse.linalg import spsolve

    # spsolve in JAX only supports 1D b. We use lax.map to handle multiple RHS
    # since spsolve does not have a batching rule for vmap.
    if b.ndim > 1:
        # b has shape (n_components, n_solver)
        solution_flat = jax.lax.map(
            lambda _b: spsolve(M.data, M.indices, M.indptr, _b), b
        ).T
    else:
        solution_flat = spsolve(M.data, M.indices, M.indptr, b)

    if lifter is not None:
        if solution_flat.ndim > 1:
            # Handle multiple RHS manually since Lifter.lift_from_zeros only supports 1D
            solution_flat = jax.vmap(lifter.lift_from_zeros, in_axes=1, out_axes=1)(
                solution_flat
            )
        else:
            solution_flat = lifter.lift_from_zeros(solution_flat)

    return solution_flat


def _make_projection(
    nnodes: int,
    dim: int,
    colored_matrix: ColoredMatrix,
    lifter: Lifter | None = None,
) -> tuple[
    Callable[[Array, Operator], ColoredMatrix], Callable[[Array, Operator], Array]
]:
    from tatva.sparse import jacfwd

    n = lifter.size_reduced if lifter is not None else nnodes * max(dim, 1)

    def dot(a: Array, b: Array) -> Array:
        # contracting dot for coupled solve or component-wise dot for scalar solve
        # handles broadcasting if a (test) is scalar and b (field) is tensor
        if a.shape == b.shape:
            return jnp.einsum("...i,...i->...", a, b)
        return a[..., None] * b if a.ndim < b.ndim else a * b

    def reshape_to_solver_dim(arr: Array) -> Array:
        if dim > 0:
            return arr.reshape(-1, dim)
        else:
            return arr

    @virtual_work_to_residual(test_size=n)
    def _lhs(test: Array, trial: Array, op: Operator) -> Array:
        if lifter is not None:
            test = jnp.zeros(lifter.size).at[lifter.free_dofs].set(test)
            trial = lifter.lift_from_zeros(trial)

        test_reshaped = reshape_to_solver_dim(test)
        trial_reshaped = reshape_to_solver_dim(trial)
        v_q = op.eval(test_reshaped)
        u_q = op.eval(trial_reshaped)
        integrand = dot(v_q, u_q)
        return op.integrate(integrand)

    @virtual_work_to_residual(test_size=n)
    def _rhs(test: Array, field: Array, op: Operator) -> Array:
        if lifter is not None:
            test = jnp.zeros(lifter.size).at[lifter.free_dofs].set(test)

        test_reshaped = reshape_to_solver_dim(test)
        test_quad = op.eval(test_reshaped)
        integrand = dot(test_quad, field)
        return op.integrate(integrand)

    lhs = jacfwd(_lhs, colored_matrix, color_batch_size=None)

    return lhs, _rhs


def make_gradient_trace(
    mesh: Mesh,
    trace_elements: Array,
    elem_type: Element,
    trace_elem_type: Element,
) -> Callable[[Array], Array]:
    """Creates a function that computes the gradient on the trace elements of a mesh.
    Useful for gradient-based averaging at interfaces such as flux averaging, stress averaging.

    Args:
        mesh: The bulk mesh containing the full domain.
        trace_elements: Array of shape (n_trace_elements, nodes_per_trace_element).
        elem_type: The element type used in the bulk mesh (e.g., Tri3).
        trace_elem_type: The element type used in the trace mesh (e.g., Line2).
    """
    if len(elem_type._reference_nodes()) != mesh.elements.shape[1]:
        raise ValueError(
            f"{type(elem_type).__name__} has {len(elem_type._reference_nodes())} nodes "
            f"but mesh has {mesh.elements.shape[1]} nodes per element."
        )

    if len(trace_elem_type._reference_nodes()) != trace_elements.shape[1]:
        raise ValueError(
            f"{type(trace_elem_type).__name__} has {len(trace_elem_type._reference_nodes())} nodes "
            f"but trace_elements has {trace_elements.shape[1]} nodes per element."
        )

    if int(trace_elements.max()) >= mesh.coords.shape[0]:
        raise ValueError(
            f"trace_elements references node {int(trace_elements.max())} "
            f"but mesh has only {mesh.coords.shape[0]} nodes."
        )

    contains = (
        (trace_elements[:, None, :, None] == mesh.elements[None, :, None, :])
        .any(axis=-1)
        .all(axis=-1)
    )  # shape (n_trace_elements, n_elements)

    if not bool(contains.any(axis=1).all()):
        n_missing = int((~contains.any(axis=1)).sum())
        raise ValueError(
            f"{n_missing} trace element(s) have no parent in the bulk mesh. "
            "Ensure all trace_elements are faces of bulk mesh elements."
        )
    parent_indices = jnp.asarray(contains.argmax(axis=1))
    parent_connectivity = mesh.elements[parent_indices]

    face_matches = trace_elements[:, :, None] == parent_connectivity[:, None, :]
    local_face_node_ids = jnp.asarray(face_matches.argmax(axis=-1))

    bulk_ref_nodes = elem_type._reference_nodes()
    face_ref_nodes = bulk_ref_nodes[local_face_node_ids]

    n_sub_qp = len(trace_elem_type.quad_points)
    N_sub = jax.vmap(trace_elem_type.shape_function)(trace_elem_type.quad_points)
    sub_qp_xi = jnp.einsum("qa,eac->eqc", N_sub, face_ref_nodes).reshape(-1, bulk_ref_nodes.shape[1])

    sub_bulk_connectivity_flat = jnp.repeat(parent_connectivity, n_sub_qp, axis=0)
    sub_coords = mesh.coords[sub_bulk_connectivity_flat]

    n_nodes = mesh.coords.shape[0]
    mapped_fn = jax.vmap(elem_type.gradient)

    @jax.jit
    def _fn(field: Array) -> Array:
        return mapped_fn(sub_qp_xi, field[sub_bulk_connectivity_flat], sub_coords)

    def wrapper(field: Array) -> Array:
        if field.shape[0] != n_nodes:
            raise ValueError(
                f"Field has {field.shape[0]} nodes but mesh has {n_nodes} nodes."
            )
        return _fn(field)

    return wrapper


def create_g2l(l2g: NDArray) -> Callable[[NDArray], NDArray]:
    # this method may not be optimal
    # it works for now
    sort_idx = np.argsort(l2g)
    sorted_l2g = l2g[sort_idx]

    def lookup(global_indices: NDArray) -> NDArray:
        pos = np.searchsorted(sorted_l2g, global_indices)
        valid = (pos < len(sorted_l2g)) & (
            sorted_l2g[np.minimum(pos, len(sorted_l2g) - 1)] == global_indices
        )
        local_indices = np.full_like(global_indices, -1)
        local_indices[valid] = sort_idx[pos[valid]]
        return local_indices

    return lookup
