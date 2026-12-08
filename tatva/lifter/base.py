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
from typing import (
    TYPE_CHECKING,
    Any,
    Concatenate,
    Literal,
    Self,
    overload,
)

import jax.numpy as jnp
import numpy as np
import scipy.sparse as sps
from jax import Array
from jax.tree_util import register_pytree_node_class
from jax.typing import ArrayLike

from tatva.lifter.common import (
    LifterError,
    RuntimeValueMap,
    _runtime_value_map_is_equal,
)
from tatva.lifter.constraints import Constraint

if TYPE_CHECKING:
    from mpi4py import MPI

    from tatva.mpi import _LocalLayout

__all__ = ["Lifter"]


@register_pytree_node_class
class Lifter:
    """Create a lifter that maps between reduced and full vectors.

    Args:
        size: Total number of dofs in the full vector.
        *constraints: Extra constraints (e.g., periodic maps).

    Examples::

        lifter = Lifter(
            6,
            Fixed(jnp.array([0, 5]), 0.0),
            Periodic(dofs=jnp.array([2]), master_dofs=jnp.array([1])),
        )
        u_reduced = jnp.array([10.0, 20.0, 30.0])
        u_full = lifter.lift_from_zeros(u_reduced)
        # u_full -> [0., 10., 10., 20., 30., 0.]
        u_reduced_back = lifter.reduce(u_full)

    """

    free_dofs: Array
    """Array of free dofs as integer indices (not constrained)."""

    constrained_dofs: Array
    """Array of constrained dofs as integer indices."""

    size: int
    """Total number of dofs in the full vector."""

    size_reduced: int
    """Number of dofs in the reduced vector (free dofs only)."""

    constraints: tuple[Constraint, ...] = ()
    """Tuple of constraints, which are applied in order during lifting. Constraints must
    specify which dofs they apply to, and can optionally specify runtime values that are
    provided to the lifter at runtime. These constraints are bound to the lifter instance,
    which allows them to access the lifter's runtime values when applying the lift."""

    _runtime_values: RuntimeValueMap
    """Mapping of runtime values for dynamic constraints; keys are RuntimeValue keys."""

    _nb_extra_ghost_dofs: int | None = None
    """For MPI only: extra ghost dofs that are added to the local layout to account for
    constraints like PeriodicMPI. lifter.lift(...) will not include them in the lifted
    full vector."""

    def tree_flatten(self) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
        # We want to be able to use lifters as static args in jax transformations, but they contain
        # runtime values that are not hashable. By treating the runtime values as non-static
        # children, we can keep the lifter itself as a static arg while still allowing the
        # runtime values to be passed in and used during lifting.
        children = (self._runtime_values, self.free_dofs, self.constrained_dofs)
        aux_data = (
            self.size,
            self.constraints,
            self.size_reduced,
            self._runtime_keys,
            self._nb_extra_ghost_dofs,
        )
        return children, aux_data

    @classmethod
    def tree_unflatten(
        cls, aux_data: tuple[Any, ...], children: tuple[Any, ...]
    ) -> Self:
        # We create a new instance without calling __init__, since we already have all the
        # necessary data and don't want to recompute anything.
        # This is a bit hacky, but it allows us to reconstruct the lifter with the correct
        # runtime values without having to go through the normal initialization process,
        # which would require us to recompute the sizes and runtime pairs.
        size, constraints, size_reduced, _runtime_keys, _nb_extra_ghost_dofs = aux_data
        _runtime_values, free_dofs, constrained_dofs = children

        lifter = cls.__new__(cls)
        lifter.__dict__ = {
            "size": size,
            "constraints": tuple(c._bind(lifter) for c in constraints),
            "free_dofs": free_dofs,
            "constrained_dofs": constrained_dofs,
            "size_reduced": size_reduced,
            "_runtime_keys": _runtime_keys,
            "_nb_extra_ghost_dofs": _nb_extra_ghost_dofs,
        }
        lifter._runtime_values = _runtime_values
        return lifter

    @property
    def at(self) -> RuntimeValueIndexer:
        """Return a ValueIndexer for setting runtime values by key."""
        return RuntimeValueIndexer(self)

    def __init__(
        self,
        size: int,
        /,
        *constraints: Constraint,
    ):
        self.size = size
        self.constraints = tuple(cond._bind(self) for cond in constraints)

        # collect all runtime specs from the constraints and store their keys and default
        # values for easy access during lifting.
        runtime_specs = tuple(
            spec for cond in self.constraints for spec in cond._get_runtime_specs()
        )
        self._runtime_keys = tuple(spec.key for spec in runtime_specs)
        self._runtime_values = {
            spec.key: spec.default for spec in runtime_specs if spec.default is not None
        }

        # compute free/constrained dofs and reduced size based on the constraints; this is
        # only based on the dofs specified in the constraints, not on any runtime values,
        # so we can compute it once at init and not have to worry about it changing at
        # runtime.
        self.free_dofs, self.constrained_dofs, self.size_reduced = self._compute_sizes()

    def __hash__(self):
        return hash((self.size, self.constraints, self._nb_extra_ghost_dofs))

    def __eq__(self, other) -> bool:
        """Check equality based on size, constraints, and runtime values. If a lifter is a
        ``static_arg`` in a jax transformation, the runtime values must be equal for
        the lifter to be considered equal.
        """
        return (
            isinstance(other, Lifter)
            and self.size == other.size
            and self.constraints == other.constraints
            and _runtime_value_map_is_equal(self._runtime_values, other._runtime_values)
            and self._nb_extra_ghost_dofs == other._nb_extra_ghost_dofs
        )

    @property
    def _local_size(self) -> int:
        """The size of the local vector from the problem definition, which does not
        include any extra ghost dofs added by constraints like PeriodicMPI. This is the
        size that lifter.lift(...) will return, and the size that lifter.reduce(...)
        expects as input."""
        return self.size - (self._nb_extra_ghost_dofs or 0)

    def add(self, condition: Constraint) -> Self:
        """Return a new lifter with ``condition`` appended to constraints."""
        return self.__class__(self.size, *self.constraints, condition)

    def lift(
        self,
        u_reduced: Array,
        u_full: Array,
    ) -> Array:
        """Lift reduced displacement vector to full size.

        Args:
            u_reduced: Vector on free dofs (length ``size_reduced``).
            u_full: Base full vector to modify; typically previous solution.

        Returns:
            Full vector with free dofs set to ``u_reduced`` and constraints
            applied (Dirichlet, periodic, etc.).
        """
        u_full = u_full.at[self.free_dofs].set(u_reduced)

        for condition in self.constraints:
            u_full = condition.apply_lift(u_full)

        return u_full[: self._local_size]  # in case constraints added extra dofs

    def lift_from_zeros(
        self,
        u_reduced: Array,
    ) -> Array:
        """Lift reduced vector to a full vector starting from zeros."""
        u_full = jnp.zeros(self.size, dtype=u_reduced.dtype)
        return self.lift(u_reduced, u_full)

    def reduce(self, u_full: Array) -> Array:
        """Extract the reduced vector by selecting free dofs from ``u_full``."""
        return u_full[self.free_dofs]

    def reduce_adjoint(self, r_full: Array) -> Array:
        """Extract the reduced dual (residual/gradient) vector from ``r_full``.

        This applies the adjoint of each constraint in reverse order to ensure that
        contributions from constrained dofs are correctly mapped back to the reduced
        space (e.g., summing residuals for periodic dofs).

        Args:
            r_full: Full dual vector (e.g., residual or gradient).

        Returns:
            Reduced dual vector on free dofs.
        """
        for condition in reversed(self.constraints):
            r_full = condition.apply_transpose(r_full)

        return r_full[self.free_dofs]

    def with_values(self, updates: RuntimeValueMap) -> Self:
        """Update the internal runtime values mapping with the given updates."""
        for key in updates:
            if key not in self._runtime_keys:
                raise LifterError(
                    f"There is no runtime value with key={key} in the lifter's constraints"
                )
        return self._replace(_runtime_values=self._runtime_values | updates)

    def _replace(self, **updates) -> Self:
        new = self.__class__.__new__(self.__class__)
        new.__dict__ = {**self.__dict__, **updates}
        new.constraints = tuple(cond._bind(new) for cond in new.constraints)
        return new

    def _compute_sizes(self) -> tuple[Array, Array, int]:
        """Compute free/constrained dofs and reduced size."""
        if not self.constraints:
            # base case: no constraints
            return (
                jnp.asarray(np.arange(self.size), dtype=int),
                jnp.asarray([], dtype=int),
                self.size,
            )

        # Lifter construction is host-side setup: these indices determine static
        # sizes and cannot depend on traced runtime values. Using JAX here would
        # compile arange, unique, scatter, and flatnonzero as separate kernels for
        # every new problem shape.
        constrained = np.unique(
            np.concatenate(
                [np.asarray(condition.dofs) for condition in self.constraints]
            )
        ).astype(np.int64, copy=False)
        mask = np.ones(self.size, dtype=bool)
        mask[constrained] = False
        free = np.flatnonzero(mask)

        return (
            jnp.asarray(free, dtype=int),
            jnp.asarray(constrained, dtype=int),
            int(free.size),
        )

    def adapt_sparsity(self, sparsity: sps.csr_matrix) -> sps.csr_matrix:
        """Augment and reduce the sparsity pattern to account for all constraints. From
        the built-in constraints, only Periodic and PeriodicMPI have non-trivial
        implementations of this method, which add entries to the sparsity pattern to
        account for the coupling between master and slave dofs.
        Returns the reduced sparsity pattern for the free DOFs.

        Args:
            sparsity: Sparsity pattern in SciPy CSR format.

        Returns:
            Augmented and reduced sparsity pattern in SciPy CSR format.
        """
        augmented = self.augment_sparsity(sparsity)
        reduced = self.reduce_sparsity(augmented)
        return reduced

    def augment_sparsity(self, sparsity: sps.csr_matrix) -> sps.csr_matrix:
        """Augment the sparsity pattern to account for all constraints.

        Args:
            sparsity: Sparsity pattern in SciPy CSR format.

        Returns:
            Augmented sparsity pattern in SciPy CSR format.
        """
        if sparsity.shape[0] < self.size:
            n_orig = sparsity.shape[0]
            extra_ptr = np.full(
                self.size - n_orig, sparsity.indptr[-1], dtype=sparsity.indptr.dtype
            )
            new_indptr = np.concatenate([sparsity.indptr, extra_ptr])
            sparsity = sps.csr_matrix(
                (sparsity.data, sparsity.indices, new_indptr),
                shape=(self.size, self.size),
            )

        for cond in self.constraints:
            sparsity = cond.augment_sparsity(sparsity)
        return sparsity

    def reduce_sparsity(self, sparsity: sps.csr_matrix) -> sps.csr_matrix:
        """Reduce the sparsity pattern to the free DOF layout.

        Args:
            sparsity: Full sparsity pattern in SciPy CSR format.

        Returns:
            Reduced sparsity pattern in SciPy CSR format.
        """
        return sparsity[self.free_dofs][:, self.free_dofs]

    def adapt_layout(
        self, layout: _LocalLayout, comm: MPI.Comm
    ) -> tuple[_LocalLayout, Lifter]:
        """MPI only. Augment the local layout to account for all constraints.

        This may add extra ghost dofs to the local array to account for periodic
        constraints, for example.

        Args:
            layout: Local layout to augment.

        Returns:
            A tuple of (augmented_reduced_layout, augmented_lifter).
        """
        from mpi4py import MPI

        from tatva.mpi import _create_dof_layout, _LocalLayout

        _dtype = np.int32

        # gather all extra ghost dofs from constraints that need to be included
        extra_ghosts = []
        for cond in self.constraints:
            if hasattr(cond, "_extra_ghost_dofs"):
                extra_ghosts.append(np.asarray(cond._extra_ghost_dofs))

        if extra_ghosts:
            # unique extra ghosts for this rank
            local_extra_g = np.unique(np.concatenate(extra_ghosts))

            # re-create the layout with these extra ghosts.
            # natural global indices stay within system bounds, so n_global is unchanged.
            new_natural_l2g = np.concatenate([layout.natural_l2g, local_extra_g])
            new_owned_mask = np.concatenate(
                [layout.owned_mask, np.zeros(len(local_extra_g), dtype=bool)]
            )

            full_layout = _create_dof_layout(
                new_natural_l2g, new_owned_mask, layout.n_global, comm
            )
        else:
            full_layout = layout

        # resolve lifter against the (potentially augmented) full layout.
        # This ensures constraints like PeriodicMPI have correct local indices
        # for masters.
        new_constraints = tuple(
            cond._resolve_indices(full_layout) for cond in self.constraints
        )
        lifter = self.__class__(full_layout.n_total, *new_constraints)
        lifter = lifter.with_values(self._runtime_values)
        if extra_ghosts:
            lifter._nb_extra_ghost_dofs = len(local_extra_g)

        # 3. Reduce the full layout to the free-DOF layout
        free_dofs = lifter.free_dofs
        mask_free = np.zeros(full_layout.n_total, dtype=bool)
        mask_free[free_dofs] = True
        mask_free_owned = full_layout.owned_mask[free_dofs]
        local_to_global_free = full_layout.local_to_global[free_dofs]

        n_owned = int(np.sum(mask_free_owned))
        n_global = comm.allreduce(n_owned, op=MPI.SUM)

        # New contiguous global indexing for free DOFs
        n_per_rank = comm.allgather(n_owned)
        offset = np.cumsum([0] + n_per_rank[:-1])[comm.rank]

        l2g = np.full(free_dofs.size, -1, dtype=_dtype)
        l2g[mask_free_owned] = offset + np.arange(n_owned, dtype=_dtype)

        # Resolve ghosts using full_layout.l2g as the unique global identifier
        local_directory = np.full(full_layout.n_global, -1, dtype=_dtype)
        # The global ID of the owned free DOFs in the ALL-DOF layout
        local_directory[local_to_global_free[mask_free_owned]] = l2g[mask_free_owned]

        global_directory = np.empty_like(local_directory)
        comm.Allreduce(local_directory, global_directory, op=MPI.MAX)

        l2g[~mask_free_owned] = global_directory[local_to_global_free[~mask_free_owned]]

        reduced_layout = _LocalLayout(
            local_to_global=l2g,
            offset=offset,
            n_owned=n_owned,
            n_total=free_dofs.size,
            n_global=n_global,
            owned_mask=mask_free_owned,
            natural_l2g=local_to_global_free,
        )

        return reduced_layout, lifter


@overload
def lifted[**P](
    *,
    argnums: tuple[int, ...] | int = 0,
    output: Literal["primal", "dual"] | None = None,
) -> Callable[[Callable[P, Array]], Callable[Concatenate[Lifter, P], Array]]: ...


@overload
def lifted[**P](
    fn: Callable[P, Array],
    *,
    argnums: tuple[int, ...] | int = 0,
    output: Literal["primal", "dual"] | None = None,
) -> Callable[Concatenate[Lifter, P], Array]: ...


def lifted[**P](
    fn: Callable[P, Array] | None = None,
    *,
    argnums: tuple[int, ...] | int = 0,
    output: Literal["primal", "dual"] | None = None,
) -> Callable:
    """Lift a function that operates on reduced vectors to one that operates on full vectors.

    This is a decorator that can be used to lift a function that takes reduced vectors as
    input and/or output to one that takes full vectors. The lifter instance is passed as the
    first argument to the lifted function, and the specified arguments are lifted from reduced
    to full vectors before being passed to the original function.

    Args:
        fn: Function to lift; must take reduced vectors as input and/or output.
        argnums: Indices of arguments to lift from reduced to full vectors; can be an int or
            a tuple of ints. Default is 0 (lift the first argument).
        output: Whether to reduce the output of the original function. If "primal", the output
            is reduced using `Lifter.reduce`. If "dual", the output is reduced using
            `Lifter.reduce_adjoint` (useful for residuals or gradients). Default is None.

    Returns:
        A new function that takes a lifter instance as the first argument, followed by the same
        arguments as ``fn``, but with the specified arguments lifted from reduced to full vectors,
        and optionally with the output reduced from a full vector to a reduced vector.
    """
    argnums = (argnums,) if isinstance(argnums, int) else argnums

    if fn is None:
        return lambda f: lifted(f, argnums=argnums, output=output)

    def lifted_fn(lifter: Lifter, *args: P.args, **kwargs: P.kwargs) -> Array:
        lifted_args = list(args)
        for i, arg in enumerate(args):
            if i not in argnums:
                continue

            if not isinstance(arg, Array):
                raise LifterError(
                    f"Argument {i} is not an Array and cannot be lifted by the lifter"
                )
            if not arg.shape == (lifter.size_reduced,):
                raise LifterError(
                    f"Argument {i} has shape {arg.shape} but expected "
                    f"{(lifter.size_reduced,)} for lifting"
                )

            lifted_args[i] = lifter.lift_from_zeros(arg)

        out = fn(*lifted_args, **kwargs)  # ty: ignore[invalid-argument-type]

        if output:
            if not isinstance(out, Array):
                raise LifterError(
                    "Output is not an Array and cannot be reduced by the lifter"
                )
            if output == "primal":
                return lifter.reduce(out)
            elif output == "dual":
                return lifter.reduce_adjoint(out)
            else:
                raise LifterError(f"Invalid value for output: {output}")

        return out

    return lifted_fn


class RuntimeValueSetter:
    """Set runtime values on a lifter by position. Similar to jnp.array's .at[] setter syntax,
    but for setting values on the lifter's internal runtime value mapping."""

    def __init__(self, lifter: Lifter, key: str):
        self.lifter = lifter
        self.key = key

    def set(self, value: ArrayLike) -> Lifter:
        """Set the runtime value for this key and return a new lifter with the updated value."""
        return self.lifter.with_values({self.key: value})


class RuntimeValueIndexer:
    """Set runtime values on a lifter by key. Similar to jnp.array's .at[] setter syntax,
    but for setting values on the lifter's internal runtime value mapping."""

    def __init__(self, lifter: Lifter):
        self.lifter = lifter

    def __getitem__(self, key) -> RuntimeValueSetter:
        return RuntimeValueSetter(self.lifter, key)

    def __call__(self, key: str) -> RuntimeValueSetter:
        return RuntimeValueSetter(self.lifter, key)
