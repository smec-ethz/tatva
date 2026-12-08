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

"""Read meshes from the caller's active Gmsh model."""

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

from tatva.mesh import Mesh, PartitionInfo, extract_local_mesh

try:
    import gmsh
except ImportError as e:
    raise ImportError(
        "The 'gmsh' Python API is required to use tatva's mesh I/O utilities. "
        "Please install gmsh and ensure that the Python API is available."
    ) from e

__all__ = ["extract_mesh"]


class PhysicalGroup(NamedTuple):
    name: str | None
    entities: tuple[int, ...]


class GlobalPartitionInfo(NamedTuple):
    """Partition layout of the whole mesh."""

    element_partition: NDArray[np.int32]
    """Zero-based owner for each row of mesh.elements, or -1 without a unique owner."""

    num_partitions: int


class MeshExtraction(NamedTuple):
    mesh: Mesh
    partition_info: GlobalPartitionInfo | PartitionInfo | None
    physical_groups: dict[tuple[int, int], PhysicalGroup]


def extract_mesh(*, rank: int | None = None) -> MeshExtraction:
    """Read the active model in a caller-initialized Gmsh session.

    By default, return the whole mesh with its cell-to-partition mapping.
    Pass a zero-based rank to extract local cells and shared-node ownership.
    An unpartitioned model always returns the whole mesh with no partition
    info. Physical groups are model-wide and keyed by (dimension, physical tag).

    Raises:
        RuntimeError: Gmsh has not been initialized.
        NotImplementedError: The model contains Gmsh ghost cells.
        ValueError: The mesh has no cells or has mixed top-dimensional cell
            types, or local extraction requires a valid rank and a single
            owning partition per top-dimensional entity with cells.
    """
    if not gmsh.isInitialized():
        raise RuntimeError("Initialize Gmsh before extracting a mesh.")

    model = gmsh.model
    for dim, tag in model.getEntities():
        ghost_elements, _ = model.mesh.getGhostElements(dim, tag)
        if len(ghost_elements):
            raise NotImplementedError("Gmsh meshes with ghost cells are unsupported.")

    for dim in range(model.getDimension(), -1, -1):
        cell_types = model.mesh.getElementTypes(dim)
        if len(cell_types):
            break
    else:
        raise ValueError("The Gmsh mesh contains no cells.")
    if len(cell_types) != 1:
        raise ValueError("The Gmsh mesh has mixed top-dimensional cell types.")

    num_partitions = model.getNumberOfPartitions()
    local_rank = rank if num_partitions else None
    if local_rank is not None and not 0 <= local_rank < num_partitions:
        raise ValueError(
            f"Rank {local_rank} is outside the range [0, {num_partitions})."
        )

    node_tags, coords, _ = model.mesh.getNodes()
    node_order = np.argsort(node_tags)
    node_tags = node_tags[node_order]
    coords = coords.reshape(-1, 3)
    coord_dim = coords.shape[1]
    while coord_dim > dim and not np.any(coords[:, coord_dim - 1]):
        coord_dim -= 1

    cell_type = cell_types[0]
    connectivity = []
    element_partitions = []
    for _, tag in model.getEntities(dim):
        element_tags, cell_nodes = model.mesh.getElementsByType(cell_type, tag)
        if not len(element_tags):
            continue
        connectivity.append(
            np.searchsorted(node_tags, cell_nodes).reshape(len(element_tags), -1)
        )
        if num_partitions:
            partitions = model.getPartitions(dim, tag)
            owner = int(partitions[0]) - 1 if len(partitions) == 1 else -1
            if owner == -1 and local_rank is not None:
                raise ValueError(
                    f"Cells on Gmsh entity ({dim}, {tag}) need one owning partition."
                )
            element_partitions.append(np.full(len(element_tags), owner, dtype=np.int32))

    mesh = Mesh(
        coords=jnp.asarray(coords[node_order, :coord_dim]),
        elements=jnp.asarray(np.concatenate(connectivity), dtype=jnp.int32),
    )
    partition_info: GlobalPartitionInfo | PartitionInfo | None = None
    if num_partitions:
        element_partition = np.concatenate(element_partitions)
        if local_rank is None:
            partition_info = GlobalPartitionInfo(element_partition, num_partitions)
        else:
            mesh, partition_info = extract_local_mesh(
                mesh, element_partition, local_rank
            )
            mesh = mesh._replace(elements=jnp.asarray(mesh.elements))

    physical_groups = {
        (group_dim, tag): PhysicalGroup(
            name=model.getPhysicalName(group_dim, tag) or None,
            entities=tuple(map(int, model.getEntitiesForPhysicalGroup(group_dim, tag))),
        )
        for group_dim, tag in model.getPhysicalGroups()
    }
    return MeshExtraction(mesh, partition_info, physical_groups)
