# OFoldX
# Copyright (C) 2026-Present  Valhalla Technology

# This file is part of OFoldX.

# OFoldX is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# any later version.

# OFoldX is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.

# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

# For additional terms and clarifications, please refer to our License FAQ at:
# <https://ofoldx.valtech.ai/about/license-faq/>.

r"""Atom-coordinate gathers and observation masks."""

from __future__ import annotations

from typing import cast

import torch
from danling.tensors import NestedTensor
from torch import Tensor

from ..projection import project_features


def project_coordinates(coordinates: Tensor, observed: Tensor, *, dtype: torch.dtype | None = None) -> Tensor:
    r"""
    Project available XYZ values into a finite numerical coordinate field.

    Args:
        coordinates: Floating-point XYZ tensor with a final axis of length three.
        observed: Boolean availability mask with shape `coordinates.shape[:-1]`.
        dtype: Optional floating-point output dtype; None retains the input dtype.

    Returns:
        Coordinates with the requested dtype and the input's shape and nested layout.
            Unavailable positions have zero values and zero coordinate derivatives.

    Raises:
        TypeError: Coordinates or the requested dtype are not floating, or the
            observation mask is not boolean.
        ValueError: Axes, layouts, or devices disagree, or available values are nonfinite.
        OverflowError: Finite available values overflow the requested dtype.

    Notes:
        Availability is applied before arithmetic or dtype conversion, including when
        excluded payload contains NaN or infinity. The supplied mask is unchanged.
        Nested masks can share the coordinate layout or use the exact dense logical
        shape; padding is ignored. Compiled calls retain device assertions for numeric
        checks, whose failures are reported by the selected compilation backend.

    Examples:
        >>> import torch
        >>> coordinates = torch.tensor([[1.0, 2.0, 3.0], [float("nan"), 0.0, 0.0]])
        >>> observed = torch.tensor([True, False])
        >>> project_coordinates(coordinates, observed).tolist()
        [[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]]
    """
    if coordinates.dim() == 0 or coordinates.shape[-1] != 3:
        raise ValueError("coordinates must have a final XYZ axis")
    if observed.ndim != coordinates.ndim - 1 or observed.device != coordinates.device:
        raise ValueError("coordinate observation axes and device must match coordinates")
    for actual, expected in zip(observed.shape, coordinates.shape[:-1], strict=True):
        torch._check_value(actual == expected, lambda: "coordinate observation axes and device must match coordinates")
    if not isinstance(coordinates, NestedTensor):
        if isinstance(observed, NestedTensor):
            raise ValueError("dense coordinates require a dense observation mask")
        return project_features(coordinates, observed.unsqueeze(-1), dtype=dtype)

    xyz = coordinates.dim() - 2
    if xyz in coordinates.ragged_dims:
        raise ValueError("the XYZ axis must be static in nested coordinates")
    mask = (
        observed
        if isinstance(observed, NestedTensor)
        else cast(NestedTensor, coordinates[..., 0]).nested_like(observed)
    )
    if mask.ragged_dims != coordinates.ragged_dims:
        raise ValueError("nested coordinate observation layouts must match")
    same_shapes = (mask.element_sizes() == coordinates.element_sizes()[:, :-1]).all()
    if torch.compiler.is_compiling():
        torch._assert_async(same_shapes, "nested coordinate observation shapes must match")
    elif not bool(same_shapes):
        raise ValueError("nested coordinate observation shapes must match")
    ragged_rank = len(coordinates.ragged_dims)
    static_order = coordinates.packed_dim_order[ragged_rank:]
    xyz_axis = 1 + static_order.index(xyz)
    point_order = tuple(dim for dim in static_order if dim != xyz)
    mask_order = mask.packed_dim_order[ragged_rank:]
    mask_values = mask.values().permute(0, *(1 + mask_order.index(dim) for dim in point_order))
    values = coordinates.values().movedim(xyz_axis, -1)
    projected = project_features(values, mask_values.unsqueeze(-1), dtype=dtype).movedim(-1, xyz_axis)
    return coordinates.packed_like(projected)


def gather_atoms_by_index(coordinates: Tensor, atom_index: Tensor) -> Tensor:
    r"""Gather atom coordinates through a per-position global atom index."""
    index = atom_index[..., None].expand(*([-1] * atom_index.dim()), coordinates.shape[-1])
    return torch.gather(coordinates, dim=-2, index=index)


def gather_observed_coordinates(
    coordinates: Tensor,
    coordinate_mask: Tensor,
    atom_index: Tensor,
    atom_mask: Tensor,
) -> tuple[Tensor, Tensor]:
    r"""
    Gather observed coordinates, excluding unknown or masked model atoms.

    The source atom axis is the penultimate coordinate axis and the final mask
    axis. Model atom indices may be ``-1`` for unavailable correspondences.
    Excluded coordinates return zero and carry zero coordinate gradients.
    """
    if coordinates.dim() < 2 or coordinates.shape[-1] != 3 or not coordinates.is_floating_point():
        raise ValueError("source coordinates must be floating XYZ values")
    if coordinates.shape[:-2] != atom_index.shape[:-1]:
        raise ValueError("source and model atom batch axes must match")
    if atom_index.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise TypeError("atom correspondence indices must be integers")
    if coordinate_mask.dtype != torch.bool or atom_mask.dtype != torch.bool:
        raise TypeError("coordinate and model atom masks must be boolean")
    if coordinate_mask.shape != coordinates.shape[:-1] or atom_mask.shape != atom_index.shape:
        raise ValueError("coordinate and model atom masks must match their axes")
    if any(value.device != coordinates.device for value in (coordinate_mask, atom_index, atom_mask)):
        raise ValueError("coordinates, masks and correspondence indices must share a device")
    atom_index = atom_index.long()
    in_range = ((atom_index >= -1) & (atom_index < coordinates.shape[-2])).all()
    if torch.compiler.is_compiling():
        torch._assert_async(in_range, "atom correspondence indices must be -1 or valid source rows")
    elif not bool(in_range):
        raise ValueError("atom correspondence indices must be -1 or valid source rows")
    valid = atom_index >= 0
    if coordinates.shape[-2] == 0:
        empty = coordinates.sum(dim=-2, keepdim=True).expand(*atom_index.shape, 3)
        return empty, torch.zeros_like(atom_index, dtype=torch.bool)
    gather_index = atom_index.clamp_min(0)
    gathered = coordinates.gather(
        -2,
        gather_index.unsqueeze(-1).expand(*([-1] * gather_index.dim()), coordinates.shape[-1]),
    )
    observed = coordinate_mask.gather(-1, gather_index) & valid & atom_mask
    return project_coordinates(gathered, observed), observed


def atom_frame_index(atom_frames: Tensor, num_atom_slots: int) -> Tensor:
    r"""Convert one triple of relative (token, slot) pairs per atom token into flat indices."""
    frames = atom_frames.reshape(-1, 3, 2).long()
    offsets = torch.arange(len(frames), device=frames.device)[:, None]
    return (offsets + frames[..., 0]) * num_atom_slots + frames[..., 1]


def atom_frame_coordinates(coordinates: Tensor, atom_mask: Tensor, atom_frames: Tensor) -> Tensor:
    r"""Replace the first three slots of atom tokens with their designated frame coordinates.

    The mask spans the batch and token axes. Frames follow the selected tokens in row-major order.
    """
    mask = atom_mask.bool()
    selected = coordinates[mask]
    indices = atom_frame_index(atom_frames, coordinates.size(-2))
    result = coordinates.clone()
    result[..., :3, :][mask] = selected.flatten(0, 1)[indices].reshape(len(selected), 3, 3)
    return result


def template_frame_coordinates(coordinates: Tensor, atom_mask: Tensor, atom_frames: Tensor) -> Tensor:
    r"""Gather frames shared by all templates in ``[batch, templates, tokens, slots, 3]``."""
    mask = atom_mask.bool()
    selected = coordinates[:, :, mask]
    indices = atom_frame_index(atom_frames, coordinates.size(-2))
    result = coordinates.clone()
    result[:, :, mask, :3] = selected.flatten(2, 3)[:, :, indices].reshape(*selected.shape[:3], 3, 3)
    return result


def reference_frame_coordinates(
    coordinates: Tensor,
    rotation: Tensor,
    translation: Tensor,
    nucleic_mask: Tensor,
    *,
    nitrogen: Tensor,
    carbon: Tensor,
    oxygen1: Tensor,
    oxygen2: Tensor,
) -> Tensor:
    r"""Place the two outer reference atoms in each local frame."""
    output = coordinates.clone()
    for slot, protein, nucleic in ((0, nitrogen, oxygen1), (2, carbon, oxygen2)):
        reference = torch.where(nucleic_mask[..., None], nucleic.to(rotation), protein.to(rotation))
        output[..., slot, :] = (rotation @ reference.unsqueeze(-1)).squeeze(-1) + translation
    return output


def torsion_mask(torsion_indices: Tensor, atom_mask: Tensor | None = None) -> Tensor:
    r"""Check whether each torsion is defined and all four of its atoms are present."""
    defined = torsion_indices[..., -1] > 0
    if atom_mask is None:
        return defined
    batch, tokens = torsion_indices.shape[:2]
    batch_indices = torch.arange(batch, device=atom_mask.device)[:, None, None, None]
    residue_indices = torch.arange(tokens, device=atom_mask.device)[None, :, None, None] - (torsion_indices < 0).long()
    return defined & atom_mask[batch_indices, residue_indices, torsion_indices.abs()].all(dim=-1)
