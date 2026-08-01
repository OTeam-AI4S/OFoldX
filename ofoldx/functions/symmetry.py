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

r"""Symmetry operations on coordinates and pair representations."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
import torch
from danling.tensors import NestedTensor
from scipy.spatial.transform import Rotation
from torch import Tensor

from ..errors import RequestRef, fail
from .kinematics.protein import normalize_quaternions, quaternions_to_rotations


def point_group_rotations(
    kind: Literal["cyclic", "dihedral", "t3", "tetrahedral", "octahedral", "icosahedral"],
    order: int | None = None,
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> tuple[Tensor, ...]:
    r"""
    Return the canonically ordered rotation matrices of a finite three-dimensional point group.

    Examples:
        >>> rotations = point_group_rotations("cyclic", 3)
        >>> len(rotations), tuple(rotations[0].shape)
        (3, (3, 3))
    """
    if kind in ("cyclic", "dihedral"):
        if order is None:
            raise ValueError(f"{kind} symmetry requires order")
        angles = np.arange(order, dtype=np.float64) * (2 * np.pi / order)
        rotations = [
            np.array(
                (
                    (np.cos(angle), -np.sin(angle), 0.0),
                    (np.sin(angle), np.cos(angle), 0.0),
                    (0.0, 0.0, 1.0),
                )
            )
            for angle in angles
        ]
        if kind == "dihedral":
            flip = np.diag((1.0, -1.0, -1.0))
            rotations = [matrix for rotation in rotations for matrix in (rotation, flip @ rotation)]
        matrices = np.stack(rotations)
    elif kind == "t3":
        matrices = np.asarray(
            (
                ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
                ((-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, -1.0)),
                ((-1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
                ((1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, -1.0)),
            )
        )
    else:
        group = {"tetrahedral": "T", "octahedral": "O", "icosahedral": "I"}[kind]
        matrices = Rotation.create_group(group).as_matrix()
        if kind == "icosahedral":
            orientation = np.array(((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, -1.0, 0.0)))
            matrices = np.einsum("ij,njk,lk->nil", orientation, matrices, orientation)
        rounded = np.round(matrices, decimals=12)
        canonical_order = sorted(range(len(matrices)), key=lambda index: tuple(rounded[index].reshape(-1)))
        matrices = matrices[np.asarray(canonical_order)]
        permutation = {
            "tetrahedral": (11, 10, 7, 6, 5, 9, 4, 8, 3, 2, 1, 0),
            "octahedral": (23, 19, 18, 21, 14, 15, 11, 10, 16, 22, 20, 17, 3, 2, 13, 7, 5, 8, 12, 6, 9, 1, 0, 4),
            "icosahedral": (
                59,
                58,
                55,
                53,
                57,
                51,
                56,
                50,
                54,
                52,
                47,
                45,
                49,
                43,
                48,
                42,
                46,
                44,
                41,
                35,
                39,
                37,
                38,
                36,
                40,
                34,
                31,
                29,
                33,
                26,
                28,
                30,
                32,
                27,
                0,
                1,
                9,
                3,
                7,
                5,
                6,
                4,
                8,
                2,
                17,
                11,
                15,
                13,
                14,
                12,
                16,
                10,
                23,
                21,
                25,
                19,
                24,
                18,
                22,
                20,
            ),
        }[kind]
        matrices = matrices[np.asarray(permutation)]
    return torch.as_tensor(matrices, dtype=dtype, device=device).unbind(0)


def symmetry_units(count: int, rotations: Sequence[Tensor]) -> int:
    r"""Return the number of equal contiguous symmetry units covering ``count`` rows."""
    if not rotations:
        return 0
    if count % len(rotations):
        fail("value_invalid", RequestRef("symmetry", str(len(rotations))), rows=count)
    return len(rotations)


def symmetry_unit_rows(
    count: int,
    rotations: Sequence[Tensor],
    *,
    device: torch.device,
) -> tuple[int, Tensor]:
    r"""Return the symmetry-unit count and the rows belonging to each unit."""
    units = symmetry_units(count, rotations)
    if not units:
        return 0, torch.empty((0, 0), dtype=torch.int64, device=device)
    return units, torch.arange(count, dtype=torch.int64, device=device).reshape(units, count // units)


def symmetry_rotation_tensor(
    rotations: Sequence[Tensor],
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> Tensor:
    r"""Stack point-group rotation matrices onto ``device`` and ``dtype``."""
    if not rotations:
        return torch.empty((0, 3, 3), dtype=dtype, device=device)
    return torch.stack(tuple(rotations)).to(device=device, dtype=dtype)


def symmetry_radial_axis(
    rotations: Sequence[Tensor],
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> Tensor:
    r"""Return each unit's symmetry-axis direction as the rotated ``x`` axis."""
    matrices = symmetry_rotation_tensor(rotations, dtype=dtype, device=device)
    return matrices[..., 0]


def symmetry_meta(symmetry_metadata: Any) -> tuple[list[Tensor], list[int]]:
    r"""Normalize raw symmetry subgroup and neighbor-count metadata."""
    groups, counts = symmetry_metadata
    return [torch.as_tensor(group, dtype=torch.long) for group in groups], [int(count) for count in counts]


def update_symmetric_rotations(
    rotations: Tensor,
    translations: Tensor,
    asymmetric_unit_length: int,
    initial_symmetry_subunit_map: Tensor,
    symmetry_subunit_map: Tensor,
    symmetry_rotations: Tensor,
) -> tuple[Tensor, Tensor]:
    r"""Apply symmetry-mate transforms to rotations and translations."""
    batch_size = translations.shape[0]
    translation_mean = translations[:, :asymmetric_unit_length].reshape(-1, 3).mean(dim=0)
    translation_mean = torch.einsum("sij,j->si", symmetry_rotations, translation_mean).mean(dim=0)
    translations = translations - translation_mean
    rotations = torch.einsum(
        "sij,brjk,slk->bsril",
        symmetry_rotations[symmetry_subunit_map],
        rotations[:, :asymmetric_unit_length],
        symmetry_rotations[initial_symmetry_subunit_map],
    )
    translations = torch.einsum(
        "sij,brj->bsri",
        symmetry_rotations[symmetry_subunit_map],
        translations[:, :asymmetric_unit_length],
    )
    return rotations.reshape(batch_size, -1, 3, 3), translations.reshape(batch_size, -1, 3)


def update_symmetry_subunits(
    rotations: Tensor,
    translations: Tensor,
    pair: Tensor,
    symmetry_ids: Tensor,
    initial_symmetry_subunit_map: Tensor | None,
    symmetry_subunit_map: Tensor,
    symmetry_rotations: Tensor,
    symmetry_metadata: Any,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    r"""Update contacting symmetry subunits and remap pair features accordingly."""
    batch_size, total_length = translations.shape[0], translations.shape[1]
    num_subunits = symmetry_subunit_map.shape[0]
    length = total_length // num_subunits
    center_of_mass = translations[:, :length].sum(dim=-2)
    rotated_centers = torch.einsum("sij,bj->si", symmetry_rotations, center_of_mass)
    subgroup_sets, neighbor_counts = symmetry_meta(symmetry_metadata)
    new_subunit_groups = []
    for group, count in zip(subgroup_sets, neighbor_counts, strict=True):
        group = group.to(rotated_centers.device)
        distances = torch.linalg.norm(rotated_centers[0, :] - rotated_centers[group, :], dim=-1)
        _, selected = torch.topk(distances, count, largest=False)
        ordered, _ = torch.sort(group[selected])
        new_subunit_groups.append(ordered.to(symmetry_subunit_map.device))
    symmetry_subunit_map_new = torch.cat(new_subunit_groups)
    previous_subunit_ids = symmetry_ids[symmetry_subunit_map[:, None], symmetry_subunit_map[None, :]]
    new_subunit_ids = symmetry_ids[symmetry_subunit_map_new[:, None], symmetry_subunit_map_new[None, :]]
    representative_pairs: dict[int, tuple[int, int]] = {}
    max_magnitudes: dict[int, Tensor] = {}
    for i in range(num_subunits):
        for j in range(num_subunits):
            previous_id = int(previous_subunit_ids[i, j].item())
            pair_block = pair[:, i * length : (i + 1) * length, j * length : (j + 1) * length, :]
            block_magnitude = torch.max(pair_block.flatten())
            if previous_id not in representative_pairs or block_magnitude > max_magnitudes[previous_id]:
                max_magnitudes[previous_id] = block_magnitude
                representative_pairs[previous_id] = (i, j)
    total = num_subunits * length
    base = torch.arange(total, device=pair.device)
    remap = base[:, None] * total + base[None, :]
    for i in range(num_subunits):
        for j in range(num_subunits):
            new_id = int(new_subunit_ids[i, j].item())
            if new_id in representative_pairs:
                new_row, new_col = representative_pairs[new_id]
                remap[i * length : (i + 1) * length, j * length : (j + 1) * length] = (
                    total * torch.arange(new_row * length, new_row * length + length, device=pair.device)[:, None]
                    + torch.arange(new_col * length, new_col * length + length, device=pair.device)[None, :]
                )
    pair = pair[:, remap.flatten() // total, remap.flatten() % total, :]
    pair = pair.reshape(batch_size, total, total, pair.shape[-1])
    if initial_symmetry_subunit_map is not None and initial_symmetry_subunit_map.shape[0] > 1:
        rotations, translations = update_symmetric_rotations(
            rotations,
            translations,
            length,
            initial_symmetry_subunit_map,
            symmetry_subunit_map_new,
            symmetry_rotations,
        )
    return rotations, translations, pair, symmetry_subunit_map_new


def symmetry_subunit_categories(length: int, repeat_length: int, neighbor_count: int) -> Tensor:
    r"""Create the subunit-pair symmetry category matrix."""
    if length % repeat_length != 0:
        fail(
            "value_invalid",
            RequestRef("repeat_length", str(repeat_length)),
            divisible_by=repeat_length,
        )
    num_subunits = length // repeat_length
    num_categories = 2 * neighbor_count + 1
    symmetry_subunits = torch.full((num_subunits, num_subunits), -1)
    for category in range(num_categories):
        offset = int(((category + 1) // 2) * (-1) ** category)
        row = torch.arange(num_subunits)
        column = torch.roll(row, offset)
        if offset < 0:
            row = row[: -abs(offset)]
            column = column[: -abs(offset)]
        elif offset > 0:
            row = row[abs(offset) :]
            column = column[abs(offset) :]
        symmetry_subunits[row, column] = category
    return symmetry_subunits.long()


def apply_pair_symmetry(
    pair: Tensor | NestedTensor,
    symmetry_map: Tensor | None = None,
    method: str = "mean",
    *,
    repeat_length: int | None = None,
    neighbor_count: int | None = None,
) -> Tensor | NestedTensor:
    r"""Apply block-wise mean or maximum repeat symmetrization to a dense or nested pair."""
    if method not in {"mean", "max"}:
        fail("value_invalid", RequestRef("symmetry_method", str(method)), allowed=("mean", "max"))
    if isinstance(pair, NestedTensor):
        if repeat_length is None or neighbor_count is None:
            fail("value_invalid", RequestRef("repeat_length", "None"))
        return _symmetrize_nested_pair(pair, int(repeat_length), int(neighbor_count), method)
    if symmetry_map is None:
        if repeat_length is None or neighbor_count is None:
            fail("value_invalid", RequestRef("repeat_length", "None"))
        symmetry_map = symmetry_subunit_categories(pair.shape[-2], int(repeat_length), int(neighbor_count))
    symmetry_map = symmetry_map.to(device=pair.device)
    length = pair.shape[-2]
    num_subunits = symmetry_map.shape[0]
    effective_length = length // num_subunits
    out = pair.clone()
    stacks: dict[int, list[Tensor]] = {}
    for row_subunit in range(num_subunits):
        for column_subunit in range(num_subunits):
            category = int(symmetry_map[row_subunit, column_subunit].item())
            if category >= 0:
                stacks.setdefault(category, []).append(
                    out[
                        :,
                        row_subunit * effective_length : (row_subunit + 1) * effective_length,
                        column_subunit * effective_length : (column_subunit + 1) * effective_length,
                    ]
                )
    if method == "mean":
        reduced = {key: torch.stack(values, dim=1).mean(dim=1) for key, values in stacks.items()}
    else:
        reduced = {key: torch.stack(values, dim=1).max(dim=1).values for key, values in stacks.items()}
    for row_subunit in range(num_subunits):
        for column_subunit in range(num_subunits):
            category = int(symmetry_map[row_subunit, column_subunit].item())
            if category >= 0:
                out[
                    :,
                    row_subunit * effective_length : (row_subunit + 1) * effective_length,
                    column_subunit * effective_length : (column_subunit + 1) * effective_length,
                ] = reduced[category]
    return out


def copy_main_repeat_2d(pair: Tensor, repeat_length: int, block_index: int) -> Tensor:
    r"""Copy the main repeat block along the diagonal of a 2D representation."""
    if isinstance(pair, NestedTensor):
        values, batch_indices, offsets, row, col, item_lengths = _nested_pair_layout(pair)
        if not bool((item_lengths % repeat_length == 0).all()):
            fail(
                "value_invalid",
                RequestRef("repeat_length", str(repeat_length)),
                token_count=item_lengths.tolist(),
            )
        pair_lengths = item_lengths.index_select(0, batch_indices)
        main_start = block_index * repeat_length
        source_row = main_start + (row % repeat_length)
        source_col = main_start + (col % repeat_length)
        source = offsets.index_select(0, batch_indices) + source_row * pair_lengths + source_col
        diagonal = torch.div(row, repeat_length, rounding_mode="floor") == torch.div(
            col, repeat_length, rounding_mode="floor"
        )
        output = torch.where(
            diagonal.unsqueeze(-1),
            values.index_select(0, source),
            values,
        )
        return pair.packed_with_static_tail(output)
    start, end = block_index * repeat_length, (block_index + 1) * repeat_length
    main = torch.clone(pair[..., start:end, start:end, :])
    length = pair.shape[-2]
    if length % repeat_length != 0:
        fail("value_invalid", RequestRef("repeat_length", str(repeat_length)), token_count=length)
    for index in range(length // repeat_length):
        pair[
            ...,
            index * repeat_length : (index + 1) * repeat_length,
            index * repeat_length : (index + 1) * repeat_length,
            :,
        ] = main
    return pair


def copy_main_repeat_1d(single: Tensor, repeat_length: int, block_index: int) -> Tensor:
    r"""Copy the main repeat block across all blocks of a 1D representation."""
    if isinstance(single, NestedTensor):
        values = single.values()
        device = values.device
        offsets = single.packed_offsets(device=device, dtype=torch.long)
        batch_indices = single.packed_batch_indices(device=device, dtype=torch.long)
        local = torch.arange(values.shape[0], device=device) - offsets.index_select(0, batch_indices)
        item_lengths = single.element_sizes()[:, 0].to(device=device, dtype=torch.long)
        if not bool((item_lengths % repeat_length == 0).all()):
            fail(
                "value_invalid",
                RequestRef("repeat_length", str(repeat_length)),
                token_count=item_lengths.tolist(),
            )
        source = offsets.index_select(0, batch_indices) + block_index * repeat_length + (local % repeat_length)
        return single.packed_with_static_tail(values.index_select(0, source))
    main = torch.clone(single[..., block_index * repeat_length : (block_index + 1) * repeat_length, :])
    length = single.shape[-2]
    if length % repeat_length != 0:
        fail("value_invalid", RequestRef("repeat_length", str(repeat_length)), token_count=length)
    for index in range(length // repeat_length):
        single[..., index * repeat_length : (index + 1) * repeat_length, :] = main
    return single


def symmetry_operator_table(symmetry_rotations: Tensor) -> Tensor:
    r"""Return a shared or per-target flat table of symmetry rotation operators."""
    if symmetry_rotations.ndim == 3:
        return symmetry_rotations
    if symmetry_rotations.ndim == 4:
        return symmetry_rotations
    return symmetry_rotations.reshape(-1, 3, 3)


def selected_symmetry_operators(
    symmetry_rotations: Tensor,
    symmetry_map: Tensor,
    batch_size: int,
) -> Tensor:
    r"""Gather per-target symmetry operators as shape ``(B, N, 3, 3)``."""
    table = symmetry_operator_table(symmetry_rotations)
    index = symmetry_map.to(dtype=torch.long)
    if table.ndim == 4:
        if table.shape[0] == 1:
            table = table.expand(batch_size, -1, -1, -1)
        if index.ndim == 1:
            index = index.unsqueeze(0).expand(batch_size, -1)
        return table.gather(1, index.reshape(batch_size, -1, 1, 1).expand(-1, -1, 3, 3))
    if index.ndim == 1:
        return table[index].unsqueeze(0).expand(batch_size, -1, -1, -1)
    return table[index]


def fit_symmetry(
    coordinates: Tensor,
    asymmetric_unit_length: int,
    symmetry_map: Tensor,
    symmetry_rotations: Tensor,
    translation_scale: float,
) -> Tensor:
    r"""Fit one correction per target, treating the fitted transform as constant in the outer graph."""
    batch_size = coordinates.shape[0]
    operators = selected_symmetry_operators(symmetry_rotations, symmetry_map, batch_size).detach()
    target_ca = coordinates[:, :, 1, :].detach()
    asymmetric_ca = target_ca[:, :asymmetric_unit_length]
    target_norm = torch.linalg.vector_norm(
        asymmetric_ca[:, :, None] - target_ca[:, None, asymmetric_unit_length:], dim=-1
    )
    center_ca = asymmetric_ca.mean(dim=1, keepdim=True)
    dtype = coordinates.dtype
    device = coordinates.device

    def quaternion_to_rotation(quaternion: Tensor) -> Tensor:
        ones = torch.ones((batch_size, 1), device=device, dtype=quaternion.dtype)
        full = normalize_quaternions(torch.cat((ones, quaternion), dim=-1))
        return quaternions_to_rotations(full)

    with torch.enable_grad():
        translation = torch.zeros((batch_size, 3), device=device, dtype=dtype, requires_grad=True)
        quaternion = torch.zeros((batch_size, 3), device=device, dtype=dtype, requires_grad=True)
        optimizer = torch.optim.LBFGS(
            [translation, quaternion],
            history_size=10,
            max_iter=4,
            line_search_fn="strong_wolfe",
        )

        def closure():
            optimizer.zero_grad()
            rotation = quaternion_to_rotation(quaternion)
            corrected = (
                torch.einsum("bij,brj->bri", rotation, asymmetric_ca - center_ca)
                + center_ca
                + translation_scale * translation[:, None, :]
            )
            symmetric = torch.einsum("bsij,brj->bsri", operators, corrected).reshape(batch_size, -1, 3)
            delta_symmetric = symmetric[:, :asymmetric_unit_length, None] - symmetric[:, None, asymmetric_unit_length:]
            loss = (torch.linalg.vector_norm(delta_symmetric, dim=-1) - target_norm).abs().mean()
            loss.backward()
            return loss

        for _ in range(4):
            optimizer.step(closure)
        rotation = quaternion_to_rotation(quaternion.detach())
        translation = translation.detach()
        asymmetric = coordinates[:, :asymmetric_unit_length]
        center = asymmetric.mean(dim=1, keepdim=True)
        return (
            torch.einsum("bij,braj->brai", rotation, asymmetric - center)
            + center
            + translation_scale * translation[:, None, None, :]
        )


def apply_coordinate_symmetry(
    backbone_coordinates: Tensor,
    asymmetric_unit_length: int,
    symmetry_map: Tensor,
    symmetry_rotations: Tensor,
    fit: bool = False,
    translation_scale: float = 1.0,
) -> Tensor:
    r"""Apply symmetry operators to asymmetric-unit coordinates.

    Fitting optimizes only its local transform. Gradients through the final application
    still reach the input coordinates and the supplied symmetry operators.
    """
    if torch.is_inference_mode_enabled():
        with torch.inference_mode(False):
            return apply_coordinate_symmetry(
                backbone_coordinates.clone(),
                asymmetric_unit_length,
                symmetry_map.clone(),
                symmetry_rotations.clone(),
                fit=fit,
                translation_scale=translation_scale,
            )
    if isinstance(backbone_coordinates, NestedTensor):
        values = backbone_coordinates.values()
        device = values.device
        offsets = backbone_coordinates.packed_offsets(device=device, dtype=torch.long)
        token_batch = backbone_coordinates.packed_batch_indices(device=device, dtype=torch.long)
        local = torch.arange(values.shape[0], device=device) - offsets.index_select(0, token_batch)
        item_lengths = backbone_coordinates.element_sizes()[:, 0].to(device=device, dtype=torch.long)
        symmetry_map = symmetry_map.to(device=device, dtype=torch.long)
        subunits = int(symmetry_map.shape[-1])
        if subunits == 0 or not bool((item_lengths % subunits == 0).all()):
            fail(
                "value_invalid",
                RequestRef("symmetry_map", str(tuple(symmetry_map.shape))),
                token_count=item_lengths.tolist(),
            )
        batch_count = int(backbone_coordinates.shape[0])
        unit_lengths = item_lengths // subunits
        unit_length_by_token = unit_lengths.index_select(0, token_batch)
        asymmetric_mask = local < unit_length_by_token
        asymmetric = values[asymmetric_mask]
        asymmetric_batch = token_batch[asymmetric_mask]
        asymmetric_local = local[asymmetric_mask]
        asymmetric_unit_lengths = unit_lengths.index_select(0, asymmetric_batch)
        operators = selected_symmetry_operators(symmetry_rotations, symmetry_map, batch_count)
        token_operators = operators.index_select(0, asymmetric_batch)
        unit_counts = int(operators.shape[1])
        destination = (
            offsets.index_select(0, asymmetric_batch)[..., None]
            + asymmetric_unit_lengths[..., None] * torch.arange(unit_counts, device=device).unsqueeze(0)
            + asymmetric_local[..., None]
        )
        rotation: Tensor | None = None
        translation: Tensor | None = None
        asymmetric_full = asymmetric
        if fit:
            ca_values = values[..., 1, :] if values.shape[-2] > 1 else values[..., 0, :]
            target_ca = ca_values.detach()
            asymmetric_ca = target_ca[asymmetric_mask]
            center_sum = asymmetric_ca.new_zeros((batch_count, 3))
            center_sum.index_add_(0, asymmetric_batch, asymmetric_ca)
            center_ca = center_sum / unit_lengths.clamp_min(1).unsqueeze(-1)
            asym_global = torch.arange(values.shape[0], device=device)[asymmetric_mask]
            rest_mask = ~asymmetric_mask
            rest_global = torch.arange(values.shape[0], device=device)[rest_mask]
            rest_counts = item_lengths - unit_lengths
            rest_offsets = torch.cat((rest_counts.new_zeros(1), rest_counts.cumsum(0)[:-1]))
            pair_counts = rest_counts.index_select(0, asymmetric_batch)
            total_pairs = int(pair_counts.sum().item())
            pair_asym_index = torch.repeat_interleave(
                torch.arange(asymmetric_batch.shape[0], device=device),
                pair_counts,
                output_size=total_pairs,
            )
            pair_batch = asymmetric_batch[pair_asym_index]
            pair_group_starts = torch.cumsum(pair_counts, 0) - pair_counts
            pair_local_rest = torch.arange(total_pairs, device=device) - pair_group_starts.index_select(
                0, pair_asym_index
            )
            pair_rest_index = rest_offsets.index_select(0, pair_batch) + pair_local_rest
            pair_asym_global = asym_global.index_select(0, pair_asym_index)
            pair_rest_global = rest_global.index_select(0, pair_rest_index)
            target_delta = target_ca.index_select(0, pair_asym_global) - target_ca.index_select(0, pair_rest_global)
            target_norm = torch.linalg.norm(target_delta, dim=-1)
            center_full_sum = asymmetric.new_zeros((batch_count, values.shape[-2], 3))
            center_full_sum.index_add_(0, asymmetric_batch, asymmetric)
            center_full = center_full_sum / unit_lengths.clamp_min(1).unsqueeze(-1).unsqueeze(-1)

            def quaternion_to_rotation(quaternion: Tensor) -> Tensor:
                ones = torch.ones((batch_count, 1), device=device, dtype=quaternion.dtype)
                return quaternions_to_rotations(normalize_quaternions(torch.cat((ones, quaternion), dim=-1)))

            with torch.enable_grad():
                translation_param = torch.zeros((batch_count, 3), device=device, dtype=values.dtype, requires_grad=True)
                quaternion_param = torch.zeros((batch_count, 3), device=device, dtype=values.dtype, requires_grad=True)
                optimizer = torch.optim.LBFGS(
                    [translation_param, quaternion_param],
                    history_size=10,
                    max_iter=4,
                    line_search_fn="strong_wolfe",
                )

                def closure():
                    optimizer.zero_grad()
                    current_rotation = quaternion_to_rotation(quaternion_param)
                    rotation_by_token = current_rotation.index_select(0, asymmetric_batch)
                    centered = asymmetric_ca - center_ca.index_select(0, asymmetric_batch)
                    corrected = (
                        torch.einsum("nij,nj->ni", rotation_by_token, centered)
                        + center_ca.index_select(0, asymmetric_batch)
                        + translation_scale * translation_param.index_select(0, asymmetric_batch)
                    )
                    symmetric = torch.einsum("nj,nsij->nsi", corrected, token_operators.detach())
                    symmetric_ca = torch.zeros_like(ca_values)
                    symmetric_ca.index_copy_(0, destination.reshape(-1), symmetric.reshape(-1, 3))
                    symmetric_delta = symmetric_ca.index_select(0, pair_asym_global) - symmetric_ca.index_select(
                        0, pair_rest_global
                    )
                    loss = torch.abs(torch.linalg.norm(symmetric_delta, dim=-1) - target_norm).mean()
                    loss.backward()
                    return loss

                for _ in range(4):
                    optimizer.step(closure)
                rotation = quaternion_to_rotation(quaternion_param.detach())
                translation = translation_param.detach()
            rotation_by_token = rotation.index_select(0, asymmetric_batch)
            centered_full = asymmetric - center_full.index_select(0, asymmetric_batch)
            asymmetric_full = (
                torch.einsum("nij,naj->nai", rotation_by_token, centered_full)
                + center_full.index_select(0, asymmetric_batch)
                + (translation_scale * translation.index_select(0, asymmetric_batch)).unsqueeze(-2)
            )
        rotated = torch.einsum("naj,nsij->nsai", asymmetric_full, token_operators)
        rotated = rotated.reshape(-1, values.shape[-2], values.shape[-1])
        output = values.new_zeros(values.shape)
        output = output.index_copy(0, destination.reshape(-1), rotated)
        return backbone_coordinates.packed_with_static_tail(output)
    batch_size = backbone_coordinates.shape[0]
    if fit:
        asymmetric = fit_symmetry(
            backbone_coordinates,
            asymmetric_unit_length,
            symmetry_map,
            symmetry_rotations,
            translation_scale,
        )
    else:
        asymmetric = backbone_coordinates[:, :asymmetric_unit_length]
    operators = selected_symmetry_operators(symmetry_rotations, symmetry_map, batch_size)
    xyz = torch.einsum("bsij,braj->bsrai", operators, asymmetric)
    return xyz.reshape(batch_size, -1, 3, 3)


def update_coordinate_symmetry_subunits(
    backbone_coordinates: Tensor,
    pair: Tensor,
    symmetry_ids: Tensor,
    symmetry_map: Tensor,
    symmetry_rotations: Tensor,
    symmetry_metadata: Any,
    fit: bool = False,
    translation_scale: float = 1.0,
) -> tuple[Tensor, Tensor, Tensor]:
    r"""Update contacting symmetry subunits and remap the pair representation per target."""
    if isinstance(backbone_coordinates, NestedTensor) or isinstance(pair, NestedTensor):
        if not isinstance(backbone_coordinates, NestedTensor) or not isinstance(pair, NestedTensor):
            fail("value_invalid", RequestRef("symmetry_subunits", "mixed dense and nested coordinates/pair"))
        device = backbone_coordinates.device
        xyz_values = backbone_coordinates.values()
        xyz_offsets = backbone_coordinates.packed_offsets(device=device, dtype=torch.long)
        xyz_batch = backbone_coordinates.packed_batch_indices(device=device, dtype=torch.long)
        xyz_local = torch.arange(xyz_values.shape[0], device=device) - xyz_offsets.index_select(0, xyz_batch)
        item_lengths = backbone_coordinates.element_sizes()[:, 0].to(device=device, dtype=torch.long)
        batch_count = int(backbone_coordinates.shape[0])
        old_index = symmetry_map.to(device=device, dtype=torch.long)
        if old_index.ndim == 1:
            old_selected = old_index.unsqueeze(0).expand(batch_count, -1)
        else:
            old_selected = old_index
        old_subunits = int(old_selected.shape[1])
        if old_subunits == 0 or not bool((item_lengths % old_subunits == 0).all()):
            fail("value_invalid", RequestRef("symmetry_map", str(tuple(symmetry_map.shape))))
        unit_lengths = item_lengths // old_subunits
        unit_length_by_token = unit_lengths.index_select(0, xyz_batch)
        asym_mask = xyz_local < unit_length_by_token
        asym_batch = xyz_batch[asym_mask]
        if xyz_values.shape[-2] > 1:
            ca_values = xyz_values[..., 1, :]
        else:
            ca_values = xyz_values[..., 0, :]
        center_sum = ca_values.new_zeros((batch_count, 3))
        center_sum.index_add_(0, asym_batch, ca_values[asym_mask])
        center = center_sum / unit_lengths.clamp_min(1).unsqueeze(-1)
        operator_table = symmetry_operator_table(symmetry_rotations)
        if operator_table.ndim == 4:
            operator_table = operator_table[0]
        rotated_centers = torch.einsum("sij,bj->bsi", operator_table, center)
        subunit_maps, neighbor_counts = symmetry_metadata
        new_chunks: list[Tensor] = []
        for group, count in zip(subunit_maps, neighbor_counts, strict=True):
            group_tensor = torch.as_tensor(group, dtype=torch.long, device=device).reshape(-1)
            if group_tensor.numel() == 0 or int(count) <= 0:
                continue
            distances = torch.linalg.norm(rotated_centers[:, :1, :] - rotated_centers[:, group_tensor, :], dim=-1)
            k = min(int(count), int(group_tensor.numel()))
            _, selected_index = torch.topk(distances, k, dim=-1, largest=False)
            selected = group_tensor[selected_index]
            selected, _ = torch.sort(selected, dim=-1)
            new_chunks.append(selected)
        if new_chunks:
            new_selected = torch.cat(new_chunks, dim=1)
        else:
            new_selected = torch.empty((batch_count, 0), dtype=torch.long, device=device)
        new_subunits = int(new_selected.shape[1])
        if new_subunits == 0:
            fail("value_invalid", RequestRef("symmetry_metadata", "empty selected subunit map"))
        if all(torch.equal(new_selected[0], row) for row in new_selected):
            new_map_out: Any = new_selected[0]
        else:
            new_map_out = new_selected
        ids = symmetry_ids.to(device=device, dtype=torch.long)
        if ids.ndim == 2:
            ids_batched = ids.unsqueeze(0).expand(batch_count, -1, -1)
        else:
            ids_batched = ids
        batch_index = torch.arange(batch_count, device=device)
        old_categories = ids_batched[batch_index[:, None, None], old_selected[:, :, None], old_selected[:, None, :]]
        new_categories = ids_batched[batch_index[:, None, None], new_selected[:, :, None], new_selected[:, None, :]]

        pair_values = pair.values()
        pair_offsets = pair.packed_offsets(device=device, dtype=torch.long)
        pair_batch = pair.packed_batch_indices(device=device, dtype=torch.long)
        pair_local = torch.arange(pair_values.shape[0], device=device) - pair_offsets.index_select(0, pair_batch)
        pair_lengths = item_lengths.index_select(0, pair_batch).clamp_min(1)
        pair_units = unit_lengths.index_select(0, pair_batch).clamp_min(1)
        pair_row = torch.div(pair_local, pair_lengths, rounding_mode="floor")
        pair_col = pair_local - pair_row * pair_lengths
        block_row = torch.div(pair_row, pair_units, rounding_mode="floor")
        block_col = torch.div(pair_col, pair_units, rounding_mode="floor")
        block_key = pair_batch * (old_subunits * old_subunits) + block_row * old_subunits + block_col
        row_max = pair_values.amax(dim=-1)
        block_magnitude = pair_values.new_full((batch_count * old_subunits * old_subunits,), float("-inf"))
        block_magnitude.scatter_reduce_(0, block_key, row_max, reduce="amax", include_self=True)
        block_magnitude = block_magnitude.reshape(batch_count, old_subunits * old_subunits)
        old_category_flat = old_categories.reshape(batch_count, -1)
        best_patch: dict[int, tuple[Tensor, Tensor]] = {}
        for category in torch.unique(old_categories).tolist():
            mask = old_category_flat == int(category)
            masked = torch.where(mask, block_magnitude, torch.full_like(block_magnitude, float("-inf")))
            best = masked.argmax(dim=1)
            valid = mask.any(dim=1)
            best_patch[int(category)] = (best, valid)

        old_row_map = torch.zeros((batch_count, new_subunits, new_subunits), dtype=torch.long, device=device)
        old_col_map = torch.zeros_like(old_row_map)
        valid_map = torch.zeros_like(old_row_map, dtype=torch.bool)
        for row_subunit in range(new_subunits):
            for column_subunit in range(new_subunits):
                categories = new_categories[:, row_subunit, column_subunit]
                best_index = torch.zeros((batch_count,), dtype=torch.long, device=device)
                valid = torch.zeros((batch_count,), dtype=torch.bool, device=device)
                for category, (patch_index, patch_valid) in best_patch.items():
                    match = categories == category
                    if not bool(match.any()):
                        continue
                    valid = valid | (match & patch_valid)
                    best_index = torch.where(match, patch_index, best_index)
                old_row_map[:, row_subunit, column_subunit] = torch.div(
                    best_index, old_subunits, rounding_mode="floor"
                ).clamp_min(0)
                old_col_map[:, row_subunit, column_subunit] = (best_index % old_subunits).clamp_min(0)
                valid_map[:, row_subunit, column_subunit] = valid

        new_br = torch.div(pair_row, pair_units, rounding_mode="floor")
        new_bc = torch.div(pair_col, pair_units, rounding_mode="floor")
        in_range = (new_br < new_subunits) & (new_bc < new_subunits)
        safe_map_idx = torch.where(in_range, new_br * new_subunits + new_bc, torch.zeros_like(new_br))
        map_flat_row = old_row_map.reshape(batch_count, -1)
        map_flat_col = old_col_map.reshape(batch_count, -1)
        map_flat_valid = valid_map.reshape(batch_count, -1)
        flat_index = pair_batch * (new_subunits * new_subunits) + safe_map_idx
        selected_valid = in_range & map_flat_valid.reshape(-1).index_select(0, flat_index)
        old_rows = map_flat_row.reshape(-1).index_select(0, flat_index)
        old_cols = map_flat_col.reshape(-1).index_select(0, flat_index)
        within_row = pair_row - new_br * pair_units
        within_col = pair_col - new_bc * pair_units
        source_rows = old_rows * pair_units + within_row
        source_cols = old_cols * pair_units + within_col
        source = source_rows * pair_lengths + source_cols
        source_global = pair_offsets.index_select(0, pair_batch) + source
        gathered = pair_values.index_select(0, source_global)
        pair_values_new = torch.where(selected_valid.unsqueeze(-1), gathered, pair_values)
        pair_new: Tensor = pair.packed_with_static_tail(pair_values_new)

        if new_subunits > 1:
            backbone_new: Tensor = apply_coordinate_symmetry(
                backbone_coordinates,
                int(unit_lengths[0].item()) if bool((unit_lengths == unit_lengths[0]).all()) else 0,
                new_map_out,
                symmetry_rotations,
                fit,
                translation_scale,
            )
        else:
            backbone_new = backbone_coordinates
        return backbone_new, pair_new, new_map_out

    batch_size, total_length = backbone_coordinates.shape[0:2]
    device = backbone_coordinates.device
    old_index = symmetry_map.to(device=device, dtype=torch.long)
    if old_index.ndim == 1:
        old_selected = old_index.unsqueeze(0).expand(batch_size, -1)
    else:
        old_selected = old_index
    old_subunits = int(old_selected.shape[1])
    if old_subunits == 0 or total_length % old_subunits != 0:
        fail("value_invalid", RequestRef("symmetry_map", str(tuple(symmetry_map.shape))))
    length = total_length // old_subunits
    operator_table = symmetry_operator_table(symmetry_rotations)
    if operator_table.ndim == 4:
        # Per-target operator tables are represented as ``(S, 3, 3)`` for compact indexing.
        operator_table = operator_table[0]
    center = backbone_coordinates[:, :length, 1].mean(dim=-2)
    rotated_centers = torch.einsum("sij,bj->bsi", operator_table, center)
    subunit_maps, neighbor_counts = symmetry_metadata
    new_chunks = []
    for group, count in zip(subunit_maps, neighbor_counts, strict=True):
        group_tensor = torch.as_tensor(group, dtype=torch.long, device=device).reshape(-1)
        if group_tensor.numel() == 0 or int(count) <= 0:
            continue
        distances = torch.linalg.norm(rotated_centers[:, :1, :] - rotated_centers[:, group_tensor, :], dim=-1)
        k = min(int(count), int(group_tensor.numel()))
        _, selected_index = torch.topk(distances, k, dim=-1, largest=False)
        selected = group_tensor[selected_index]
        selected, _ = torch.sort(selected, dim=-1)
        new_chunks.append(selected)
    if new_chunks:
        new_selected = torch.cat(new_chunks, dim=1)
    else:
        new_selected = torch.empty((batch_size, 0), dtype=torch.long, device=device)
    new_subunits = int(new_selected.shape[1])
    if new_subunits == 0:
        fail("value_invalid", RequestRef("symmetry_metadata", "empty selected subunit map"))
    if all(torch.equal(new_selected[0], row) for row in new_selected):
        new_map_out = new_selected[0]
    else:
        new_map_out = new_selected
    ids = symmetry_ids.to(device=device, dtype=torch.long)
    if ids.ndim == 2:
        ids_batched = ids.unsqueeze(0).expand(batch_size, -1, -1)
    else:
        ids_batched = ids
    batch_index = torch.arange(batch_size, device=device)
    old_categories = ids_batched[batch_index[:, None, None], old_selected[:, :, None], old_selected[:, None, :]]
    new_categories = ids_batched[batch_index[:, None, None], new_selected[:, :, None], new_selected[:, None, :]]

    pair_flat = pair.reshape(batch_size, -1, pair.shape[-1])
    pair_new = pair_flat.clone()
    pair_blocks = pair.reshape(batch_size, old_subunits, length, old_subunits, length, pair.shape[-1])
    block_magnitude = pair_blocks.amax(dim=(2, 4, 5)).reshape(batch_size, -1)
    old_category_flat = old_categories.reshape(batch_size, -1)
    best_patch = {}
    for category in torch.unique(old_categories).tolist():
        mask = old_category_flat == int(category)
        masked = torch.where(mask, block_magnitude, torch.full_like(block_magnitude, float("-inf")))
        best = masked.argmax(dim=1)
        valid = mask.any(dim=1)
        best_patch[int(category)] = (best, valid)
    total_old = old_subunits * length
    row_local = torch.arange(length, device=device)
    for row_subunit in range(new_subunits):
        row_start = row_subunit * length
        for column_subunit in range(new_subunits):
            column_start = column_subunit * length
            destination = ((row_start + row_local)[:, None] * total_old + (column_start + row_local)[None, :]).reshape(
                -1
            )
            categories = new_categories[:, row_subunit, column_subunit]
            best_index = torch.zeros((batch_size,), dtype=torch.long, device=device)
            valid = torch.zeros((batch_size,), dtype=torch.bool, device=device)
            for category, (patch_index, patch_valid) in best_patch.items():
                match = categories == category
                if not bool(match.any()):
                    continue
                valid = valid | (match & patch_valid)
                best_index = torch.where(match, patch_index, best_index)
            if not bool(valid.any()):
                continue
            old_row = (best_index // old_subunits).clamp_min(0)
            old_column = (best_index % old_subunits).clamp_min(0)
            source_rows = old_row[:, None] * length + row_local[None, :]
            source_columns = old_column[:, None] * length + row_local[None, :]
            source = source_rows[:, :, None] * total_old + source_columns[:, None, :]
            source_flat = source.reshape(batch_size, -1)
            gathered = torch.gather(
                pair_flat,
                1,
                source_flat[:, :, None].expand(-1, -1, pair_flat.shape[-1]),
            )
            valid_rows = torch.nonzero(valid, as_tuple=False).flatten()
            destination_batch = destination[None, :].expand(valid_rows.numel(), -1)
            pair_new[valid_rows[:, None], destination_batch] = gathered[valid_rows]
    pair_new = pair_new.reshape(batch_size, total_old, total_old, pair.shape[-1])
    if new_subunits > 1:
        backbone_coordinates = apply_coordinate_symmetry(
            backbone_coordinates,
            length,
            new_map_out,
            symmetry_rotations,
            fit,
            translation_scale,
        )
    return backbone_coordinates, pair_new, new_map_out


def _nested_pair_layout(pair: NestedTensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    r"""Return packed pair values with their batch, row, and column indices."""
    values = pair.values()
    device = values.device
    offsets = pair.packed_offsets(device=device, dtype=torch.long)
    batch_indices = pair.packed_batch_indices(device=device, dtype=torch.long)
    local = torch.arange(values.shape[0], device=device) - offsets.index_select(0, batch_indices)
    item_lengths = pair.element_sizes()[:, 0].to(device=device, dtype=torch.long)
    pair_lengths = item_lengths.index_select(0, batch_indices).clamp_min(1)
    row = torch.div(local, pair_lengths, rounding_mode="floor")
    col = local - row * pair_lengths
    return values, batch_indices, offsets, row, col, item_lengths


def _symmetrize_nested_pair(
    pair: NestedTensor,
    repeat_length: int,
    neighbor_count: int,
    method: str,
) -> NestedTensor:
    r"""Apply block symmetrization to a ragged pair representation without per-item loops."""
    if method not in {"mean", "max"}:
        fail("value_invalid", RequestRef("symmetry_method", str(method)), allowed=("mean", "max"))
    values, batch_indices, _offsets, row, col, item_lengths = _nested_pair_layout(pair)
    if not bool((item_lengths % repeat_length == 0).all()):
        fail(
            "value_invalid",
            RequestRef("repeat_length", str(repeat_length)),
            token_count=item_lengths.tolist(),
        )
    device = values.device
    batch_count = int(pair.shape[0])
    block_rows = torch.div(row, repeat_length, rounding_mode="floor")
    block_cols = torch.div(col, repeat_length, rounding_mode="floor")
    subunits = (item_lengths // repeat_length).index_select(0, batch_indices)
    delta = block_cols - block_rows
    categories = torch.full_like(delta, -1)
    categories = torch.where(delta == 0, torch.zeros_like(categories), categories)
    categories = torch.where((delta > 0) & (delta <= neighbor_count), 2 * delta - 1, categories)
    categories = torch.where((delta < 0) & (-delta <= neighbor_count), -2 * delta, categories)
    valid = (categories >= 0) & (block_rows < subunits) & (block_cols < subunits)
    within_row = row - block_rows * repeat_length
    within_col = col - block_cols * repeat_length
    group_size = repeat_length * repeat_length
    keys = batch_indices * group_size + within_row * repeat_length + within_col
    output = values.clone()
    capacity = batch_count * group_size
    ones = torch.ones((), dtype=values.dtype, device=device)
    for category in range(2 * neighbor_count + 1):
        mask = valid & (categories == category)
        if not bool(mask.any()):
            continue
        selected_keys = keys[mask]
        selected_values = values[mask]
        if method == "mean":
            total = values.new_zeros((capacity, values.shape[-1]))
            total.index_add_(0, selected_keys, selected_values)
            count = values.new_zeros((capacity,))
            count.index_add_(0, selected_keys, ones.expand_as(selected_keys))
            reduced = total / count.clamp_min(1).unsqueeze(-1)
        else:
            reduced = values.new_full((capacity, values.shape[-1]), float("-inf"))
            reduced.scatter_reduce_(
                0,
                selected_keys.unsqueeze(-1).expand(-1, values.shape[-1]),
                selected_values,
                reduce="amax",
                include_self=True,
            )
        output[mask] = reduced.index_select(0, selected_keys)
    return pair.packed_with_static_tail(output)
