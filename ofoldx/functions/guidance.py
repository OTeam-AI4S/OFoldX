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

r"""Stateless tensor operations for training-free guidance."""

from __future__ import annotations

import math
from collections.abc import Iterator

import torch
import torch.nn.functional as F
from multimolecule.graph import scatter_mean
from torch import Tensor

from ..chemistry.scoring import VAN_DER_WAALS_RADII
from ..data.guidance import ContactGuidanceContext
from ..errors import RequestRef, fail
from .geometry import weighted_rigid_align
from .potential import (
    indexed_distance,
    indexed_distance_with_gradient,
    linear_flat_bottom_derivative,
    linear_flat_bottom_energy,
)


def zero_energy(coordinates: Tensor) -> Tensor:
    return coordinates[..., :0, :].sum(dim=(-1, -2))


def vina_energy_terms(
    coordinates: Tensor,
    atom_index: Tensor,
    equilibrium_distance: Tensor,
    *,
    buffer: float,
    backend: str = "auto",
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    r"""Evaluate complete Vina energy and retain its active-pair terms for analytic differentiation."""
    if atom_index.numel() == 0:
        empty_index = atom_index.new_empty((0,))
        empty = coordinates.new_empty((0,))
        return zero_energy(coordinates), empty_index, empty_index, empty, empty, empty

    batch_shape = coordinates.shape[:-2]
    num_atoms = coordinates.shape[-2]
    flattened_batch = math.prod(batch_shape) if batch_shape else 1
    flattened_coordinates = coordinates.reshape(flattened_batch, num_atoms, 3)
    distances = indexed_distance(flattened_coordinates, atom_index, minimum=1e-8, backend=backend)
    equilibrium = equilibrium_distance.to(device=distances.device)
    active = distances < equilibrium.unsqueeze(0) * (1.0 - buffer)
    batch_index, pair_index = active.nonzero(as_tuple=True)
    if batch_index.numel() == 0:
        empty = coordinates.new_empty((0,))
        return zero_energy(coordinates), batch_index, pair_index, empty, empty, empty

    active_equilibrium = equilibrium.index_select(0, pair_index)
    active_distance = distances[batch_index, pair_index]
    difference = active_distance - active_equilibrium
    first_gaussian = -0.0356 * torch.exp(-((difference / 0.5) ** 2))
    second_gaussian = -0.00516 * torch.exp(-(((difference - 3.0) / 2.0) ** 2))
    repulsion = 0.840 * torch.where(difference < 0.0, difference**2, 0.0)

    contributions = first_gaussian + second_gaussian + repulsion
    energy = contributions.new_zeros((flattened_batch,))
    energy.scatter_add_(0, batch_index, contributions)
    return energy.reshape(batch_shape), batch_index, pair_index, difference, first_gaussian, second_gaussian


def vina_energy_and_gradient(
    coordinates: Tensor,
    atom_index: Tensor,
    equilibrium_distance: Tensor,
    *,
    buffer: float,
    backend: str = "auto",
) -> tuple[Tensor, Tensor]:
    energy, batch_index, pair_index, difference, first_gaussian, second_gaussian = vina_energy_terms(
        coordinates, atom_index, equilibrium_distance, buffer=buffer, backend=backend
    )
    if batch_index.numel() == 0:
        return energy, torch.zeros_like(coordinates)

    num_atoms = coordinates.shape[-2]
    first_atom = atom_index[0].index_select(0, pair_index)
    second_atom = atom_index[1].index_select(0, pair_index)
    flat_first_atom = batch_index * num_atoms + first_atom
    flat_second_atom = batch_index * num_atoms + second_atom
    _, endpoint_gradient = indexed_distance_with_gradient(
        coordinates.reshape(-1, 3), torch.stack((flat_first_atom, flat_second_atom)), minimum=1e-8, backend=backend
    )
    distance_derivative = (
        -2.0 * first_gaussian * (difference / 0.5) * (1.0 / 0.5)
        - 0.5 * second_gaussian * (difference - 3.0)
        + 0.840 * torch.where(difference < 0.0, 2.0 * difference, 0.0)
    )
    first_gradient = distance_derivative.unsqueeze(-1) * endpoint_gradient[0]
    flattened_gradient = first_gradient.new_zeros(coordinates.shape).reshape(-1, 3)
    flattened_gradient.scatter_add_(
        0,
        flat_first_atom.unsqueeze(-1).expand(-1, 3),
        first_gradient,
    )
    flattened_gradient.scatter_add_(
        0,
        flat_second_atom.unsqueeze(-1).expand(-1, 3),
        -first_gradient,
    )
    gradient = flattened_gradient.reshape(*coordinates.shape)
    return energy, gradient


def atom_angle(coordinates: Tensor, atom_index: Tensor) -> Tensor:
    first = coordinates.index_select(-2, atom_index[0]) - coordinates.index_select(-2, atom_index[1])
    second = coordinates.index_select(-2, atom_index[2]) - coordinates.index_select(-2, atom_index[1])
    return torch.atan2(
        torch.linalg.vector_norm(torch.linalg.cross(first, second, dim=-1), dim=-1),
        torch.linalg.vecdot(first, second) + 1e-8,
    )


def atom_angle_and_gradient(
    coordinates: Tensor,
    atom_index: Tensor,
) -> tuple[Tensor, Tensor]:
    first = coordinates.index_select(-2, atom_index[0]) - coordinates.index_select(-2, atom_index[1])
    second = coordinates.index_select(-2, atom_index[2]) - coordinates.index_select(-2, atom_index[1])
    cross = torch.linalg.cross(first, second, dim=-1)
    cross_norm = torch.linalg.vector_norm(cross, dim=-1)
    dot = torch.linalg.vecdot(first, second) + 1e-8
    angle = torch.atan2(cross_norm, dot)
    # Differentiate this stabilized atan2, including its radial epsilon term.
    # vector_norm uses the zero subgradient when the cross product is zero.
    safe_cross_norm = torch.where(cross_norm > 0, cross_norm, 1.0).unsqueeze(-1)
    denominator = (cross_norm.square() + dot.square()).unsqueeze(-1)
    first_gradient = (
        dot.unsqueeze(-1) * torch.linalg.cross(second, cross, dim=-1) / safe_cross_norm
        - cross_norm.unsqueeze(-1) * second
    ) / denominator
    third_gradient = (
        dot.unsqueeze(-1) * torch.linalg.cross(cross, first, dim=-1) / safe_cross_norm
        - cross_norm.unsqueeze(-1) * first
    ) / denominator
    second_gradient = -first_gradient - third_gradient
    return angle, torch.stack(
        (first_gradient, second_gradient, third_gradient),
        dim=-3,
    )


def planar_improper_energy(coordinates: Tensor, atom_index: Tensor) -> Tensor:
    (
        _first,
        _second,
        third,
        normal,
        _first_scale,
        _second_scale,
        _third_scale,
        _first_length,
        _second_length,
        _third_length,
        _normal_length,
        valid,
    ) = _planar_improper_geometry(coordinates, atom_index)
    sine = torch.linalg.vector_norm(torch.linalg.cross(normal, third, dim=-1), dim=-1)
    return torch.where(valid, 1.0 - sine.clamp_min(1e-8), 0.0)


def planar_improper_energy_and_gradient(
    coordinates: Tensor,
    atom_index: Tensor,
) -> tuple[Tensor, Tensor]:
    (
        first,
        second,
        third,
        normal,
        first_scale,
        second_scale,
        third_scale,
        first_length,
        second_length,
        third_length,
        normal_length,
        valid,
    ) = _planar_improper_geometry(coordinates, atom_index)
    cross = torch.linalg.cross(normal, third, dim=-1)
    sine = torch.linalg.vector_norm(cross, dim=-1, keepdim=True)
    energy = torch.where(valid, 1.0 - sine.squeeze(-1).clamp_min(1e-8), 0.0)

    # A Half angular floor may round to zero; the norm's zero subgradient still applies.
    active = valid.unsqueeze(-1) & (sine >= 1e-8) & (sine > 0)
    cross_gradient = -torch.where(active, cross, 0.0) / torch.where(active, sine, 1.0)
    normal_gradient = torch.linalg.cross(third, cross_gradient, dim=-1)
    third_gradient = torch.linalg.cross(cross_gradient, normal, dim=-1)
    normal_gradient = normal_gradient - normal * (normal * normal_gradient).sum(dim=-1, keepdim=True)
    first_gradient = torch.linalg.cross(normal_gradient, second, dim=-1)
    second_gradient = torch.linalg.cross(first, normal_gradient, dim=-1)
    # Apply the coordinate-scale pullback before small length divisions, and defer
    # the plane inverse until after the complete endpoint tangent projection.
    first_gradient = (
        (first_gradient - first * (first * first_gradient).sum(dim=-1, keepdim=True))
        * 0.5
        / first_length
        / first_scale
        / normal_length
    )
    second_gradient = (
        (second_gradient - second * (second * second_gradient).sum(dim=-1, keepdim=True))
        * 0.5
        / second_length
        / second_scale
        / normal_length
    )
    third_gradient = (
        (third_gradient - third * (third * third_gradient).sum(dim=-1, keepdim=True)) * 0.5 / third_length / third_scale
    )
    center_gradient = -(first_gradient + second_gradient + third_gradient)
    gradient = torch.stack(
        (first_gradient, second_gradient, center_gradient, third_gradient),
        dim=-3,
    )
    return energy, gradient


def aggregate_atom_gradient(
    coordinates: Tensor,
    atom_index: Tensor,
    value_gradient: Tensor,
    energy_derivative: Tensor,
) -> Tensor:
    combined = energy_derivative.unsqueeze(-2).unsqueeze(-1) * value_gradient
    flattened_gradient = combined.flatten(start_dim=-3, end_dim=-2)
    flattened_index = atom_index.flatten()
    batch_shape = coordinates.shape[:-2]
    target_index = flattened_index.view(
        *([1] * len(batch_shape)),
        -1,
        1,
    ).expand(*batch_shape, -1, 3)
    gradient = combined.new_zeros(coordinates.shape)
    gradient.scatter_add_(
        dim=-2,
        index=target_index,
        src=flattened_gradient,
    )
    return gradient


def constraint_projection(
    coordinates: Tensor,
    atom_index: Tensor,
    violation: Tensor,
    value_gradient: Tensor,
    active: Tensor,
) -> Tensor:
    r"""Solve the minimum-norm linearized correction for each coordinate sample."""
    batch_shape = coordinates.shape[:-2]
    num_atoms = coordinates.shape[-2]
    num_constraints = atom_index.shape[1]
    flattened_batch = math.prod(batch_shape) if batch_shape else 1
    dtype = torch.promote_types(value_gradient.dtype, violation.dtype)
    work_dtype = torch.promote_types(dtype, torch.float32)
    violation = violation.to(dtype=work_dtype).reshape(flattened_batch, num_constraints)
    active = active.reshape(flattened_batch, num_constraints)
    value_gradient = value_gradient.to(dtype=work_dtype).reshape(
        flattened_batch,
        atom_index.shape[0],
        num_constraints,
        3,
    )
    delta = value_gradient.new_zeros((flattened_batch, num_atoms, 3))
    for batch_index in range(flattened_batch):
        selected = active[batch_index]
        num_selected = int(selected.sum())
        if num_selected == 0:
            continue
        selected_index = atom_index[:, selected]
        selected_gradient = value_gradient[batch_index, :, selected, :]
        atom_gradient = value_gradient.new_zeros((num_selected, num_atoms, 3))
        rows = torch.arange(num_selected, device=coordinates.device)
        for endpoint in range(atom_index.shape[0]):
            atom_gradient[rows, selected_index[endpoint]] += selected_gradient[endpoint]
        with torch.autocast(device_type=coordinates.device.type, enabled=False):
            jacobian = atom_gradient.reshape(num_selected, num_atoms * 3)
            right_hand_side = violation[batch_index, selected]
            gram = jacobian @ jacobian.T
            gram = gram + 1e-8 * torch.eye(
                num_selected,
                device=coordinates.device,
                dtype=work_dtype,
            )
            multiplier = torch.linalg.solve(gram, right_hand_side)
            delta[batch_index] = (-(jacobian.T @ multiplier)).reshape(num_atoms, 3)
    return delta.reshape(*coordinates.shape).to(dtype=coordinates.dtype)


def preserve_chain_radius(
    coordinates: Tensor,
    delta: Tensor,
    *,
    atom_index: Tensor,
    atom_chain: Tensor,
) -> Tensor:
    r"""Rescale the proposed move of the constrained atoms so each chain keeps its centre's radius of gyration."""
    affected = torch.zeros(coordinates.shape[-2], dtype=torch.bool, device=coordinates.device)
    affected[atom_index.flatten()] = True
    selected = affected.nonzero().squeeze(-1)
    chains, group = torch.unique(atom_chain[selected], return_inverse=True)
    count = len(chains)
    original = coordinates[..., selected, :]
    proposed = original + delta[..., selected, :]
    original_center = scatter_mean(original, group, dim=-2, dim_size=count)[..., group, :]
    proposed_center = scatter_mean(proposed, group, dim=-2, dim_size=count)[..., group, :]
    original_radius = scatter_mean(((original - original_center) ** 2).sum(dim=-1), group, dim=-1, dim_size=count)
    proposed_radius = scatter_mean(((proposed - proposed_center) ** 2).sum(dim=-1), group, dim=-1, dim_size=count)
    scale = torch.sqrt(original_radius / proposed_radius.clamp_min(1e-12))[..., group, None]
    corrected = delta.clone()
    corrected[..., selected, :] = (proposed - proposed_center) * scale + original_center - original
    return corrected


def vdw_radii(device: torch.device, *, dtype: torch.dtype | None = None) -> Tensor:
    r"""
    Build the per-element (atomic-number-indexed) van-der-Waals radius lookup table.

    Args:
        device: Device to allocate the table on.
        dtype: Optional floating-point dtype for the lookup table.

    Returns:
        A ``[128]`` float tensor indexed by atomic number (index 0 and unused entries are zero).
    """
    radii = torch.zeros(128, dtype=dtype, device=device)
    radii[1:119] = torch.tensor(VAN_DER_WAALS_RADII[1:119], dtype=dtype, device=device)
    return radii


def pair_vdw_radii(
    reference_elements: Tensor,
    pair_index: Tensor,
    *,
    dtype: torch.dtype | None = None,
) -> Tensor:
    r"""Read supported radii only for participating, exactly Z-encoded pair endpoints."""
    selected = reference_elements[pair_index.to(device=reference_elements.device)]
    if not pair_index.numel():
        return selected.new_empty(pair_index.shape, dtype=selected.dtype if dtype is None else dtype)
    valid = ((selected == 0) | (selected == 1)).all(dim=-1) & (selected.sum(dim=-1) == 1)
    if not bool(valid.all()):
        fail("value_invalid", RequestRef("reference_elements", "not exact atomic-number one-hot rows"))
    atomic_numbers = selected.argmax(dim=-1)
    if bool((atomic_numbers == 0).any()):
        fail("value_invalid", RequestRef("reference_elements", "atomic number 0"))
    radii_dtype = selected.dtype if dtype is None else dtype
    radii = vdw_radii(selected.device, dtype=radii_dtype)[atomic_numbers]
    if bool((radii <= 0).any()):
        fail("model_capacity", RequestRef("reference_elements", "no van-der-Waals radius"))
    return radii


def contact_guidance_energy(
    coordinates: Tensor,
    contexts: tuple[ContactGuidanceContext, ...],
    *,
    num_samples: int,
    t: float,
    backend: str = "auto",
) -> Tensor:
    r"""Evaluate the released soft-union contact energy for every flattened sample."""
    batch_size = len(contexts)
    coordinates_by_batch = coordinates.reshape(batch_size, num_samples, *coordinates.shape[1:])
    union_lambda = 8.0 * (1.0 - math.expm1(-2.0 * t) / math.expm1(-2.0))
    energies = []
    for batch_index, context in enumerate(contexts):
        row_coordinates = coordinates_by_batch[batch_index]
        energy = row_coordinates.new_zeros(row_coordinates.shape[0])
        if context.contact_pair_index.shape[1]:
            distance = indexed_distance(row_coordinates, context.contact_pair_index, backend=backend)
            forced_energy = linear_flat_bottom_energy(
                distance,
                distance.new_tensor(1.0),
                distance.new_tensor(float("-inf")),
                context.contact_threshold,
                backend=backend,
            )
            for union_mask in context.contact_union_masks:
                values = forced_energy[:, union_mask]
                minimum_energy = values.amin(dim=-1, keepdim=True)
                centered_energy = values - minimum_energy
                weights = (-union_lambda * centered_energy).softmax(dim=-1)
                energy = energy + minimum_energy.squeeze(-1) + (centered_energy * weights).sum(dim=-1)
        energies.append(energy)
    return torch.cat(energies)


def template_guidance_energy(
    coordinates: Tensor,
    contexts: tuple[ContactGuidanceContext, ...],
    *,
    num_samples: int,
    backend: str = "auto",
) -> Tensor:
    r"""Evaluate the released template-frame distance energy for every flattened sample."""
    batch_size = len(contexts)
    coordinates_by_batch = coordinates.reshape(batch_size, num_samples, *coordinates.shape[1:])
    energies = []
    for batch_index, context in enumerate(contexts):
        row_coordinates = coordinates_by_batch[batch_index]
        energy = row_coordinates.new_zeros(row_coordinates.shape[0])
        if context.template_reference is not None:
            representative = row_coordinates[:, context.token_representative_atom_index]
            for _members, delta, threshold in _template_frames(context, representative, backend=backend):
                distance = torch.linalg.vector_norm(delta, dim=-1)
                energy = energy + linear_flat_bottom_energy(
                    distance,
                    distance.new_tensor(1.0),
                    distance.new_tensor(float("-inf")),
                    threshold,
                    backend=backend,
                ).sum(dim=-1)
        energies.append(energy)
    return torch.cat(energies)


def contact_guidance_gradient(
    coordinates: Tensor,
    contexts: tuple[ContactGuidanceContext, ...],
    *,
    num_samples: int,
    t: float,
    backend: str = "auto",
) -> Tensor:
    r"""Evaluate the released soft-union contact gradient for every flattened sample."""
    batch_size = len(contexts)
    coordinates_by_batch = coordinates.reshape(batch_size, num_samples, *coordinates.shape[1:])
    gradients = []
    union_lambda = 8.0 * (1.0 - math.expm1(-2.0 * t) / math.expm1(-2.0))
    for batch_index, context in enumerate(contexts):
        row_coordinates = coordinates_by_batch[batch_index]
        row_gradient = torch.zeros_like(row_coordinates)
        if context.contact_pair_index.shape[1]:
            distance, distance_gradient = indexed_distance_with_gradient(
                row_coordinates, context.contact_pair_index, backend=backend
            )
            energy = linear_flat_bottom_energy(
                distance,
                distance.new_tensor(1.0),
                distance.new_tensor(float("-inf")),
                context.contact_threshold,
                backend=backend,
            )
            energy_slope = linear_flat_bottom_derivative(
                distance,
                distance.new_tensor(1.0),
                distance.new_tensor(float("-inf")),
                context.contact_threshold,
                backend=backend,
            )
            coefficient = torch.zeros_like(energy)
            for union_mask in context.contact_union_masks:
                union_energy = energy[:, union_mask]
                centered_energy = union_energy - union_energy.amin(dim=-1, keepdim=True)
                weights = (-union_lambda * centered_energy).softmax(dim=-1)
                centered_mean = (centered_energy * weights).sum(dim=-1, keepdim=True)
                coefficient[:, union_mask] = (
                    weights - union_lambda * weights * (centered_energy - centered_mean)
                ) * energy_slope[:, union_mask]
            row_gradient = aggregate_atom_gradient(
                row_coordinates, context.contact_pair_index, distance_gradient, coefficient
            )
        gradients.append(row_gradient)
    return torch.cat(gradients)


def template_guidance_gradient(
    coordinates: Tensor,
    contexts: tuple[ContactGuidanceContext, ...],
    *,
    num_samples: int,
    backend: str = "auto",
) -> Tensor:
    r"""Evaluate the released template-frame distance gradient for every flattened sample."""
    batch_size = len(contexts)
    coordinates_by_batch = coordinates.reshape(batch_size, num_samples, *coordinates.shape[1:])
    gradients = []
    for batch_index, context in enumerate(contexts):
        row_coordinates = coordinates_by_batch[batch_index]
        row_gradient = torch.zeros_like(row_coordinates)
        if context.template_reference is not None:
            representative = row_coordinates[:, context.token_representative_atom_index]
            token_gradient = torch.zeros_like(representative)
            for members, delta, threshold in _template_frames(context, representative, backend=backend):
                distance = torch.linalg.vector_norm(delta, dim=-1)
                direction = F.normalize(delta, dim=-1, eps=1e-8)
                slope = linear_flat_bottom_derivative(
                    distance,
                    distance.new_tensor(1.0),
                    distance.new_tensor(float("-inf")),
                    threshold,
                    backend=backend,
                )
                token_gradient[:, members] += slope.unsqueeze(-1) * direction
            row_gradient = token_gradient[:, context.atom_to_token]
        gradients.append(row_gradient)
    return torch.cat(gradients)


def _planar_improper_geometry(coordinates: Tensor, atom_index: Tensor) -> tuple[Tensor, ...]:
    center = coordinates.index_select(-2, atom_index[2])
    first_atom = coordinates.index_select(-2, atom_index[0])
    second_atom = coordinates.index_select(-2, atom_index[1])
    third_atom = coordinates.index_select(-2, atom_index[3])
    # Preserve native physical cutoffs without using overflowing lengths as divisors.
    valid_distance = (
        (torch.linalg.vector_norm(first_atom - center, dim=-1) > 1e-5)
        & (torch.linalg.vector_norm(second_atom - center, dim=-1) > 1e-5)
        & (torch.linalg.vector_norm(third_atom - center, dim=-1) > 1e-5)
    )
    first = torch.where(valid_distance.unsqueeze(-1), 0.5 * first_atom - 0.5 * center, 0.0)
    second = torch.where(valid_distance.unsqueeze(-1), 0.5 * second_atom - 0.5 * center, 0.0)
    third = torch.where(valid_distance.unsqueeze(-1), 0.5 * third_atom - 0.5 * center, 0.0)

    def normalize(vector: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        scale = vector.abs().amax(dim=-1, keepdim=True).detach()
        scale = torch.where(scale > 0, scale, 1.0)
        scaled = vector / scale
        length = torch.linalg.vector_norm(scaled, dim=-1, keepdim=True)
        length = torch.where(length > 0, length, 1.0)
        return scaled / length, scale, length

    first, first_scale, first_length = normalize(first)
    second, second_scale, second_length = normalize(second)
    normal = torch.linalg.cross(-first, second, dim=-1)
    normal_length = torch.linalg.vector_norm(normal, dim=-1, keepdim=True)
    valid = valid_distance & (normal_length.squeeze(-1) > 1e-5)
    normal_length = torch.where(valid.unsqueeze(-1), normal_length, 1.0)
    normal = torch.where(valid.unsqueeze(-1), normal, 0.0) / normal_length
    third, third_scale, third_length = normalize(torch.where(valid.unsqueeze(-1), third, 0.0))
    return (
        first,
        second,
        third,
        normal,
        first_scale,
        second_scale,
        third_scale,
        first_length,
        second_length,
        third_length,
        normal_length,
        valid,
    )


def _template_frames(
    context: ContactGuidanceContext,
    representative: Tensor,
    *,
    backend: str,
) -> Iterator[tuple[Tensor, Tensor, Tensor]]:
    r"""Align only observations belonging to one established template placement."""
    assert context.template_reference is not None
    assert context.template_reference_mask is not None
    assert context.template_frame_index is not None
    assert context.template_threshold is not None
    for template, reference in enumerate(context.template_reference):
        frame_index = context.template_frame_index[template]
        observed = context.template_reference_mask[template].bool() & (frame_index >= 0)
        for frame in torch.unique(frame_index[observed]):
            members = observed & (frame_index == frame)
            target = representative[:, members]
            source = reference[members].expand(representative.shape[0], -1, -1)
            aligned = weighted_rigid_align(
                source=source,
                target=target,
                weight=torch.ones_like(target[..., 0]),
                backend=backend,
            ).detach()
            yield members, target - aligned, context.template_threshold[template]
