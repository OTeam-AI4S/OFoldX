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

r"""Geometry utilities shared by model modules and losses."""

from __future__ import annotations

import math
from numbers import Real
from typing import cast

import torch
import torch.nn.functional as F
from danling.tensors import NestedTensor
from torch import Tensor

from .backend.oops import OOpsUnsupportedError, oops_kernel
from .backend.resolve import resolve_tensor_backend
from .reduction import weighted_mean


def rotate_vectors(vectors: Tensor, rotation: Tensor) -> Tensor:
    r"""Apply row-vector rotation ``vectors @ rotation`` without materializing a matmul."""
    return (vectors.unsqueeze(-1) * rotation.unsqueeze(-3)).sum(dim=-2)


def apply_rigid_transform(points: Tensor, rotation: Tensor, translation: Tensor) -> Tensor:
    r"""
    Apply a column-vector rigid transform to points ``[..., P, 3]``.

    ``rotation[..., 3, 3]`` and ``translation[..., 3]`` broadcast over the
    leading frame axes. The result is ``points @ rotation.mT + translation``;
    single-vector callers insert their own singleton point axis.
    """
    return rotate_vectors(points, rotation.mT) + translation.unsqueeze(-2)


def apply_inverse_rigid_transform(points: Tensor, rotation: Tensor, translation: Tensor) -> Tensor:
    r"""
    Invert a rigid transform on points ``[..., P, 3]`` using ``rotation.mT``.

    The rotation is orthogonal and uses the same column-vector convention as
    ``apply_rigid_transform``. The result is ``(points - translation) @ rotation``.
    Leading frame axes broadcast; callers supply the explicit point axis.
    """
    return rotate_vectors(points - translation.unsqueeze(-2), rotation)


def normalize_vectors(vectors: Tensor) -> Tensor:
    r"""Normalize each nonzero vector along its last axis in its input dtype."""
    scale = vectors.detach().abs().amax(dim=-1, keepdim=True)
    vectors = vectors / scale
    return vectors / torch.linalg.vector_norm(vectors, dim=-1, keepdim=True)


def quaternion_to_rotation(quaternion: Tensor) -> Tensor:
    r"""
    Normalize scalar-first ``(..., 4)`` quaternions and return column-vector rotations.

    Nonzero ``(w, x, y, z)`` quaternions represent the same rotation at every
    nonzero scale, including the opposite gauge. The result has shape
    ``(..., 3, 3)`` and maps a vector as ``rotation @ vector``.
    """
    return unit_quaternion_to_rotation(normalize_vectors(quaternion))


def unit_quaternion_to_rotation(quaternion: Tensor) -> Tensor:
    r"""
    Convert scalar-first unit quaternions ``(..., 4)`` to column-vector rotations.

    The caller supplies unit ``(w, x, y, z)`` coefficients. This operation does
    not normalize them; nonunit coefficients are outside its input contract.
    """
    w, x, y, z = quaternion.unbind(dim=-1)
    return torch.stack(
        (
            torch.stack((1 - 2 * (y.square() + z.square()), 2 * (x * y - w * z), 2 * (x * z + w * y)), dim=-1),
            torch.stack((2 * (x * y + w * z), 1 - 2 * (x.square() + z.square()), 2 * (y * z - w * x)), dim=-1),
            torch.stack((2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x.square() + y.square())), dim=-1),
        ),
        dim=-2,
    )


def rotation_to_quaternion(rotation: Tensor) -> Tensor:
    r"""
    Return scalar-first unit quaternions from proper ``(..., 3, 3)`` rotations.

    Select the strongest quaternion component and normalize its bilinear row.
    This keeps exact half turns and avoids square roots of vanishing unselected
    components. The scalar is nonnegative; at an exact half turn, the first
    strongest vector component is positive.
    """
    row0, row1, row2 = rotation.unbind(dim=-2)
    xx, xy, xz = row0.unbind(dim=-1)
    yx, yy, yz = row1.unbind(dim=-1)
    zx, zy, zz = row2.unbind(dim=-1)
    ww = 1 + xx + yy + zz
    xx_component = 1 + xx - yy - zz
    yy_component = 1 - xx + yy - zz
    zz_component = 1 - xx - yy + zz
    candidates = torch.stack(
        (
            torch.stack((ww, zy - yz, xz - zx, yx - xy), dim=-1),
            torch.stack((zy - yz, xx_component, xy + yx, xz + zx), dim=-1),
            torch.stack((xz - zx, xy + yx, yy_component, yz + zy), dim=-1),
            torch.stack((yx - xy, xz + zx, yz + zy, zz_component), dim=-1),
        ),
        dim=-2,
    )
    strongest = torch.stack((ww, xx_component, yy_component, zz_component), dim=-1).argmax(dim=-1)
    index = strongest.unsqueeze(-1).unsqueeze(-1).expand(*([-1] * strongest.dim()), 1, 4)
    quaternion = candidates.gather(-2, index).squeeze(-2)
    quaternion = normalize_vectors(quaternion)
    return torch.where(quaternion[..., :1] < 0, -quaternion, quaternion)


def neighbor_atom_distances(
    coordinates: Tensor, neighbor_indices: Tensor, *, eps: float = 1e-6, backend: str = "auto"
) -> Tensor:
    r"""
    Return ordered atom distances along a sample-local residue neighbor graph.

    Args:
        coordinates: Atom coordinates ``[B, N, A, 3]``.
        neighbor_indices: Target residue indexes ``[B, N, K]`` for each source.
        eps: Added to the squared Cartesian distance before the square root.
        backend: Operator provider.

    Returns:
        Distances ``[B, N, K, A, A]``, with source atom before target atom.
            A packed residue axis retains its original topology.
    """
    from .graph import gather_nodes

    neighbors = gather_nodes(coordinates.flatten(start_dim=-2), neighbor_indices)
    neighbors = neighbors.unflatten(-1, (coordinates.shape[-2], coordinates.shape[-1]))
    displacement = coordinates.unsqueeze(-3).unsqueeze(-2) - neighbors.unsqueeze(-3)
    return smoothed_vector_norm(displacement, eps=eps, backend=backend)


def rotation_from_two_vectors(
    x_vector: Tensor, xy_vector: Tensor, *, eps: float = 1e-8, backend: str = "auto"
) -> Tensor:
    r"""
    Build the right-handed rotation whose x-axis follows ``x_vector`` and whose xy-plane contains ``xy_vector``.

    Gram-Schmidt: the x-axis is ``x_vector`` normalized, the y-axis is the component of ``xy_vector``
    orthogonal to it, normalized, and the z-axis is their cross product. Every normalization divides by
    ``sqrt(|v|^2 + eps)``, so a zero vector gives a zero axis rather than NaN. The frame convention is
    the caller's choice of vectors: a backbone frame with the x-axis along ``C - CA`` passes
    ``(C - CA, N - CA)``; AlphaFold's negative-x-axis frames pass ``(origin - negative_x, xy - origin)``.

    Args:
        x_vector: `[..., 3]` vector defining the x-axis.
        xy_vector: `[..., 3]` vector spanning the xy-plane with ``x_vector``.
        eps: Added to every squared norm before the square root.
        backend: Operator provider.

    Returns:
        `[..., 3, 3]` rotations whose columns are the frame axes, so ``rotation @ local + origin`` maps
            frame coordinates to global coordinates.
    """
    x_axis = x_vector / smoothed_vector_norm(x_vector, eps=eps, keepdim=True, backend=backend)
    y_vector = xy_vector - (xy_vector * x_axis).sum(dim=-1, keepdim=True) * x_axis
    y_axis = y_vector / smoothed_vector_norm(y_vector, eps=eps, keepdim=True, backend=backend)
    z_axis = torch.cross(x_axis, y_axis, dim=-1)
    return torch.stack((x_axis, y_axis, z_axis), dim=-1)


def dihedral_angle(
    first: Tensor, second: Tensor, third: Tensor, fourth: Tensor, *, eps: float = 1e-8, backend: str = "auto"
) -> Tensor:
    r"""
    Return the signed dihedral angle of four points about the ``second``-``third`` bond.

    The angle follows the IUPAC convention: positive when, looking along ``second -> third``, the
    ``first`` bond must turn clockwise to eclipse the ``fourth`` bond. Both outer bonds are projected
    onto the plane normal to the central bond and the angle is ``atan2`` of their sine and cosine, which
    keeps full precision near ``0`` and ``pi``.

    Args:
        first: `[..., 3]` first point.
        second: `[..., 3]` start of the central bond.
        third: `[..., 3]` end of the central bond.
        fourth: `[..., 3]` fourth point.
        eps: Added to the squared central-bond length before the square root.
        backend: Operator provider.

    Returns:
        `[...]` dihedral angles in radians, in ``[-pi, pi]``.
    """
    axis = third - second
    axis = axis / smoothed_vector_norm(axis, eps=eps, keepdim=True, backend=backend)
    first_bond = first - second
    fourth_bond = fourth - third
    first_bond = first_bond - (first_bond * axis).sum(dim=-1, keepdim=True) * axis
    fourth_bond = fourth_bond - (fourth_bond * axis).sum(dim=-1, keepdim=True) * axis
    cosine = (first_bond * fourth_bond).sum(dim=-1)
    sine = (torch.cross(axis, first_bond, dim=-1) * fourth_bond).sum(dim=-1)
    return torch.atan2(sine, cosine)


def atom37_to_torsion_angles(
    positions: Tensor,
    atom_mask: Tensor,
    *,
    chi_atom_indices: Tensor,
    chi_angles_mask: Tensor,
    chi_pi_periodic: Tensor,
    eps: float = 1e-8,
    backend: str = "auto",
) -> tuple[Tensor, Tensor, Tensor]:
    r"""
    Compute the seven AlphaFold torsion angles of every residue from atom37 coordinates.

    The torsions are pre-omega, phi, psi, and chi1 through chi4, each as a normalized ``(sin, cos)``
    pair. Each torsion's frame has its x-axis from the second to the third atom and the first atom in
    its xy-plane; the fourth atom's position in that frame gives the angle. Psi is negated to follow
    AlphaFold's rigid-group convention. The alternative angles add ``pi`` to the chi angles that
    ``chi_pi_periodic`` marks, whose two placements are chemically equivalent.

    Args:
        positions: `[..., L, 37, 3]` atom37 coordinates of consecutive residues.
        atom_mask: `[..., L, 37]` boolean atom existence mask.
        chi_atom_indices: `[..., L, 4, 4]` atom37 indices of the four atoms of each chi angle.
        chi_angles_mask: `[..., L, 4]` boolean mask of the chi angles each residue defines.
        chi_pi_periodic: `[..., L, 4]` boolean mask of the pi-periodic chi angles.
        eps: Added to every squared norm before the square root.
        backend: Operator provider.

    Returns:
        ``(torsion_sin_cos, alternative_torsion_sin_cos, torsion_mask)`` with shapes `[..., L, 7, 2]`,
            `[..., L, 7, 2]`, and `[..., L, 7]`; the mask is boolean.
    """
    previous_positions = torch.cat([torch.zeros_like(positions[..., :1, :, :]), positions[..., :-1, :, :]], dim=-3)
    previous_mask = torch.cat([torch.zeros_like(atom_mask[..., :1, :]), atom_mask[..., :-1, :]], dim=-2)
    pre_omega = torch.cat([previous_positions[..., 1:3, :], positions[..., :2, :]], dim=-2)
    phi = torch.cat([previous_positions[..., 2:3, :], positions[..., :3, :]], dim=-2)
    psi = torch.cat([positions[..., :3, :], positions[..., 4:5, :]], dim=-2)
    pre_omega_mask = previous_mask[..., 1:3].all(dim=-1) & atom_mask[..., :2].all(dim=-1)
    phi_mask = previous_mask[..., 2] & atom_mask[..., :3].all(dim=-1)
    psi_mask = atom_mask[..., :3].all(dim=-1) & atom_mask[..., 4]

    chi_positions = torch.take_along_dim(positions.unsqueeze(-3), chi_atom_indices.unsqueeze(-1), dim=-2)
    chi_atom_mask = torch.take_along_dim(atom_mask.unsqueeze(-2), chi_atom_indices, dim=-1)
    chi_mask = chi_angles_mask & chi_atom_mask.all(dim=-1)

    torsion_atoms = torch.cat([pre_omega.unsqueeze(-3), phi.unsqueeze(-3), psi.unsqueeze(-3), chi_positions], dim=-3)
    torsion_mask = torch.cat(
        [pre_omega_mask.unsqueeze(-1), phi_mask.unsqueeze(-1), psi_mask.unsqueeze(-1), chi_mask], dim=-1
    )
    first, second, third, fourth = torsion_atoms.unbind(dim=-2)
    rotation = rotation_from_two_vectors(third - second, first - third, eps=eps, backend=backend)
    fourth_bond = fourth - third
    torsion_sin_cos = torch.stack(
        (
            (fourth_bond * rotation[..., 2]).sum(dim=-1),
            (fourth_bond * rotation[..., 1]).sum(dim=-1),
        ),
        dim=-1,
    )
    torsion_sin_cos = torsion_sin_cos / smoothed_vector_norm(torsion_sin_cos, eps=eps, keepdim=True, backend=backend)
    torsion_sin_cos = torsion_sin_cos * torsion_sin_cos.new_tensor((1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0))[..., None]
    mirror = torch.cat(
        [
            torch.ones_like(torsion_sin_cos[..., :3, 0]),
            1.0 - 2.0 * chi_pi_periodic.to(torsion_sin_cos.dtype),
        ],
        dim=-1,
    )
    return torsion_sin_cos, torsion_sin_cos * mirror.unsqueeze(-1), torsion_mask


def torsion_angles_to_frames(
    backbone_rotation: Tensor,
    backbone_translation: Tensor,
    torsion_sin_cos: Tensor,
    *,
    default_frames: Tensor,
) -> tuple[Tensor, Tensor]:
    r"""
    Build the eight global AlphaFold rigid-group frames of every residue from its backbone frame and torsions.

    The groups are backbone, pre-omega, phi, psi, and chi1 through chi4. Each group's default frame is
    rotated about its x-axis by the group's torsion; chi2 through chi4 chain onto the preceding chi
    frame, and every group is then mapped into global coordinates through the backbone frame.

    Args:
        backbone_rotation: `[..., 3, 3]` backbone rotations.
        backbone_translation: `[..., 3]` backbone translations.
        torsion_sin_cos: `[..., 7, 2]` ``(sin, cos)`` torsions in the order of
            [`atom37_to_torsion_angles`][ofoldx.functions.geometry.atom37_to_torsion_angles].
        default_frames: `[..., 8, 4, 4]` default rigid-group transforms of each residue.

    Returns:
        ``(rotation, translation)`` of the global group frames with shapes `[..., 8, 3, 3]` and `[..., 8, 3]`.
    """
    sine = torch.cat([torch.zeros_like(torsion_sin_cos[..., :1, 0]), torsion_sin_cos[..., 0]], dim=-1)
    cosine = torch.cat([torch.ones_like(torsion_sin_cos[..., :1, 1]), torsion_sin_cos[..., 1]], dim=-1)
    zeros = torch.zeros_like(sine)
    ones = torch.ones_like(sine)
    torsion_rotation = torch.stack(
        [
            torch.stack([ones, zeros, zeros], dim=-1),
            torch.stack([zeros, cosine, -sine], dim=-1),
            torch.stack([zeros, sine, cosine], dim=-1),
        ],
        dim=-2,
    )
    rotations = list((default_frames[..., :3, :3] @ torsion_rotation).unbind(dim=-3))
    translations = list(default_frames[..., :3, 3].unbind(dim=-2))
    for group in (5, 6, 7):
        translations[group] = (rotations[group - 1] @ translations[group].unsqueeze(-1)).squeeze(-1) + translations[
            group - 1
        ]
        rotations[group] = rotations[group - 1] @ rotations[group]
    rotation = torch.stack(rotations, dim=-3)
    translation = torch.stack(translations, dim=-2)
    global_translation = (backbone_rotation.unsqueeze(-3) @ translation.unsqueeze(-1)).squeeze(
        -1
    ) + backbone_translation.unsqueeze(-2)
    return backbone_rotation.unsqueeze(-3) @ rotation, global_translation


def frames_to_atom14_positions(
    rotation: Tensor,
    translation: Tensor,
    *,
    atom14_to_rigid_group: Tensor,
    atom14_rigid_group_positions: Tensor,
    atom14_mask: Tensor,
) -> Tensor:
    r"""
    Place each residue's ideal atom14 positions with its global rigid-group frames.

    Args:
        rotation: `[..., 8, 3, 3]` global rigid-group rotations.
        translation: `[..., 8, 3]` global rigid-group translations.
        atom14_to_rigid_group: `[..., 14]` rigid group of each atom14 slot.
        atom14_rigid_group_positions: `[..., 14, 3]` ideal atom positions in their group frames.
        atom14_mask: `[..., 14]` boolean mask of the atoms each residue defines.

    Returns:
        `[..., 14, 3]` global atom14 positions; undefined atoms are zero.
    """
    atom_rotation = torch.take_along_dim(rotation, atom14_to_rigid_group[..., None, None], dim=-3)
    atom_translation = torch.take_along_dim(translation, atom14_to_rigid_group[..., None], dim=-2)
    positions = (atom_rotation @ atom14_rigid_group_positions.unsqueeze(-1)).squeeze(-1) + atom_translation
    return positions * atom14_mask.unsqueeze(-1)


def virtual_beta_carbon(nitrogen: Tensor, alpha_carbon: Tensor, carbon: Tensor) -> Tensor:
    r"""Reconstruct the idealized protein Cβ coordinate from N, Cα, and C coordinates."""
    b = alpha_carbon - nitrogen
    c = carbon - alpha_carbon
    return -0.58273431 * torch.cross(b, c, dim=-1) + 0.56802827 * b - 0.54067466 * c + alpha_carbon


def kabsch_transform(
    *,
    source: Tensor,
    target: Tensor,
    weight: Tensor,
    eps: float = 1e-8,
    svd_driver: str | None = "gesvd",
    backend: str = "auto",
) -> tuple[Tensor, Tensor, Tensor]:
    r"""
    Fit a differentiable weighted rigid transform from ``source`` onto ``target``.

    Computes weighted centroids and the proper SO(3) orthogonal Procrustes
    rotation. Autograd follows PyTorch's SVD derivative; rank degeneracy and
    repeated singular values have its ordinary derivative limitations. Inputs use
    their common promoted dtype.

    Args:
        source: Coordinates ``[..., N, 3]`` to align.
        target: Target coordinates ``[..., N, 3]``.
        weight: Non-negative per-point weights ``[..., N]``.
        eps: Denominator used when total weight is zero.
        svd_driver: CUDA SVD driver. Pass ``None`` to use PyTorch's driver selection.
        backend: Operator provider.

    Returns:
        Column-vector rotation and source/target centroids. Apply to row-vector
            coordinates as ``(source - source_centroid) @ rotation.mT + target_centroid``.
    """
    dtype = torch.promote_types(torch.promote_types(source.dtype, target.dtype), weight.dtype)
    source = source.to(dtype=dtype)
    target = target.to(dtype=dtype)
    weight_f = weight.to(dtype=dtype)
    source = source.masked_fill((weight_f == 0).unsqueeze(-1) & ~torch.isfinite(source), 0.0)
    target = target.masked_fill((weight_f == 0).unsqueeze(-1) & ~torch.isfinite(target), 0.0)
    present = (weight_f > 0).any(dim=-1)
    empty_mean = torch.zeros((), device=source.device, dtype=source.dtype) / eps
    source_centroid = weighted_mean(source.transpose(-2, -1), weight_f.unsqueeze(-2), backend=backend)
    target_centroid = weighted_mean(target.transpose(-2, -1), weight_f.unsqueeze(-2), backend=backend)
    source_centroid = torch.where(present.unsqueeze(-1), source_centroid, empty_mean).unsqueeze(-2)
    target_centroid = torch.where(present.unsqueeze(-1), target_centroid, empty_mean).unsqueeze(-2)
    source_centered = source - source_centroid
    target_centered = target - target_centroid
    products = target_centered.unsqueeze(-1) * source_centered.unsqueeze(-2)
    covariance = weighted_mean(products.movedim(-3, -1), weight_f.unsqueeze(-2).unsqueeze(-2), backend=backend)
    covariance = torch.where(present.unsqueeze(-1).unsqueeze(-1), covariance, empty_mean)
    u, _, vh = torch.linalg.svd(covariance, driver=svd_driver if covariance.is_cuda else None)
    rotation, _ = proper_svd_rotation(u, vh)
    return rotation, source_centroid, target_centroid


def rigid_alignment_transform(
    *,
    source: Tensor,
    target: Tensor,
    weight: Tensor,
    eps: float = 1e-8,
    svd_driver: str | None = "gesvd",
    backend: str = "auto",
) -> tuple[Tensor, Tensor, Tensor]:
    r"""
    Fit the weighted Kabsch rotation and centroids that align ``source`` onto ``target``.

    Solves the weighted orthogonal Procrustes problem: the rotation (no translation, scale, or
    reflection) that minimizes the weighted squared distance between centered ``source`` and
    ``target``. Uses native tensor dtype promotion.
    Dtype and device support follows `torch.linalg.svd`. Every returned tensor is detached
    from autograd, so this is meant for building alignment targets rather than as a
    differentiable layer.

    Returned separately from [`weighted_rigid_align`][ofoldx.functions.geometry.weighted_rigid_align]
    so a caller can reuse one fitted transform against coordinates other than ``source`` itself
    (for example, scoring several candidate correspondences under the same rigid fit).

    Args:
        source: `[..., N, 3]` coordinates to align.
        target: `[..., N, 3]` target coordinates.
        weight: `[..., N]` non-negative per-point weights; points with weight ``0`` are ignored.
        eps: Denominator used for all-zero weights; positive weights normalize exactly.
        svd_driver: CUDA SVD driver. Pass ``None`` to use PyTorch's driver selection.
        backend: Operator provider.

    Returns:
        ``(rotation, source_centroid, target_centroid)``: a `[..., 3, 3]` rotation mapping
            centered ``source`` onto centered ``target``, and the `[..., 1, 3]` weighted centroids
            used to center each side, with native input promotion. Apply as
            ``(source - source_centroid) @ rotation.mT + target_centroid`` for row-vector
            coordinates: the returned rotation maps column vectors onto the target.
    """
    with torch.no_grad():
        rotation, source_centroid, target_centroid = kabsch_transform(
            source=source, target=target, weight=weight, eps=eps, backend=backend, svd_driver=svd_driver
        )
    return rotation.detach(), source_centroid.detach(), target_centroid.detach()


def weighted_rigid_align(
    *,
    source: Tensor,
    target: Tensor,
    weight: Tensor,
    eps: float = 1e-8,
    svd_driver: str | None = "gesvd",
    backend: str = "auto",
) -> Tensor:
    r"""
    Rigidly align ``source`` onto ``target`` with a weighted Kabsch fit.

    Solves the weighted orthogonal Procrustes problem: the rigid transform (rotation plus
    translation, no scale or reflection) that minimizes the weighted squared distance between
    ``source`` and ``target``. See
    [`rigid_alignment_transform`][ofoldx.functions.geometry.rigid_alignment_transform] for the
    dtype and autograd behavior of the underlying fit; the result here uses native input promotion
    and is detached from autograd, so this is meant for building alignment
    targets rather than as a differentiable layer.

    Args:
        source: `[..., N, 3]` coordinates to align.
        target: `[..., N, 3]` target coordinates.
        weight: `[..., N]` non-negative per-point weights; points with weight ``0`` are ignored.
        eps: Denominator used for all-zero weights; positive weights normalize exactly.
        svd_driver: CUDA SVD driver. Pass ``None`` to use PyTorch's driver selection.
        backend: Operator provider.

    Returns:
        Aligned ``source`` of shape `[..., N, 3]`, detached from autograd.
    """
    rotation, source_centroid, target_centroid = rigid_alignment_transform(
        source=source, target=target, weight=weight, eps=eps, backend=backend, svd_driver=svd_driver
    )
    source_centered = source - source_centroid
    aligned = apply_rigid_transform(source_centered, rotation, target_centroid.squeeze(-2))
    return aligned.detach()


def uniform_random_rotation(
    num_samples: int = 1,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
    generator: torch.Generator | None = None,
) -> Tensor:
    r"""
    Sample Haar-uniform ``SO(3)`` rotation matrices.

    Uses Shoemake's method (a uniform unit quaternion drawn from three uniform deviates, then
    converted to a matrix): closed-form, branch-free, and half-precision-safe, unlike
    QR-of-Gaussian. Intended for coordinate augmentation, so only the uniformity of the
    distribution matters, not the specific matrices produced.

    Args:
        num_samples: Number of rotation matrices to draw.
        device: Device for the sampled tensor; defaults to the current default device.
        dtype: Floating dtype for the sampled tensor; defaults to the current default dtype.
        generator: Optional random generator for reproducible sampling.

    Returns:
        Rotation matrices of shape `[num_samples, 3, 3]`, each orthonormal with determinant ``+1``.
    """
    device = torch.get_default_device() if device is None else device
    random_device = device if generator is None else generator.device
    random = torch.empty((num_samples, 3), device=random_device, dtype=dtype).uniform_(generator=generator).to(device)
    u1, u2, u3 = torch.unbind(random, dim=-1)
    q1 = torch.sqrt(1 - u1) * torch.sin(2 * torch.pi * u2)
    q2 = torch.sqrt(1 - u1) * torch.cos(2 * torch.pi * u2)
    q3 = torch.sqrt(u1) * torch.sin(2 * torch.pi * u3)
    q4 = torch.sqrt(u1) * torch.cos(2 * torch.pi * u3)

    return quaternion_to_rotation(torch.stack((q1, q2, q3, q4), dim=-1))


def local_backbone_frame_features(
    nitrogen: Tensor,
    alpha_carbon: Tensor,
    carbon: Tensor,
    points: Tensor,
    *,
    backend: str = "auto",
) -> Tensor:
    r"""
    Express context-point directions in each residue's local backbone frame.

    Builds a right-handed frame at each alpha carbon with its x-axis along ``nitrogen - alpha_carbon``
    and ``carbon - alpha_carbon`` in its xy-plane, then encodes every context point as four scale-free
    numbers: the in-plane direction cosine pair, the planar-to-spatial radius ratio, and the out-of-plane
    direction cosine.

    Args:
        nitrogen: Backbone nitrogen coordinates `[B, L, 3]`.
        alpha_carbon: Alpha-carbon coordinates `[B, L, 3]`, the frame origin.
        carbon: Backbone carbon coordinates `[B, L, 3]`.
        points: Context points to encode `[B, L, P, 3]`.
        backend: Operator provider.

    Returns:
        Direction features `[B, L, P, 4]`.
    """
    frame = rotation_from_two_vectors(nitrogen - alpha_carbon, carbon - alpha_carbon, backend=backend)
    local = torch.einsum("blqp,blyq->blyp", frame, points - alpha_carbon[:, :, None])
    planar_radius = smoothed_vector_norm(local[..., :2], eps=1e-8, backend=backend)
    spatial_radius = smoothed_vector_norm(local, eps=0, backend=backend) + 1e-8
    return torch.stack(
        (
            local[..., 0] / planar_radius,
            local[..., 1] / planar_radius,
            planar_radius / spatial_radius,
            local[..., 2] / spatial_radius,
        ),
        dim=-1,
    )


# ---------------------------------------------------------------------------
# Quaternion / rotation-matrix conversions and Kabsch alignment
# ---------------------------------------------------------------------------


def quaternion_to_matrix(quaternions: Tensor) -> Tensor:
    r"""Convert quaternions with real part first to rotation matrices."""
    r, i, j, k = torch.unbind(quaternions, -1)
    two_s = 2.0 / (quaternions * quaternions).sum(-1)

    o = torch.stack(
        (
            1 - two_s * (j * j + k * k),
            two_s * (i * j - k * r),
            two_s * (i * k + j * r),
            two_s * (i * j + k * r),
            1 - two_s * (i * i + k * k),
            two_s * (j * k - i * r),
            two_s * (i * k - j * r),
            two_s * (j * k + i * r),
            1 - two_s * (i * i + j * j),
        ),
        -1,
    )
    return o.reshape(quaternions.shape[:-1] + (3, 3))


def axis_angle_to_quaternion(axis_angle: Tensor) -> Tensor:
    r"""Convert axis-angle vectors to quaternions with real part first."""
    angles = torch.norm(axis_angle, p=2, dim=-1, keepdim=True)
    half_angles = 0.5 * angles
    eps = 1e-6
    small_angles = angles.abs() < eps
    sin_half_angles_over_angles = torch.empty_like(angles)
    sin_half_angles_over_angles[~small_angles] = torch.sin(half_angles[~small_angles]) / angles[~small_angles]
    sin_half_angles_over_angles[small_angles] = 0.5 - (angles[small_angles] * angles[small_angles]) / 48
    return torch.cat([torch.cos(half_angles), axis_angle * sin_half_angles_over_angles], dim=-1)


def axis_angle_to_matrix(axis_angle: Tensor) -> Tensor:
    r"""Convert axis-angle vectors to rotation matrices."""
    return quaternion_to_matrix(axis_angle_to_quaternion(axis_angle))


def matrix_to_quaternion(matrix: Tensor) -> Tensor:
    r"""Convert rotation matrices to quaternions with real part first."""
    if matrix.size(-1) != 3 or matrix.size(-2) != 3:
        raise ValueError(f"Invalid rotation matrix shape {matrix.shape}.")

    batch_dim = matrix.shape[:-2]
    m00, m01, m02, m10, m11, m12, m20, m21, m22 = torch.unbind(matrix.reshape(batch_dim + (9,)), dim=-1)
    q_abs = _sqrt_positive_part(
        torch.stack(
            [
                1.0 + m00 + m11 + m22,
                1.0 + m00 - m11 - m22,
                1.0 - m00 + m11 - m22,
                1.0 - m00 - m11 + m22,
            ],
            dim=-1,
        )
    )
    quat_by_rijk = torch.stack(
        [
            torch.stack([q_abs[..., 0] ** 2, m21 - m12, m02 - m20, m10 - m01], dim=-1),
            torch.stack([m21 - m12, q_abs[..., 1] ** 2, m10 + m01, m02 + m20], dim=-1),
            torch.stack([m02 - m20, m10 + m01, q_abs[..., 2] ** 2, m12 + m21], dim=-1),
            torch.stack([m10 - m01, m20 + m02, m21 + m12, q_abs[..., 3] ** 2], dim=-1),
        ],
        dim=-2,
    )
    flr = torch.tensor(0.1, dtype=q_abs.dtype, device=q_abs.device)
    quat_candidates = quat_by_rijk / (2.0 * q_abs[..., None].max(flr))
    return quat_candidates[F.one_hot(q_abs.argmax(dim=-1), num_classes=4) > 0.5, :].reshape(batch_dim + (4,))


def quaternion_to_axis_angle(quaternions: Tensor) -> Tensor:
    norms = torch.norm(quaternions[..., 1:], p=2, dim=-1, keepdim=True)
    half_angles = torch.atan2(norms, quaternions[..., :1])
    angles = 2 * half_angles
    eps = 1e-6
    small_angles = angles.abs() < eps
    sin_half_angles_over_angles = torch.empty_like(angles)
    sin_half_angles_over_angles[~small_angles] = torch.sin(half_angles[~small_angles]) / angles[~small_angles]
    sin_half_angles_over_angles[small_angles] = 0.5 - (angles[small_angles] * angles[small_angles]) / 48
    return quaternions[..., 1:] / sin_half_angles_over_angles


def matrix_to_axis_angle(matrix: Tensor) -> Tensor:
    return quaternion_to_axis_angle(matrix_to_quaternion(matrix))


def modify_conformer_torsion_angles(
    coordinates: Tensor,
    edge_index: Tensor,
    rotation_mask: Tensor,
    torsion_updates: Tensor,
) -> Tensor:
    r"""
    Rotate selected fragments in directed edge order.

    Args:
        coordinates: Positions with shape ``[..., num_atoms, 3]``.
        edge_index: Selected directed edges with shape ``[2, num_torsions]``.
        rotation_mask: Boolean mask ``[num_torsions, num_atoms]`` shared across the batch.
        torsion_updates: Angle changes in radians, shaped ``[..., num_torsions]``.

    Returns:
        Updated positions with the input shape. Each rotation uses the axis after all prior updates.
    """
    for index, bond in enumerate(edge_index.unbind(-1)):
        source, pivot = coordinates.index_select(-2, bond).unbind(-2)
        axis = source - pivot
        length = torch.linalg.vector_norm(axis, dim=-1, keepdim=True)
        axis = axis / length.masked_fill(length == 0, 1)
        rotation = axis_angle_to_matrix(axis * torsion_updates[..., index, None])
        origin = pivot.unsqueeze(-2)
        rotated = (coordinates - origin) @ rotation.mT + origin
        coordinates = torch.where(rotation_mask[index, :, None], rotated, coordinates)
    return coordinates


def modify_conformer_batch(
    coordinates: Tensor,
    translation_update: Tensor,
    rotation_update: Tensor,
    *,
    edge_index: Tensor,
    rotation_mask: Tensor,
    torsion_updates: Tensor | None = None,
) -> Tensor:
    r"""
    Apply rigid and optional torsion updates to conformers with a shared topology.

    Args:
        coordinates: Positions with shape ``[batch_size, num_atoms, 3]``.
        translation_update: Translation per conformer, shaped ``[batch_size, 3]``.
        rotation_update: Axis-angle update per conformer, shaped ``[batch_size, 3]``.
        edge_index: Selected directed edges with shape ``[2, num_torsions]``.
        rotation_mask: Boolean mask ``[num_torsions, num_atoms]``.
        torsion_updates: Optional angle changes in radians, shaped ``[batch_size, num_torsions]``.

    Returns:
        Updated positions in the input layout, aligned to the rigid update after torsion changes.
    """
    center = coordinates.mean(dim=1, keepdim=True)
    rotation = axis_angle_to_matrix(rotation_update)
    rigid = torch.bmm(coordinates - center, rotation.mT) + translation_update.unsqueeze(1) + center
    if torsion_updates is None:
        return rigid
    flexible = modify_conformer_torsion_angles(rigid, edge_index, rotation_mask, torsion_updates)
    return _align_conformer_coordinates(flexible, rigid)


def proper_svd_rotation(u: Tensor, vh: Tensor) -> tuple[Tensor, Tensor]:
    r"""Compose the proper Kabsch rotation in the SVD's dtype under TF32 matmul policies."""
    handedness = (torch.linalg.det(u) * torch.linalg.det(vh)).sign()
    corrected = torch.cat((u[..., :-1], u[..., -1:] * handedness[..., None, None]), dim=-1)
    return rotate_vectors(corrected, vh), handedness


def pairwise_distance(coordinates: Tensor, other: Tensor | None = None) -> Tensor:
    r"""
    Return Euclidean distances over dense coordinate axes ``[..., N, D]``.

    The output is ``[..., N, M]``; omitted ``other`` compares the same axis.
    Float32/float64 use native ``cdist`` on coordinate differences, avoiding
    cancellation between squared terms under a common translation. Lower
    precision uses native vector norms without coordinate conversion.
    Coincident points have the ordinary norm zero subgradient.
    """
    if other is None:
        other = coordinates
    if coordinates.dtype in (torch.float16, torch.bfloat16):
        return torch.linalg.vector_norm(coordinates.unsqueeze(-2) - other.unsqueeze(-3), dim=-1)
    return torch.cdist(coordinates, other, compute_mode="donot_use_mm_for_euclid_dist")


def coordinate_distogram(
    positions: Tensor,
    *,
    min_distance: float,
    max_distance: float,
    num_bins: int,
) -> Tensor:
    r"""
    Encode pairwise coordinate distances in strict-open distance intervals.

    Lower edges are ``num_bins`` evenly spaced distances from ``min_distance`` to
    ``max_distance``, inclusive. Each upper edge is the next lower edge, except
    the last squared upper edge, which is ``1e8``. Distances equal to an edge or
    containing NaN belong to no interval.

    Args:
        positions: Coordinates ``[..., N, 3]``, in Angstrom.
        min_distance: First distance-bin lower edge, in Angstrom.
        max_distance: Last distance-bin lower edge, in Angstrom.
        num_bins: Number of distance intervals.

    Returns:
        Binary features ``[..., N, N, num_bins]`` in ``positions``' dtype and device.
    """
    work = positions.float() if positions.dtype in (torch.float16, torch.bfloat16) else positions
    squared_distances = (work.unsqueeze(-2) - work.unsqueeze(-3)).square().sum(dim=-1, keepdim=True)
    lower = torch.linspace(
        min_distance,
        max_distance,
        num_bins,
        device=positions.device,
        dtype=work.dtype,
    ).square()
    upper = torch.cat((lower[1:], lower.new_tensor([1e8])))
    return ((squared_distances > lower) & (squared_distances < upper)).to(dtype=positions.dtype)


_oops_smoothed_vector_norm = oops_kernel("smoothed_vector_norm")


def smoothed_vector_norm(vectors: Tensor, *, eps: float = 1e-8, keepdim: bool = False, backend: str = "auto") -> Tensor:
    r"""
    Compute a smoothed Euclidean norm over the final vector axis.

    Args:
        vectors: Input tensor with a static final vector axis. Nested inputs retain
            their logical axes and packed ragged layout.
        eps: Finite nonnegative smoothing term added to the sum of squares.
        keepdim: Whether to retain the final axis with length one.
        backend: Operator backend request, such as eager, auto, or oops.

    Returns:
        ``sqrt(sum(vectors**2, dim=-1) + eps)`` in the input dtype. Logical axes,
            nested cardinality, and empty batches are retained.
    """
    if isinstance(eps, bool) or not isinstance(eps, Real):
        raise TypeError("smoothed_vector_norm eps must be a real scalar")
    if not 0 <= eps < math.inf:
        raise ValueError("smoothed_vector_norm eps must be finite and non-negative")
    if type(keepdim) is not bool:
        raise TypeError("smoothed_vector_norm keepdim must be a bool")
    if vectors.dim() == 0 or (isinstance(vectors, NestedTensor) and vectors.dim() == 1):
        raise ValueError("smoothed_vector_norm vectors must have at least one axis")
    if isinstance(vectors, NestedTensor) and vectors.dim() - 2 in vectors.ragged_dims:
        raise NotImplementedError("smoothed_vector_norm requires a static final vector axis")
    resolved = resolve_tensor_backend(
        backend,
        tensors=(vectors,),
        supported=("oops", "eager"),
        public_default="eager",
        oops=_oops_smoothed_vector_norm,
    )
    if resolved == "oops":
        try:
            return cast(Tensor, _oops_smoothed_vector_norm(vectors, eps=eps, keepdim=keepdim))
        except OOpsUnsupportedError:
            if backend != "auto":
                raise
    axis = 0 if isinstance(vectors, NestedTensor) and not vectors.batch_first and vectors.dim() == 2 else -1
    work = torch.promote_types(vectors.dtype, torch.float32)
    norm = torch.linalg.vector_norm(vectors, dim=axis, keepdim=keepdim, dtype=work)
    if eps != 0:
        norm = (norm.square() + eps).sqrt()
    return norm.to(vectors.dtype)


def backbone_frame(
    nitrogen: Tensor, alpha_carbon: Tensor, carbon: Tensor, target_cosine: Tensor, eps: float
) -> tuple[Tensor, Tensor]:
    r"""Construct the local rotation and origin for a specified target bond-angle cosine."""
    dims = nitrogen.shape[:-1]
    v1 = carbon - alpha_carbon
    v2 = nitrogen - alpha_carbon
    e1 = v1 / (torch.norm(v1, dim=-1, keepdim=True) + eps)
    u2 = v2 - (torch.einsum("...li,...li->...l", e1, v2)[..., None] * e1)
    e2 = u2 / (torch.norm(u2, dim=-1, keepdim=True) + eps)
    e3 = torch.cross(e1, e2, dim=-1)
    rotation = torch.cat([e1[..., None], e2[..., None], e3[..., None]], dim=-1)

    v2 = v2 / (torch.norm(v2, dim=-1, keepdim=True) + eps)
    reference_cosine = torch.sum(e1 * v2, dim=-1)
    double_angle_cosine = torch.clamp(
        reference_cosine * target_cosine
        + torch.sqrt((1 - reference_cosine * reference_cosine) * (1 - target_cosine * target_cosine) + eps),
        min=-1.0,
        max=1.0,
    )
    cosine = torch.sqrt(0.5 * (1 + double_angle_cosine) + eps)
    sine = torch.sign(target_cosine - reference_cosine) * torch.sqrt(1 - 0.5 * (1 + double_angle_cosine) + eps)
    correction = torch.eye(3, device=nitrogen.device, dtype=nitrogen.dtype).repeat(*dims, 1, 1)
    correction[..., 0, 0] = cosine
    correction[..., 0, 1] = -sine
    correction[..., 1, 0] = sine
    correction[..., 1, 1] = cosine
    rotation = torch.einsum("...ij,...jk->...ik", rotation, correction)
    return rotation, alpha_carbon


def reconstruct_beta_carbon(nitrogen: Tensor, alpha_carbon: Tensor, carbon: Tensor) -> Tensor:
    r"""Reconstruct pseudo-CB positions from backbone N, CA, and C coordinates."""
    b = alpha_carbon - nitrogen
    c = carbon - alpha_carbon
    a = torch.cross(b, c, dim=-1)
    return -0.57910144 * a + 0.5689693 * b - 0.5441217 * c + alpha_carbon


def make_rotation_x(angs: Tensor, eps: float = 1e-6) -> Tensor:
    r"""Build 4x4 homogeneous rotations about the local X axis from cos/sin pairs."""
    batch_size, num_tokens = angs.shape[:2]
    norm = torch.linalg.norm(angs, dim=-1) + eps
    transforms = torch.eye(4, device=angs.device, dtype=angs.dtype).repeat(batch_size, num_tokens, 1, 1)
    transforms[:, :, 1, 1] = angs[:, :, 0] / norm
    transforms[:, :, 1, 2] = -angs[:, :, 1] / norm
    transforms[:, :, 2, 1] = angs[:, :, 1] / norm
    transforms[:, :, 2, 2] = angs[:, :, 0] / norm
    return transforms


def make_rotation_z(angs: Tensor, eps: float = 1e-6) -> Tensor:
    r"""Build 4x4 homogeneous rotations about the local Z axis from cos/sin pairs."""
    batch_size, num_tokens = angs.shape[:2]
    norm = torch.linalg.norm(angs, dim=-1) + eps
    transforms = torch.eye(4, device=angs.device, dtype=angs.dtype).repeat(batch_size, num_tokens, 1, 1)
    transforms[:, :, 0, 0] = angs[:, :, 0] / norm
    transforms[:, :, 0, 1] = -angs[:, :, 1] / norm
    transforms[:, :, 1, 0] = angs[:, :, 1] / norm
    transforms[:, :, 1, 1] = angs[:, :, 0] / norm
    return transforms


def make_axis_rotation(angs: Tensor, u: Tensor, eps: float = 1e-6) -> Tensor:
    r"""Build homogeneous rotations around arbitrary axes ``u``."""
    batch_size, num_tokens = angs.shape[:2]
    norm = torch.linalg.norm(angs, dim=-1) + eps
    transforms = torch.eye(4, device=angs.device, dtype=angs.dtype).repeat(batch_size, num_tokens, 1, 1)
    ct = angs[:, :, 0] / norm
    st = angs[:, :, 1] / norm
    u0, u1, u2 = u[:, :, 0], u[:, :, 1], u[:, :, 2]
    transforms[:, :, 0, 0] = ct + u0 * u0 * (1 - ct)
    transforms[:, :, 0, 1] = u0 * u1 * (1 - ct) - u2 * st
    transforms[:, :, 0, 2] = u0 * u2 * (1 - ct) + u1 * st
    transforms[:, :, 1, 0] = u0 * u1 * (1 - ct) + u2 * st
    transforms[:, :, 1, 1] = ct + u1 * u1 * (1 - ct)
    transforms[:, :, 1, 2] = u1 * u2 * (1 - ct) - u0 * st
    transforms[:, :, 2, 0] = u0 * u2 * (1 - ct) - u1 * st
    transforms[:, :, 2, 1] = u1 * u2 * (1 - ct) + u0 * st
    transforms[:, :, 2, 2] = ct + u2 * u2 * (1 - ct)
    return transforms


def bond_angle(first: Tensor, center: Tensor, last: Tensor, eps: float = 1e-6) -> Tensor:
    r"""Return the angle in radians with the cosine clipped to [-0.999, 0.999]."""
    v = first - center
    w = last - center
    vn = v / (torch.norm(v, dim=-1, keepdim=True) + eps)
    wn = w / (torch.norm(w, dim=-1, keepdim=True) + eps)
    return torch.acos(torch.clamp(torch.sum(vn * wn, dim=-1), -0.999, 0.999))


def stabilized_dihedral_angle(
    first: Tensor, second: Tensor, third: Tensor, fourth: Tensor, eps: float = 1e-6
) -> Tensor:
    r"""Add ``eps`` to the bond norm and both atan2 arguments for template and loss calculations."""
    b0 = first - second
    b1 = third - second
    b2 = fourth - third
    b1n = b1 / (torch.norm(b1, dim=-1, keepdim=True) + eps)
    v = b0 - torch.sum(b0 * b1n, dim=-1, keepdim=True) * b1n
    w = b2 - torch.sum(b2 * b1n, dim=-1, keepdim=True) * b1n
    x = torch.sum(v * w, dim=-1)
    y = torch.sum(torch.cross(b1n, v, dim=-1) * w, dim=-1)
    return torch.atan2(y + eps, x + eps)


def _sqrt_positive_part(x: Tensor) -> Tensor:
    ret = torch.zeros_like(x)
    positive_mask = x > 0
    ret[positive_mask] = torch.sqrt(x[positive_mask])
    return ret


def _align_conformer_coordinates(source: Tensor, target: Tensor) -> Tensor:
    r"""Fit the unweighted transform using the unscaled covariance and PyTorch's default SVD driver."""
    source_center = source.mean(dim=1, keepdim=True)
    target_center = target.mean(dim=1, keepdim=True)
    covariance = torch.bmm((source - source_center).mT, target - target_center)
    left, _, right_transposed = torch.linalg.svd(covariance)
    rotation = torch.bmm(right_transposed.mT, left.mT)
    reflection = source.new_tensor([1.0, 1.0, -1.0]).diag()
    reflected = torch.bmm(right_transposed.mT @ reflection, left.mT)
    rotation = torch.where(torch.linalg.det(rotation)[:, None, None] < 0, reflected, rotation)
    translation = torch.bmm(-rotation, source_center.mT) + target_center.mT
    return torch.bmm(source, rotation.mT) + translation.mT
