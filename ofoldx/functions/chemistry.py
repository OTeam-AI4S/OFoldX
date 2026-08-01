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

r"""Canonical token masks and tensor geometry features."""

from __future__ import annotations

import torch
from torch import Tensor

from ..data.tokenization import TOKEN_INDEX


def is_protein_token(tokens: Tensor) -> Tensor:
    r"""Whether canonical token ids belong to protein polymer classes."""
    return (tokens >= TOKEN_INDEX["A"]) & (tokens <= TOKEN_INDEX["O"])


def is_nucleic_token(tokens: Tensor) -> Tensor:
    r"""Whether canonical token ids belong to RNA or DNA polymer classes."""
    return (tokens >= TOKEN_INDEX["RNA_A"]) & (tokens <= TOKEN_INDEX["DNA_X"])


def is_dna_token(tokens: Tensor) -> Tensor:
    r"""Whether canonical token ids belong to DNA polymer classes."""
    return (tokens >= TOKEN_INDEX["DNA_A"]) & (tokens <= TOKEN_INDEX["DNA_X"])


def is_rna_token(tokens: Tensor) -> Tensor:
    r"""Whether canonical token ids belong to RNA polymer classes."""
    return (tokens >= TOKEN_INDEX["RNA_A"]) & (tokens <= TOKEN_INDEX["RNA_X"])


def is_atom_token(tokens: Tensor) -> Tensor:
    r"""Whether canonical token ids represent non-polymer atom tokens."""
    return tokens == TOKEN_INDEX["OTHER"]


def make_frame(x: Tensor, y: Tensor) -> Tensor:
    r"""Build a right-handed orthonormal frame from two vectors."""
    x_axis = x / torch.linalg.norm(x)
    y = y - torch.dot(y, x_axis) * x_axis
    y_axis = y / torch.linalg.norm(y)
    z = torch.linalg.cross(x_axis, y_axis)
    z_axis = z / torch.linalg.norm(z)
    return torch.stack((x_axis, y_axis, z_axis), dim=-1)


def angle_features(ab: Tensor, bc: Tensor, eps: float = 1e-8) -> Tensor:
    r"""Return the cosine and sine of the angle between two vectors, stacked on the last axis."""
    ab = _normalize(ab, eps)
    bc = _normalize(bc, eps)
    cosine = torch.clamp((ab * bc).sum(-1), -1, 1)
    sine = torch.sqrt(1 - cosine.square() + eps)
    return torch.stack((cosine, sine), dim=-1)


def dihedral_features(a: Tensor, b: Tensor, c: Tensor, d: Tensor) -> Tensor:
    r"""Return the cosine and sine of the dihedral defined by four points."""
    return dihedral_vector_features(a - b, b - c, c - d)


def dihedral_vector_features(ab: Tensor, bc: Tensor, cd: Tensor) -> Tensor:
    r"""Return the cosine and sine of the dihedral defined by three bond vectors."""
    ab, bc, cd = _normalize(ab), _normalize(bc), _normalize(cd)
    first_normal = _normalize(torch.cross(ab, bc, dim=-1))
    second_normal = _normalize(torch.cross(bc, cd, dim=-1))
    sine = (torch.cross(first_normal, bc, dim=-1) * second_normal).sum(-1)
    cosine = (first_normal * second_normal).sum(-1)
    return torch.stack((cosine, sine), dim=-1)


def _normalize(vector: Tensor, eps: float = 1e-8) -> Tensor:
    return vector / vector.square().sum(-1, keepdim=True).add(eps).sqrt()
