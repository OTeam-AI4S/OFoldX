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
r"""Contact contributions for assigning equivalent chains to a complex."""

from collections.abc import Callable, Sequence
from math import isqrt, prod

import torch
from torch import Tensor

from ..metrics.residue_lddt import _LDDT_THRESHOLDS
from ..modules.functional import pairwise_distance

_DISTANCE_PAIRS = 1_000_000


def _qs_terms(reference_distances: Tensor, model_distances: Tensor) -> tuple[Tensor, Tensor]:
    reference_distances = reference_distances.nan_to_num(nan=torch.inf, posinf=torch.inf)
    model_distances = model_distances.nan_to_num(nan=torch.inf, posinf=torch.inf)
    reference_contacts, model_contacts = reference_distances < 12, model_distances < 12
    shared = reference_contacts & model_contacts
    minimum = torch.minimum(reference_distances, model_distances)
    weight = (-2 * ((minimum - 5).clamp_min(0) / 4.28).square()).exp()
    difference = (reference_distances - model_distances).abs().masked_fill(~shared, 0)
    numerator = (weight * (1 - difference / 12)).masked_fill(~shared, 0).sum(dim=(-2, -1))
    denominator = weight.masked_fill(~(reference_contacts | model_contacts), 0).sum(dim=(-2, -1))
    return numerator, denominator


def _pair_terms(
    left_reference: Tensor,
    right_reference: Tensor,
    left_models: Tensor,
    right_models: Tensor,
    *,
    within_chain: bool,
    nucleic: bool,
) -> tuple[Tensor, Tensor]:
    if not within_chain:
        left_models, right_models = left_models.unsqueeze(2), right_models.unsqueeze(1)
    shape = torch.broadcast_shapes(left_models.shape[:-2], right_models.shape[:-2])
    dtype = torch.int64 if nucleic else left_reference.dtype
    numerator = left_reference.new_zeros(shape, dtype=dtype)
    denominator = left_reference.new_zeros(() if nucleic else shape, dtype=dtype)
    if not len(left_reference) or not len(right_reference):
        return numerator, denominator

    # Bound the number of atom-pair distances across model batches and options.
    tile = max(1, _DISTANCE_PAIRS // max(1, prod(shape)))
    right_block = min(len(right_reference), max(isqrt(tile), tile // len(left_reference)))
    left_block = max(1, tile // right_block)
    right_axis = torch.arange(len(right_reference), device=right_reference.device)
    left_axis = torch.arange(len(left_reference), device=left_reference.device)
    for start in range(0, len(left_reference), left_block):
        end = min(start + left_block, len(left_reference))
        for offset in range(0, len(right_reference), right_block):
            stop = min(offset + right_block, len(right_reference))
            if within_chain and stop <= start + 1:
                continue
            reference_distances = pairwise_distance(left_reference[start:end], right_reference[offset:stop])
            model_distances = pairwise_distance(left_models[..., start:end, :], right_models[..., offset:stop, :])
            if nucleic:
                contacts = reference_distances < 30.0
                if within_chain:
                    contacts &= left_axis[start:end, None] < right_axis[None, offset:stop]
                difference = (model_distances - reference_distances).abs()
                for threshold in _LDDT_THRESHOLDS:
                    numerator += ((difference < threshold) & contacts).sum(dim=(-2, -1))
                denominator += len(_LDDT_THRESHOLDS) * contacts.sum()
            else:
                matched, total = _qs_terms(reference_distances, model_distances)
                numerator += matched
                denominator += total
    return numerator, denominator


@torch.no_grad()
def build_chain_contact_scores(
    references: Sequence[Tensor], models: Sequence[Tensor], *, nucleic: bool
) -> Callable[[Tensor], Tensor]:
    """Precompute chain contact terms for a batch of equivalent-chain assignments.

    Each reference chain has shape `[N, 3]`. The matching model tensor has
    shape `[B, O, N, 3]`, with one option axis per chain. The returned scorer
    takes `[B, K, C]` local option indices and returns `[B, K]` complex scores.
    Protein QS terms include all inter-chain contacts and normalize after
    aggregation. Nucleic scores use 30 Å reference contacts between distinct
    anchor atoms, including contacts within chains.
    """
    dtype = torch.float64 if any(t.dtype == torch.float64 for t in (*references, *models)) else torch.float32
    references = tuple(reference.to(dtype) for reference in references)
    models = tuple(model.to(dtype) for model in models)
    factors = []
    reference_contacts = references[0].new_zeros((), dtype=torch.int64)
    for left, (left_reference, left_models) in enumerate(zip(references, models, strict=True)):
        for right in range(left if nucleic else left + 1, len(references)):
            numerator, denominator = _pair_terms(
                left_reference,
                references[right],
                left_models,
                models[right],
                within_chain=left == right,
                nucleic=nucleic,
            )
            if nucleic:
                reference_contacts += denominator
            factors.append((left, right, numerator, None if nucleic else denominator))

    device = references[0].device

    def score(assignments: Tensor) -> Tensor:
        batch = torch.arange(assignments.shape[0], device=device)[:, None]
        numerator = torch.zeros(assignments.shape[:2], dtype=torch.int64 if nucleic else dtype, device=device)
        denominator = torch.zeros_like(numerator)
        for left, right, matched, total in factors:
            key: tuple[Tensor, ...] = (batch, assignments[..., left])
            if left != right:
                key += (assignments[..., right],)
            numerator += matched[key]
            if total is not None:
                denominator += total[key]
        if nucleic:
            return numerator.to(dtype) / reference_contacts.clamp_min(1)
        return numerator / denominator.clamp_min(torch.finfo(dtype).tiny)

    return score
