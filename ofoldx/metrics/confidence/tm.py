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

r"""Predicted TM-score and iPSAE reductions from expected aligned errors."""

from __future__ import annotations

from collections.abc import Iterable
from math import prod
from typing import cast

import torch
from danling.tensors import NestedTensor
from torch import Tensor

from ...functions import indexed_sum, indexed_weighted_mean, weighted_mean
from ..distances import strict_contacts
from .categorical import categorical_expectation, confidence_accumulation_dtype


def tm_length_scale(num_tokens: Tensor | float) -> Tensor | float:
    r"""Return ``d0(n) = 1.24 * (max(n, 19) - 15) ** (1 / 3) - 1.8``."""
    if isinstance(num_tokens, Tensor):
        dtype = confidence_accumulation_dtype(num_tokens.dtype)
        work = num_tokens.to(dtype).clamp(min=19)
        scale = 1.24 * (work - 15.0) ** (1.0 / 3.0) - 1.8
        return scale.to(num_tokens.dtype) if dtype != num_tokens.dtype else scale
    return 1.24 * (max(float(num_tokens), 19.0) - 15.0) ** (1.0 / 3.0) - 1.8


def tm_bin_weights(bin_centers: Tensor, num_tokens: Tensor | float) -> Tensor:
    r"""Return the per-bin weight ``1 / (1 + (center / d0(n)) ** 2)``."""
    scale = tm_length_scale(num_tokens)
    if isinstance(scale, Tensor):
        scale = scale.unsqueeze(-1)
    return _tm_distance_weight(bin_centers, scale)


def tm_weight_from_pae(pae_logits: Tensor, num_tokens: Tensor | float, *, bin_centers: Tensor) -> Tensor:
    r"""
    Return the expected TM weight over the final PAE bin axis.

    For paired logits ``(..., N_source, N_target, K)``, a compact token count
    tensor broadcasts over leading batch axes. Pair-specific token counts may
    specify both pair axes, with leading singleton axes to disambiguate them
    from batch counts. A scalar applies to all pairs.
    """
    if isinstance(num_tokens, Tensor) and 0 < num_tokens.ndim <= pae_logits.ndim - 3:
        num_tokens = num_tokens.unsqueeze(-1).unsqueeze(-1)
    probability = pae_logits.softmax(dim=-1)
    return categorical_expectation(probability, tm_bin_weights(bin_centers, num_tokens))


def protenix_ranking_score[T: (Tensor, float)](ptm: T, iptm: T | None, has_clash: T) -> T:
    r"""Combine 0.8 ipTM and 0.2 pTM with the Protenix 100-point clash penalty.

    Pass ``iptm=None`` for a single chain, whose interface contribution is zero.
    """
    interface_term = 0.0 if iptm is None else 0.8 * iptm
    return interface_term + 0.2 * ptm - 100.0 * has_clash


def predicted_tm_score(
    tm_weights: Tensor,
    *,
    pair_weights: Tensor | None = None,
    reference_weights: Tensor | None = None,
    backend: str = "auto",
) -> Tensor:
    r"""
    Return the TM mean at the best eligible source reference frame.

    Target weights normalize each source row exactly. Reference weights choose
    the largest weighted row mean; the returned mean retains its original scale.
    Without explicit reference weights, only rows with positive target weight
    are eligible. An empty eligible-reference set scores zero. A source explicitly
    declared eligible with no target weight has an undefined mean (NaN).

    Args:
        tm_weights: Expected per-pair TM terms with shape ``(..., N_source, N_target)``.
        pair_weights: Nonnegative target-pair weights broadcastable to
            ``tm_weights``; ``None`` gives every target equal weight.
        reference_weights: Nonnegative source-reference selection weights with
            shape broadcastable to ``(..., N_source)``; zero excludes a source.
        backend: Operator provider.

    Returns:
        Scores with shape ``(...)`` on the ``0--1`` TM scale.

    Examples:
        >>> import torch
        >>> from ofoldx.metrics.confidence import predicted_tm_score
        >>> weights = torch.tensor([[0.8, 0.6], [0.9, 0.9]])
        >>> round(predicted_tm_score(weights).item(), 4)
        0.9
    """
    if pair_weights is None:
        pair_weights = torch.ones((), device=tm_weights.device, dtype=tm_weights.dtype)
    weights = torch.broadcast_tensors(tm_weights, pair_weights.to(device=tm_weights.device))[1]
    references = (
        (weights > 0).any(dim=-1).to(dtype=tm_weights.dtype)
        if reference_weights is None
        else reference_weights.to(device=tm_weights.device)
    )
    means = weighted_mean(tm_weights, weights, backend=backend)
    return _best_reference_score(means, references)


def mean_partner_tm_scores(
    chain_pair_scores: Tensor, *, pair_mask: Tensor | None = None, backend: str = "auto"
) -> Tensor:
    r"""
    Average finite scores over distinct eligible partner chains once each.

    Rows identify the chain and columns its partners. Diagonal entries are
    excluded. ``pair_mask`` carries the owner's observation eligibility;
    an empty partner domain returns NaN with zero excluded-value gradients.
    """
    if chain_pair_scores.ndim < 2 or chain_pair_scores.shape[-2] != chain_pair_scores.shape[-1]:
        raise ValueError("chain_pair_scores must end with a square [C, C] matrix")
    eligible = torch.isfinite(chain_pair_scores) & ~torch.eye(
        chain_pair_scores.shape[-1], device=chain_pair_scores.device, dtype=torch.bool
    )
    if pair_mask is not None:
        eligible = eligible & pair_mask.to(device=chain_pair_scores.device)
    return weighted_mean(chain_pair_scores, eligible, backend=backend)


def chain_pair_tm_scores(
    tm_weights: Tensor,
    chain_index: Tensor,
    chain_ids: Iterable[int] | Tensor,
    *,
    pair_weights: Tensor | None = None,
    backend: str = "auto",
) -> Tensor:
    r"""
    Return directed chain-pair scores from already calibrated TM expectations.

    Each matrix entry selects the best eligible frame in its source chain and
    averages over targets in its target chain. Diagonal entries are intra-chain
    scores. An empty source/target pair scores zero. A one-dimensional tensor of
    chain IDs keeps the output axes in the supplied order. Calibration belongs to the
    caller, so this function does not change the length scale.
    """
    return _chain_pair_scores(tm_weights, chain_index, chain_ids, pair_weights, select_frame=True, backend=backend)


def chain_pair_mean_tm_scores(
    tm_weights: Tensor,
    chain_index: Tensor,
    chain_ids: Iterable[int] | Tensor,
    *,
    pair_weights: Tensor | None = None,
    backend: str = "auto",
) -> Tensor:
    r"""
    Average calibrated TM expectations over both directed chain-pair axes.

    Rows identify source chains and columns identify target chains in
    ``chain_ids`` order. A one-dimensional tensor can supply dynamic IDs.
    Diagonal entries retain the intra-chain pair mean, and
    empty observation domains return zero with zero gradients. Calibration
    belongs to the caller, and this reduction does not select a source frame.
    """
    return _chain_pair_scores(tm_weights, chain_index, chain_ids, pair_weights, select_frame=False, backend=backend)


def directional_ipsae(
    pae: Tensor,
    *,
    source_mask: Tensor,
    target_mask: Tensor,
    frame_mask: Tensor,
    token_mask: Tensor,
    cutoff: float = 15.0,
    d0_min: float | Tensor = 1.0,
    backend: str = "auto",
) -> Tensor:
    r"""
    Compute directional iPSAE from expected pairwise aligned errors in angstroms.

    Finite, nonnegative target errors below the cutoff determine each source
    row's length scale. The first source frame with the largest mean TM weight
    determines the score. Frame validity applies to the source endpoint and
    token validity applies to both endpoints.

    Args:
        pae: Expected errors with shape ``(..., N, N)``.
        source_mask: Source-token selection with shape ``(..., N)``.
        target_mask: Target-token selection with shape ``(..., N)``.
        frame_mask: Valid source frames with shape ``(..., N)``.
        token_mask: Valid tokens with shape ``(..., N)``.
        cutoff: Strict upper bound on scored errors, in angstroms.
        d0_min: Minimum row length scale, in angstroms.
        backend: Operator provider.

    Returns:
        One directional score per leading batch element, with shape ``(...)``.
    """
    source_mask = source_mask.to(device=pae.device)
    target_mask = target_mask.to(device=pae.device)
    frame_mask = frame_mask.to(device=pae.device)
    token_mask = token_mask.to(device=pae.device)
    if source_mask.dtype == target_mask.dtype == frame_mask.dtype == token_mask.dtype == torch.bool:
        sources = source_mask & frame_mask & token_mask
        targets = target_mask & token_mask
        pair_mask = sources.unsqueeze(-1) & targets.unsqueeze(-2)
    else:
        pair_mask = (
            frame_mask.unsqueeze(-1)
            * token_mask.unsqueeze(-2)
            * token_mask.unsqueeze(-1)
            * source_mask.unsqueeze(-1).to(pae.dtype)
            * target_mask.unsqueeze(-2).to(pae.dtype)
        )
    return _directional_ipsae(pae, pair_mask, cutoff=cutoff, d0_min=d0_min, backend=backend)


def chain_pair_ipsae(
    pae: Tensor,
    chain_index: Tensor,
    chain_ids: Iterable[int] | Tensor,
    *,
    frame_mask: Tensor,
    token_mask: Tensor,
    cutoff: float = 15.0,
    d0_min: float | Tensor = 1.0,
    backend: str = "auto",
) -> Tensor:
    r"""
    Return directed iPSAE for all requested chain pairs.

    ``pae`` has shape ``(..., N, N)`` and the chain labels and validity masks
    broadcast across the token axes. Rows are source chains and columns are
    target chains, both ordered by ``chain_ids``. Intra-chain entries are zero.
    A scalar or chain-pair matrix ``d0_min`` sets the minimum row length scale.
    Each score uses the target chain's count of finite, nonnegative errors
    strictly below the cutoff. It selects the first best-scoring source frame
    on ties. CUDA ``auto`` uses the same backend selection as directional iPSAE.
    """
    if isinstance(chain_ids, Tensor) and chain_ids.ndim != 1:
        raise ValueError("chain_ids must be one-dimensional")
    chains = chain_ids.to(device=pae.device) if isinstance(chain_ids, Tensor) else tuple(chain_ids)
    count = len(chains)
    floors = d0_min
    if isinstance(floors, Tensor):
        if floors.shape not in ((), (count, count)):
            raise ValueError("d0_min must be a scalar or one value per directed chain pair")
        floors = floors.to(pae)
    chain_index = chain_index.to(device=pae.device)
    frame_mask = frame_mask.to(device=pae.device)
    token_mask = token_mask.to(device=pae.device)
    if isinstance(chains, Tensor):
        if isinstance(floors, Tensor) and floors.ndim:
            capturing = chains.is_cuda and torch.cuda.is_current_stream_capturing()
            if torch.compiler.is_compiling() or capturing:
                return _pairwise_tensor_ipsae(
                    pae, chain_index, chains, frame_mask, token_mask, cutoff, floors, backend=backend
                )
            if count > 1:
                sorted_chains = chains.sort().values
                if bool((sorted_chains[1:] == sorted_chains[:-1]).any()):
                    return _pairwise_tensor_ipsae(
                        pae, chain_index, chains, frame_mask, token_mask, cutoff, floors, backend=backend
                    )
        weights = (frame_mask * token_mask).unsqueeze(-1) * token_mask.unsqueeze(-2)
        return _tensor_chain_pair_scores(
            pae, chain_index, chains, weights, select_frame=True, ipsae=(cutoff, floors), backend=backend
        )
    if (
        count > 1
        and len(set(chains)) == count
        and frame_mask.dtype == token_mask.dtype == torch.bool
        and _uses_eager_tensor_reduction(pae, chain_index, frame_mask, token_mask, backend=backend)
    ):
        return _grouped_chain_pair_ipsae(pae, chain_index, chains, frame_mask, token_mask, cutoff, floors)

    leading = torch.broadcast_shapes(
        pae.shape[:-2], chain_index.shape[:-1], frame_mask.shape[:-1], token_mask.shape[:-1]
    )
    zero = _empty_score(pae, frame_mask, token_mask, floors if isinstance(floors, Tensor) else None)
    if not count:
        return zero.expand(*leading, 0, 0)
    zero = zero.expand(leading)
    membership = [chain_index == chain for chain in chains]
    rows = []
    for row, source in enumerate(membership):
        scores = []
        for column, target in enumerate(membership):
            score = zero
            if chains[row] != chains[column]:
                minimum = floors[row, column] if isinstance(floors, Tensor) and floors.ndim else floors
                score = directional_ipsae(
                    pae,
                    source_mask=source,
                    target_mask=target,
                    frame_mask=frame_mask,
                    token_mask=token_mask,
                    cutoff=cutoff,
                    d0_min=minimum,
                    backend=backend,
                )
            scores.append(score)
        rows.append(torch.stack(scores, dim=-1))
    return torch.stack(rows, dim=-2)


def _tm_distance_weight(distance: Tensor, scale: Tensor | float) -> Tensor:
    r"""Compute the TM term using ratios bounded by one."""
    distance = distance.abs()
    large = distance > scale
    # Divide numerator and denominator by the larger squared term.
    ratio = torch.where(large, scale, distance) / torch.where(large, distance, scale)
    squared = ratio.square()
    return torch.where(large, squared, 1.0) / (1.0 + squared)


def _best_reference_score(means: Tensor, references: Tensor) -> Tensor:
    eligible = references > 0
    alignment = torch.where(eligible, means, 0.0)
    alignment, references = torch.broadcast_tensors(alignment, references)
    eligible = references > 0
    dtype = confidence_accumulation_dtype(torch.promote_types(alignment.dtype, references.dtype))
    selection = (alignment.to(dtype) * references).masked_fill(~eligible, -torch.inf)
    # An identity candidate defines the empty reference domain without changing
    # ordinary max/argmax's empty-tensor contract or adding a ragged-only formula.
    identity = torch.zeros_like(alignment.sum(dim=-1, keepdim=True))
    alignment = torch.cat((alignment, identity), dim=-1)
    selection = torch.cat((selection, torch.full_like(identity, -torch.inf, dtype=dtype)), dim=-1)
    best_reference = selection.argmax(dim=-1, keepdim=True)
    score = alignment.gather(-1, best_reference).squeeze(-1)
    return torch.where(eligible.any(dim=-1), score, 0.0)


def _empty_score(values: Tensor, *coefficients: Tensor | None) -> Tensor:
    # Summing an empty view gives zero gradients even for nonfinite inputs.
    storage = values.values() if isinstance(values, NestedTensor) else values
    score = storage.unsqueeze(0)[:0].sum(dtype=storage.dtype)
    for coefficient in coefficients:
        if coefficient is not None and coefficient.requires_grad:
            storage = coefficient.values() if isinstance(coefficient, NestedTensor) else coefficient
            score = score + storage.unsqueeze(0)[:0].sum().to(score)
    return score


def _best_chain_frames(means: Tensor, eligible: Tensor, source: Tensor, chains: int) -> Tensor:
    batch, frames, targets = means.shape
    groups = source.unsqueeze(-1).expand_as(means)
    selection = means.detach().masked_fill(~eligible, -torch.inf)
    maxima = means.new_full((batch, chains + 1, targets), -torch.inf).scatter_reduce(
        1, groups, selection, reduce="amax"
    )
    maximum = maxima.gather(1, groups)
    # Match argmax's first-frame tie break, including a selected NaN mean.
    wins = eligible & ((selection == maximum) | (selection.isnan() & maximum.isnan()))
    indices = torch.arange(frames, device=means.device)[None, :, None].expand_as(groups)
    winners = groups.new_full(maxima.shape, frames).scatter_reduce(
        1, groups, indices.masked_fill(~wins, frames), reduce="amin"
    )
    padded = torch.cat((means, means.new_zeros((batch, 1, targets))), dim=1)
    return padded.gather(1, winners[:, :chains])


def _chain_slots(chain_index: Tensor, chains: tuple[int, ...]) -> Tensor:
    labels = torch.tensor(chains, device=chain_index.device, dtype=torch.long)
    membership = chain_index.unsqueeze(-1) == labels
    return membership.long().argmax(-1).masked_fill(~membership.any(-1), len(chains))


def _uses_eager_tensor_reduction(values: Tensor, *operands: Tensor | None, backend: str) -> bool:
    r"""Check whether the dense eager reduction applies to these inputs."""
    return (backend == "eager" or (backend == "auto" and not values.is_cuda)) and not any(
        isinstance(value, NestedTensor) for value in (values, *operands)
    )


def _dense_chain_pair_scores(
    tm_weights: Tensor,
    chain_index: Tensor,
    chains: tuple[int, ...],
    pair_weights: Tensor | None,
    *,
    select_frame: bool,
) -> Tensor:
    unique = tuple(dict.fromkeys(chains))
    count = len(unique)
    slots = _chain_slots(chain_index, unique)
    weights = torch.ones((), device=tm_weights.device, dtype=torch.bool) if pair_weights is None else pair_weights
    values, weights, _, _ = torch.broadcast_tensors(tm_weights, weights, slots.unsqueeze(-1), slots.unsqueeze(-2))
    leading, frames, targets = values.shape[:-2], values.shape[-2], values.shape[-1]
    batch = prod(leading)
    values = values.reshape(batch, frames, targets)
    weights = weights.reshape(batch, frames, targets)
    source = slots.expand(*leading, frames).reshape(batch, frames)
    target = slots.expand(*leading, targets).reshape(batch, targets)
    if select_frame and torch.float64 in (values.dtype, weights.dtype):
        means, valid_rows = [], []
        selected_source = source.unsqueeze(-1) < count
        for chain in range(count):
            selected = selected_source & (target.unsqueeze(-2) == chain)
            coefficients = weights.masked_fill(~selected, 0)
            means.append(weighted_mean(values, coefficients, backend="eager"))
            valid_rows.append((coefficients > 0).any(-1))
        scores = _best_chain_frames(torch.stack(means, -1), torch.stack(valid_rows, -1), source, count)
    else:
        scores = _grouped_tm_scores(values, weights, source, target, count, select_frame=select_frame)
    scores = scores.to(tm_weights.dtype).reshape(*leading, count, count)
    if len(chains) != count:
        positions = {chain: index for index, chain in enumerate(unique)}
        order = source.new_tensor([positions[chain] for chain in chains])
        scores = scores.index_select(-2, order).index_select(-1, order)
    return scores


def _grouped_tm_scores(
    values: Tensor, weights: Tensor, source: Tensor, target: Tensor, count: int, *, select_frame: bool
) -> Tensor:
    batch, frames, _ = values.shape
    # For best-frame TM, reduce each frame over its target chains. For mean
    # TM, reduce both axes directly. Each input observation enters one group.
    row = torch.arange(frames, device=source.device)[:, None] if select_frame else source.unsqueeze(-1)
    groups = row * count + target.unsqueeze(-2)
    excluded = (source.unsqueeze(-1) == count) | (target.unsqueeze(-2) == count)
    group_count = (frames if select_frame else count) * count + 1
    offsets = torch.arange(batch, device=source.device)[:, None, None] * group_count
    groups = (groups.masked_fill(excluded, group_count - 1) + offsets).flatten()
    weights = weights.masked_fill(excluded, 0).flatten()
    means = indexed_weighted_mean(values.flatten(), weights, groups, batch * group_count)
    eligible = torch.zeros(batch * group_count, device=source.device, dtype=torch.int32)
    eligible.scatter_reduce_(0, groups, (weights > 0).to(eligible.dtype), reduce="amax")
    means = means.reshape(batch, group_count)[:, :-1]
    eligible = eligible.reshape(batch, group_count)[:, :-1].bool()
    if select_frame:
        return _best_chain_frames(
            means.reshape(batch, frames, count), eligible.reshape(batch, frames, count), source, count
        )
    return means.masked_fill(~eligible, 0).reshape(batch, count, count)


def _tensor_chain_pair_scores(
    values: Tensor,
    chain_index: Tensor,
    chain_ids: Tensor,
    weights: Tensor | None,
    *,
    select_frame: bool,
    ipsae: tuple[float, float | Tensor] | None = None,
    backend: str,
) -> Tensor:
    r"""Group observations and reference frames without iterating over tensor-valued chain labels."""
    if chain_ids.ndim != 1:
        raise ValueError("chain_ids must be one-dimensional")
    device = values.device
    ids = chain_ids.to(device=device)
    labels, perm = ids.sort()
    count = labels.shape[0]
    if weights is None:
        weights = torch.ones_like(values, dtype=torch.bool)
    else:
        values, weights = torch.broadcast_tensors(values, weights)
    leading = torch.broadcast_shapes(values.shape[:-2], chain_index.shape[:-1])
    if tuple(values.shape[:-2]) != leading:
        values = values.expand(*leading, -1, -1)
        weights = weights.expand(*leading, -1, -1)
    if (
        isinstance(values, NestedTensor)
        and isinstance(weights, NestedTensor)
        and weights.packed_dim_order != values.packed_dim_order
    ):
        weights = weights.expand_as(values)
    batch = prod(leading)
    chain_index, batches = torch.broadcast_tensors(chain_index, torch.arange(batch, device=device).reshape(*leading, 1))

    # Number the real frames once. Expand both coordinates into the pair
    # layout so transposed and ragged axes follow the same frame ordering.
    def storage(x: Tensor) -> Tensor:
        return x.values() if isinstance(x, NestedTensor) else x

    chains = storage(chain_index)
    frames = torch.arange(chains.numel(), device=device).view_as(chains)
    if isinstance(chain_index, NestedTensor):
        frames = chain_index.packed_like(frames)
    row = storage(frames.unsqueeze(-1).expand_as(values)).flatten()
    col = storage(frames.unsqueeze(-2).expand_as(values)).flatten()
    chains, frame_batch = chains.flatten(), storage(batches).flatten()
    values, weights = storage(values).flatten(), storage(weights).flatten()

    # The slot after the last requested label collects excluded observations.
    slots = torch.searchsorted(labels, chains.contiguous())
    slots = slots.masked_fill(torch.cat((labels, labels.new_zeros(1)))[slots] != chains, count)
    source = frame_batch * count + slots
    groups = (row if select_frame else source[row]) * count + slots[col]
    total = (chains.numel() if select_frame else batch * count) * count
    excluded = (slots[row] == count) | (slots[col] == count)
    if ipsae is not None:
        excluded = excluded | (slots[row] == slots[col]) | ~_ipsae_observation_mask(values, ipsae[0])
    groups = groups.masked_fill(excluded, total)
    dtype = confidence_accumulation_dtype(torch.promote_types(values.dtype, weights.dtype))
    w = weights.masked_fill(excluded, 0).to(dtype)
    x = values.masked_fill((w == 0) & ~values.isfinite(), 0.0).to(dtype)
    if ipsae is not None:
        # iPSAE uses a separate length scale for each source frame and target chain.
        contacts = indexed_sum(w, groups, total + 1, backend=backend)
        floor = ipsae[1]
        if isinstance(floor, Tensor) and floor.ndim:
            sorted_floors = floor.index_select(0, perm).index_select(1, perm)
            padded_floors = torch.cat((sorted_floors, sorted_floors.new_ones(1, count)), dim=0)
            floor = torch.cat((padded_floors[slots].reshape(-1), sorted_floors.new_ones(1)))
        scales = _ipsae_length_scale(contacts, values.dtype, floor)
        x = _tm_distance_weight(x.to(values.dtype), scales[groups]).to(dtype)
    sums = indexed_sum(torch.stack((x * w, w), -1), groups, total + 1, backend=backend)
    numerator, denominator = sums[:-1].unbind(-1)
    present = denominator > 0
    means = torch.where(present, numerator / torch.where(present, denominator, 1.0), 0.0).to(values.dtype)
    if select_frame:
        shape = (1, chains.numel(), count)
        means = _best_chain_frames(means.reshape(shape), present.reshape(shape), source.unsqueeze(0), batch * count)
    scores = means.reshape(*leading, count, count)
    order = torch.searchsorted(labels, ids.contiguous())
    return scores.index_select(-2, order).index_select(-1, order)


def _chain_pair_scores(
    tm_weights: Tensor,
    chain_index: Tensor,
    chain_ids: Iterable[int] | Tensor,
    pair_weights: Tensor | None,
    *,
    select_frame: bool,
    backend: str,
) -> Tensor:
    chain_index = chain_index.to(device=tm_weights.device)
    if pair_weights is not None:
        pair_weights = pair_weights.to(device=tm_weights.device)
    if isinstance(chain_ids, Tensor):
        return _tensor_chain_pair_scores(
            tm_weights, chain_index, chain_ids, pair_weights, select_frame=select_frame, backend=backend
        )
    chains = tuple(chain_ids)
    count = len(set(chains))
    # Contiguous reductions are faster for few groups or heavily contended
    # mean reductions over long token axes. Best-frame groups already split
    # the reduction by source frame and do not have the same contention.
    use_groups = count > 1 and (select_frame or (count >= 4 and max(tm_weights.shape[-2:]) <= 128 * count))
    if use_groups and _uses_eager_tensor_reduction(tm_weights, chain_index, pair_weights, backend=backend):
        return _dense_chain_pair_scores(tm_weights, chain_index, chains, pair_weights, select_frame=select_frame)
    if not chains:
        leading = torch.broadcast_shapes(
            tm_weights.shape[:-2], chain_index.shape[:-1], () if pair_weights is None else pair_weights.shape[:-2]
        )
        return _empty_score(tm_weights, pair_weights).expand(*leading, 0, 0)

    membership = [chain_index == chain for chain in chains]
    rows = []
    for source in membership:
        scores = []
        for target in membership:
            pairs = source.unsqueeze(-1) & target.unsqueeze(-2)
            weights = pairs if pair_weights is None else pairs * pair_weights
            if select_frame:
                score = predicted_tm_score(tm_weights, pair_weights=weights, backend=backend)
            else:
                values, weights = torch.broadcast_tensors(tm_weights, weights)
                mean = weighted_mean(values.flatten(-2), weights.flatten(-2), backend=backend)
                score = mean.masked_fill(~(weights > 0).any(dim=(-2, -1)), 0)
            scores.append(score)
        rows.append(torch.stack(scores, dim=-1))
    return torch.stack(rows, dim=-2).to(tm_weights.dtype)


def _directional_ipsae(
    pae: Tensor,
    pair_mask: Tensor,
    *,
    cutoff: float = 15.0,
    d0_min: float | Tensor = 1.0,
    backend: str = "auto",
) -> Tensor:
    if isinstance(d0_min, Tensor):
        row_shape = (*torch.broadcast_shapes(pae.shape[:-2], pair_mask.shape[:-2]), pae.shape[-2])
        if d0_min.ndim > len(row_shape):
            raise ValueError("d0_min must broadcast over source frames without adding leading dimensions")
        try:
            torch.broadcast_shapes(d0_min.shape, row_shape)
        except RuntimeError as error:
            raise ValueError("d0_min must broadcast over source frames") from error
        d0_min = d0_min.to(pae)
    observed = _ipsae_observation_mask(pae, cutoff)
    weights = observed & pair_mask if pair_mask.dtype == torch.bool else observed.to(pae.dtype) * pair_mask
    means, eligible = _ipsae_row_scores(pae, weights, d0_min, backend=backend)
    return _best_reference_score(means, eligible)


def _ipsae_observation_mask(pae: Tensor, cutoff: float) -> Tensor:
    return (pae >= 0) & strict_contacts(pae, cutoff)


def _ipsae_row_scores(pae: Tensor, weights: Tensor, d0_min: float | Tensor, *, backend: str) -> tuple[Tensor, Tensor]:
    contacts = weights.sum(dim=-1)
    boolean_weights = weights.dtype == torch.bool
    scale = (
        _ipsae_length_scale(contacts, pae.dtype, d0_min)
        if boolean_weights
        else cast(Tensor, tm_length_scale(contacts)).clamp_min(d0_min)
    )
    unobserved = weights == 0
    terms = _tm_distance_weight(pae.masked_fill(unobserved, 0), scale.unsqueeze(-1))
    # Integer contact counts and bounded TM terms accumulate in at least FP32.
    if boolean_weights and _uses_eager_tensor_reduction(terms, backend=backend):
        accumulation_dtype = confidence_accumulation_dtype(terms.dtype)
        total = terms.masked_fill(unobserved, 0).sum(dim=-1, dtype=accumulation_dtype)
        return (total / contacts.clamp_min(1)).to(terms.dtype), contacts > 0

    if weights.requires_grad:
        # A finite zero-weight observation can still affect a coefficient's
        # gradient. Retain its value without differentiating its TM term.
        nonfinite = ~torch.isfinite(pae)
        excluded_terms = _tm_distance_weight(pae.detach().masked_fill(nonfinite, 0), scale.detach().unsqueeze(-1))
        terms = torch.where(unobserved, excluded_terms.masked_fill(nonfinite, 0), terms)
    return weighted_mean(terms, weights, backend=backend), (weights > 0).any(dim=-1)


def _ipsae_length_scale(contacts: Tensor, dtype: torch.dtype, floor: float | Tensor) -> Tensor:
    r"""Calibrate an integer contact count before rounding to the PAE dtype."""
    scale = cast(Tensor, tm_length_scale(contacts.to(confidence_accumulation_dtype(dtype))))
    return scale.to(dtype).clamp_min(floor)


def _pairwise_tensor_ipsae(
    pae: Tensor,
    chain_index: Tensor,
    chains: Tensor,
    frame_mask: Tensor,
    token_mask: Tensor,
    cutoff: float,
    floors: Tensor,
    *,
    backend: str,
) -> Tensor:
    r"""Evaluate directed iPSAE for each tensor chain pair in O(N^2) memory without host sync."""
    count = chains.shape[0]
    leading = torch.broadcast_shapes(
        pae.shape[:-2], chain_index.shape[:-1], frame_mask.shape[:-1], token_mask.shape[:-1]
    )
    zero = _empty_score(pae, frame_mask, token_mask, floors).expand(leading)
    if not count:
        return zero.expand(*leading, 0, 0)
    memberships = [chain_index == chains[i] for i in range(count)]
    rows_out = []
    for r in range(count):
        source = memberships[r]
        row_scores = []
        for c in range(count):
            score = directional_ipsae(
                pae,
                source_mask=source,
                target_mask=memberships[c],
                frame_mask=frame_mask,
                token_mask=token_mask,
                cutoff=cutoff,
                d0_min=floors[r, c],
                backend=backend,
            )
            row_scores.append(torch.where(chains[r] == chains[c], zero, score))
        rows_out.append(torch.stack(row_scores, dim=-1))
    return torch.stack(rows_out, dim=-2)


def _grouped_chain_pair_ipsae(
    pae: Tensor,
    chain_index: Tensor,
    chains: tuple[int, ...],
    frame_mask: Tensor,
    token_mask: Tensor,
    cutoff: float,
    floors: float | Tensor,
) -> Tensor:
    count = len(chains)
    slots = _chain_slots(chain_index, chains)
    pae = torch.broadcast_tensors(
        pae,
        slots.unsqueeze(-1),
        slots.unsqueeze(-2),
        frame_mask.unsqueeze(-1),
        token_mask.unsqueeze(-1),
        token_mask.unsqueeze(-2),
    )[0]
    leading, frames, targets = pae.shape[:-2], pae.shape[-2], pae.shape[-1]
    batch = prod(leading)
    pae = pae.reshape(batch, frames, targets)
    source = slots.expand(*leading, frames).reshape(batch, frames)
    target = slots.expand(*leading, targets).reshape(batch, targets)
    source_active = frame_mask.expand(*leading, frames) & token_mask.expand(*leading, frames)
    source_active = source_active.reshape(batch, frames) & (source < count)
    target_active = token_mask.expand(*leading, targets).reshape(batch, targets) & (target < count)
    eligible = (
        _ipsae_observation_mask(pae, cutoff)
        & source_active.unsqueeze(-1)
        & target_active.unsqueeze(-2)
        & (source.unsqueeze(-1) != target.unsqueeze(-2))
    )
    minimum = floors[source.clamp_max(count - 1)] if isinstance(floors, Tensor) and floors.ndim else floors
    if pae.dtype == torch.float64:
        # Use the directional row reduction so a different summation order
        # cannot change which source frame receives the gradient.
        row_scores, valid_rows = [], []
        for chain in range(count):
            weights = eligible & (target.unsqueeze(-2) == chain)
            floor = minimum[..., chain] if isinstance(minimum, Tensor) and minimum.ndim else minimum
            means, row_valid = _ipsae_row_scores(pae, weights, floor, backend="eager")
            row_scores.append(means)
            valid_rows.append(row_valid)
        means, present = torch.stack(row_scores, -1), torch.stack(valid_rows, -1)
    else:
        means, present = _grouped_ipsae_row_scores(pae, eligible, target, minimum, count)
    return _best_chain_frames(means, present, source, count).reshape(*leading, count, count)


def _grouped_ipsae_row_scores(
    pae: Tensor, eligible: Tensor, target: Tensor, minimum: float | Tensor, count: int
) -> tuple[Tensor, Tensor]:
    batch, frames, _ = pae.shape
    # Each target contributes to its own chain's length and weighted mean.
    # Reuse the same per-row chain slots for the count and score reductions.
    groups = target.clamp_max(count - 1).unsqueeze(-2).expand_as(pae)
    contacts = torch.zeros((batch, frames, count), device=pae.device, dtype=torch.int32).scatter_add(
        -1, groups, eligible.to(torch.int32)
    )
    scales = _ipsae_length_scale(contacts, pae.dtype, minimum)
    terms = _tm_distance_weight(pae.masked_fill(~eligible, 0), scales.gather(-1, groups)).masked_fill(~eligible, 0)
    # Terms are bounded by one and the integer counts are exact. Accumulate
    # in at least FP32, preserving the input dtype of the means.
    accumulation_dtype = confidence_accumulation_dtype(pae.dtype)
    totals = torch.zeros_like(contacts, dtype=accumulation_dtype).scatter_add(-1, groups, terms.to(accumulation_dtype))
    return (totals / contacts.clamp_min(1)).to(pae.dtype), contacts > 0
