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

r"""Shared training contracts, objectives, and batch operations."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import fields, is_dataclass
from typing import Any, cast

import torch
from danling.tensors import NestedTensor
from tensordict import is_tensorclass
from torch import Tensor

from ..base import Model, Processor
from ..functions.diffusion.loss import edm_denoising_loss, resolved_atom_mask
from ..modules.mpnn import MpnnSequenceLoss
from ..registry import TrainingSpec
from .targets import require_output_classes

__all__ = [
    "TrainingSpec",
    "collate",
    "coordinate_batch",
    "denoising_criterion",
    "mpnn_criterion",
    "resolved_structure_count",
    "sequence_batch",
]


def denoising_criterion(model: Model, processor: Processor) -> Callable[[Any, Any], Tensor]:
    r"""Build the shared coordinate denoising loss."""
    sigma_data = float(model.config.denoiser.sigma_data)
    backend = model.backend

    def criterion(prediction: Any, resolved: Tensor) -> Tensor:
        return edm_denoising_loss(
            prediction.coordinates,
            prediction.augmented_target_coordinates,
            prediction.noise_level,
            resolved,
            sigma_data=sigma_data,
            backend=backend,
        )

    return criterion


def mpnn_criterion(model: Model, processor: Processor) -> Callable[[Any, Any], Tensor]:
    r"""Score designed residues over the amino acid classes represented by the model."""
    loss = MpnnSequenceLoss(backend=model.backend)

    def criterion(prediction: Any, target: Mapping[str, Any]) -> Tensor:
        features, truth = target["input"], target["target"]
        logits, tokens = prediction.logits, truth.tokens
        mask = features.residue_mask.bool() & features.design_mask.bool() & truth.mask
        if isinstance(logits, NestedTensor):
            logits, tokens, mask = logits.values(), tokens.values(), mask.values()
        trained = cast(Tensor, model.trained_classes)
        require_output_classes(trained, tokens, mask)
        positions = torch.cumsum(trained, dim=0) - 1
        labels = positions[torch.where(mask, tokens, 0)]
        return loss(logits[..., trained], labels, mask)

    return criterion


def collate(
    values: list[Any],
    *,
    ragged_dims: tuple[int, ...] = (0,),
    batched: bool = True,
    packed: bool = False,
    batch_first: bool = True,
    padding_value: float = 0.0,
    mask_value: bool = False,
) -> Any:
    r"""
    Collate model inputs and targets using the axes declared by their data types.

    Variable-size tensors use NestedTensor. Packed graph fields concatenate nodes
    and edges and adjust their indices according to the field metadata.
    """
    if len(values) == 1:
        return values[0]
    first = values[0]
    if first is None:
        if any(value is not None for value in values):
            raise ValueError("a batch must use consistent optional fields")
        return None
    if isinstance(first, Tensor):
        if packed:
            return torch.cat(values, dim=0)
        if not ragged_dims:
            return torch.cat(values, dim=0)
        if isinstance(first, NestedTensor):
            items = (
                [item for value in values for item in value.unbind(0 if value.batch_first else 1)]
                if batched
                else values
            )
            return NestedTensor(
                items,
                ragged_dims=first.ragged_dims,
                batch_first=first.batch_first,
                padding_value=first.padding_value,
                mask_value=first.mask_value,
            )
        squeeze_leading = batched and all(value.ndim > 1 and value.shape[0] == 1 for value in values)
        nested = NestedTensor(
            [value.squeeze(0) for value in values] if squeeze_leading else values,
            ragged_dims=ragged_dims,
            batch_first=batch_first,
            padding_value=padding_value,
            mask_value=mask_value,
        )
        return nested
    if is_dataclass(first):
        data = {}
        for field in fields(first):
            items = [getattr(value, field.name) for value in values]
            index_field = field.metadata.get("packed_index") if packed else None
            if index_field is not None:
                counts = [len(getattr(value, index_field)) for value in values]
                virtual_field = field.metadata.get("packed_virtual")
                virtual_counts = [len(getattr(value, virtual_field)) for value in values] if virtual_field else []
                total_nodes = sum(counts)
                node_offset = 0
                virtual_offset = 0
                indexed = []
                for index, item in enumerate(items):
                    if virtual_field:
                        item = torch.where(
                            item < counts[index],
                            item + node_offset,
                            item - counts[index] + total_nodes + virtual_offset,
                        )
                        virtual_offset += virtual_counts[index]
                    else:
                        item = item + node_offset
                    indexed.append(item)
                    node_offset += counts[index]
                data[field.name] = torch.cat(indexed, dim=1)
            elif packed and field.metadata.get("packed_batch"):
                data[field.name] = torch.cat([item + index for index, item in enumerate(items)])
            else:
                data[field.name] = collate(
                    items,
                    ragged_dims=field.metadata.get("ragged_dims", (0,)),
                    batched=field.metadata.get("batched", True),
                    packed=packed,
                    batch_first=field.metadata.get("batch_first", True),
                    padding_value=field.metadata.get("padding_value", 0.0),
                    mask_value=field.metadata.get("mask_value", False),
                )
        constructor: Any = type(first)
        if is_tensorclass(first):
            return constructor(**data, batch_size=[len(values)] if cast(Any, first).batch_size else [])
        return constructor(**data)
    if isinstance(first, tuple):
        return tuple(collate(list(items), packed=packed) for items in zip(*values, strict=True))
    if isinstance(first, Mapping):
        return {key: collate([value[key] for value in values], packed=packed) for key in first}
    return torch.utils.data.default_collate(values)


def sequence_batch(batch: list[Any]) -> dict[str, Any]:
    r"""Prepare the model inputs and aligned sequence targets for an objective."""
    input, target = collate(batch)
    count = int((input.residue_mask.bool() & input.design_mask.bool() & target.mask).sum())
    if not count:
        raise ValueError("the batch has no known designable residue to score")
    return {"input": input, "target": {"input": input, "target": target}, "loss_normalizer": count}


def coordinate_batch(batch: list[Any]) -> dict[str, Any]:
    r"""Prepare model inputs and aligned coordinate targets for an objective."""
    input, target = collate(batch)
    resolved = resolved_atom_mask(target.coordinate_mask, input.atom_mask, input.atom_index)
    return {
        "input": {"input": input, "target": target},
        "target": resolved,
        "loss_normalizer": resolved_structure_count(resolved),
    }


def resolved_structure_count(resolved: torch.Tensor) -> int:
    resolved_per_structure = resolved.sum(dim=-1)
    if bool((resolved_per_structure == 0).any()):
        raise ValueError("every structure in the batch must have a resolved atom to score")
    return resolved_per_structure.numel()
