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

r"""
Typed tensor output collections and canonical NumPy-to-tensor column copies.

Canonical arrays are read-only. Model tensors receive independent storage on the
requested device, so modifying a feature leaves the source value unchanged.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from inspect import get_annotations
from typing import TYPE_CHECKING, Any, NotRequired, TypeAlias

import numpy as np
import torch
from tensordict import TypedTensorDict
from torch import Tensor

from ..data.molecular import MolecularSystem
from ..data.structure import Structure

if TYPE_CHECKING:
    OptionalTensor: TypeAlias = Tensor | None
else:
    OptionalTensor = NotRequired[Tensor]


class TensorCollection(TypedTensorDict, dict):  # type: ignore[misc]
    r"""
    Typed tensor collection discoverable by PyTorch's ``dict``-based output walkers.

    ``TypedTensorDict`` supplies the storage and mapping methods. The nominal
    ``dict`` base lets DDP find output tensors when determining unused
    parameters; PyTorch's walker does not currently accept arbitrary mappings.
    """

    def __getattr__(self, name: str) -> Any:
        if name in type(self).__optional_keys__:
            return self.get(name)
        return super().__getattr__(name)

    def to_tuple(self) -> tuple[Any, ...]:
        r"""Return populated values in field declaration order, omitting ``None``."""
        fields: dict[str, Any] = {}
        for cls in reversed(type(self).__mro__):
            if issubclass(cls, TypedTensorDict):
                fields.update(get_annotations(cls))

        values = []
        for name in fields:
            if name in self and (value := self[name]) is not None:
                values.append(value)
        return tuple(values)


if TYPE_CHECKING:
    ShadowTensorCollection: TypeAlias = TensorCollection
else:
    ShadowTensorCollection = TensorCollection["shadow"]


def to_tensors(
    value: Structure | MolecularSystem, columns: Sequence[str], *, device: torch.device
) -> Mapping[str, Tensor]:
    r"""
    Copy named canonical columns to PyTorch tensors on a device.

    Args:
        value: A molecular system or structure supplying the columns. A structure
            exposes both its own columns and its system's columns.
        columns: Names of the columns to copy.
        device: Destination device.

    Returns:
        Tensors indexed by column name, with storage independent of the source arrays.
        Memory use is proportional to the selected columns.
    """
    own = value.arrays()
    system = value.system.arrays() if isinstance(value, Structure) else own
    return {name: torch.from_numpy(np.array(own[name] if name in own else system[name])).to(device) for name in columns}
