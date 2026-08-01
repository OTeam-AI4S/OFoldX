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

r"""Representation degrees and channel sizes for constructing SE(3) layers."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from enum import Enum

from ...functions.se3.primitives import degree_to_dim


class Se3FuseLevel(Enum):
    r"""Degree fusion for tensor-product convolutions."""

    FULL = 2
    PARTIAL = 1
    NONE = 0


class Fiber(dict[int, int]):
    r"""Channel multiplicity by degree, with absent degrees contributing zero channels."""

    def __init__(self, structure: Mapping[int, int] | Iterable[tuple[int, int]]) -> None:
        pairs = structure.items() if isinstance(structure, Mapping) else structure
        # Preserve the projection registration order used by existing checkpoints.
        super().__init__(sorted(((int(k), int(v)) for k, v in pairs), key=lambda pair: pair[1]))

    @property
    def degrees(self) -> list[int]:
        return sorted(self)

    @property
    def channels(self) -> list[int]:
        return [self[degree] for degree in self.degrees]

    @property
    def num_features(self) -> int:
        return sum(channels * degree_to_dim(degree) for degree, channels in self.items())

    @classmethod
    def create(cls, num_degrees: int, num_channels: int) -> Fiber:
        r"""Build a fiber with the same channel count for every degree."""
        return cls((degree, num_channels) for degree in range(num_degrees))

    @classmethod
    def scalar_vector(cls, scalar_size: int, vector_size: int) -> Fiber:
        r"""Build an input or output fiber with optional vector channels."""
        return cls({0: scalar_size, 1: vector_size} if vector_size > 0 else {0: scalar_size})

    def __missing__(self, degree: int) -> int:
        return 0

    def __add__(self, other: Fiber) -> Fiber:
        r"""Append channels from the other fiber for each degree present in this one."""
        return Fiber((degree, channels + other[degree]) for degree, channels in self.items())
