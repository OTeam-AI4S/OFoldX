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


r"""Reusable atom-level encoding, chemistry, geometry, and transfer components."""

from __future__ import annotations

from .encoders import (
    AtomConditioner,
    AtomPairEncoder,
    AtomToTokenEncoder,
    CoordinateAtomToTokenEncoder,
    LocalAtomAttention,
    TokenToAtomDecoder,
    TrunkToAtomConditioning,
)
from .transfer import AtomToTokenMean, TokenPairToLocalAtomPairBroadcast, TokenToAtomBroadcast
from .window import ClampedLocalAtomWindowing, LocalAtomWindowing

__all__ = [
    "AtomConditioner",
    "AtomPairEncoder",
    "AtomToTokenEncoder",
    "AtomToTokenMean",
    "ClampedLocalAtomWindowing",
    "CoordinateAtomToTokenEncoder",
    "LocalAtomAttention",
    "LocalAtomWindowing",
    "TokenPairToLocalAtomPairBroadcast",
    "TokenToAtomBroadcast",
    "TokenToAtomDecoder",
    "TrunkToAtomConditioning",
]
