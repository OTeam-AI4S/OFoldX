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
Resolve component definitions, interpret connections and build molecular graphs.

File reads and explicit recipes share the same attachment rules and graph construction code.
The package also provides reference graph operations and SMILES and RDKit interfaces.

``ofoldx.io`` decodes sources into the chemical input types defined here.
``ofoldx.reference.ccd`` builds and retrieves component libraries.
"""

from __future__ import annotations

from .attachments import resolve_attachments
from .construction import Molecule, PolymerSequence, Recipe, RecipeBond, build_system, polymer_sequence
from .declarations import AssumptionRule, AssumptionSet
from .definitions import (
    ChemicalComponent,
    ComponentLibrary,
    Definitions,
    configured_library,
    get_component,
    load_library,
)
from .rdkit import constraint_features, embed_conformer, symmetry_candidates, to_rdkit, to_rdkit_subgraph
from .realize import valence_excess
from .smiles import SmilesImport, read_smiles

__all__ = [
    "AssumptionRule",
    "AssumptionSet",
    "ChemicalComponent",
    "ComponentLibrary",
    "Definitions",
    "Molecule",
    "PolymerSequence",
    "Recipe",
    "RecipeBond",
    "SmilesImport",
    "build_system",
    "configured_library",
    "constraint_features",
    "embed_conformer",
    "get_component",
    "load_library",
    "polymer_sequence",
    "read_smiles",
    "resolve_attachments",
    "symmetry_candidates",
    "to_rdkit",
    "to_rdkit_subgraph",
    "valence_excess",
]
