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

r"""Polymer, chain, residue-symmetry, and ligand graph correspondences."""

from __future__ import annotations

from .chains import chain_signature, qs_score, select_chain_mappings, select_rectangular_mapping
from .contact_scores import build_chain_contact_scores, qs_contact_weights
from .ligand import (
    AttachmentMapping,
    LigandAtomMapping,
    LigandGraphError,
    LigandStereo,
    LigandTopology,
    ligand_atom_mappings,
    ligand_atom_permutations,
    ligand_attachment_mapping,
    ligand_stereo,
    ligand_stereo_partners,
    ligand_topology,
)
from .polymer import (
    chain_rows,
    coordinates_on_axis,
    mapped_polymer_sites,
    observed_atom_mask,
    placed_atom_mask,
    polymer_atom_indices,
    polymer_atoms,
    polymer_component_pairs,
    polymer_components_compatible,
)
from .symmetry import allowed_atom_swaps, symmetric_atom_pairs

__all__ = [
    "AttachmentMapping",
    "LigandAtomMapping",
    "LigandGraphError",
    "LigandStereo",
    "LigandTopology",
    "allowed_atom_swaps",
    "build_chain_contact_scores",
    "chain_rows",
    "chain_signature",
    "coordinates_on_axis",
    "ligand_atom_mappings",
    "ligand_atom_permutations",
    "ligand_attachment_mapping",
    "ligand_stereo",
    "ligand_stereo_partners",
    "ligand_topology",
    "mapped_polymer_sites",
    "observed_atom_mask",
    "placed_atom_mask",
    "polymer_atom_indices",
    "polymer_atoms",
    "polymer_component_pairs",
    "polymer_components_compatible",
    "qs_contact_weights",
    "qs_score",
    "select_chain_mappings",
    "select_rectangular_mapping",
    "symmetric_atom_pairs",
]
