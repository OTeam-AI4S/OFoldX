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

r"""Domain-organized biomolecular structure, sequence, confidence, and diversity metrics."""

from __future__ import annotations

from .confidence import (
    categorical_entropy_from_logits,
    categorical_expectation,
    categorical_mean,
    categorical_probability_below,
    chain_pair_ipsae,
    chain_pair_mean_tm_scores,
    chain_pair_tm_scores,
    directional_ipsae,
    interface_confidence_weights,
    mean_partner_tm_scores,
    minimum_confidence_error,
    plddt_from_logits,
    predicted_tm_score,
    protenix_ranking_score,
    resolved_probability_from_logits,
    tm_bin_weights,
    tm_length_scale,
    tm_weight_from_pae,
)
from .diversity import normalized_psd_projection, sequence_vendi_score, vendi_score
from .interface import (
    DockQResult,
    binding_site_adherence,
    binding_site_adherence_curve,
    dockq,
    interchain_clash_count,
)
from .lddt import InterchainLddtResult, distance_lddt, interchain_lddt, lddt, residue_lddt
from .ligand import (
    LigandReferenceContacts,
    lddt_lp,
    lddt_pli,
    ligand_pocket_mask,
    ligand_rmsd,
    prepare_ligand_reference_contacts,
)
from .secondary_structure import (
    backbone_secondary_structure,
    secondary_structure_agreement,
    secondary_structure_fractions,
)
from .sequence import (
    amino_acid_fractions,
    known_recovery_mask,
    sequence_alignment_score,
    sequence_hydrophobicity,
    sequence_isoelectric_point,
    sequence_nll,
    sequence_recovery,
    token_recovery,
)
from .stereochemistry import StereochemistryResult, stereochemistry
from .superposition import (
    StructureTmResult,
    aligned_rmsd,
    gdt_ts,
    structure_tm_scores,
    tm_score,
    tm_score_realigned,
)

__all__ = [
    "DockQResult",
    "InterchainLddtResult",
    "LigandReferenceContacts",
    "StereochemistryResult",
    "StructureTmResult",
    "aligned_rmsd",
    "amino_acid_fractions",
    "backbone_secondary_structure",
    "binding_site_adherence",
    "binding_site_adherence_curve",
    "categorical_entropy_from_logits",
    "categorical_expectation",
    "categorical_mean",
    "categorical_probability_below",
    "chain_pair_ipsae",
    "chain_pair_mean_tm_scores",
    "chain_pair_tm_scores",
    "directional_ipsae",
    "distance_lddt",
    "dockq",
    "gdt_ts",
    "interchain_clash_count",
    "interchain_lddt",
    "interface_confidence_weights",
    "known_recovery_mask",
    "lddt",
    "lddt_lp",
    "lddt_pli",
    "ligand_pocket_mask",
    "ligand_rmsd",
    "mean_partner_tm_scores",
    "minimum_confidence_error",
    "normalized_psd_projection",
    "plddt_from_logits",
    "predicted_tm_score",
    "prepare_ligand_reference_contacts",
    "protenix_ranking_score",
    "residue_lddt",
    "resolved_probability_from_logits",
    "secondary_structure_agreement",
    "secondary_structure_fractions",
    "sequence_alignment_score",
    "sequence_hydrophobicity",
    "sequence_isoelectric_point",
    "sequence_nll",
    "sequence_recovery",
    "sequence_vendi_score",
    "stereochemistry",
    "structure_tm_scores",
    "tm_bin_weights",
    "tm_length_scale",
    "tm_score",
    "tm_score_realigned",
    "tm_weight_from_pae",
    "token_recovery",
    "vendi_score",
]
