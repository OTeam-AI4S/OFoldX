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

r"""GPU-capable metrics over fixed FoldBench atom correspondences."""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

from ..metrics.alignment import gdt_ts_from_coordinates, tm_score_from_coordinates, tm_score_with_realign
from ..metrics.interface import _clash_count_from_distances, _dockq_with_distances, inter_chain_clash_count
from ..metrics.ligand import (
    lddt_lp_from_coordinates,
    lddt_pli_from_coordinates,
    ligand_pocket_mask,
    ligand_rmsd_from_coordinates,
)
from ..metrics.structure import aligned_rmsd_from_coordinates, lddt_from_coordinates
from .geometry_targets import LIGAND_CONTACT_CUTOFF, LIGAND_TYPE, MONOMER_TYPES, GeometryScope
from .lddt_parity import symmetric_atom_pairs
from .ligand_parity import ligand_atom_permutations


def _monomer(
    scope: GeometryScope, reference: Tensor, models: Tensor, model_anchor_traces: Tensor | None
) -> tuple[int, dict[str, Tensor]]:
    anchor = torch.as_tensor(scope.anchors, device=models.device)
    reference_anchor, model_anchor = reference[anchor], models[:, anchor]
    if not len(reference_anchor):
        unavailable = models.new_full((len(models),), float("nan"))
        values = dict.fromkeys(("rmsd", "lddt_anchor", "gdt_ts", "tm_score"), unavailable)
        count = torch.zeros(len(models), dtype=torch.long, device=models.device)
        values["n_matched_anchor"] = count
        if scope.target.kind == "monomer_protein":
            values.update(n_matched_ca=count, rmsd_ca=unavailable, lddt_ca=unavailable)
        return 0, values
    matched = torch.isfinite(model_anchor).all(dim=-1)
    count = matched.sum(dim=-1)
    rmsd = aligned_rmsd_from_coordinates(reference_anchor, model_anchor, align_mask=matched)
    rmsd = rmsd.masked_fill(count < 3, float("nan"))
    nucleic = scope.target.kind != "monomer_protein"
    if model_anchor_traces is None:
        tm = tm_score_from_coordinates(reference_anchor, model_anchor, nucleic_acid=nucleic)
    else:
        tm = tm_score_with_realign(
            reference_anchor,
            model_anchor_traces,
            initial_mapping=torch.as_tensor(scope.anchor_mapping(), device=reference.device),
            nucleic_acid=nucleic,
        )
    values = {
        "n_matched_anchor": count,
        "rmsd": rmsd,
        "lddt_anchor": lddt_from_coordinates(reference_anchor, model_anchor),
        "gdt_ts": gdt_ts_from_coordinates(reference_anchor, model_anchor),
        "tm_score": tm,
    }
    if scope.target.kind == "monomer_protein":
        values.update(n_matched_ca=count, rmsd_ca=rmsd, lddt_ca=values["lddt_anchor"])
    return len(reference_anchor), values


def _interface(scope: GeometryScope, reference: Tensor, models: Tensor) -> dict[str, Tensor]:
    device = models.device
    chain = torch.as_tensor(scope.chains)
    residue = torch.as_tensor(scope.residue)
    backbone = torch.as_tensor(scope.backbone)
    peptide = scope.target.kind == "interface_protein_peptide"
    if peptide and "peptide" in scope.target.chain_types:
        ligand = scope.target.chain_types.index("peptide")
    else:
        sizes = [len(np.unique(scope.residue[scope.chains == i])) for i in range(2)]
        ligand = 1 - int(sizes[1] >= sizes[0])
    receptor = 1 - ligand
    # The frozen FoldBench scorer enables standard DockQ for peptide tasks.
    result, predicted_cross_chain = _dockq_with_distances(
        reference, models, residue, chain, backbone, receptor_chain=receptor, ligand_chain=ligand
    )
    cutoff, eligible = scope.clash_domain(receptor, ligand, device)
    if reference.dtype == torch.float64 and models.dtype != torch.float64:
        # Standalone clashes use the model's precision independently of the reference.
        clashes = inter_chain_clash_count(
            models, chain, receptor_chain=receptor, ligand_chain=ligand, cutoff=cutoff, pair_mask=eligible
        )
    else:
        clashes = _clash_count_from_distances(predicted_cross_chain.distances, cutoff, eligible)
    clash_complete = (
        eligible.any()
        & (predicted_cross_chain.receptor_present | ~eligible.any(dim=-1)).all(dim=-1)
        & (predicted_cross_chain.ligand_present | ~eligible.any(dim=-2)).all(dim=-1)
    )
    success = (result.dockq >= 0.23).to(reference).masked_fill(~torch.isfinite(result.dockq), float("nan"))
    return {
        "dockq": result.dockq,
        "irmsd": result.irmsd,
        "lrmsd": result.lrmsd,
        "fnat": result.fnat,
        "clash_count": clashes,
        "clash_complete": clash_complete,
        "dockq_success": success,
    }


def _ligand(scope: GeometryScope, reference: Tensor, models: Tensor, residue: Tensor) -> dict[str, Tensor]:
    device = models.device
    ligand_index = scope.target.chain_types.index("ligand")
    receptors = scope.chains != ligand_index
    if not receptors.any():
        unavailable = models.new_full((len(models),), float("nan"))
        return dict.fromkeys(("ligand_rmsd", "lddt_pli", "lddt_lp", "ligand_success"), unavailable)
    is_ligand = torch.as_tensor(~receptors, device=device)
    ref_receptor, ref_ligand = reference[~is_ligand], reference[is_ligand]
    models_receptor, models_ligand = models[:, ~is_ligand], models[:, is_ligand]
    _, receptor_residue = torch.unique(residue[~is_ligand], return_inverse=True)
    pocket = ligand_pocket_mask(ref_receptor, ref_ligand, receptor_residue)
    anchors = torch.as_tensor(scope.anchors, device=device)[~is_ligand] & pocket
    backbone = torch.as_tensor(scope.backbone, device=device)[~is_ligand] & pocket
    # Use full backbone when a candidate has fewer than three shared anchor coordinates.
    anchor_count = (torch.isfinite(models_receptor).all(dim=-1) & anchors).sum(dim=-1)
    fit_mask = torch.where(anchor_count[:, None] >= 3, anchors, backbone)
    ligand_atoms = scope.atoms[scope.chains == ligand_index]
    permutations = (
        torch.as_tensor(ligand_atom_permutations(scope.reference.system, ligand_atoms), device=device)
        if scope.ligand_topology_complete
        else None
    )
    names = np.array([site.atom for site in scope.sites])
    symmetry_pairs = torch.as_tensor(
        symmetric_atom_pairs(
            names[receptors].tolist(), scope.components[receptors].tolist(), scope.residue[receptors].tolist()
        ),
        device=device,
    )
    rmsd = ligand_rmsd_from_coordinates(
        ref_receptor,
        models_receptor,
        ref_ligand,
        models_ligand,
        align_mask=fit_mask,
        permutations=permutations,
    )
    pli = lddt_pli_from_coordinates(
        ref_receptor,
        models_receptor,
        ref_ligand,
        models_ligand,
        cutoff=LIGAND_CONTACT_CUTOFF,
        permutations=permutations,
        receptor_residue_index=receptor_residue,
        symmetry_pairs=symmetry_pairs,
    )
    lp = lddt_lp_from_coordinates(
        ref_receptor,
        models_receptor,
        receptor_residue,
        pocket_mask=pocket,
        symmetry_pairs=symmetry_pairs,
    )
    success = ((rmsd < 2.0) & (pli > 0.8)).to(reference)
    return {
        "ligand_rmsd": rmsd,
        "lddt_pli": pli,
        "lddt_lp": lp,
        "ligand_success": success.masked_fill(~(torch.isfinite(rmsd) & torch.isfinite(pli)), float("nan")),
    }


@torch.inference_mode()
def score_coordinates(
    scope: GeometryScope, reference: Tensor, models: Tensor, *, model_anchor_traces: Tensor | None = None
) -> tuple[int, dict[str, Tensor]]:
    """Score one aligned FoldBench target on the tensors' device."""
    if scope.target.kind == LIGAND_TYPE:
        n_observed = int(np.isfinite(scope.coordinates).all(axis=-1).sum())
        residue = torch.as_tensor(scope.residue, device=models.device)
        return n_observed, _ligand(scope, reference, models, residue)
    if scope.target.kind in MONOMER_TYPES:
        count, scores = _monomer(scope, reference, models, model_anchor_traces)
        return count, scores
    return len(reference), _interface(scope, reference, models)
