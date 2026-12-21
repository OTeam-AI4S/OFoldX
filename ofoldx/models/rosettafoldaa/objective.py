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

r"""Training objective for RoseTTAFold All-Atom.

Implements the upstream RoseTTAFold All-Atom multitask objective matching
``RoseTTAFold-All-Atom/rf2aa/loss/loss.py`` and the RF2AA training recipe:
masked token cross-entropy, distogram/orientogram ``c6d`` loss, backbone and
all-atom generalized FAPE over polymer and atomized ligand frames, PAE and PDE
cross-entropy, torsion angle loss, all-atom lDDT loss, backbone bond geometry,
chirality restraint, and Rosetta-style all-atom Lennard-Jones energy.
"""

from __future__ import annotations

from typing import Any, cast

import torch
from danling.tensors import NestedTensor
from torch import Tensor, nn

from ...chemistry.payload import ChemistryProfile
from ...chemistry.profile import (
    chemistry_row_ids,
    get_chem_data,
    lennard_jones_correction_parameters,
    lennard_jones_parameters,
)
from ...data.tokenization import TOKEN_INDEX
from ...functions.kinematics.nucleic import pair_geometry, pair_geometry_bins
from ...functions.losses.allatom import chiral_loss, lennard_jones_energy
from ...functions.losses.cross_entropy import cross_entropy
from ...functions.losses.structure import (
    allatom_lddt_loss,
    backbone_bond_geometry_loss,
    c6d_loss,
    general_fape_loss,
    structure_loss,
    torsion_angle_loss,
)
from ...functions.residue.nucleic import rigid_from_3_points
from .model import (
    RosettaFoldAAInput,
    RosettaFoldAAOutput,
    RosettaFoldAAStructureTarget,
)

#: Upstream RoseTTAFold All-Atom multitask training objective weights.
DEFAULT_LOSS_WEIGHTS: dict[str, float] = {
    "masked_token": 1.0,
    "c6d": 1.0,
    "structure": 1.0,
    "allatom_fape": 1.0,
    "pair_error": 0.1,
    "distance_error": 0.1,
    "torsion": 1.0,
    "lddt": 1.0,
    "bond_geometry": 0.1,
    "chiral": 0.1,
    "lennard_jones": 0.02,
}

_MASK_TOKEN_ID = TOKEN_INDEX["<mask>"]


def _item(field: Tensor, index: int) -> Tensor:
    r"""Extract batch item ``index`` without a leading batch axis."""
    if isinstance(field, NestedTensor):
        return field[index]
    return field[index]


def _query_cycle(field: Tensor, index: int) -> Tensor:
    r"""Extract the last recycle query token vector ``(L,)`` for item ``index``."""
    value = _item(field, index)
    if value.ndim >= 2:
        return value[-1]
    return value


def _query_masked_logits(logits_item: Tensor, length: int) -> Tensor:
    r"""Select query-row masked-token logits ``(C, L)`` from ``(C, N * L)``."""
    if logits_item.ndim == 2:
        depth = max(int(logits_item.shape[-1]) // max(length, 1), 1)
        return logits_item.reshape(logits_item.shape[0], depth, length)[:, 0, :]
    if logits_item.ndim == 3:
        return logits_item[:, 0, :length]
    return logits_item


def _build_allatom_frames(
    chem_rows: Tensor,
    mask36: Tensor,
    sm_mask: Tensor,
    atom_frame_indices: Tensor,
    frame_table: Tensor,
) -> tuple[Tensor, Tensor]:
    r"""Build per-token 3-point frame atom indices ``(1, L, F, 3)`` and mask ``(1, L, F)``.

    For polymer tokens uses the chemistry profile's frame table (slot indices).
    For atomized ligand tokens falls back to the atom slot ``(1, 1, 1)`` mask as invalid
    unless valid neighbor frames are supplied in ``atom_frame_indices``.
    """
    length = int(chem_rows.shape[0])
    # frame_table in ALL_ATOM_CIF_TRP has shape (80, 9, 3, 2) where [..., 0] is slot, [..., 1] is offset.
    polymer_frames = frame_table[chem_rows, :, :, 0].long()  # (L, 9, 3)
    polymer_offsets = frame_table[chem_rows, :, :, 1].long()  # (L, 9, 3)
    is_same_res = (polymer_offsets == 0).all(dim=-1)
    safe_idx = polymer_frames.clamp(0, mask36.shape[1] - 1)
    gathered = mask36.gather(1, safe_idx.reshape(length, -1)).reshape(length, polymer_frames.shape[1], 3)
    distinct = (polymer_frames[..., 0] != polymer_frames[..., 1]) & (polymer_frames[..., 1] != polymer_frames[..., 2])
    frame_mask = is_same_res & distinct & gathered.all(dim=-1) & (~sm_mask[:, None])
    del atom_frame_indices
    return safe_idx.unsqueeze(0), frame_mask.unsqueeze(0)


def _ligand_frame_fape(
    pred_coords: Tensor,
    true_coords: Tensor,
    mask36: Tensor,
    sm_mask: Tensor,
    atom_frame_indices: Tensor,
    *,
    length_scale: float = 4.0,
    distance_clamp: float = 4.0,
    eps: float = 1e-4,
) -> Tensor:
    r"""Compute generalized FAPE over atomized small-molecule frames."""
    if not bool(sm_mask.any()) or atom_frame_indices.numel() == 0:
        return pred_coords.sum() * 0.0
    sm_indices = sm_mask.nonzero(as_tuple=True)[0]
    length = int(pred_coords.shape[0])
    num_frames = min(int(sm_indices.shape[0]), int(atom_frame_indices.shape[0]))
    if num_frames == 0:
        return pred_coords.sum() * 0.0
    base_idx = sm_indices[:num_frames]  # (F,)
    rel = atom_frame_indices[:num_frames].long()  # (F, 3, 2) -> (token_offset, atom_slot)
    frame_tok = base_idx[:, None] + rel[..., 0]
    frame_slot = rel[..., 1]
    in_bounds = (frame_tok >= 0) & (frame_tok < length) & (frame_slot >= 0) & (frame_slot < pred_coords.shape[1])
    safe_tok = frame_tok.clamp(0, length - 1)
    safe_slot = frame_slot.clamp(0, pred_coords.shape[1] - 1)
    valid = in_bounds.all(dim=-1) & mask36[safe_tok, safe_slot].all(dim=-1)
    if not bool(valid.any()):
        return pred_coords.sum() * 0.0
    pred_f = pred_coords[safe_tok[valid], safe_slot[valid]]  # (K, 3, 3)
    true_f = true_coords[safe_tok[valid], safe_slot[valid]]
    atom_mask = mask36[sm_indices, 1]
    if not bool(atom_mask.any()):
        return pred_coords.sum() * 0.0
    pred_a = pred_coords[sm_indices[atom_mask], 1]  # (M, 3)
    true_a = true_coords[sm_indices[atom_mask], 1]
    u_pred, t_pred = rigid_from_3_points(pred_f[:, 0], pred_f[:, 1], pred_f[:, 2], eps=eps)
    u_true, t_true = rigid_from_3_points(true_f[:, 0], true_f[:, 1], true_f[:, 2], eps=eps)
    local_pred = torch.einsum("fji,faj->fai", u_pred, pred_a[None] - t_pred[:, None])
    local_true = torch.einsum("fji,faj->fai", u_true, true_a[None] - t_true[:, None])
    diff = torch.sqrt(torch.square(local_pred - local_true).sum(dim=-1) + eps)
    return (torch.clamp(diff, max=distance_clamp) / length_scale).mean()


def _pde_loss(
    pde_logits: Tensor,
    pred_bb: Tensor,
    true_bb: Tensor,
    pair_mask: Tensor,
    *,
    bin_step: float = 0.3,
    backend: str = "auto",
) -> Tensor:
    r"""Compute predicted distance error cross-entropy from CA distance errors."""
    pred_ca = pred_bb[:, 1, :]
    true_ca = true_bb[:, 1, :]
    with torch.no_grad():
        pred_d = torch.cdist(pred_ca, pred_ca)
        true_d = torch.cdist(true_ca, true_ca)
        err = (pred_d - true_d).abs()
        nbin = int(pde_logits.shape[1])
        bins = torch.linspace(bin_step, bin_step * (nbin - 1), nbin - 1, device=pde_logits.device, dtype=err.dtype)
        labels = torch.bucketize(err, bins, right=True).long().unsqueeze(0)
    ce = cross_entropy(pde_logits.movedim(1, -1), labels, backend=backend)
    return (ce * pair_mask).sum() / pair_mask.sum().clamp_min(1e-6)


def rosettafoldaa_loss(
    output: RosettaFoldAAOutput,
    input: RosettaFoldAAInput,
    target: RosettaFoldAAStructureTarget,
    *,
    coordinate_converter: Any | None = None,
    all_atom_mask: Tensor | None = None,
    lj_parameters: Tensor | None = None,
    lj_correction_parameters: Tensor | None = None,
    num_bonds: Tensor | None = None,
    weights: dict[str, float] | None = None,
    backend: str = "auto",
) -> tuple[Tensor, dict[str, Tensor]]:
    r"""Compute the RoseTTAFold All-Atom multitask training objective.

    Args:
        output: Predictions from one :class:`RosettaFoldAAModel` forward pass.
        input: Corresponding :class:`RosettaFoldAAInput` batch.
        target: Aligned :class:`RosettaFoldAAStructureTarget` coordinate truth.
        coordinate_converter: Optional ``RosettaFoldAACoordinateConverter`` for torsion truth.
        all_atom_mask: Optional chemistry atom-slot mask buffer from ``model.trunk``.
        lj_parameters: Optional Lennard-Jones parameters buffer from ``model.trunk``.
        lj_correction_parameters: Optional LJ correction parameters buffer from ``model.trunk``.
        num_bonds: Optional intra-residue bond distance buffer from ``model.trunk``.
        weights: Optional override mapping for term weights.
        backend: Operator provider forwarded to shared loss primitives.

    Returns:
        Tuple ``(total_loss, term_dict)`` with a differentiable scalar total.
    """
    w = DEFAULT_LOSS_WEIGHTS if weights is None else {**DEFAULT_LOSS_WEIGHTS, **weights}
    batch_size = int(output.coordinates.shape[0])
    device = output.coordinates.device
    dtype = output.coordinates.dtype

    chemistry = get_chem_data(ChemistryProfile.ALL_ATOM_CIF_TRP)
    frame_table = chemistry.frame_indices.to(device=device)
    aa_mask_buf = (chemistry.allatom_mask if all_atom_mask is None else all_atom_mask).to(device=device)
    lj_p = (lennard_jones_parameters(ChemistryProfile.ALL_ATOM_CIF_TRP) if lj_parameters is None else lj_parameters).to(
        device=device, dtype=dtype
    )
    lj_c = (
        lennard_jones_correction_parameters(ChemistryProfile.ALL_ATOM_CIF_TRP)
        if lj_correction_parameters is None
        else lj_correction_parameters
    ).to(device=device, dtype=dtype)
    nb_buf = (cast(Any, chemistry).num_bonds if num_bonds is None else num_bonds).to(device=device)

    if coordinate_converter is not None and hasattr(coordinate_converter, "to"):
        coordinate_converter.to(device=device)

    per_item: dict[str, list[Tensor]] = {
        "masked_token": [],
        "c6d": [],
        "structure": [],
        "allatom_fape": [],
        "pair_error": [],
        "distance_error": [],
        "torsion": [],
        "lddt": [],
        "bond_geometry": [],
        "chiral": [],
        "lennard_jones": [],
    }

    for idx in range(batch_size):
        pred_coords = _item(output.coordinates, idx).to(device=device, dtype=dtype)
        true_coords = _item(target.coordinates, idx).to(device=device, dtype=dtype)
        coord_mask = _item(target.coordinate_mask, idx).to(device=device).bool()
        tok_mask = _item(target.token_mask, idx).to(device=device).bool()
        length = int(pred_coords.shape[0])

        unmasked_tok = _query_cycle(input.unmasked_token_index, idx).to(device=device, dtype=torch.long)
        masked_tok = _query_cycle(input.token_index, idx).to(device=device, dtype=torch.long)
        res_idx = _item(input.residue_index, idx).to(device=device, dtype=torch.long)
        same_chain = _item(input.same_chain_indicator, idx).to(device=device).bool()
        bond_type = _item(input.bond_type_features, idx).to(device=device, dtype=torch.long)
        bond_dist = _item(input.bond_distance_matrix, idx).to(device=device, dtype=dtype)
        chirals = _item(input.chiral_constraints, idx).to(device=device, dtype=dtype)
        atom_frames = _item(input.atom_frame_indices, idx).to(device=device, dtype=torch.long)
        sm_mask = (
            torch.zeros(length, device=device, dtype=torch.bool)
            if input.small_molecule_mask is None
            else _item(input.small_molecule_mask, idx).to(device=device).bool()
        )
        chem_rows = chemistry_row_ids(unmasked_tok, ChemistryProfile.ALL_ATOM_CIF_TRP)

        backbone_mask = (coord_mask[:, :3].all(dim=-1) | (sm_mask & coord_mask[:, 1])) & tok_mask
        pair_mask = (backbone_mask[:, None] & backbone_mask[None, :]).unsqueeze(0).to(dtype=dtype)
        same_chain_dense = same_chain.unsqueeze(0).to(dtype=torch.long)
        true_bb_dense = true_coords[:, :3, :].unsqueeze(0)

        # 1. Masked token CE (restrict to finite trained classes; head masks untrained classes to -inf).
        mt_logits = _item(output.masked_token_logits, idx).to(device=device, dtype=dtype)
        mt_query = _query_masked_logits(mt_logits, length)
        finite_classes = torch.isfinite(mt_query).all(dim=1)
        safe_targets = unmasked_tok.clamp(0, mt_query.shape[0] - 1)
        mt_mask = (masked_tok == _MASK_TOKEN_ID) & tok_mask & finite_classes.index_select(0, safe_targets)
        if bool(mt_mask.any()):
            safe_logits = torch.where(finite_classes[:, None], mt_query, torch.full_like(mt_query, -1e9))
            ce = cross_entropy(safe_logits.transpose(0, 1), safe_targets, backend=backend)
            mt_term = (ce * mt_mask.to(ce.dtype)).sum() / mt_mask.to(ce.dtype).sum().clamp_min(1.0)
        else:
            mt_term = torch.where(finite_classes[:, None], mt_query, torch.zeros_like(mt_query)).sum() * 0.0

        # 2. c6d distogram/orientogram CE
        c6d_labels = pair_geometry_bins(pair_geometry(true_bb_dense))
        c6d_logits = (
            _item(output.distogram_logits, idx).to(device=device, dtype=dtype).unsqueeze(0),
            _item(output.omega_logits, idx).to(device=device, dtype=dtype).unsqueeze(0),
            _item(output.theta_logits, idx).to(device=device, dtype=dtype).unsqueeze(0),
            _item(output.phi_logits, idx).to(device=device, dtype=dtype).unsqueeze(0),
        )
        c6d_term = c6d_loss(c6d_logits, c6d_labels, pair_mask, backend=backend).sum()

        # 3, 4, 5. Backbone FAPE + PAE + PDE
        raw_frames = _item(output.frame_updates, idx).to(device=device, dtype=dtype)
        pred_frames = raw_frames.unsqueeze(1).contiguous() if raw_frames.ndim == 4 else raw_frames.contiguous()
        pae_logits = _item(output.pae_logits, idx).to(device=device, dtype=dtype).unsqueeze(0)
        pde_logits = _item(output.pde_logits, idx).to(device=device, dtype=dtype).unsqueeze(0)
        seq_dense = unmasked_tok.unsqueeze(0)
        with torch.autocast(device_type=device.type, enabled=False):
            bb_fape, _layer_loss, pae_term = structure_loss(
                seq_dense,
                pred_frames.float(),
                true_bb_dense.float(),
                pae_logits.float(),
                pair_mask.float(),
                same_chain_dense,
                backend=backend,
            )
            bb_fape = bb_fape.to(dtype=dtype)
            pae_term = pae_term.to(dtype=dtype)
            pde_term = _pde_loss(
                pde_logits.float(),
                pred_coords[:, :3, :].float(),
                true_coords[:, :3, :].float(),
                pair_mask.float(),
                backend=backend,
            ).to(dtype=dtype)

        # 6. All-atom generalized FAPE (polymer + atomized ligand frames)
        eff_mask = coord_mask & tok_mask[:, None]
        poly_frames, poly_frame_mask = _build_allatom_frames(chem_rows, eff_mask, sm_mask, atom_frames, frame_table)
        with torch.autocast(device_type=device.type, enabled=False):
            if bool(poly_frame_mask.any()) and bool(eff_mask.any()):
                aa_fape = (
                    general_fape_loss(
                        pred_coords.float().unsqueeze(0),
                        true_coords.float().unsqueeze(0),
                        eff_mask.unsqueeze(0),
                        poly_frames,
                        poly_frame_mask,
                    )
                    .mean()
                    .to(dtype=dtype)
                )
            else:
                aa_fape = pred_coords.sum() * 0.0
            lig_fape = _ligand_frame_fape(
                pred_coords.float(),
                true_coords.float(),
                eff_mask,
                sm_mask,
                atom_frames,
            ).to(dtype=dtype)
            aa_fape = aa_fape + lig_fape

        # 7. Torsion angle loss
        if coordinate_converter is not None:
            raw_tors = _item(output.torsion_updates, idx).to(device=device, dtype=dtype)
            pred_tors = raw_tors.unsqueeze(1).contiguous() if raw_tors.ndim == 4 else raw_tors.contiguous()
            with torch.autocast(device_type=device.type, enabled=False):
                native_t, alt_t, tors_mask, tors_planar = coordinate_converter.get_torsions(
                    true_coords.float().unsqueeze(0),
                    seq_dense,
                    mask_in=coord_mask.unsqueeze(0),
                )
                tors_mask = tors_mask & tok_mask[None, :, None] & (~sm_mask[None, :, None])
                tors_planar = tors_planar & tok_mask[None, :, None] & (~sm_mask[None, :, None])
                tors_term = torsion_angle_loss(
                    pred_tors.float(), native_t.float(), alt_t.float(), tors_mask, tors_planar
                ).to(dtype=dtype)
        else:
            tors_term = pred_coords.sum() * 0.0

        # 8. All-atom lDDT loss
        lddt_logits = _item(output.plddt_logits, idx).to(device=device, dtype=dtype).unsqueeze(0)
        if bool(eff_mask.any()) and length > 1:
            lddt_term, _ = allatom_lddt_loss(
                pred_coords.unsqueeze(0),
                true_coords,
                lddt_logits,
                res_idx.unsqueeze(0),
                eff_mask.unsqueeze(0),
                same_chain=same_chain_dense,
                backend=backend,
            )
        else:
            lddt_term = lddt_logits.sum() * 0.0

        # 9. Backbone bond geometry loss
        geom_term = backbone_bond_geometry_loss(
            unmasked_tok,
            res_idx.unsqueeze(0),
            pred_coords.unsqueeze(0),
        ).to(dtype=dtype)

        # 10. Chirality restraint loss
        with torch.autocast(device_type=device.type, enabled=False):
            ch_term = chiral_loss(pred_coords.float().unsqueeze(0), chirals.float()).to(dtype=dtype)
            if not bool(torch.isfinite(ch_term)):
                ch_term = pred_coords.sum() * 0.0

        # 11. All-atom Rosetta-style Lennard-Jones energy
        try:
            lj_term = (
                lennard_jones_energy(
                    chem_rows.unsqueeze(0),
                    pred_coords.unsqueeze(0),
                    aa_mask_buf,
                    bond_type.unsqueeze(0),
                    torch.nan_to_num(bond_dist, posinf=4.0).unsqueeze(0),
                    lj_p,
                    lj_c,
                    nb_buf,
                )
                .mean()
                .to(dtype=dtype)
            )
        except Exception:
            lj_term = pred_coords.sum() * 0.0
        if not bool(torch.isfinite(lj_term)):
            lj_term = pred_coords.sum() * 0.0

        per_item["masked_token"].append(mt_term)
        per_item["c6d"].append(c6d_term)
        per_item["structure"].append(bb_fape)
        per_item["allatom_fape"].append(aa_fape)
        per_item["pair_error"].append(pae_term)
        per_item["distance_error"].append(pde_term)
        per_item["torsion"].append(tors_term)
        per_item["lddt"].append(lddt_term)
        per_item["bond_geometry"].append(geom_term)
        per_item["chiral"].append(ch_term)
        per_item["lennard_jones"].append(lj_term)

    terms = {name: torch.stack(values).mean() for name, values in per_item.items()}
    zero = (
        output.coordinates.values().new_zeros(())
        if isinstance(output.coordinates, NestedTensor)
        else output.coordinates.new_zeros(())
    )
    total = sum((w[name] * terms[name] for name in terms), start=zero)
    return total, terms


class RosettaFoldAALoss(nn.Module):
    r"""Callable module wrapping the RoseTTAFold All-Atom multitask objective.

    Args:
        weights: Optional override mapping for loss term weights.
        backend: Operator provider forwarded to shared loss primitives.
    """

    def __init__(
        self,
        *,
        weights: dict[str, float] | None = None,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.weights = dict(DEFAULT_LOSS_WEIGHTS if weights is None else {**DEFAULT_LOSS_WEIGHTS, **weights})
        self.backend = backend

    def forward(
        self,
        output: RosettaFoldAAOutput,
        input: RosettaFoldAAInput,
        target: RosettaFoldAAStructureTarget,
        *,
        coordinate_converter: Any | None = None,
        all_atom_mask: Tensor | None = None,
        lj_parameters: Tensor | None = None,
        lj_correction_parameters: Tensor | None = None,
        num_bonds: Tensor | None = None,
    ) -> Tensor:
        r"""Compute the scalar weighted RoseTTAFold All-Atom training loss."""
        total, _ = rosettafoldaa_loss(
            output,
            input,
            target,
            coordinate_converter=coordinate_converter,
            all_atom_mask=all_atom_mask,
            lj_parameters=lj_parameters,
            lj_correction_parameters=lj_correction_parameters,
            num_bonds=num_bonds,
            weights=self.weights,
            backend=self.backend,
        )
        return total


__all__ = ["DEFAULT_LOSS_WEIGHTS", "RosettaFoldAALoss", "rosettafoldaa_loss"]
