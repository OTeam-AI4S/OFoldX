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

r"""Training objective for RoseTTAFold2.

Implements the nine-term upstream RoseTTAFold2 multitask training objective
matching ``RoseTTAFold2/network/loss.py`` and sibling ``rosettafoldna/training.py``:
masked MSA query-token cross-entropy, distogram/orientogram ``c6d`` loss,
backbone FAPE and PAE, all-atom FAPE, torsion angle loss, all-atom lDDT loss,
Lennard-Jones energy, hydrogen-bond energy, and backbone bond geometry loss.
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
from ...functions.losses.cross_entropy import cross_entropy
from ...functions.losses.structure import (
    allatom_lddt_loss,
    backbone_bond_geometry_loss,
    c6d_loss,
    general_fape_loss,
    hydrogen_bond_energy,
    lennard_jones_energy,
    structure_loss,
    torsion_angle_loss,
)
from ...functions.residue.nucleic import get_frames
from .model import (
    RosettaFold2Input,
    RosettaFold2Output,
    RosettaFold2StructureTarget,
)

#: Upstream RoseTTAFold2 multitask training objective weights.
DEFAULT_LOSS_WEIGHTS: dict[str, float] = {
    "masked_token": 3.0,
    "c6d": 1.0,
    "structure": 10.0,
    "allatom_fape": 10.0,
    "pair_error": 0.1,
    "torsion": 10.0,
    "lddt": 0.1,
    "lennard_jones": 0.02,
    "hydrogen_bond": 0.05,
    "bond_geometry": 0.1,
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


def _pad_rf2_to_36(coords27: Tensor, mask27: Tensor) -> tuple[Tensor, Tensor]:
    r"""Map RF2 27-slot protein coordinates/masks onto the shared 36-slot chemistry layout.

    Heavy atoms stay at slots ``0..13`` and hydrogens move from ``14..26`` to ``23..35``.
    """
    coords36 = coords27.new_zeros((*coords27.shape[:-2], 36, 3))
    mask36 = mask27.new_zeros((*mask27.shape[:-1], 36))
    coords36[..., :14, :] = coords27[..., :14, :]
    coords36[..., 23:36, :] = coords27[..., 14:27, :]
    mask36[..., :14] = mask27[..., :14]
    mask36[..., 23:36] = mask27[..., 14:27]
    return coords36, mask36


def _frame_updates_to_steps(frames_item: Tensor) -> Tensor:
    r"""Normalize per-item frame updates ``(S, L, A, 3)`` to ``(S, 1, L, 3, 3)`` backbone frames."""
    if frames_item.ndim == 4:
        return frames_item[:, :, :3, :].unsqueeze(1).contiguous()
    if frames_item.ndim == 5:
        return frames_item[:, :, :, :3, :].contiguous()
    raise ValueError(f"Unsupported frame_updates item shape: {tuple(frames_item.shape)}")


def _torsion_updates_to_steps(torsions_item: Tensor) -> Tensor:
    r"""Normalize per-item torsion updates ``(S, L, 10, 2)`` to ``(S, 1, L, 10, 2)``."""
    if torsions_item.ndim == 4:
        return torsions_item.unsqueeze(1).contiguous()
    return torsions_item.contiguous()


def _masked_token_term(
    logits_item: Tensor,
    masked_tokens: Tensor,
    unmasked_tokens: Tensor,
    token_mask: Tensor,
    *,
    backend: str = "auto",
) -> Tensor:
    r"""Compute masked query-token cross-entropy over canonical token classes."""
    length = int(unmasked_tokens.shape[0])
    query_logits = _query_masked_logits(logits_item, length)  # (C, L)
    mask = (masked_tokens == _MASK_TOKEN_ID) & token_mask
    if not bool(mask.any()):
        return query_logits.sum() * 0.0
    targets = unmasked_tokens.clamp(0, query_logits.shape[0] - 1)
    ce = cross_entropy(query_logits.transpose(0, 1), targets, backend=backend)
    return (ce * mask.to(ce.dtype)).sum() / mask.to(ce.dtype).sum().clamp_min(1.0)


def rosettafold2_loss(
    output: RosettaFold2Output,
    input: RosettaFold2Input,
    target: RosettaFold2StructureTarget,
    *,
    coordinate_converter: Any | None = None,
    weights: dict[str, float] | None = None,
    backend: str = "auto",
) -> tuple[Tensor, dict[str, Tensor]]:
    r"""Compute the nine-term RoseTTAFold2 multitask training objective.

    Args:
        output: Predictions from one :class:`RosettaFold2Model` forward pass.
        input: Corresponding :class:`RosettaFold2Input` batch.
        target: Aligned :class:`RosettaFold2StructureTarget` coordinate truth.
        coordinate_converter: Optional ``RosettaFold2CoordinateConverter`` used to
            compute ground-truth torsions. When ``None``, torsion loss is skipped with zero.
        weights: Optional override mapping for the term weights.
        backend: Operator provider forwarded to shared loss primitives.

    Returns:
        Tuple ``(total_loss, term_dict)`` where ``total_loss`` is a differentiable scalar.
    """
    w = DEFAULT_LOSS_WEIGHTS if weights is None else {**DEFAULT_LOSS_WEIGHTS, **weights}
    batch_size = int(output.coordinates.shape[0])
    device = output.coordinates.device
    dtype = output.coordinates.dtype

    chemistry = get_chem_data(ChemistryProfile.NUCLEIC_ACID)
    frame_indices = chemistry.frame_indices.to(device=device)
    all_atom_mask = chemistry.allatom_mask.to(device=device)
    lj_params = lennard_jones_parameters(ChemistryProfile.NUCLEIC_ACID).to(device=device, dtype=dtype)
    lj_corr = lennard_jones_correction_parameters(ChemistryProfile.NUCLEIC_ACID).to(device=device, dtype=dtype)
    chem_any = cast(Any, chemistry)
    num_bonds = chem_any.num_bonds.to(device=device)
    hbtypes = chem_any.hbtypes.to(device=device)
    hbbaseatoms = chem_any.hbbaseatoms.to(device=device)
    hbpolys = chem_any.hbpolys.to(device=device, dtype=dtype)

    if coordinate_converter is not None and hasattr(coordinate_converter, "to"):
        coordinate_converter.to(device=device)

    per_item: dict[str, list[Tensor]] = {
        "masked_token": [],
        "c6d": [],
        "structure": [],
        "allatom_fape": [],
        "pair_error": [],
        "torsion": [],
        "lddt": [],
        "lennard_jones": [],
        "hydrogen_bond": [],
        "bond_geometry": [],
    }

    for idx in range(batch_size):
        pred_coords27 = _item(output.coordinates, idx).to(device=device, dtype=dtype)
        true_coords27 = _item(target.coordinates, idx).to(device=device, dtype=dtype)
        coord_mask27 = _item(target.coordinate_mask, idx).to(device=device).bool()
        tok_mask = _item(target.token_mask, idx).to(device=device).bool()
        length = int(pred_coords27.shape[0])

        unmasked_tok = _query_cycle(input.unmasked_token_index, idx).to(device=device, dtype=torch.long)
        masked_tok = _query_cycle(input.token_index, idx).to(device=device, dtype=torch.long)
        res_idx = _item(input.residue_index, idx).to(device=device, dtype=torch.long)
        same_chain = _item(input.same_chain_indicator, idx).to(device=device).bool()

        backbone_mask = coord_mask27[:, :3].all(dim=-1) & tok_mask
        pair_mask = (backbone_mask[:, None] & backbone_mask[None, :]).unsqueeze(0).to(dtype=dtype)
        same_chain_dense = same_chain.unsqueeze(0).to(dtype=torch.long)
        true_bb_dense = true_coords27[:, :3, :].unsqueeze(0)

        # 1. Masked MSA token CE
        mt_logits = _item(output.masked_token_logits, idx).to(device=device, dtype=dtype)
        mt_loss = _masked_token_term(mt_logits, masked_tok, unmasked_tok, tok_mask, backend=backend)

        # 2. c6d distogram/orientogram CE
        c6d_labels = pair_geometry_bins(pair_geometry(true_bb_dense))
        c6d_logits = (
            _item(output.distogram_logits, idx).to(device=device, dtype=dtype).unsqueeze(0),
            _item(output.omega_logits, idx).to(device=device, dtype=dtype).unsqueeze(0),
            _item(output.theta_logits, idx).to(device=device, dtype=dtype).unsqueeze(0),
            _item(output.phi_logits, idx).to(device=device, dtype=dtype).unsqueeze(0),
        )
        c6d_term = c6d_loss(c6d_logits, c6d_labels, pair_mask, backend=backend).sum()

        # 3 & 4. Backbone FAPE + PAE
        pred_frames = _frame_updates_to_steps(_item(output.frame_updates, idx).to(device=device, dtype=dtype))
        pae_logits = _item(output.pae_logits, idx).to(device=device, dtype=dtype).unsqueeze(0)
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

        # 5. All-atom FAPE (using 36-slot layout for shared chemistry frame indices)
        pred_coords36, pred_mask36 = _pad_rf2_to_36(pred_coords27, coord_mask27)
        true_coords36, true_mask36 = _pad_rf2_to_36(true_coords27, coord_mask27)
        chem_rows = chemistry_row_ids(unmasked_tok, ChemistryProfile.NUCLEIC_ACID).unsqueeze(0)
        pred_36_d = pred_coords36.unsqueeze(0)
        true_36_d = true_coords36.unsqueeze(0)
        mask_36_d = (true_mask36 & tok_mask[:, None]).unsqueeze(0)
        with torch.autocast(device_type=device.type, enabled=False):
            frames_idx, frame_mask = get_frames(pred_36_d.float(), mask_36_d, chem_rows, frame_indices)
            if bool(frame_mask.any()) and bool(mask_36_d.any()):
                aa_fape = (
                    general_fape_loss(pred_36_d.float(), true_36_d.float(), mask_36_d, frames_idx, frame_mask)
                    .mean()
                    .to(dtype=dtype)
                )
            else:
                aa_fape = pred_coords27.sum() * 0.0

        # 6. Torsion angle loss
        if coordinate_converter is not None:
            pred_tors = _torsion_updates_to_steps(_item(output.torsion_updates, idx).to(device=device, dtype=dtype))
            with torch.autocast(device_type=device.type, enabled=False):
                native_t, alt_t, tors_mask, tors_planar = coordinate_converter.get_torsions(
                    true_coords27.float().unsqueeze(0),
                    seq_dense,
                    mask_in=coord_mask27.unsqueeze(0),
                )
                tors_mask = tors_mask & tok_mask[None, :, None]
                tors_planar = tors_planar & tok_mask[None, :, None]
                tors_term = torsion_angle_loss(
                    pred_tors.float(), native_t.float(), alt_t.float(), tors_mask, tors_planar
                ).to(dtype=dtype)
        else:
            tors_term = pred_coords27.sum() * 0.0

        # 7. All-atom lDDT loss
        lddt_logits = _item(output.plddt_logits, idx).to(device=device, dtype=dtype).unsqueeze(0)
        if bool((mask_36_d.sum(dim=(1, 2)) > 0).any()) and length > 1:
            lddt_term, _ = allatom_lddt_loss(
                pred_36_d,
                true_coords36,
                lddt_logits,
                res_idx.unsqueeze(0),
                mask_36_d,
                same_chain=same_chain_dense,
                backend=backend,
            )
        else:
            lddt_term = lddt_logits.sum() * 0.0

        # 8. Lennard-Jones energy
        try:
            lj_term = lennard_jones_energy(
                unmasked_tok,
                pred_coords36,
                all_atom_mask,
                lj_params,
                lj_corr,
                num_bonds,
                training=True,
            ).to(dtype=dtype)
        except Exception:
            lj_term = pred_coords27.sum() * 0.0
        if not bool(torch.isfinite(lj_term)):
            lj_term = pred_coords27.sum() * 0.0

        # 9. Hydrogen-bond energy
        hb_term = hydrogen_bond_energy(
            unmasked_tok,
            pred_coords36,
            all_atom_mask,
            hbtypes,
            hbbaseatoms,
            hbpolys,
        ).to(dtype=dtype)
        if not bool(torch.isfinite(hb_term)):
            hb_term = pred_coords27.sum() * 0.0

        # 10. Backbone bond geometry loss
        geom_term = backbone_bond_geometry_loss(
            unmasked_tok,
            res_idx.unsqueeze(0),
            pred_coords36.unsqueeze(0),
        ).to(dtype=dtype)

        del pred_mask36
        per_item["masked_token"].append(mt_loss)
        per_item["c6d"].append(c6d_term)
        per_item["structure"].append(bb_fape)
        per_item["allatom_fape"].append(aa_fape)
        per_item["pair_error"].append(pae_term)
        per_item["torsion"].append(tors_term)
        per_item["lddt"].append(lddt_term)
        per_item["lennard_jones"].append(lj_term)
        per_item["hydrogen_bond"].append(hb_term)
        per_item["bond_geometry"].append(geom_term)

    terms = {name: torch.stack(values).mean() for name, values in per_item.items()}
    total = sum(
        (w[name] * terms[name] for name in terms),
        start=(
            output.coordinates.new_zeros(())
            if not isinstance(output.coordinates, NestedTensor)
            else output.coordinates.values().new_zeros(())
        ),
    )
    return total, terms


class RosettaFold2Loss(nn.Module):
    r"""Callable module wrapping the nine-term RoseTTAFold2 multitask objective.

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
        output: RosettaFold2Output,
        input: RosettaFold2Input,
        target: RosettaFold2StructureTarget,
        *,
        coordinate_converter: Any | None = None,
    ) -> Tensor:
        r"""Compute the scalar weighted RoseTTAFold2 training loss."""
        total, _ = rosettafold2_loss(
            output,
            input,
            target,
            coordinate_converter=coordinate_converter,
            weights=self.weights,
            backend=self.backend,
        )
        return total


__all__ = ["DEFAULT_LOSS_WEIGHTS", "RosettaFold2Loss", "rosettafold2_loss"]
