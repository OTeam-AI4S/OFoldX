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

r"""Training objectives for MPNN Packer."""

from __future__ import annotations

import torch
import torch.distributions as distributions
from danling.tensors import NestedTensor
from torch import Tensor, nn

from ...data import residue_constants as rc
from ...data.tokenization import STANDARD_AMINO_ACID_TOKEN_IDS, STANDARD_AMINO_ACID_TOKENS, TOKENS
from ...functions.geometry import atom37_to_torsion_angles
from .model import AMINO_ACID_COMPONENT_IDS, MpnnPackerInput, MpnnPackerOutput, MpnnPackerStructureTarget

_UNKNOWN = len(AMINO_ACID_COMPONENT_IDS)
_STANDARD_ORDER = [rc.AMINO_ACID_ONE_LETTER_CODES.index(letter) for letter in STANDARD_AMINO_ACID_TOKENS]
_AMINO_ACID_ORDER = [*_STANDARD_ORDER, len(rc.AMINO_ACID_ONE_LETTER_CODES)]
_COMPONENT_IDS = (*AMINO_ACID_COMPONENT_IDS, "UNK")


def _build_packer_tables(device: torch.device) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    r"""Build residue-geometry lookup tables matching ``MpnnPackerModel``."""
    packer_residue = torch.full((len(TOKENS),), _UNKNOWN, dtype=torch.long, device=device)
    packer_residue[list(STANDARD_AMINO_ACID_TOKEN_IDS)] = torch.arange(_UNKNOWN, device=device)
    atom14_mask = torch.tensor(rc.AMINO_ACID_ATOM14_MASK[_AMINO_ACID_ORDER], dtype=torch.bool, device=device)
    atom14_to_atom37 = torch.tensor(
        [[rc.atom_order[name] if name else 0 for name in rc.AMINO_ACID_ATOM14_NAMES[cid]] for cid in _COMPONENT_IDS],
        dtype=torch.long,
        device=device,
    )
    chi_atom_indices = torch.tensor(rc.AMINO_ACID_CHI_ATOM_INDICES[_AMINO_ACID_ORDER], dtype=torch.long, device=device)
    chi_angles_mask = torch.tensor(
        [*[rc.chi_angles_mask[idx] for idx in _STANDARD_ORDER], [False, False, False, False]],
        dtype=torch.bool,
        device=device,
    )
    chi_pi_periodic = torch.tensor(
        [*[rc.chi_pi_periodic[idx] for idx in _STANDARD_ORDER], [False, False, False, False]],
        dtype=torch.bool,
        device=device,
    )
    return packer_residue, atom14_mask, atom14_to_atom37, chi_atom_indices, chi_angles_mask, chi_pi_periodic


def _atom14_to_atom37(
    atom14_coords: Tensor,
    atom14_mask: Tensor,
    aa_index: Tensor,
    table_atom14_mask: Tensor,
    table_atom14_to_atom37: Tensor,
) -> tuple[Tensor, Tensor]:
    r"""Scatter atom14 coordinates and masks onto atom37 layout."""
    exists14 = table_atom14_mask[aa_index]
    index37 = table_atom14_to_atom37[aa_index]
    valid14 = atom14_mask.bool() & exists14
    num_atom37 = len(rc.atom_types)
    atom37_coords = atom14_coords.new_zeros((*atom14_coords.shape[:-2], num_atom37, 3))
    atom37_mask = torch.zeros((*atom14_mask.shape[:-1], num_atom37), dtype=torch.bool, device=atom14_coords.device)
    atom37_coords.scatter_(
        -2,
        index37.unsqueeze(-1).expand_as(atom14_coords),
        torch.where(valid14.unsqueeze(-1), atom14_coords, torch.zeros_like(atom14_coords)),
    )
    atom37_mask.scatter_(-1, index37, valid14)
    return atom37_coords, atom37_mask


def _nll_dense(
    mean: Tensor,
    concentration: Tensor,
    mix_logits: Tensor,
    sequence_tokens: Tensor,
    residue_mask: Tensor,
    pack_mask: Tensor,
    chi_mask: Tensor,
    target_atom14_coords: Tensor,
    target_atom14_mask: Tensor,
    tables: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor],
    *,
    backend: str,
) -> tuple[Tensor, Tensor]:
    r"""Return ``(loss_sum, count)`` of von Mises mixture chi-angle NLL for dense tensors."""
    packer_residue, atom14_exists_tbl, atom14_to_atom37_tbl, chi_idx_tbl, chi_mask_tbl, chi_pi_tbl = tables
    res_mask = residue_mask.bool()
    tokens = torch.where(res_mask, sequence_tokens.long(), 0)
    aa_index = packer_residue[tokens]
    with torch.autocast(device_type=mean.device.type, enabled=False):
        mean_f = mean.float()
        conc_f = concentration.float().clamp_min(1e-6)
        logits_f = mix_logits.float()
        coords_f = target_atom14_coords.float()
        atom37_coords, atom37_mask = _atom14_to_atom37(
            coords_f,
            target_atom14_mask,
            aa_index,
            atom14_exists_tbl,
            atom14_to_atom37_tbl,
        )
        torsion_sin_cos, alt_torsion_sin_cos, torsion_mask = atom37_to_torsion_angles(
            atom37_coords,
            atom37_mask,
            chi_atom_indices=chi_idx_tbl[aa_index],
            chi_angles_mask=chi_mask_tbl[aa_index],
            chi_pi_periodic=chi_pi_tbl[aa_index],
            backend=backend,
        )
        chi_sc = torsion_sin_cos[..., 3:, :]
        alt_chi_sc = alt_torsion_sin_cos[..., 3:, :]
        chi_angles = torch.atan2(chi_sc[..., 0], chi_sc[..., 1]).detach()
        alt_chi_angles = torch.atan2(alt_chi_sc[..., 0], alt_chi_sc[..., 1]).detach()
        dist = distributions.MixtureSameFamily(
            distributions.Categorical(logits=logits_f),
            distributions.VonMises(mean_f, conc_f),
        )
        log_prob = dist.log_prob(chi_angles)
        alt_log_prob = dist.log_prob(alt_chi_angles)
        pi_periodic = chi_pi_tbl[aa_index]
        # Match OpenFold/LigandMPNN symmetry handling: min(-log_p, -log_p_alt) == -max(log_p, log_p_alt).
        scored_log_prob = torch.where(pi_periodic, torch.maximum(log_prob, alt_log_prob), log_prob)
        valid = torsion_mask[..., 3:] & chi_mask.bool() & pack_mask.bool().unsqueeze(-1) & res_mask.unsqueeze(-1)
        valid = valid & torch.isfinite(scored_log_prob)
        nll = (-scored_log_prob).masked_fill(~valid, 0.0)
        count = valid.sum()
        if count == 0:
            return mean_f.sum() * 0.0, count
        return nll.sum(), count


def mpnn_packer_loss(
    output: MpnnPackerOutput,
    input: MpnnPackerInput,
    target: MpnnPackerStructureTarget,
    *,
    tables: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor] | None = None,
    backend: str = "auto",
) -> Tensor:
    r"""
    Compute the negative log-likelihood of ground-truth side-chain torsions.

    Computes $(\chi_1, \chi_2, \chi_3, \chi_4)$ from ``target.atom14_coordinates``
    and ``target.atom14_mask`` via ``ofoldx.functions.geometry.atom37_to_torsion_angles``
    and scores them under the predicted von Mises mixture, accounting for
    $\pi$-periodic symmetric side-chain angles by taking the minimum NLL between
    $\chi$ and $\chi + \pi$ (matching LigandMPNN / OpenFold).
    """
    device = output.mean.device
    if tables is None:
        tables = _build_packer_tables(device)
    nested = isinstance(output.mean, NestedTensor) or isinstance(target.atom14_coordinates, NestedTensor)
    if nested:
        total_loss = output.mean.values().new_zeros((), dtype=torch.float32)
        total_count = torch.zeros((), dtype=torch.long, device=device)
        for idx in range(output.mean.shape[0]):
            loss_i, count_i = _nll_dense(
                output.mean[idx].unsqueeze(0),
                output.concentration[idx].unsqueeze(0),
                output.mix_logits[idx].unsqueeze(0),
                input.sequence_tokens[idx].unsqueeze(0),
                input.residue_mask[idx].unsqueeze(0),
                input.pack_mask[idx].unsqueeze(0),
                input.chi_mask[idx].unsqueeze(0),
                target.atom14_coordinates[idx].unsqueeze(0),
                target.atom14_mask[idx].unsqueeze(0),
                tables,
                backend=backend,
            )
            total_loss = total_loss + loss_i
            total_count = total_count + count_i
        if total_count == 0:
            return total_loss.to(output.mean.dtype)
        return (total_loss / total_count).to(output.mean.dtype)

    total_loss, total_count = _nll_dense(
        output.mean,
        output.concentration,
        output.mix_logits,
        input.sequence_tokens,
        input.residue_mask,
        input.pack_mask,
        input.chi_mask,
        target.atom14_coordinates,
        target.atom14_mask,
        tables,
        backend=backend,
    )
    if total_count == 0:
        return total_loss.to(output.mean.dtype)
    return (total_loss / total_count).to(output.mean.dtype)


class MpnnPackerLoss(nn.Module):
    r"""
    Von Mises mixture negative log-likelihood for side-chain chi angles.

    Accounts for $\pi$-periodic symmetric side-chain torsions (ASP, GLU, PHE, TYR).
    """

    packer_residue: Tensor
    amino_acid_atom14_mask: Tensor
    amino_acid_atom14_to_atom37: Tensor
    amino_acid_chi_atom_indices: Tensor
    amino_acid_chi_angles_mask: Tensor
    amino_acid_chi_pi_periodic: Tensor

    def __init__(self, *, backend: str = "auto") -> None:
        super().__init__()
        self.backend = backend
        tables = _build_packer_tables(torch.device("cpu"))
        self.register_buffer("packer_residue", tables[0], persistent=False)
        self.register_buffer("amino_acid_atom14_mask", tables[1], persistent=False)
        self.register_buffer("amino_acid_atom14_to_atom37", tables[2], persistent=False)
        self.register_buffer("amino_acid_chi_atom_indices", tables[3], persistent=False)
        self.register_buffer("amino_acid_chi_angles_mask", tables[4], persistent=False)
        self.register_buffer("amino_acid_chi_pi_periodic", tables[5], persistent=False)

    def forward(
        self,
        output: MpnnPackerOutput,
        input: MpnnPackerInput,
        target: MpnnPackerStructureTarget,
    ) -> Tensor:
        r"""Evaluate the mean side-chain chi-angle negative log-likelihood."""
        tables = (
            self.packer_residue,
            self.amino_acid_atom14_mask,
            self.amino_acid_atom14_to_atom37,
            self.amino_acid_chi_atom_indices,
            self.amino_acid_chi_angles_mask,
            self.amino_acid_chi_pi_periodic,
        )
        return mpnn_packer_loss(output, input, target, tables=tables, backend=self.backend)
