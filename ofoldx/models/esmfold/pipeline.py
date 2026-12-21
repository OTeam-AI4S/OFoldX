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

r"""Pipelines for ESMFold v1."""

from __future__ import annotations

from collections.abc import Sequence
from os import PathLike

import numpy as np
import torch

from ...chemistry.construction import PolymerSequence
from ...chemistry.definitions import ComponentLibrary
from ...data import residue_constants
from ...data.molecular import AtomSite, ComponentRef
from ...data.structure import Structure
from ...data.validation import pointer_to_index
from ...errors import RequestRef, fail
from ...pipelines import FoldPipeline, ModelPipeline, resolve_generator
from ...pipelines.input import resolve_polymer_input
from ...results import FoldPrediction, FoldResult, Metric, PairMetric, Score, floating_numpy
from ..preparation import PreparedInput, decode_coordinates
from .model import EsmFoldInput, EsmFoldModel, EsmFoldOutput
from .processor import EsmFoldProcessor

_FoldInput = Structure | PolymerSequence | Sequence[PolymerSequence] | str | PathLike[str]


class EsmFoldPipeline(ModelPipeline[EsmFoldModel, EsmFoldProcessor], FoldPipeline):
    r"""
    Protein structure prediction pipeline for ESMFold v1.

    Notes:
        Preparation accepts protein polymer chains. Multiple chains are joined by the configured
        chain linker and separated by residue-index offsets. The model output is deterministic, so
        no sampling controls are exposed.
    """

    model_architecture = "esmfold"

    def prepare(
        self,
        structure: _FoldInput,
        *,
        library: ComponentLibrary | None = None,
        masking_pattern: torch.Tensor | np.ndarray | None = None,
        generator: torch.Generator | None = None,
    ) -> PreparedInput[EsmFoldInput]:
        r"""
        Prepare one protein target for ESMFold v1.

        Args:
            structure: Target structure, protein polymer sequence, sequences, inline sequence or
                path (``resolve_polymer_input``).
            library: Component definitions used to build structures from sequences.
            masking_pattern: Optional binary mask selecting language-model positions to replace
                with ``<mask>``. It may cover the original target tokens or the expanded
                linker-inclusive token axis.
            generator: Retained for the shared pipeline interface; ESMFold v1 consumes no
                reference conformers.

        Returns:
            The prepared model input and its target correspondence.
        """
        resolved = resolve_polymer_input(structure, library=library)
        return self.processor.prepare_input(
            resolved,
            masking_pattern=masking_pattern,
            generator=generator,
        )

    @torch.inference_mode()
    def forward(
        self,
        prepared: PreparedInput[EsmFoldInput],
        *,
        masking_pattern: torch.Tensor | None = None,
        num_recycles: int | None = None,
    ) -> EsmFoldOutput:
        r"""
        Predict ESMFold outputs for the prepared input.

        Args:
            prepared: Prepared input returned by :meth:`prepare`.
            masking_pattern: Optional binary mask overriding ``prepared.features.masking_pattern``.
            num_recycles: Number of recycling iterations. ``None`` uses the configured default.

        Returns:
            Raw model output.
        """
        return self.model.sample(
            prepared.features,
            masking_pattern=masking_pattern,
            num_recycles=num_recycles,
        )

    def postprocess(self, prepared: PreparedInput[EsmFoldInput], output: EsmFoldOutput) -> FoldResult:
        r"""
        Decode the predicted protein structure and confidence maps.

        Args:
            prepared: Prepared input whose slot correspondence maps predicted atoms to the target.
            output: Raw model output.

        Returns:
            One prediction containing the decoded structure, mean pLDDT score, pTM score,
            per-residue and per-atom pLDDT, predicted aligned error, and distogram probabilities.
        """
        if output.coordinates.shape[0] != 1:
            fail(
                "value_invalid",
                RequestRef("output", str(tuple(output.coordinates.shape))),
                expected_batch=1,
            )
        structure = _decode_structure(prepared, output)
        token_axis = _token_axis(prepared)
        atom_axis = _atom_axis(prepared)
        real = _real_tokens(prepared)
        plddt = output.plddt
        real = real.to(plddt.device)
        plddt_all = plddt[0].detach()
        exists_all = output.final_atom_mask[0].detach().to(dtype=plddt_all.dtype)
        plddt_values = floating_numpy(_residue_plddt(plddt_all[real], exists_all[real]))
        mean_plddt = float((plddt_all[real] * exists_all[real]).sum() / exists_all[real].sum().clamp(min=1.0))
        atom_plddt = _slot_plddt(prepared, plddt_all, exists_all)
        pae = output.pae[0].detach()[real][:, real]
        distogram = torch.softmax(output.distogram_logits[0].detach()[real][:, real], dim=-1)
        ptm = float(output.ptm.reshape(-1)[0].detach())
        prediction = FoldPrediction(
            structure,
            {
                "mean_plddt": Score(mean_plddt, preferred="higher"),
                "ptm": Score(ptm, preferred="higher"),
            },
            {
                "plddt": Metric(values=plddt_values, axis=token_axis),
                "plddt_per_atom": Metric(values=atom_plddt, axis=atom_axis),
            },
            {
                "pae": PairMetric(
                    values=floating_numpy(pae),
                    row_axis=token_axis,
                    column_axis=token_axis,
                    unit="angstrom",
                ),
                "distogram": PairMetric(
                    values=floating_numpy(distogram),
                    row_axis=token_axis,
                    column_axis=token_axis,
                ),
            },
        )
        return FoldResult(predictions=(prediction,))

    def fold(
        self,
        structure: _FoldInput,
        *,
        library: ComponentLibrary | None = None,
        masking_pattern: torch.Tensor | np.ndarray | None = None,
        num_recycles: int | None = None,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> FoldResult:
        r"""
        Predict the structure of one protein target with ESMFold v1.

        Args:
            structure: Target structure, protein polymer sequence, sequences, inline sequence or
                path (``resolve_polymer_input``).
            library: Component definitions used to build structures from sequences.
            masking_pattern: Optional binary mask selecting language-model positions to replace
                with ``<mask>``.
            num_recycles: Number of recycling iterations. ``None`` uses the configured default.
            seed: Optional seed retained for the shared pipeline interface, mutually exclusive
                with ``generator``. Prediction itself is deterministic and consumes no reference
                conformers.
            generator: Optional generator retained for the shared pipeline interface, mutually
                exclusive with ``seed``.

        Returns:
            The decoded prediction on the target in a new coordinate frame. Unpredicted atoms have
            unavailable coordinates. pLDDT is on the ``0--100`` scale; PAE and distogram maps follow
            the valid protein residue token axis.
        """
        torch_generator = resolve_generator(device=self.processor.device, seed=seed, generator=generator)
        prepared = self.prepare(
            structure,
            library=library,
            masking_pattern=masking_pattern,
            generator=torch_generator,
        )
        output = self.forward(prepared, num_recycles=num_recycles)
        return self.postprocess(prepared, output)


def _real_tokens(prepared: PreparedInput[EsmFoldInput]) -> torch.Tensor:
    r"""Return expanded-model token indices that correspond to structural residues."""
    layout = prepared.context.slots.layout
    return torch.from_numpy(np.flatnonzero(layout.token_component >= 0))


def _token_axis(prepared: PreparedInput[EsmFoldInput]) -> tuple[ComponentRef, ...]:
    r"""Return the axis of residue metrics: one component reference per real protein token."""
    system = prepared.context.structure.system
    layout = prepared.context.slots.layout
    components = layout.token_component[layout.token_component >= 0]
    return tuple(system.component_refs(components))


def _atom_axis(prepared: PreparedInput[EsmFoldInput]) -> tuple[AtomSite, ...]:
    r"""Return the prepared atom (slot) axis."""
    system = prepared.context.structure.system
    atoms = prepared.context.slots.atom
    refs = system.component_refs(pointer_to_index(system.component_atom_ptr)[atoms])
    names = system.text("atom", system.atom_symbol[atoms]).tolist()
    return tuple(AtomSite(ref.instance, ref.component, name) for ref, name in zip(refs, names))


def _residue_plddt(plddt: torch.Tensor, exists: torch.Tensor) -> torch.Tensor:
    r"""Average per-atom pLDDT over the existing atoms of each residue."""
    return (plddt * exists).sum(dim=-1) / exists.sum(dim=-1).clamp(min=1.0)


def _slot_plddt(
    prepared: PreparedInput[EsmFoldInput],
    plddt: torch.Tensor,
    exists: torch.Tensor,
) -> np.ndarray:
    r"""Project existing per-residue atom37 pLDDT values onto the prepared atom slots."""
    slots = prepared.context.slots
    system = prepared.context.structure.system
    atom_names = system.reference_atom_names()
    plddt_np = floating_numpy(plddt)
    exists_np = exists.detach().cpu().numpy() > 0
    values = np.full(len(slots.atom), np.nan, dtype=plddt_np.dtype)
    for slot, (atom, token) in enumerate(zip(slots.atom.tolist(), slots.token.tolist())):
        if atom < 0 or token < 0:
            continue
        name = str(atom_names[atom]).strip()
        index = residue_constants.atom_order.get(name)
        if index is None or not exists_np[token, index]:
            continue
        values[slot] = plddt_np[token, index]
    return values


def _decode_structure(prepared: PreparedInput[EsmFoldInput], output: EsmFoldOutput) -> Structure:
    r"""Map final atom14 coordinates onto the prepared atom slots and decode them."""
    layout = prepared.context.slots.layout
    slots = prepared.context.slots
    system = prepared.context.structure.system
    coordinates = output.coordinates[0].detach().to(device="cpu", dtype=torch.float64).numpy()
    atom14_exists = output.final_atom14_mask[0].detach().cpu().numpy() > 0.0
    atom14_to_atom37 = output.atom14_to_atom37[0].detach().cpu().numpy()
    atom_names = system.reference_atom_names()
    slot_coordinates = np.zeros((len(slots.atom), 3), dtype=np.float64)
    slot_valid = np.zeros(len(slots.atom), dtype=bool)
    for slot, (atom, token) in enumerate(zip(slots.atom.tolist(), slots.token.tolist())):
        if atom < 0 or token < 0 or token >= len(layout.token_component):
            continue
        name = str(atom_names[atom]).strip()
        atom37_index = residue_constants.atom_order.get(name)
        if atom37_index is None:
            continue
        candidates = np.flatnonzero(atom14_to_atom37[token] == atom37_index)
        for index in candidates.tolist():
            atom_coordinates = coordinates[token, index]
            if atom14_exists[token, index] and np.isfinite(atom_coordinates).all():
                slot_coordinates[slot] = atom_coordinates
                slot_valid[slot] = True
                break
    structure, _ = decode_coordinates(prepared, slot_coordinates, valid=slot_valid)
    return structure
