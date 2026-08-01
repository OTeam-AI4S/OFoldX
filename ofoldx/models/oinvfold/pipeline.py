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

r"""Pipelines for OInvFold."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar, Literal

import numpy as np
import torch
from numpy.typing import NDArray

from ...chemistry.definitions import ComponentLibrary, configured_library
from ...data.molecular import ComponentRef
from ...data.structure import Structure
from ...errors import RequestRef, fail
from ...pipelines import DesignPipeline, ModelPipeline, resolve_generator
from ...results import DesignCandidate, DesignResult, Score, floating_numpy
from ..design import DesignRecord, PositionSelection, produce_design
from ..preparation import PreparedInput
from .model import (
    OInvFoldLigandInput,
    OInvFoldLigandModel,
    OInvFoldOutput,
    OInvFoldPolymerInput,
    OInvFoldPolymerModel,
)
from .processor import OINVFOLD_DESIGN_CLASSES, OInvFoldLigandProcessor, OInvFoldPolymerProcessor


class OInvFoldPolymerPipeline(ModelPipeline[OInvFoldPolymerModel, OInvFoldPolymerProcessor], DesignPipeline):
    r"""
    Polymer inverse-folding pipeline for OInvFold.

    Each candidate decodes canonical classes on the prepared backbone rows by
    greedy or beam decoding over the modality's classes. The design producer
    builds each candidate's final target once.
    """

    model_architecture = "oinvfold"

    def prepare(
        self,
        structure: Structure,
        *,
        design: PositionSelection = PositionSelection(),
        filter_by_occupancy: bool = True,
    ) -> PreparedInput[OInvFoldPolymerInput]:
        r"""
        Prepare one polymer structure for OInvFold.

        Args:
            structure: Target structure with observed backbone coordinates.
            design: Positions to design. Defaults to every eligible residue.
            filter_by_occupancy: Whether atoms with known occupancy at or below zero are treated as unobserved.

        Returns:
            The prepared model input and its canonical correspondence.

        Notes:
            Preparation selects one polymer instance. The selected modality determines the observed atoms required for
            the backbone.
        """
        return self.processor.prepare_input(structure, design=design, filter_by_occupancy=filter_by_occupancy)

    @torch.no_grad()
    def forward(self, prepared: PreparedInput[OInvFoldPolymerInput]) -> OInvFoldOutput:
        r"""Return raw model outputs for the prepared input."""
        return self.model(prepared.features)

    def postprocess(
        self,
        prepared: PreparedInput[OInvFoldPolymerInput],
        output: OInvFoldOutput,
        *,
        num_beams: int = 1,
        use_beam: bool = False,
        probability_temperature: float = 1.0,
        library: ComponentLibrary | None = None,
    ) -> OInvFoldPolymerResult:
        r"""
        Decode candidates from raw polymer logits.

        Returns:
            Candidates with their logits, log probabilities, and probability view.

        Notes:
            A decoded class representing the source occurrence retains that occurrence: MSE predicted as M stays MSE.
            Other designed positions are replaced by the class's standard component with backbone guide coordinates
            retained.
            The loss refuses scored classes outside the predicted vocabulary.

            Greedy decoding returns one candidate. Beam decoding uses ``num_beams`` as a width and returns only
            supported candidates; excluded classes do not pad the beam. Selection uses unscaled logits and raw log
            probabilities. ``probability_temperature`` changes the returned probability view only. Candidate scores
            include total and mean raw log probabilities; raw results retain logits, log probabilities, and the
            temperature-view probabilities.
        """
        _require_temperature(probability_temperature)
        input = prepared.features
        log_probabilities = output.log_probabilities
        rows = torch.nonzero(input.design_mask, as_tuple=False).flatten()
        sequences = _decode_token_sequences(
            log_probabilities[rows],
            OINVFOLD_DESIGN_CLASSES[self.processor.config.modality],
            num_beams=num_beams,
            use_beam=use_beam,
        )
        system = prepared.context.structure.system
        positions = input.component_index[rows].cpu().numpy()
        scope = frozenset(system.component_refs(positions))
        library = configured_library() if library is None else library
        candidates, records = [], []
        for tokens in sequences:
            selected = log_probabilities[rows, torch.tensor(tokens, device=rows.device)]
            target, record = produce_design(
                prepared,
                np.array(tokens, dtype=np.int64),
                positions=positions,
                table=self.processor.layout,
                library=library,
            )
            scores = {
                "total_log_probability": Score(float(selected.sum()), "nat", "higher", scope),
                "mean_log_probability": Score(float(selected.mean()), "nat/residue", "higher", scope),
            }
            candidates.append(DesignCandidate(target, scores))
            records.append(record)
        return OInvFoldPolymerResult(
            candidates=tuple(candidates),
            components=system.component_refs(input.component_index.cpu().numpy()),
            design_mask=input.design_mask.cpu().numpy(),
            logits=floating_numpy(output.logits),
            log_probabilities=floating_numpy(log_probabilities),
            probabilities=floating_numpy(torch.softmax(output.logits / probability_temperature, dim=-1)),
            records=tuple(records),
        )

    def design(
        self,
        structure: Structure,
        *,
        design: PositionSelection = PositionSelection(),
        num_beams: int = 1,
        use_beam: bool = False,
        probability_temperature: float = 1.0,
        filter_by_occupancy: bool = True,
        library: ComponentLibrary | None = None,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> OInvFoldPolymerResult:
        r"""
        Design polymer sequences for one structure.

        ``probability_temperature`` changes only the returned probability view; greedy and beam candidates are
        selected from the unscaled log probabilities. Greedy decoding returns one candidate; ``num_beams`` is the beam
        width only when ``use_beam`` is true. Definitions come from ``library`` (default the configured one).
        """
        resolve_generator(device=self.processor.device, seed=seed, generator=generator)
        prepared = self.prepare(structure, design=design, filter_by_occupancy=filter_by_occupancy)
        return self.postprocess(
            prepared,
            self.forward(prepared),
            num_beams=num_beams,
            use_beam=use_beam,
            probability_temperature=probability_temperature,
            library=library,
        )


class OInvFoldLigandPipeline(ModelPipeline[OInvFoldLigandModel, OInvFoldLigandProcessor], DesignPipeline):
    r"""
    Ligand element-assignment pipeline for OInvFold.

    Candidates retain the provisional slot identifiers, coordinates, and element
    assignments. Bond topology remains unresolved.
    """

    model_architecture = "oinvfold_ligand"

    def prepare(
        self,
        structure: Structure | torch.Tensor | NDArray,
        *,
        instance: str | None = None,
        slot_ids: Sequence[str] | None = None,
        context: Structure | None = None,
        slot_logit_bias: torch.Tensor | NDArray | None = None,
        filter_by_occupancy: bool = True,
    ) -> PreparedInput[OInvFoldLigandInput] | OInvFoldLigandInput:
        r"""
        Prepare one ligand instance of a structure or ordered provisional coordinates for element assignment.

        Args:
            structure: Either a canonical ``Structure`` holding a ligand instance, or provisional atom coordinates
                in slot order.
            instance: The ligand instance when ``structure`` is a ``Structure``; may be omitted when exactly one
                non-polymer instance exists.
            slot_ids: Stable caller-owned identifiers in coordinate order when ``structure`` holds provisional
                coordinates.
            context: Optional canonical context retained with provisional-coordinate inputs.
            slot_logit_bias: Optional additive element-logit bias aligned to slots.
            filter_by_occupancy: Whether atoms with known occupancy at or below zero are treated as unobserved.

        Returns:
            The prepared model input for the ligand atoms.

        Notes:
            The coordinate frame requires noncoincident, noncollinear points. Element assignments leave bonds, formal
            charge, and canonical component identity unresolved.
        """
        return self.processor.prepare_input(
            structure,
            instance=instance,
            slot_ids=slot_ids,
            context=context,
            slot_logit_bias=slot_logit_bias,
            filter_by_occupancy=filter_by_occupancy,
        )

    @torch.no_grad()
    def forward(self, prepared: PreparedInput[OInvFoldLigandInput] | OInvFoldLigandInput) -> OInvFoldOutput:
        r"""Return raw model outputs for the prepared input."""
        features = prepared.features if isinstance(prepared, PreparedInput) else prepared
        return self.model(features)

    def postprocess(
        self,
        prepared: PreparedInput[OInvFoldLigandInput] | OInvFoldLigandInput,
        output: OInvFoldOutput,
        *,
        num_beams: int = 1,
        use_beam: bool = False,
        probability_temperature: float = 1.0,
    ) -> OInvFoldLigandResult:
        r"""
        Decode candidates from raw ligand element logits.

        Returns:
            Candidates with their logits, log probabilities, and probability view.

        Notes:
            Greedy decoding returns one candidate. Beam decoding uses ``num_beams`` as a width and returns only
            supported candidates; excluded classes do not pad the beam. Selection uses unscaled logits and raw log
            probabilities. ``probability_temperature`` changes the returned probability view only. Candidate scores
            include total and mean raw log probabilities; raw results retain logits, log probabilities, and the
            temperature-view probabilities.
        """
        _require_temperature(probability_temperature)
        features = prepared.features if isinstance(prepared, PreparedInput) else prepared
        log_probabilities = output.log_probabilities
        element_labels = self.model.config.element_labels
        token_sequences = _decode_token_sequences(
            log_probabilities,
            tuple(index for index, label in enumerate(element_labels) if label not in ("UNK", "*")),
            num_beams=num_beams,
            use_beam=use_beam,
        )
        probability_view = torch.softmax(output.logits / probability_temperature, dim=-1)
        candidates = tuple(
            _ligand_candidate(features, log_probabilities, probability_view, tokens, element_labels)
            for tokens in token_sequences
        )
        return OInvFoldLigandResult(
            context=features.context,
            slot_ids=features.slot_ids,
            coordinates=floating_numpy(features.coordinates),
            logits=floating_numpy(output.logits),
            log_probabilities=floating_numpy(log_probabilities),
            probabilities=floating_numpy(probability_view),
            candidates=candidates,
        )

    def design(
        self,
        structure: Structure | torch.Tensor | NDArray,
        *,
        instance: str | None = None,
        slot_ids: Sequence[str] | None = None,
        context: Structure | None = None,
        slot_logit_bias: torch.Tensor | NDArray | None = None,
        num_beams: int = 1,
        use_beam: bool = False,
        probability_temperature: float = 1.0,
        filter_by_occupancy: bool = True,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> OInvFoldLigandResult:
        r"""
        Assign element categories to a ligand instance of a structure or ordered provisional atom coordinates.

        Returns:
            Candidate element assignments with their provisional coordinates and unresolved bond topology.
        """
        resolve_generator(device=self.processor.device, seed=seed, generator=generator)
        prepared = self.prepare(
            structure,
            instance=instance,
            slot_ids=slot_ids,
            context=context,
            slot_logit_bias=slot_logit_bias,
            filter_by_occupancy=filter_by_occupancy,
        )
        output = self.forward(prepared)
        return self.postprocess(
            prepared,
            output,
            num_beams=num_beams,
            use_beam=use_beam,
            probability_temperature=probability_temperature,
        )


def _require_temperature(temperature: float) -> None:
    r"""Require a finite positive probability temperature."""
    if not math.isfinite(temperature) or temperature <= 0:
        fail("value_invalid", RequestRef("probability_temperature", str(temperature)))


def _decode_token_sequences(
    log_probabilities: torch.Tensor,
    allowed: tuple[int, ...],
    *,
    num_beams: int,
    use_beam: bool,
) -> tuple[tuple[int, ...], ...]:
    r"""Decode greedy or beam-ranked token sequences over the allowed classes."""
    allowed_tensor = torch.tensor(
        allowed,
        dtype=torch.long,
        device=log_probabilities.device,
    )
    allowed_values = log_probabilities[:, allowed_tensor]
    if not bool(torch.isfinite(allowed_values).any(dim=-1).all()):
        fail("value_invalid", RequestRef("output", "a decoded row without a finite allowed class"))
    if not use_beam:
        relative = allowed_values.argmax(dim=-1)
        return (tuple(allowed_tensor[relative].tolist()),)

    if num_beams <= 0:
        fail("value_invalid", RequestRef("num_beams", str(num_beams)))
    beams: list[tuple[tuple[int, ...], float]] = [((), 0.0)]
    host_log_probabilities = log_probabilities.detach().cpu()
    for row in host_log_probabilities:
        candidates = [
            (tokens + (token,), score + float(row[token]))
            for tokens, score in beams
            for token in allowed
            if bool(torch.isfinite(row[token]))
        ]
        candidates.sort(key=lambda candidate: candidate[1], reverse=True)
        beams = candidates[:num_beams]
    return tuple(tokens for tokens, _ in beams)


def _ligand_candidate(
    input: OInvFoldLigandInput,
    log_probabilities: torch.Tensor,
    probability_view: torch.Tensor,
    tokens: tuple[int, ...],
    element_labels: Sequence[str],
) -> OInvFoldLigandCandidate:
    r"""Assemble one scored ligand element-assignment candidate."""
    indices = torch.tensor(tokens, dtype=torch.long, device=log_probabilities.device)
    rows = torch.arange(indices.shape[0], device=indices.device)
    selected_log_probabilities = log_probabilities[rows, indices]
    selected_probabilities = probability_view[rows, indices]
    return OInvFoldLigandCandidate(
        context=input.context,
        slot_ids=input.slot_ids,
        coordinates=floating_numpy(input.coordinates),
        elements=tuple(element_labels[index] for index in tokens),
        per_atom_probabilities=floating_numpy(selected_probabilities),
        total_log_probability=float(selected_log_probabilities.sum()),
        mean_log_probability=float(selected_log_probabilities.mean()),
    )


@dataclass(eq=False)
class OInvFoldPolymerResult(DesignResult):
    r"""
    Raw per-row predictions over the 72 canonical classes and the candidates in rank order, each with its design record.

    Attributes:
        components: The component of each row.
        design_mask: Whether each row is designed.
        logits: Raw logits (``-inf`` outside the released output columns).
        log_probabilities: Raw log probabilities.
        probabilities: The temperature view of the probabilities.
        records: Per candidate, what ``produce_design`` did.
    """

    ranking_score_names: ClassVar[tuple[str, ...]] = ("total_log_probability",)

    components: tuple[ComponentRef, ...]
    design_mask: NDArray[np.bool_]
    logits: NDArray
    log_probabilities: NDArray
    probabilities: NDArray
    records: tuple[DesignRecord, ...] = ()

    @property
    def best(self) -> DesignCandidate:
        r"""Return the highest-ranked greedy or beam candidate."""
        return self.candidates[0]


@dataclass(eq=False)
class OInvFoldLigandCandidate:
    r"""
    One atom-element assignment without fabricated molecular connectivity.

    Attributes:
        context: Optional canonical context retained from the input.
        slot_ids: Ordered caller-owned provisional atom identifiers.
        coordinates: Coordinates aligned with ``slot_ids``.
        elements: Predicted element-category labels aligned with ``slot_ids``.
        per_atom_probabilities: Temperature-view probabilities of the selected labels.
        total_log_probability: Sum of raw per-atom log probabilities.
        mean_log_probability: Mean raw per-atom log probability.
        bond_state: Explicitly unresolved bond topology.
    """

    context: Structure | None
    slot_ids: tuple[str, ...]
    coordinates: NDArray
    elements: tuple[str, ...]
    per_atom_probabilities: NDArray
    total_log_probability: float
    mean_log_probability: float
    bond_state: Literal["unresolved"] = "unresolved"

    @property
    def scores(self) -> dict[str, Score]:
        r"""Return element-assignment log probabilities in the shared score vocabulary."""
        return {
            "total_log_probability": Score(self.total_log_probability, unit="nat", preferred="higher"),
            "mean_log_probability": Score(
                self.mean_log_probability,
                unit="nat/atom",
                preferred="higher",
            ),
        }


@dataclass(eq=False)
class OInvFoldLigandResult:
    r"""Raw atom predictions and generation-ordered element assignments."""

    context: Structure | None
    slot_ids: tuple[str, ...]
    coordinates: NDArray
    logits: NDArray
    log_probabilities: NDArray
    probabilities: NDArray
    candidates: tuple[OInvFoldLigandCandidate, ...]

    @property
    def best(self) -> OInvFoldLigandCandidate:
        r"""Return the highest-ranked greedy or beam candidate."""
        return self.candidates[0]
