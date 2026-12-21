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

r"""Pipelines for RoseTTAFold2."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from os import PathLike
from typing import Any

import numpy as np
import torch
from danling.tensors import NestedTensor
from torch import Tensor

from ...chemistry.construction import PolymerSequence
from ...chemistry.definitions import ComponentLibrary
from ...data.molecular import AtomSite, ComponentRef, MonomerType
from ...data.structure import Structure
from ...data.tokenization import TOKEN_INDEX
from ...errors import RequestRef, fail
from ...msa import MSA, MsaCollection
from ...pipelines import FoldPipeline, ModelPipeline
from ...pipelines.generator import resolve_generators
from ...pipelines.input import resolve_msa_input, resolve_polymer_input
from ...results import FoldPrediction, FoldResult, Metric, PairMetric, Score, floating_numpy
from ...templates import Template
from ..preparation import PreparedInput, decode_coordinates
from .model import RosettaFold2Input, RosettaFold2Model, RosettaFold2Output
from .processor import ROSETTAFOLD2_RESIDUE_SLOTS, RosettaFold2Processor

_FoldInput = Structure | PolymerSequence | Sequence[PolymerSequence] | str | PathLike[str]
_MsaInput = Mapping[str, MSA] | MsaCollection | str | PathLike[str] | None
_PreparedInput = PreparedInput[RosettaFold2Input]


class RosettaFold2Pipeline(ModelPipeline[RosettaFold2Model, RosettaFold2Processor], FoldPipeline):
    r"""
    Protein structure prediction pipeline for RoseTTAFold2.

    Notes:
        Preparation accepts protein polymer chains. Supplied protein MSA pools are paired with
        ``pair_msas`` and featurized with cycle-stacked canonical cluster-profile,
        insertion/deletion, terminal, and masking semantics. Supplied template evidence uses
        canonical ``Template`` objects aligned per chain. Recycling starts from the first
        template or a single noisy blank template. The seed or generator controls MSA
        sampling, masking and blank-template noise.
    """

    model_architecture = "rosettafold2"

    @property
    def supports_msa(self) -> bool:
        r"""Whether the pipeline accepts sequence alignments."""
        return True

    @property
    def supports_templates(self) -> bool:
        r"""Whether the pipeline accepts external structural templates."""
        return True

    def prepare(
        self,
        structure: _FoldInput,
        *,
        msa: _MsaInput = None,
        templates: Sequence[Template] = (),
        library: ComponentLibrary | None = None,
        generator: np.random.Generator | torch.Generator | None = None,
    ) -> _PreparedInput:
        r"""
        Prepare one protein target for RoseTTAFold2.

        Args:
            structure: Target structure, protein polymer sequence, sequences, inline sequence or
                path (``resolve_polymer_input``).
            msa: Optional protein MSA pools by instance, an exact row plan, or an alignment path
                (``resolve_msa_input``).
            templates: Optional canonical protein template evidence aligned per chain.
            library: Component definitions used to build structures from sequences.
            generator: Optional NumPy or PyTorch generator for preparation randomness.

        Returns:
            The prepared model input and its target correspondence.
        """
        resolved = resolve_polymer_input(structure, library=library)
        pools = resolve_msa_input(msa, resolved.system, monomer_types=(MonomerType.PROTEIN,))
        return self.processor.prepare_input(
            resolved,
            msa=pools,
            templates=templates,
            generator=generator,
        )

    def forward(
        self,
        prepared: _PreparedInput,
        *,
        num_recycles: int | None = None,
    ) -> RosettaFold2Output:
        r"""
        Return the best-scoring RoseTTAFold2 output for one prepared input.

        Args:
            prepared: Prepared input returned by :meth:`prepare`.
            num_recycles: Optional number of recycling passes, including the final
                pass. ``None`` uses the model configuration.

        Returns:
            The best recycling cycle of the network as a typed output.
        """
        return self.model.sample(prepared.features, num_recycles=num_recycles)

    def postprocess(self, prepared: _PreparedInput, output: RosettaFold2Output) -> FoldResult:
        r"""
        Decode the predicted protein structure and confidence maps.

        Args:
            prepared: Prepared input whose slot correspondence maps predicted atoms to the target.
            output: Raw model output for the dense batch-of-one prediction.

        Returns:
            One prediction containing the decoded structure, mean pLDDT score, per-residue pLDDT,
            predicted aligned error, distogram probabilities, and binder probability.
        """
        coordinates = output.coordinates
        if (
            isinstance(coordinates, NestedTensor)
            or not isinstance(coordinates, torch.Tensor)
            or coordinates.ndim != 4
            or coordinates.shape[0] != 1
        ):
            batch_size = (
                len(coordinates)
                if isinstance(coordinates, NestedTensor)
                else (
                    int(coordinates.shape[0])
                    if isinstance(coordinates, torch.Tensor) and coordinates.ndim > 0
                    else None
                )
            )
            fail("value_invalid", RequestRef("coordinates", str(batch_size)), expected_batch=1)
        return FoldResult(predictions=(_postprocess_prediction(prepared, output),))

    def fold(
        self,
        structure: _FoldInput,
        *,
        msa: _MsaInput = None,
        templates: Sequence[Template] = (),
        library: ComponentLibrary | None = None,
        num_recycles: int | None = None,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> FoldResult:
        r"""
        Predict the structure of one protein target with RoseTTAFold2.

        Args:
            structure: Target structure, protein polymer sequence, sequences, inline sequence or
                path (``resolve_polymer_input``).
            msa: Optional protein MSA pools by instance, an exact row plan, or an alignment path
                (``resolve_msa_input``).
            templates: Optional canonical protein template evidence aligned per chain.
            library: Component definitions used to build structures from sequences.
            num_recycles: Optional number of recycling passes, including the final
                pass. ``None`` uses the model configuration.
            seed: Optional seed for MSA sampling, masking and blank-template noise. Mutually
                exclusive with ``generator``.
            generator: Optional generator for preparation randomness, mutually exclusive with
                ``seed``.

        Returns:
            The decoded prediction on the target in a new coordinate frame. Unpredicted atoms have
            unavailable coordinates. pLDDT is on the ``0--100`` scale; PAE and distogram maps follow
            the valid protein residue token axis.
        """
        _sampling, preparation_generator = resolve_generators(
            device=self.processor.device,
            seed=seed,
            generator=generator,
            random_preparation=True,
        )
        prepared = self.prepare(
            structure,
            msa=msa,
            templates=templates,
            library=library,
            generator=preparation_generator,
        )
        output = self.forward(prepared, num_recycles=num_recycles)
        return self.postprocess(prepared, output)


def _token_axis(prepared: _PreparedInput) -> tuple[ComponentRef | AtomSite, ...]:
    r"""Return the axis of residue metrics: one component reference per valid protein token."""
    system = prepared.context.structure.system
    layout = prepared.context.slots.layout
    return tuple(system.component_refs(layout.token_component))


def _symmetry_order(prepared: _PreparedInput) -> int:
    r"""Return the prepared symmetry expansion order, one for C1."""
    mapping = prepared.features.symmetry_subunit_map
    return int(mapping.numel()) if isinstance(mapping, Tensor) and mapping.numel() > 0 else 1


def _decode_structure(prepared: _PreparedInput, output: RosettaFold2Output) -> Structure:
    r"""Map the model's per-token 27-slot atom block onto the prepared atom slots and decode it."""
    layout = prepared.context.slots.layout
    slots = prepared.context.slots
    num_tokens = len(layout.token_component)
    order = _symmetry_order(prepared)
    expected_tokens = num_tokens * order
    coordinates = output.coordinates[0].detach().to(device="cpu", dtype=torch.float64, copy=True).numpy()
    if coordinates.shape != (expected_tokens, 27, 3):
        fail(
            "value_invalid",
            RequestRef("coordinates", str(tuple(coordinates.shape))),
            expected=(expected_tokens, 27, 3),
        )
    if order > 1:
        coordinates = coordinates[:num_tokens]
    # The HIS pseudo-torsion can place the CG-bonded nitrogen in the NE2 slot.
    # The released decoder identifies this orientation by a CG distance below 1.7 Å.
    histidine = ROSETTAFOLD2_RESIDUE_SLOTS["HIS"]
    cg, nd1, ne2 = (histidine.index(name) for name in ("CG", "ND1", "NE2"))
    for token in np.flatnonzero(layout.token_class == TOKEN_INDEX["H"]):
        if np.linalg.norm(coordinates[token, ne2] - coordinates[token, cg]) < 1.7:
            coordinates[token, [nd1, ne2]] = coordinates[token, [ne2, nd1]]
    slot_coordinates = np.zeros((len(slots.atom), 3), dtype=np.float64)
    slot_valid = np.zeros(len(slots.atom), dtype=bool)
    local = np.full(num_tokens, -1, dtype=np.int64)
    for slot in range(len(slots.atom)):
        token = int(slots.token[slot])
        atom = int(slots.atom[slot])
        if token < 0 or token >= num_tokens:
            continue
        local[token] += 1
        slot_index = int(local[token])
        if atom < 0:
            continue
        if slot_index >= 27:
            fail(
                "value_invalid",
                RequestRef("coordinates", str(tuple(coordinates.shape))),
                expected_slots=27,
            )
        atom_coordinates = coordinates[token, slot_index]
        if not np.isfinite(atom_coordinates).all():
            continue
        slot_coordinates[slot] = atom_coordinates
        slot_valid[slot] = True
    structure, _ = decode_coordinates(prepared, slot_coordinates, valid=slot_valid)
    return structure


def _exact_field(value: Any, *, name: str, expected: tuple[int, ...], index: int = 0) -> Tensor:
    r"""Select one batch item and require the exact expected non-batch shape."""
    if not isinstance(value, Tensor):
        fail("value_invalid", RequestRef(name, type(value).__name__), expected="Tensor")
    if value.ndim == 0 or index < 0 or index >= value.shape[0]:
        fail("value_invalid", RequestRef(name, str(tuple(value.shape))), expected_batch=1)
    selected = value[index]
    if tuple(selected.shape) != expected:
        fail(
            "value_invalid",
            RequestRef(name, str(tuple(selected.shape))),
            expected=expected,
        )
    return selected


def _postprocess_prediction(prepared: _PreparedInput, output: RosettaFold2Output) -> FoldPrediction:
    r"""Decode one dense batch-of-one prediction onto its prepared target."""
    structure = _decode_structure(prepared, output)
    token_axis = _token_axis(prepared)
    num_tokens = len(token_axis)
    order = _symmetry_order(prepared)
    expected_tokens = num_tokens * order
    plddt = floating_numpy(_exact_field(output.plddt, name="plddt", expected=(expected_tokens,))[:num_tokens].detach())
    pae = floating_numpy(
        _exact_field(output.pae, name="pae", expected=(expected_tokens, expected_tokens))[
            :num_tokens, :num_tokens
        ].detach()
    )
    distogram = (
        _exact_field(
            output.distogram_probabilities,
            name="distogram_probabilities",
            expected=(output.distogram_probabilities.shape[1], expected_tokens, expected_tokens),
        )[:, :num_tokens, :num_tokens]
        .detach()
        .movedim(0, -1)
    )
    distogram_np = floating_numpy(distogram)
    binder_probability = float(
        _exact_field(output.binder_probability, name="binder_probability", expected=(1,))[0].detach().item()
    )
    return FoldPrediction(
        structure,
        {
            "mean_plddt": Score(float(np.mean(plddt)), preferred="higher"),
            "binder_probability": Score(binder_probability, preferred="higher"),
        },
        {"plddt": Metric(values=plddt, axis=token_axis)},
        {
            "pae": PairMetric(
                values=pae,
                row_axis=token_axis,
                column_axis=token_axis,
                unit="angstrom",
            ),
            "distogram": PairMetric(
                values=distogram_np,
                row_axis=token_axis,
                column_axis=token_axis,
            ),
        },
    )
