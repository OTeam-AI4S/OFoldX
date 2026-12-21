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

r"""Pipelines for RoseTTAFold2NA."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from os import PathLike

import numpy as np
import torch
from danling.tensors import NestedTensor
from numpy.typing import NDArray

from ...chemistry.construction import PolymerSequence
from ...chemistry.definitions import ComponentLibrary
from ...data.molecular import AtomSite, ComponentRef, MonomerType
from ...data.structure import CoordinateEvidence, Structure
from ...data.tokenization import TOKEN_INDEX
from ...errors import RequestRef, fail
from ...msa import MSA, MsaCollection
from ...pipelines import FoldPipeline, ModelPipeline
from ...pipelines.generator import resolve_generators
from ...pipelines.input import resolve_msa_input, resolve_polymer_input
from ...results import FoldPrediction, FoldResult, Metric, PairMetric, Score, floating_numpy
from ...templates import Template
from ..preparation import PreparedInput, decode_coordinates
from .model import RosettaFoldNAInput, RosettaFoldNAModel, RosettaFoldNAOutput
from .processor import ROSETTAFOLD_NA_RESIDUE_SLOTS, RosettaFoldNAProcessor

_FoldInput = Structure | PolymerSequence | Sequence[PolymerSequence] | str | PathLike[str]
_MsaInput = Mapping[str, MSA] | MsaCollection | str | PathLike[str] | None
_PreparedInput = PreparedInput[RosettaFoldNAInput]


class RosettaFoldNAPipeline(ModelPipeline[RosettaFoldNAModel, RosettaFoldNAProcessor], FoldPipeline):
    r"""
    Structure prediction pipeline for RoseTTAFold2NA.

    Notes:
        Preparation accepts structures containing protein, RNA, and DNA polymer chains.
        Supplied MSA pools are paired with ``pair_msas`` and capped at the configured
        depth; with no MSA the query sequence alone is used. Supplied protein templates
        use canonical ``Template`` evidence and upstream template featurization; without
        templates one canonical blank slot is emitted, matching upstream ``maxtmpl=1``.
        Every supplied DNA chain is an explicit strand (upstream ``S`` convention);
        upstream ``D`` double-strand complement generation is represented by supplying
        both complementary DNA chains. The network is deterministic; ``seed`` and
        ``generator`` on :meth:`fold` control all preparation randomness (MSA sampling
        and masking draws, template realignment, and blank-template noise), not sampling.
    """

    model_architecture = "rosettafoldna"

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
        generator: np.random.Generator | None = None,
    ) -> PreparedInput[RosettaFoldNAInput]:
        r"""
        Prepare one protein-nucleic acid target for RoseTTAFold2NA.

        Args:
            structure: Target structure, polymer sequence, sequences, inline
                sequence, or path (``resolve_polymer_input``).
            msa: Optional MSA pools by instance, an exact row plan, or an
                alignment path (``resolve_msa_input``).
            templates: Optional aligned protein template evidence using the canonical
                ``Template`` API.
            library: Component definitions used to build structures from sequences.
            generator: Optional NumPy random generator controlling preparation
                randomization. ``None`` uses the processor seed.

        Returns:
            The prepared model input and its target correspondence.
        """
        resolved = resolve_polymer_input(structure, library=library)
        pools = resolve_msa_input(
            msa,
            resolved.system,
            monomer_types=(MonomerType.PROTEIN, MonomerType.RNA, MonomerType.DNA),
        )
        return self.processor.prepare_input(resolved, msa=pools, templates=templates, generator=generator)

    def forward(
        self,
        prepared: _PreparedInput,
        *,
        num_recycles: int | None = None,
    ) -> RosettaFoldNAOutput:
        r"""
        Return the predicted output for one prepared input.

        Args:
            prepared: Prepared input returned by :meth:`prepare`.
            num_recycles: Optional number of recycling passes, including the final
                pass. ``None`` uses the model configuration.

        Returns:
            The predicted all-atom coordinates, auxiliary logits, and confidence
            readouts as a typed output.
        """
        return self.model.sample(prepared.features, num_recycles=num_recycles)

    def postprocess(
        self,
        prepared: _PreparedInput,
        output: RosettaFoldNAOutput,
    ) -> FoldResult:
        r"""
        Decode the predicted complex structure and confidence readouts.

        Args:
            prepared: Prepared input whose slot correspondence maps predicted atoms
                to the target.
            output: Raw model output for one dense batch-of-one prediction.

        Returns:
            One decoded prediction containing the structure, mean pLDDT score,
            per-token pLDDT, pairwise PAE, distance-bin probabilities, and binder
            probability.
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
        return FoldResult(predictions=(_postprocess_one(prepared, output),))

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
        Predict a protein-nucleic acid complex with RoseTTAFold2NA.

        Args:
            structure: Target structure, polymer sequence, sequences, inline
                sequence, or path (``resolve_polymer_input``).
            msa: Optional MSA pools by instance, an exact row plan, or an alignment
                path (``resolve_msa_input``).
            templates: Optional aligned protein template evidence using the canonical
                ``Template`` API.
            library: Component definitions used to build structures from sequences.
            num_recycles: Optional number of recycling passes, including the final
                pass. ``None`` uses the model configuration.
            seed: Optional seed for preparation randomness (MSA sampling, template
                realignment noise, and blank-template coordinate noise). Mutually
                exclusive with ``generator``.
            generator: Optional generator for preparation randomness. Mutually
                exclusive with ``seed``.

        Returns:
            The decoded prediction on the target in a new coordinate frame. Unpredicted
            atoms have unavailable coordinates. pLDDT is on the ``0--100`` scale;
            pairwise maps follow the valid residue token axis, and distance-bin
            probabilities occupy the final axis.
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


def _postprocess_one(prepared: _PreparedInput, output: RosettaFoldNAOutput) -> FoldPrediction:
    r"""Decode one dense batch-of-one prediction and its prepared correspondence."""
    token_axis = _token_axis(prepared)
    num_tokens = len(token_axis)
    structure = _decode_structure(prepared, output)
    plddt = floating_numpy(output.plddt[0].detach()) * 100.0
    if plddt.shape != (num_tokens,):
        fail("value_invalid", RequestRef("plddt", str(tuple(plddt.shape))), expected=num_tokens)
    pae = floating_numpy(output.pae[0].detach())
    if pae.shape != (num_tokens, num_tokens):
        fail("value_invalid", RequestRef("pae", str(tuple(pae.shape))), expected=(num_tokens, num_tokens))
    distogram = floating_numpy(output.distogram_probabilities[0].detach().movedim(0, -1))
    if distogram.shape[:2] != (num_tokens, num_tokens):
        fail(
            "value_invalid",
            RequestRef("distogram", str(tuple(distogram.shape))),
            expected=(num_tokens, num_tokens),
        )
    binder = output.binder_probability
    if (
        isinstance(binder, NestedTensor)
        or not isinstance(binder, torch.Tensor)
        or binder.ndim != 2
        or tuple(binder.shape) != (1, 1)
    ):
        fail("value_invalid", RequestRef("binder_probability", str(getattr(binder, "shape", None))), expected=(1, 1))
    binder_probability = float(binder[0, 0].detach().item())
    return FoldPrediction(
        structure,
        {
            "mean_plddt": Score(float(plddt.mean()), preferred="higher"),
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
                values=distogram,
                row_axis=token_axis,
                column_axis=token_axis,
            ),
        },
    )


def _token_axis(
    prepared: PreparedInput[RosettaFoldNAInput],
) -> tuple[ComponentRef | AtomSite, ...]:
    r"""Return the axis of residue metrics: one component reference per valid token."""
    system = prepared.context.structure.system
    layout = prepared.context.slots.layout
    return tuple(system.component_refs(layout.token_component))


def _decode_structure(
    prepared: PreparedInput[RosettaFoldNAInput],
    output: RosettaFoldNAOutput,
) -> Structure:
    r"""Map the predicted all-atom token blocks onto prepared atom slots and decode."""
    slots = prepared.context.slots
    coordinates: NDArray[np.float64] = (
        output.coordinates[0].detach().to(device="cpu", dtype=torch.float64, copy=True).numpy().reshape(-1, 3)
    )
    if coordinates.shape[0] != len(slots.atom):
        fail(
            "value_invalid",
            RequestRef("coordinates", str(coordinates.shape)),
            expected=len(slots.atom),
        )
    # The HIS pseudo-torsion can place the CG-bonded nitrogen in the NE2 slot.
    # The released decoder identifies this orientation by a CG distance below 1.7 Å.
    histidine = ROSETTAFOLD_NA_RESIDUE_SLOTS["HIS"]
    cg, nd1, ne2 = (histidine.index(name) for name in ("CG", "ND1", "NE2"))
    blocks = coordinates.reshape(-1, len(histidine), 3)
    for token in np.flatnonzero(slots.layout.token_class == TOKEN_INDEX["H"]):
        if np.linalg.norm(blocks[token, ne2] - blocks[token, cg]) < 1.7:
            blocks[token, [nd1, ne2]] = blocks[token, [ne2, nd1]]
    valid = (slots.atom >= 0) & np.isfinite(coordinates).all(axis=1)
    structure, _report = decode_coordinates(
        prepared,
        coordinates,
        valid=valid,
        evidence=CoordinateEvidence.PREDICTED,
    )
    return structure
