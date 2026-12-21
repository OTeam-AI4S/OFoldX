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

r"""Pipelines for Chai-1."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from ...chemistry.definitions import ChemicalComponent, ComponentLibrary
from ...data.crop import Cropper
from ...data.molecular import AtomSite, ComponentRef
from ...data.validation import pointer_to_index
from ...errors import RequestRef, fail
from ...msa import MSA, MsaCollection
from ...pipelines import FoldPipeline, ModelPipeline, resolve_generator
from ...pipelines.generator import resolve_generators
from ...pipelines.input import StructureInput, resolve_structure_input
from ...results import FoldPrediction, FoldResult, Metric, PairMetric, Score, floating_numpy
from ...templates import Template
from ..preparation import PreparedInput, decode_coordinates
from .model import Chai1Input, Chai1Model, Chai1SamplingOutput, chai1_confidence_summary
from .processor import Chai1Processor

_PreparedInput = PreparedInput[Chai1Input]
_ATOM_METRICS = ("plddt",)
_CHAIN_METRICS = ("chain_plddt", "chain_ptm", "chain_mean_partner_iptm", "chain_gpde")
_TOKEN_PAIRS = ("pae", "pde")
_CHAIN_PAIRS = ("chain_pair_complex_iptm", "chain_pair_mean_partner_iptm", "chain_pair_gpde", "chain_pair_plddt")
_ANGSTROM = frozenset(("chain_gpde", "pae", "pde", "chain_pair_gpde"))
_PER_SAMPLE = (*_ATOM_METRICS, *_CHAIN_METRICS, *_TOKEN_PAIRS, *_CHAIN_PAIRS)


class Chai1Pipeline(ModelPipeline[Chai1Model, Chai1Processor], FoldPipeline):
    r"""
    All-atom structure prediction pipeline for Chai-1.

    Notes:
        The pipeline prepares and decodes one target per call. Prepared inputs carry field
        metadata for :func:`ofoldx.models.training.collate`, which creates batch-first
        ``NestedTensor`` fields for ragged batches; dense ``Tensor`` batches with a leading batch
        axis are also accepted directly at the model boundary with caller-owned padding.
    """

    model_architecture = "chai1"

    @property
    def supports_msa(self) -> bool:
        return not self.processor.config.single_sequence

    @property
    def supports_templates(self) -> bool:
        return self.processor.config.max_templates > 0

    @property
    def supports_sampling_steps(self) -> bool:
        return True

    def prepare(
        self,
        structure: StructureInput,
        *,
        msa: Mapping[str, MSA] | MsaCollection | None = None,
        templates: Sequence[Template] = (),
        esm_embeddings: Tensor | NDArray[np.floating] | None = None,
        cropper: Cropper | None = None,
        generator: torch.Generator | np.random.Generator | None = None,
        library: ComponentLibrary | None = None,
        components: Mapping[str, ChemicalComponent] | None = None,
    ) -> PreparedInput[Chai1Input]:
        r"""
        Prepare one structure for Chai-1.

        Args:
            structure: Target structure, polymer sequence, sequences, inline sequence, path or
                recipe. A structure carries its complete chemistry.
            msa: Optional MSA pools by instance or an exact plan.
            templates: Template evidence aligned to the target's protein chains.
            esm_embeddings: Optional per-token ESM embedding channel.
            cropper: Optional training crop.
            generator: PyTorch or NumPy generator controlling cropping and reference-conformer
                embedding. ``None`` uses the configured reference-conformer seed.
            library: Component definitions used to build structures from recipes or sequences.
            components: Caller component definitions used to build structures from recipes.

        Returns:
            The prepared model input and its target correspondence.
        """
        resolved, _ = resolve_structure_input(structure, library=library, components=components)
        return self.processor.prepare_input(
            resolved,
            msa=msa,
            templates=templates,
            esm_embeddings=esm_embeddings,
            cropper=cropper,
            generator=generator,
        )

    def forward(
        self,
        prepared: _PreparedInput,
        *,
        num_samples: int | None = None,
        num_recycles: int | None = None,
        num_sampling_steps: int | None = None,
        sample_chunk_size: int | None = None,
        generator: torch.Generator | None = None,
        seed: int | None = None,
    ) -> Chai1SamplingOutput:
        r"""
        Return raw model outputs for one prepared input.

        Args:
            prepared: Prepared input returned by :meth:`prepare`.
            num_samples: Number of coordinate samples. ``None`` uses five.
            num_recycles: Number of trunk recycling iterations. ``None`` uses the configured value.
            num_sampling_steps: Number of diffusion steps. ``None`` uses the configured value.
            sample_chunk_size: Maximum number of samples denoised together.
            generator: Optional generator for coordinate noise.
            seed: Optional seed for coordinate noise. Mutually exclusive with ``generator``.
        """
        if not isinstance(prepared, PreparedInput):
            fail("value_invalid", RequestRef("prepared", type(prepared).__name__), expected="PreparedInput")
        self.processor._validate_prepared(prepared)
        torch_generator = resolve_generator(device=self.processor.device, seed=seed, generator=generator)
        return self.model.sample(
            prepared.features,
            num_samples=num_samples,
            num_sampling_steps=num_sampling_steps,
            num_recycles=num_recycles,
            sample_chunk_size=sample_chunk_size,
            generator=torch_generator,
        )

    def postprocess(
        self,
        prepared: _PreparedInput,
        output: Chai1SamplingOutput,
    ) -> FoldResult:
        r"""
        Decode structures and confidence from raw model outputs.

        Args:
            prepared: Prepared input whose slot correspondence maps predicted atoms to the target.
            output: Raw model output for that prepared input.

        Returns:
            One prediction per sample in sampling order.

        Notes:
            Prepared atom correspondences place coordinates on the target in a new frame.
            Confidence values use the prepared atom, token and chain axes. Ranking is
            ``0.8 * ipTM + 0.2 * pTM - 100 * has_clash``; the ipTM term contributes zero for a
            single chain.
        """
        if not isinstance(prepared, PreparedInput):
            fail("value_invalid", RequestRef("prepared", type(prepared).__name__), expected="PreparedInput")
        self.processor._validate_prepared(prepared)
        return FoldResult(predictions=self._postprocess_one(prepared, output))

    def _postprocess_one(
        self,
        prepared: _PreparedInput,
        output: Chai1SamplingOutput,
    ) -> tuple[FoldPrediction, ...]:
        r"""Decode one prepared target's sample predictions."""
        model_input = prepared.features
        atom_valid = model_input.atom_mask[0].detach().cpu().numpy().astype(bool)
        token_valid = model_input.token_mask[0].detach().cpu().numpy().astype(bool)
        samples = output.coordinates[0].detach().cpu().double().numpy()
        decoded = [decode_coordinates(prepared, sample, valid=atom_valid)[0] for sample in samples]
        confidence = chai1_confidence_summary(output, model_input, backend=self.model.backend)
        atom_axis, token_axis, chain_axis = _axes(prepared, atom_valid, token_valid)
        contact = floating_numpy(confidence["contact_probability"])
        predictions: list[FoldPrediction] = []
        for index, structure in enumerate(decoded):
            value = {name: floating_numpy(confidence[name][index]) for name in _PER_SAMPLE}
            scores = {
                "mean_plddt": Score(float(confidence["plddt"][index].mean()), preferred="higher"),
                "gpde": Score(float(confidence["gpde"][index]), unit="angstrom", preferred="lower"),
                "ptm": Score(float(confidence["ptm"][index]), preferred="higher"),
                "iptm": Score(float(confidence["iptm"][index]), preferred="higher"),
                "has_clash": Score(float(confidence["has_clash"][index]), preferred="lower"),
                "ranking_score": Score(float(confidence["ranking_score"][index]), preferred="higher"),
            }
            metrics = {name: Metric(values=value[name], axis=atom_axis) for name in _ATOM_METRICS}
            metrics |= {
                name: Metric(values=value[name], axis=chain_axis, unit="angstrom" if name in _ANGSTROM else None)
                for name in _CHAIN_METRICS
            }
            pair_metrics = {
                name: PairMetric(
                    values=value[name],
                    row_axis=token_axis,
                    column_axis=token_axis,
                    unit="angstrom" if name in _ANGSTROM else None,
                )
                for name in _TOKEN_PAIRS
            }
            pair_metrics["contact_probs"] = PairMetric(
                values=contact[index],
                row_axis=token_axis,
                column_axis=token_axis,
            )
            pair_metrics |= {
                name: PairMetric(
                    values=value[name],
                    row_axis=chain_axis,
                    column_axis=chain_axis,
                    unit="angstrom" if name in _ANGSTROM else None,
                )
                for name in _CHAIN_PAIRS
            }
            predictions.append(FoldPrediction(structure, scores, metrics, pair_metrics))
        return tuple(predictions)

    def fold(
        self,
        structure: StructureInput,
        *,
        msa: Mapping[str, MSA] | MsaCollection | None = None,
        templates: Sequence[Template] = (),
        esm_embeddings: Tensor | NDArray[np.floating] | None = None,
        library: ComponentLibrary | None = None,
        components: Mapping[str, ChemicalComponent] | None = None,
        num_samples: int | None = None,
        num_recycles: int | None = None,
        num_sampling_steps: int | None = None,
        sample_chunk_size: int | None = None,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> FoldResult:
        r"""
        Predict structures for the target with Chai-1.

        Args:
            structure: Target structure, polymer sequence, sequences, inline sequence, path or
                recipe. A structure uses its supplied chemistry.
            msa: Optional MSA pools by instance or an exact plan.
            templates: Template evidence aligned to the target's protein chains.
            esm_embeddings: Optional per-token ESM embedding channel.
            library: Component definitions used to build structures from recipes or sequences.
            components: Caller component definitions used to build structures from recipes.
            num_samples: Number of coordinate samples. ``None`` uses five.
            num_recycles: Number of trunk recycling iterations. ``None`` uses the configured value.
            num_sampling_steps: Number of diffusion steps. ``None`` uses the configured value.
            sample_chunk_size: Maximum number of samples denoised together.
            seed: Optional seed for preparation and coordinate sampling.
            generator: Optional generator for preparation and coordinate sampling.

        Returns:
            Predictions in sampling order, decoded onto the target in a new coordinate frame.
            Unpredicted atoms have unavailable coordinates. Coordinates, PAE, and PDE are in
            angstroms. pLDDT is on the ``0--100`` scale.
        """
        sampling, preparation = resolve_generators(
            device=self.processor.device,
            seed=seed,
            generator=generator,
            random_preparation=self.processor.config.augment_reference_positions,
        )
        prepared = self.prepare(
            structure,
            msa=msa,
            templates=templates,
            esm_embeddings=esm_embeddings,
            library=library,
            components=components,
            generator=preparation,
        )
        output = self.forward(
            prepared,
            num_samples=num_samples,
            num_recycles=num_recycles,
            num_sampling_steps=num_sampling_steps,
            sample_chunk_size=sample_chunk_size,
            generator=sampling,
        )
        return self.postprocess(prepared, output)


def _axes(
    prepared: PreparedInput[Chai1Input],
    atom_valid: NDArray[np.bool_],
    token_valid: NDArray[np.bool_],
) -> tuple[tuple[AtomSite, ...], tuple[ComponentRef | AtomSite, ...], tuple[str, ...]]:
    r"""Return the valid atom, token, and chain axes of confidence values."""
    system = prepared.context.structure.system
    layout = prepared.context.slots.layout
    owner = pointer_to_index(system.component_atom_ptr)

    def sites(atoms: NDArray[np.int64]) -> list[AtomSite]:
        names = system.text("atom", system.atom_symbol[atoms]).tolist()
        return [
            AtomSite(ref.instance, int(ref.component), str(name))
            for ref, name in zip(system.component_refs(owner[atoms]), names, strict=True)
        ]

    centres = sites(layout.token_centre_atom)
    refs = system.component_refs(layout.token_component)
    tokens = [
        ref if residue else site
        for ref, site, residue in zip(refs, centres, layout.token_is_residue.tolist(), strict=True)
    ]
    instance = pointer_to_index(system.instance_component_ptr)[layout.token_component[token_valid]]
    chains = system.text("instance", system.instance_symbol[np.unique(instance)]).tolist()
    return (
        tuple(sites(prepared.context.slots.atom[atom_valid])),
        tuple(token for token, valid in zip(tokens, token_valid.tolist(), strict=True) if valid),
        tuple(chains),
    )
