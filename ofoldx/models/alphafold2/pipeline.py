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

r"""Pipelines for AlphaFold 2."""

from __future__ import annotations

import io
import math
import operator
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cache
from typing import Any, Literal, Protocol, TypeVar, cast

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from ...data import residue_constants
from ...data.molecular import ELEMENTS, ComponentRef, MolecularSystem
from ...data.structure import CoordinateEvidence, Structure, replace_coordinates
from ...data.tokenization import Encoding, token_classes
from ...data.validation import pointer_to_index
from ...errors import RequestRef, StructureRef, fail
from ...metrics import categorical_expectation, plddt_from_logits
from ...msa import MSA, MsaCollection
from ...pipelines import ComponentSpec, CompositePipeline, FoldPipeline, ModelPipeline, resolve_generator
from ...provenance import known
from ...results import FoldPrediction, FoldResult, Metric, PairMetric, Score, floating_numpy
from ...templates import Template
from ..preparation import PreparedInput, decode_coordinates
from .config import AlphaFold2Config, AlphaFold2MultimerConfig
from .model import (
    AlphaFold2InitialGuessInput,
    AlphaFold2InitialGuessModel,
    AlphaFold2Input,
    AlphaFold2Model,
    AlphaFold2MultimerInput,
    AlphaFold2MultimerModel,
    AlphaFold2Output,
    alphafold2_predicted_interface_tm_score,
    alphafold2_predicted_tm_score,
)
from .processor import AlphaFold2InitialGuessProcessor, AlphaFold2MultimerProcessor, AlphaFold2Processor

InputT = TypeVar("InputT")


class AlphaFold2Pipeline(ModelPipeline[AlphaFold2Model, AlphaFold2Processor], FoldPipeline):
    r"""Structure prediction pipeline for AlphaFold 2."""

    model_architecture = "alphafold2"

    @property
    def supports_msa(self) -> bool:
        return True

    @property
    def supports_templates(self) -> bool:
        return self.model.template_embedder is not None

    def prepare(
        self,
        structure: Structure,
        *,
        msa: Mapping[str, MSA] | MsaCollection | None = None,
        templates: Sequence[Template] = (),
    ) -> PreparedInput[AlphaFold2Input]:
        r"""
        Prepare one protein chain for AlphaFold 2.

        Args:
            structure: Target structure containing one protein chain.
            msa: Optional MSA pools by instance or an exact plan.
            templates: Template evidence aligned to the target. Requires a learned template embedder.

        Returns:
            The prepared model input and its target correspondence.

        Notes:
            The atom37 and atom14 representations and the pseudo-beta convention follow the residue vocabulary.
            Template observations and initial coordinates have separate availability masks. Backbone frames require
            available, noncollinear defining atoms.
        """
        if templates and self.model.template_embedder is None:
            fail("value_invalid", RequestRef("templates", "provided"), invariant="template_embedder_configured")
        return self.processor.prepare_input(structure, msa=msa, templates=templates)

    @torch.no_grad()
    def forward(
        self,
        prepared: PreparedInput[AlphaFold2Input],
        *,
        num_samples: int = 1,
        num_recycles: int | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[AlphaFold2Output, ...]:
        r"""
        Return raw model outputs for the prepared input.

        Notes:
            Each sample runs one independent AlphaFold 2 forward.
        """
        features = prepared.features
        return sample_alphafold2(
            features,
            lambda model_input, recycles, rng: self.model(model_input, num_recycles=recycles, generator=rng),
            device=features.residue_type_ids.device,
            num_samples=num_samples,
            num_recycles=num_recycles,
            generator=generator,
        )

    def postprocess(self, prepared: PreparedInput[AlphaFold2Input], output: Sequence[AlphaFold2Output]) -> FoldResult:
        r"""
        Decode structures and confidence from raw model outputs.

        Notes:
            Coordinates are decoded onto the prepared target in a new frame. Unpredicted hydrogens, ligands, and
            terminal OXT have unavailable coordinates. Residue labels retain the prepared axis order.
        """
        return _decode_monomer_outputs(prepared, output, self.model.config, backend=self.model.backend)

    def fold(
        self,
        structure: Structure,
        *,
        msa: Mapping[str, MSA] | MsaCollection | None = None,
        templates: Sequence[Template] = (),
        num_samples: int = 1,
        num_recycles: int | None = None,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> FoldResult:
        r"""
        Predict structures for one protein chain with AlphaFold 2.

        Args:
            structure: The target (read or constructed) whose residues form one protein chain.
            msa: Optional MSA pools by instance or an exact plan.
            templates: Template evidence aligned to the target. Requires a learned template embedder.
            num_samples: Number of structure predictions to generate.
            num_recycles: Number of trunk passes, including the initial pass. ``None`` uses the configured value.
            seed: Optional seed for stochastic MSA feature construction. Mutually exclusive with ``generator``.
            generator: Optional generator for stochastic MSA feature construction. Mutually exclusive with ``seed``.

        Returns:
            Generation-ordered predictions decoded onto the target. Coordinates and PAE values are in angstroms;
                pLDDT is on the ``0--100`` scale.
        """
        generator = resolve_generator(device=self.processor.device, seed=seed, generator=generator)
        prepared = self.prepare(structure, msa=msa, templates=templates)
        output = self.forward(
            prepared,
            num_samples=num_samples,
            num_recycles=num_recycles,
            generator=generator,
        )
        return self.postprocess(prepared, output)


class AlphaFold2InitialGuessPipeline(
    ModelPipeline[AlphaFold2InitialGuessModel, AlphaFold2InitialGuessProcessor],
    FoldPipeline,
):
    r"""Structure prediction pipeline for AlphaFold 2 with an initial guess."""

    model_architecture = "alphafold2_initial_guess"

    def prepare(self, structure: Structure, *, binder_instance_id: str) -> PreparedInput[AlphaFold2InitialGuessInput]:
        r"""
        Prepare one complex for AlphaFold 2 with an initial guess.

        Args:
            structure: Target structure with the initial binder coordinates.
            binder_instance_id: Identifier of the binder instance.

        Returns:
            The prepared model input and its target correspondence.
        """
        return self.processor.prepare_input(structure, binder_instance_id=binder_instance_id)

    @torch.no_grad()
    def forward(
        self,
        prepared: PreparedInput[AlphaFold2InitialGuessInput],
        *,
        num_samples: int = 1,
        num_recycles: int | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[AlphaFold2Output, ...]:
        r"""
        Return raw model outputs for the prepared input.

        Notes:
            Each sample runs one independent AlphaFold 2 initial-guess forward.
        """
        features = prepared.features
        return sample_alphafold2(
            features,
            lambda model_input, recycles, rng: self.model(model_input, num_recycles=recycles, generator=rng),
            device=features.residue_type_ids.device,
            num_samples=num_samples,
            num_recycles=num_recycles,
            generator=generator,
        )

    def postprocess(
        self, prepared: PreparedInput[AlphaFold2InitialGuessInput], output: Sequence[AlphaFold2Output]
    ) -> FoldResult:
        r"""Decode raw initial-guess outputs and add binder/interface scores."""
        input = prepared.features
        result = _decode_monomer_outputs(prepared, output, self.model.config, backend=self.model.backend)
        binder_mask = input.binder_mask[0].bool()
        target_mask = input.residue_mask[0].bool() & ~binder_mask
        interface_mask = (binder_mask[:, None] & target_mask[None, :]).cpu().numpy()
        binder = binder_mask.cpu().numpy()
        binder_scope = frozenset(ref for ref, selected in zip(_residue_axis(prepared), binder) if selected)
        for sample, prediction in zip(output, result.predictions, strict=True):
            binder_plddt = prediction.metrics["plddt"].values[binder]
            prediction.scores["binder_mean_plddt"] = Score(
                float(binder_plddt.mean()), preferred="higher", scope=binder_scope
            )
            if sample.pae_logits is None:
                continue
            pae = prediction.pair_metrics["pae"].values
            raw_interface_pae = float(((pae + pae.T) / 2.0)[interface_mask].mean())
            iptm = alphafold2_predicted_interface_tm_score(
                sample.pae_logits[0],
                input.chain_index[0],
                input.residue_mask[0],
                self.model.config,
                backend=self.model.backend,
            )
            prediction.scores["iptm"] = Score(iptm, preferred="higher")
            prediction.scores["interface_pae"] = Score(raw_interface_pae, unit="angstrom", preferred="lower")
            prediction.scores["normalized_interface_pae"] = Score(raw_interface_pae / 31.0, preferred="lower")
        return result

    def fold(
        self,
        structure: Structure,
        *,
        binder_instance_id: str,
        num_samples: int = 1,
        num_recycles: int = 4,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> FoldResult:
        r"""
        Predict a complex from its generated atom37 recycling state.

        Args:
            structure: Sequence-assigned generated target--binder complex.
            binder_instance_id: The protein instance treated as the binder.
            num_samples: Number of predictions.
            num_recycles: Number of trunk passes, including the initial pass.
            seed: Optional MSA sampling seed, mutually exclusive with ``generator``.
            generator: Optional MSA sampling generator, mutually exclusive with ``seed``.

        Returns:
            Complex predictions with binder pLDDT, pTM, iPTM, and raw and normalized interface PAE scores.
        """
        generator = resolve_generator(device=self.processor.device, seed=seed, generator=generator)
        prepared = self.prepare(structure, binder_instance_id=binder_instance_id)
        output = self.forward(
            prepared,
            num_samples=num_samples,
            num_recycles=num_recycles,
            generator=generator,
        )
        return self.postprocess(prepared, output)


class AlphaFold2MultimerPipeline(ModelPipeline[AlphaFold2MultimerModel, AlphaFold2MultimerProcessor], FoldPipeline):
    r"""Structure prediction pipeline for AlphaFold-Multimer."""

    model_architecture = "alphafold2_multimer"

    @property
    def supports_msa(self) -> bool:
        return True

    @property
    def supports_templates(self) -> bool:
        return self.model.template_embedder is not None

    def prepare(
        self,
        structure: Structure,
        *,
        msa: Mapping[str, MSA] | MsaCollection | None = None,
        templates: Sequence[Template] = (),
    ) -> PreparedInput[AlphaFold2MultimerInput]:
        r"""
        Prepare one protein assembly for AlphaFold-Multimer.

        Args:
            structure: Target protein assembly.
            msa: Optional MSA pools by instance or an exact plan.
            templates: Template evidence aligned to the target. Requires a learned template embedder.

        Returns:
            The prepared model input and its target correspondence.
        """
        if templates and self.model.template_embedder is None:
            fail("value_invalid", RequestRef("templates", "provided"), invariant="template_embedder_configured")
        return self.processor.prepare_input(structure, msa=msa, templates=templates)

    @torch.no_grad()
    def forward(
        self,
        prepared: PreparedInput[AlphaFold2MultimerInput],
        *,
        num_samples: int = 1,
        num_recycles: int | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[AlphaFold2Output, ...]:
        r"""
        Return raw model outputs for the prepared input.

        Notes:
            Each sample runs one independent AlphaFold-Multimer forward.
        """
        features = prepared.features
        return sample_alphafold2(
            features,
            lambda model_input, recycles, rng: self.model(model_input, num_recycles=recycles, generator=rng),
            device=features.residue_type_ids.device,
            num_samples=num_samples,
            num_recycles=num_recycles,
            generator=generator,
        )

    def postprocess(
        self, prepared: PreparedInput[AlphaFold2MultimerInput], output: Sequence[AlphaFold2Output]
    ) -> FoldResult:
        r"""
        Decode structures and confidence from raw model outputs.

        Notes:
            Coordinates are decoded onto the prepared target in a new frame. Unpredicted hydrogens, ligands, and
            terminal OXT have unavailable coordinates. Residue labels retain the prepared axis order.
        """
        input = prepared.features
        config, backend = self.model.config, self.model.backend
        axis = _residue_axis(prepared)
        predictions = []
        for sample in output:
            plddt = floating_numpy(plddt_from_logits(sample.plddt_logits[0].detach()))
            pae_logits = sample.pae_logits
            assert pae_logits is not None  # the multimer TM head is always constructed
            pae = _predicted_aligned_error(pae_logits[0], config)
            ptm = alphafold2_predicted_tm_score(pae_logits[0], input.residue_mask[0], config, backend=backend)
            iptm = alphafold2_predicted_interface_tm_score(
                pae_logits[0], input.chain_index[0], input.residue_mask[0], config, backend=backend
            )
            weights = config.heads.predicted_aligned_error
            predictions.append(
                FoldPrediction(
                    structure=_decode_sample(prepared, sample),
                    scores={
                        "mean_plddt": Score(float(plddt.mean()), preferred="higher"),
                        "ptm": Score(ptm, preferred="higher"),
                        "iptm": Score(iptm, preferred="higher"),
                        "ranking_score": Score(
                            weights.iptm_weight * iptm + weights.ptm_weight * ptm, preferred="higher"
                        ),
                    },
                    metrics={"plddt": Metric(values=plddt, axis=axis)},
                    pair_metrics={"pae": PairMetric(values=pae, row_axis=axis, column_axis=axis, unit="angstrom")},
                )
            )
        return FoldResult(predictions=tuple(predictions))

    def fold(
        self,
        structure: Structure,
        *,
        msa: Mapping[str, MSA] | MsaCollection | None = None,
        templates: Sequence[Template] = (),
        num_samples: int = 1,
        num_recycles: int | None = None,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> FoldResult:
        r"""
        Predict structures for one protein assembly with AlphaFold-Multimer.

        Args:
            structure: The target (read or constructed); its protein chains are folded together.
            msa: Optional MSA pools by instance or an exact plan.
            templates: Template evidence aligned to the target. Requires a learned template embedder.
            num_samples: Number of structure predictions to generate.
            num_recycles: Maximum number of trunk passes, including the initial pass.
                Early stopping may execute fewer. ``None`` uses the configured value.
            seed: Optional seed for stochastic MSA feature construction. Mutually exclusive with ``generator``.
            generator: Optional generator for stochastic MSA feature construction. Mutually exclusive with ``seed``.

        Returns:
            Generation-ordered predictions decoded onto the target. Coordinates and PAE values are in angstroms;
                pLDDT is on the ``0--100`` scale.
        """
        generator = resolve_generator(device=self.processor.device, seed=seed, generator=generator)
        prepared = self.prepare(structure, msa=msa, templates=templates)
        output = self.forward(
            prepared,
            num_samples=num_samples,
            num_recycles=num_recycles,
            generator=generator,
        )
        return self.postprocess(prepared, output)


class AlphaFold2Casp14Pipeline(CompositePipeline, FoldPipeline):
    r"""
    Structure prediction pipeline for the five-checkpoint AlphaFold 2 CASP14 ensemble.

    Args:
        model_1: Ordinary eight-ensemble ``model_1`` monomer pipeline.
        model_2: Ordinary eight-ensemble ``model_2`` monomer pipeline.
        model_3: Ordinary eight-ensemble ``model_3`` monomer pipeline.
        model_4: Ordinary eight-ensemble ``model_4`` monomer pipeline.
        model_5: Ordinary eight-ensemble ``model_5`` monomer pipeline.
    """

    relaxation: AlphaFold2AmberRelaxation

    component_layout = (
        ComponentSpec("model_1", "model_1"),
        ComponentSpec("model_2", "model_2"),
        ComponentSpec("model_3", "model_3"),
        ComponentSpec("model_4", "model_4"),
        ComponentSpec("model_5", "model_5"),
    )

    def __init__(
        self,
        *,
        model_1: AlphaFold2Pipeline,
        model_2: AlphaFold2Pipeline,
        model_3: AlphaFold2Pipeline,
        model_4: AlphaFold2Pipeline,
        model_5: AlphaFold2Pipeline,
    ) -> None:
        super().__init__(
            {
                "model_1": model_1,
                "model_2": model_2,
                "model_3": model_3,
                "model_4": model_4,
                "model_5": model_5,
            }
        )
        self.relaxation = AlphaFold2AmberRelaxation()
        for model_name, pipeline in self._models_in_generation_order():
            if pipeline.model.config.num_ensembles != 8:
                fail("model_capacity", RequestRef(model_name, "num_ensembles"), num_ensembles=8)

    @property
    def supports_msa(self) -> bool:
        return True

    @property
    def supports_templates(self) -> bool:
        return any(pipeline.supports_templates for _, pipeline in self._models_in_generation_order())

    @property
    def model_1(self) -> AlphaFold2Pipeline:
        return cast(AlphaFold2Pipeline, self.components["model_1"])

    @property
    def model_2(self) -> AlphaFold2Pipeline:
        return cast(AlphaFold2Pipeline, self.components["model_2"])

    @property
    def model_3(self) -> AlphaFold2Pipeline:
        return cast(AlphaFold2Pipeline, self.components["model_3"])

    @property
    def model_4(self) -> AlphaFold2Pipeline:
        return cast(AlphaFold2Pipeline, self.components["model_4"])

    @property
    def model_5(self) -> AlphaFold2Pipeline:
        return cast(AlphaFold2Pipeline, self.components["model_5"])

    def prediction_count(self, num_samples: int) -> int:
        r"""Return the total of ``num_samples`` predictions from each checkpoint."""
        return num_samples * len(self.component_layout)

    def prepare(
        self,
        structure: Structure,
        *,
        msa: Mapping[str, MSA] | MsaCollection | None = None,
        templates: Sequence[Template] = (),
    ) -> PreparedInput[AlphaFold2Input]:
        r"""
        Prepare the common molecular input and evidence for all five checkpoints.

        Args:
            structure: Target structure containing one protein chain.
            msa: Optional MSA pools by instance or an exact plan.
            templates: Template evidence aligned to the target. At least one checkpoint must support templates.

        Returns:
            The prepared model input and its target correspondence.
        """
        if not templates or self.model_1.model.template_embedder is not None:
            return self.model_1.prepare(structure, msa=msa, templates=templates)
        if not any(pipeline.model.template_embedder is not None for _, pipeline in self._models_in_generation_order()):
            fail("value_invalid", RequestRef("templates", "provided"), invariant="template_embedder_configured")
        return self.model_1.processor.prepare_input(structure, msa=msa, templates=templates)

    def forward(
        self,
        prepared: PreparedInput[AlphaFold2Input],
        *,
        num_samples: int = 1,
        num_recycles: int | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[AlphaFold2Casp14Prediction, ...]:
        r"""Generate checkpoint-labelled predictions in model and sample order."""
        generated: list[AlphaFold2Casp14Prediction] = []
        for model_name, pipeline in self._models_in_generation_order():
            output = pipeline.forward(
                prepared,
                num_samples=num_samples,
                num_recycles=num_recycles,
                generator=generator,
            )
            result = pipeline.postprocess(prepared, output)
            generated.extend(
                AlphaFold2Casp14Prediction(
                    model_name=model_name,
                    sample_index=sample_index,
                    prediction=prediction,
                )
                for sample_index, prediction in enumerate(result.predictions)
            )
        return tuple(generated)

    def postprocess(
        self,
        prepared: PreparedInput[AlphaFold2Input],
        output: Sequence[AlphaFold2Casp14Prediction],
        *,
        models_to_relax: Literal["none", "best", "all"] = "best",
        platform: str = "CPU",
        platform_properties: Mapping[str, str] | None = None,
    ) -> AlphaFold2Casp14Result:
        r"""Rank ensemble predictions and optionally relax their structures."""
        if models_to_relax not in ("none", "best", "all"):
            fail("value_invalid", RequestRef("models_to_relax", str(models_to_relax)))
        ranked = tuple(
            sorted(
                output,
                key=lambda item: item.prediction.scores["mean_plddt"].value,
                reverse=True,
            )
        )

        if models_to_relax == "none":
            relax_indices: tuple[int, ...] = ()
        elif models_to_relax == "best":
            relax_indices = (0,)
        else:
            relax_indices = tuple(range(len(ranked)))

        relaxed = list(ranked)
        for index in relax_indices:
            candidate = relaxed[index]
            relaxed[index] = AlphaFold2Casp14Prediction(
                model_name=candidate.model_name,
                sample_index=candidate.sample_index,
                prediction=candidate.prediction,
                relaxation=self.relaxation.relax(
                    candidate.prediction.structure,
                    platform=platform,
                    platform_properties=platform_properties,
                ),
            )
        return AlphaFold2Casp14Result(ranked=tuple(relaxed))

    def fold(
        self,
        structure: Structure,
        *,
        msa: Mapping[str, MSA] | MsaCollection | None = None,
        templates: Sequence[Template] = (),
        num_samples: int = 1,
        num_recycles: int | None = None,
        models_to_relax: Literal["none", "best", "all"] = "best",
        platform: str = "CPU",
        platform_properties: Mapping[str, str] | None = None,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> AlphaFold2Casp14Result:
        r"""
        Predict, rank, and optionally relax the fixed CASP14 five-model ensemble.

        The structure is prepared once through ``model_1``'s Processor; every checkpoint consumes that same
        prepared input sequentially.

        Args:
            structure: The target whose residues form one protein chain.
            msa: Optional MSA pools by instance, or an exact plan.
            templates: Template evidence aligned to the target. Requires a learned template embedder in at least one
                ensemble member.
            num_samples: Number of predictions generated by each checkpoint.
            num_recycles: Number of trunk passes, including the initial pass.
                ``None`` uses each model's configured value.
            models_to_relax: Whether Amber relaxation is applied to no
                prediction, only the best prediction, or every prediction.
            platform: Exact OpenMM platform name passed to Amber relaxation.
            platform_properties: Properties passed directly to the selected
                OpenMM platform.
            seed: Optional MSA sampling seed, mutually exclusive with
                ``generator``.
            generator: Optional MSA sampling generator, mutually exclusive with
                ``seed``.

        Returns:
            Every prediction in stable descending mean-pLDDT order, including
                checkpoint identity, sample identity, and any relaxation result.
        """
        if models_to_relax not in ("none", "best", "all"):
            fail("value_invalid", RequestRef("models_to_relax", str(models_to_relax)))
        generator = resolve_generator(device=self.model_1.processor.device, seed=seed, generator=generator)
        prepared = self.prepare(structure, msa=msa, templates=templates)
        output = self.forward(
            prepared,
            num_samples=num_samples,
            num_recycles=num_recycles,
            generator=generator,
        )
        return self.postprocess(
            prepared,
            output,
            models_to_relax=models_to_relax,
            platform=platform,
            platform_properties=platform_properties,
        )

    def _models_in_generation_order(self) -> tuple[tuple[str, AlphaFold2Pipeline], ...]:
        r"""Return the five monomer pipelines paired with their canonical checkpoint names."""
        return (
            ("model_1", self.model_1),
            ("model_2", self.model_2),
            ("model_3", self.model_3),
            ("model_4", self.model_4),
            ("model_5", self.model_5),
        )


def sample_alphafold2(
    input: InputT,
    model: Callable[[InputT, int | None, torch.Generator | None], AlphaFold2Output],
    *,
    device: torch.device,
    num_samples: int = 1,
    num_recycles: int | None = None,
    generator: torch.Generator | None = None,
) -> tuple[AlphaFold2Output, ...]:
    r"""
    Execute independent AlphaFold 2 samples with one child stream per model call.

    Args:
        input: Prepared model input shared across samples.
        model: Callable running one forward pass from ``(input, num_recycles, generator)``.
        device: Device used to construct per-sample child generators.
        num_samples: Number of independent samples to execute.
        num_recycles: Number of recycling passes forwarded to ``model``.
        generator: Optional root generator from which per-sample child streams are drawn.

    Returns:
        Tuple of raw [`AlphaFold2Output`][] instances in sample order.
    """
    num_samples = operator.index(num_samples)
    if num_samples < 1:
        fail("value_invalid", RequestRef("num_samples", str(num_samples)))
    return tuple(model(input, num_recycles, _sample_generator(generator, device)) for _ in range(num_samples))


def _sample_generator(root: torch.Generator | None, device: torch.device) -> torch.Generator | None:
    r"""Draw one independent per-sample generator from the root stream."""
    if root is None:
        return None
    subseed = int(torch.randint(0, 2**63 - 1, (1,), generator=root, device=root.device).item())
    return torch.Generator(device=device).manual_seed(subseed)


def _residue_axis(prepared: PreparedInput) -> tuple[ComponentRef, ...]:
    r"""Return component references along the prepared residue axis."""
    return prepared.context.structure.system.component_refs(prepared.context.slots.layout.token_component)


def _decode_sample(prepared: PreparedInput, sample: AlphaFold2Output) -> Structure:
    r"""Decode one sample's predicted atom37 coordinates onto the prepared target."""
    coordinates = sample.final_atom_positions[0].detach().cpu().double().numpy().reshape(-1, 3)
    valid = (sample.final_atom_mask[0] > 0).cpu().numpy().reshape(-1)
    return decode_coordinates(prepared, coordinates, valid=valid)[0]


def _predicted_aligned_error(logits: Tensor, config: AlphaFold2Config | AlphaFold2MultimerConfig) -> np.ndarray:
    r"""Return expected aligned error in angstrom for one AlphaFold 2 example."""
    logits = logits.detach()
    max_error = config.heads.predicted_aligned_error.max_error_bin
    breaks = torch.linspace(0.0, max_error, logits.shape[-1] - 1, device=logits.device, dtype=logits.dtype)
    step = breaks[1] - breaks[0]
    centers = torch.cat([breaks + step / 2, breaks[-1:] + 3 * step / 2])
    return floating_numpy(categorical_expectation(logits.softmax(dim=-1), centers))


def _decode_monomer_outputs(
    prepared: PreparedInput[AlphaFold2Input] | PreparedInput[AlphaFold2InitialGuessInput],
    output: Sequence[AlphaFold2Output],
    config: AlphaFold2Config,
    *,
    backend: str = "auto",
) -> FoldResult:
    r"""Decode monomer-family raw outputs into generation-ordered predictions."""
    residue_mask = prepared.features.residue_mask[0]
    axis = _residue_axis(prepared)
    predictions = []
    for sample in output:
        plddt = floating_numpy(plddt_from_logits(sample.plddt_logits[0].detach()))
        scores = {"mean_plddt": Score(float(plddt.mean()), preferred="higher")}
        pair_metrics: dict[str, PairMetric] = {}
        if sample.pae_logits is not None:
            ptm = alphafold2_predicted_tm_score(sample.pae_logits[0], residue_mask, config, backend=backend)
            scores["ptm"] = Score(ptm, preferred="higher")
            pae = _predicted_aligned_error(sample.pae_logits[0], config)
            pair_metrics["pae"] = PairMetric(values=pae, row_axis=axis, column_axis=axis, unit="angstrom")
        predictions.append(
            FoldPrediction(
                structure=_decode_sample(prepared, sample),
                scores=scores,
                metrics={"plddt": Metric(values=plddt, axis=axis)},
                pair_metrics=pair_metrics,
            )
        )
    return FoldResult(predictions=tuple(predictions))


@dataclass(eq=False)
class AlphaFold2Casp14Prediction:
    r"""
    One ranked prediction from the fixed five-model CASP14 ensemble.

    Attributes:
        model_name: Official checkpoint name, from ``"model_1"`` through
            ``"model_5"``.
        sample_index: Zero-based sample index within that checkpoint.
        prediction: Decoded AlphaFold 2 prediction.
        relaxation: Amber result when this ranked prediction was selected for
            relaxation.
    """

    model_name: str
    sample_index: int
    prediction: FoldPrediction
    relaxation: AlphaFold2RelaxationResult | None = None


@dataclass(eq=False)
class AlphaFold2Casp14Result(FoldResult):
    r"""
    Complete stable ranking from the fixed five-model CASP14 ensemble.

    Attributes:
        predictions: Decoded predictions in checkpoint and sample generation order.
        ranked: Predictions in descending mean-pLDDT order, with checkpoint and
            sample generation order breaking ties.
    """

    predictions: tuple[FoldPrediction, ...] = field(init=False)
    ranked: tuple[AlphaFold2Casp14Prediction, ...]

    @property
    def best(self) -> AlphaFold2Casp14Prediction:
        r"""Return the highest-ranked prediction."""
        return self.ranked[0]

    def __post_init__(self) -> None:
        self.predictions = tuple(
            item.prediction for item in sorted(self.ranked, key=lambda item: (item.model_name, item.sample_index))
        )


# ---------------------------------------------------------------------------
# Amber/OpenMM relaxation and structural-violation evaluation.

# The equations and default minimization parameters follow DeepMind AlphaFold revision
# ``c77e5d2a8961d1a353632c462914ff0a32a950f6``. OpenMM and PDBFixer are imported only when
# relaxation is requested; violation evaluation itself is an ordinary PyTorch calculation
# over a canonical ``Structure``.


_CA_C_N_COSINE = -0.4473


_CA_C_N_STDDEV = 0.0311


_C_N_CA_COSINE = -0.5203


_C_N_CA_STDDEV = 0.0353


_C_N_LENGTH = (1.329, 1.341)


_C_N_STDDEV = (0.014, 0.016)


_VAN_DER_WAALS_RADIUS = {"C": 1.7, "N": 1.55, "O": 1.52, "S": 1.8}


_STEREOCHEMICAL_PROPS = r"""
Bond			Residue		Mean		StdDev
CA-CB			ALA		1.520		0.021
N-CA			ALA		1.459		0.020
CA-C			ALA		1.525		0.026
C-O			ALA		1.229		0.019
CA-CB			ARG		1.535		0.022
CB-CG			ARG		1.521		0.027
CG-CD			ARG		1.515		0.025
CD-NE			ARG		1.460		0.017
NE-CZ			ARG		1.326		0.013
CZ-NH1			ARG		1.326		0.013
CZ-NH2			ARG		1.326		0.013
N-CA			ARG		1.459		0.020
CA-C			ARG		1.525		0.026
C-O			ARG		1.229		0.019
CA-CB			ASN		1.527		0.026
CB-CG			ASN		1.506		0.023
CG-OD1			ASN		1.235		0.022
CG-ND2			ASN		1.324		0.025
N-CA			ASN		1.459		0.020
CA-C			ASN		1.525		0.026
C-O			ASN		1.229		0.019
CA-CB			ASP		1.535		0.022
CB-CG			ASP		1.513		0.021
CG-OD1			ASP		1.249		0.023
CG-OD2			ASP		1.249		0.023
N-CA			ASP		1.459		0.020
CA-C			ASP		1.525		0.026
C-O			ASP		1.229		0.019
CA-CB			CYS		1.526		0.013
CB-SG			CYS		1.812		0.016
N-CA			CYS		1.459		0.020
CA-C			CYS		1.525		0.026
C-O			CYS		1.229		0.019
CA-CB			GLU		1.535		0.022
CB-CG			GLU		1.517		0.019
CG-CD			GLU		1.515		0.015
CD-OE1			GLU		1.252		0.011
CD-OE2			GLU		1.252		0.011
N-CA			GLU		1.459		0.020
CA-C			GLU		1.525		0.026
C-O			GLU		1.229		0.019
CA-CB			GLN		1.535		0.022
CB-CG			GLN		1.521		0.027
CG-CD			GLN		1.506		0.023
CD-OE1			GLN		1.235		0.022
CD-NE2			GLN		1.324		0.025
N-CA			GLN		1.459		0.020
CA-C			GLN		1.525		0.026
C-O			GLN		1.229		0.019
N-CA			GLY		1.456		0.015
CA-C			GLY		1.514		0.016
C-O			GLY		1.232		0.016
CA-CB			HIS		1.535		0.022
CB-CG			HIS		1.492		0.016
CG-ND1			HIS		1.369		0.015
CG-CD2			HIS		1.353		0.017
ND1-CE1			HIS		1.343		0.025
CD2-NE2			HIS		1.415		0.021
CE1-NE2			HIS		1.322		0.023
N-CA			HIS		1.459		0.020
CA-C			HIS		1.525		0.026
C-O			HIS		1.229		0.019
CA-CB			ILE		1.544		0.023
CB-CG1			ILE		1.536		0.028
CB-CG2			ILE		1.524		0.031
CG1-CD1			ILE		1.500		0.069
N-CA			ILE		1.459		0.020
CA-C			ILE		1.525		0.026
C-O			ILE		1.229		0.019
CA-CB			LEU		1.533		0.023
CB-CG			LEU		1.521		0.029
CG-CD1			LEU		1.514		0.037
CG-CD2			LEU		1.514		0.037
N-CA			LEU		1.459		0.020
CA-C			LEU		1.525		0.026
C-O			LEU		1.229		0.019
CA-CB			LYS		1.535		0.022
CB-CG			LYS		1.521		0.027
CG-CD			LYS		1.520		0.034
CD-CE			LYS		1.508		0.025
CE-NZ			LYS		1.486		0.025
N-CA			LYS		1.459		0.020
CA-C			LYS		1.525		0.026
C-O			LYS		1.229		0.019
CA-CB			MET		1.535		0.022
CB-CG			MET		1.509		0.032
CG-SD			MET		1.807		0.026
SD-CE			MET		1.774		0.056
N-CA			MET		1.459		0.020
CA-C			MET		1.525		0.026
C-O			MET		1.229		0.019
CA-CB			PHE		1.535		0.022
CB-CG			PHE		1.509		0.017
CG-CD1			PHE		1.383		0.015
CG-CD2			PHE		1.383		0.015
CD1-CE1			PHE		1.388		0.020
CD2-CE2			PHE		1.388		0.020
CE1-CZ			PHE		1.369		0.019
CE2-CZ			PHE		1.369		0.019
N-CA			PHE		1.459		0.020
CA-C			PHE		1.525		0.026
C-O			PHE		1.229		0.019
CA-CB			PRO		1.531		0.020
CB-CG			PRO		1.495		0.050
CG-CD			PRO		1.502		0.033
CD-N			PRO		1.474		0.014
N-CA			PRO		1.468		0.017
CA-C			PRO		1.524		0.020
C-O			PRO		1.228		0.020
CA-CB			SER		1.525		0.015
CB-OG			SER		1.418		0.013
N-CA			SER		1.459		0.020
CA-C			SER		1.525		0.026
C-O			SER		1.229		0.019
CA-CB			THR		1.529		0.026
CB-OG1			THR		1.428		0.020
CB-CG2			THR		1.519		0.033
N-CA			THR		1.459		0.020
CA-C			THR		1.525		0.026
C-O			THR		1.229		0.019
CA-CB			TRP		1.535		0.022
CB-CG			TRP		1.498		0.018
CG-CD1			TRP		1.363		0.014
CG-CD2			TRP		1.432		0.017
CD1-NE1			TRP		1.375		0.017
NE1-CE2			TRP		1.371		0.013
CD2-CE2			TRP		1.409		0.012
CD2-CE3			TRP		1.399		0.015
CE2-CZ2			TRP		1.393		0.017
CE3-CZ3			TRP		1.380		0.017
CZ2-CH2			TRP		1.369		0.019
CZ3-CH2			TRP		1.396		0.016
N-CA			TRP		1.459		0.020
CA-C			TRP		1.525		0.026
C-O			TRP		1.229		0.019
CA-CB			TYR		1.535		0.022
CB-CG			TYR		1.512		0.015
CG-CD1			TYR		1.387		0.013
CG-CD2			TYR		1.387		0.013
CD1-CE1			TYR		1.389		0.015
CD2-CE2			TYR		1.389		0.015
CE1-CZ			TYR		1.381		0.013
CE2-CZ			TYR		1.381		0.013
CZ-OH			TYR		1.374		0.017
N-CA			TYR		1.459		0.020
CA-C			TYR		1.525		0.026
C-O			TYR		1.229		0.019
CA-CB			VAL		1.543		0.021
CB-CG1			VAL		1.524		0.021
CB-CG2			VAL		1.524		0.021
N-CA			VAL		1.459		0.020
CA-C			VAL		1.525		0.026
C-O			VAL		1.229		0.019
-

Angle			Residue		Mean		StdDev
N-CA-CB			ALA		110.1		1.4
CB-CA-C			ALA		110.1		1.5
N-CA-C			ALA		111.0		2.7
CA-C-O			ALA		120.1		2.1
N-CA-CB			ARG		110.6		1.8
CB-CA-C			ARG		110.4		2.0
CA-CB-CG		ARG		113.4		2.2
CB-CG-CD		ARG		111.6		2.6
CG-CD-NE		ARG		111.8		2.1
CD-NE-CZ		ARG		123.6		1.4
NE-CZ-NH1		ARG		120.3		0.5
NE-CZ-NH2		ARG		120.3		0.5
NH1-CZ-NH2		ARG		119.4		1.1
N-CA-C			ARG		111.0		2.7
CA-C-O			ARG		120.1		2.1
N-CA-CB			ASN		110.6		1.8
CB-CA-C			ASN		110.4		2.0
CA-CB-CG		ASN		113.4		2.2
CB-CG-ND2		ASN		116.7		2.4
CB-CG-OD1		ASN		121.6		2.0
ND2-CG-OD1		ASN		121.9		2.3
N-CA-C			ASN		111.0		2.7
CA-C-O			ASN		120.1		2.1
N-CA-CB			ASP		110.6		1.8
CB-CA-C			ASP		110.4		2.0
CA-CB-CG		ASP		113.4		2.2
CB-CG-OD1		ASP		118.3		0.9
CB-CG-OD2		ASP		118.3		0.9
OD1-CG-OD2		ASP		123.3		1.9
N-CA-C			ASP		111.0		2.7
CA-C-O			ASP		120.1		2.1
N-CA-CB			CYS		110.8		1.5
CB-CA-C			CYS		111.5		1.2
CA-CB-SG		CYS		114.2		1.1
N-CA-C			CYS		111.0		2.7
CA-C-O			CYS		120.1		2.1
N-CA-CB			GLU		110.6		1.8
CB-CA-C			GLU		110.4		2.0
CA-CB-CG		GLU		113.4		2.2
CB-CG-CD		GLU		114.2		2.7
CG-CD-OE1		GLU		118.3		2.0
CG-CD-OE2		GLU		118.3		2.0
OE1-CD-OE2		GLU		123.3		1.2
N-CA-C			GLU		111.0		2.7
CA-C-O			GLU		120.1		2.1
N-CA-CB			GLN		110.6		1.8
CB-CA-C			GLN		110.4		2.0
CA-CB-CG		GLN		113.4		2.2
CB-CG-CD		GLN		111.6		2.6
CG-CD-OE1		GLN		121.6		2.0
CG-CD-NE2		GLN		116.7		2.4
OE1-CD-NE2		GLN		121.9		2.3
N-CA-C			GLN		111.0		2.7
CA-C-O			GLN		120.1		2.1
N-CA-C			GLY		113.1		2.5
CA-C-O			GLY		120.6		1.8
N-CA-CB			HIS		110.6		1.8
CB-CA-C			HIS		110.4		2.0
CA-CB-CG		HIS		113.6		1.7
CB-CG-ND1		HIS		123.2		2.5
CB-CG-CD2		HIS		130.8		3.1
CG-ND1-CE1		HIS		108.2		1.4
ND1-CE1-NE2		HIS		109.9		2.2
CE1-NE2-CD2		HIS		106.6		2.5
NE2-CD2-CG		HIS		109.2		1.9
CD2-CG-ND1		HIS		106.0		1.4
N-CA-C			HIS		111.0		2.7
CA-C-O			HIS		120.1		2.1
N-CA-CB			ILE		110.8		2.3
CB-CA-C			ILE		111.6		2.0
CA-CB-CG1		ILE		111.0		1.9
CB-CG1-CD1		ILE		113.9		2.8
CA-CB-CG2		ILE		110.9		2.0
CG1-CB-CG2		ILE		111.4		2.2
N-CA-C			ILE		111.0		2.7
CA-C-O			ILE		120.1		2.1
N-CA-CB			LEU		110.4		2.0
CB-CA-C			LEU		110.2		1.9
CA-CB-CG		LEU		115.3		2.3
CB-CG-CD1		LEU		111.0		1.7
CB-CG-CD2		LEU		111.0		1.7
CD1-CG-CD2		LEU		110.5		3.0
N-CA-C			LEU		111.0		2.7
CA-C-O			LEU		120.1		2.1
N-CA-CB			LYS		110.6		1.8
CB-CA-C			LYS		110.4		2.0
CA-CB-CG		LYS		113.4		2.2
CB-CG-CD		LYS		111.6		2.6
CG-CD-CE		LYS		111.9		3.0
CD-CE-NZ		LYS		111.7		2.3
N-CA-C			LYS		111.0		2.7
CA-C-O			LYS		120.1		2.1
N-CA-CB			MET		110.6		1.8
CB-CA-C			MET		110.4		2.0
CA-CB-CG		MET		113.3		1.7
CB-CG-SD		MET		112.4		3.0
CG-SD-CE		MET		100.2		1.6
N-CA-C			MET		111.0		2.7
CA-C-O			MET		120.1		2.1
N-CA-CB			PHE		110.6		1.8
CB-CA-C			PHE		110.4		2.0
CA-CB-CG		PHE		113.9		2.4
CB-CG-CD1		PHE		120.8		0.7
CB-CG-CD2		PHE		120.8		0.7
CD1-CG-CD2		PHE		118.3		1.3
CG-CD1-CE1		PHE		120.8		1.1
CG-CD2-CE2		PHE		120.8		1.1
CD1-CE1-CZ		PHE		120.1		1.2
CD2-CE2-CZ		PHE		120.1		1.2
CE1-CZ-CE2		PHE		120.0		1.8
N-CA-C			PHE		111.0		2.7
CA-C-O			PHE		120.1		2.1
N-CA-CB			PRO		103.3		1.2
CB-CA-C			PRO		111.7		2.1
CA-CB-CG		PRO		104.8		1.9
CB-CG-CD		PRO		106.5		3.9
CG-CD-N			PRO		103.2		1.5
CA-N-CD			PRO		111.7		1.4
N-CA-C			PRO		112.1		2.6
CA-C-O			PRO		120.2		2.4
N-CA-CB			SER		110.5		1.5
CB-CA-C			SER		110.1		1.9
CA-CB-OG		SER		111.2		2.7
N-CA-C			SER		111.0		2.7
CA-C-O			SER		120.1		2.1
N-CA-CB			THR		110.3		1.9
CB-CA-C			THR		111.6		2.7
CA-CB-OG1		THR		109.0		2.1
CA-CB-CG2		THR		112.4		1.4
OG1-CB-CG2		THR		110.0		2.3
N-CA-C			THR		111.0		2.7
CA-C-O			THR		120.1		2.1
N-CA-CB			TRP		110.6		1.8
CB-CA-C			TRP		110.4		2.0
CA-CB-CG		TRP		113.7		1.9
CB-CG-CD1		TRP		127.0		1.3
CB-CG-CD2		TRP		126.6		1.3
CD1-CG-CD2		TRP		106.3		0.8
CG-CD1-NE1		TRP		110.1		1.0
CD1-NE1-CE2		TRP		109.0		0.9
NE1-CE2-CD2		TRP		107.3		1.0
CE2-CD2-CG		TRP		107.3		0.8
CG-CD2-CE3		TRP		133.9		0.9
NE1-CE2-CZ2		TRP		130.4		1.1
CE3-CD2-CE2		TRP		118.7		1.2
CD2-CE2-CZ2		TRP		122.3		1.2
CE2-CZ2-CH2		TRP		117.4		1.0
CZ2-CH2-CZ3		TRP		121.6		1.2
CH2-CZ3-CE3		TRP		121.2		1.1
CZ3-CE3-CD2		TRP		118.8		1.3
N-CA-C			TRP		111.0		2.7
CA-C-O			TRP		120.1		2.1
N-CA-CB			TYR		110.6		1.8
CB-CA-C			TYR		110.4		2.0
CA-CB-CG		TYR		113.4		1.9
CB-CG-CD1		TYR		121.0		0.6
CB-CG-CD2		TYR		121.0		0.6
CD1-CG-CD2		TYR		117.9		1.1
CG-CD1-CE1		TYR		121.3		0.8
CG-CD2-CE2		TYR		121.3		0.8
CD1-CE1-CZ		TYR		119.8		0.9
CD2-CE2-CZ		TYR		119.8		0.9
CE1-CZ-CE2		TYR		119.8		1.6
CE1-CZ-OH		TYR		120.1		2.7
CE2-CZ-OH		TYR		120.1		2.7
N-CA-C			TYR		111.0		2.7
CA-C-O			TYR		120.1		2.1
N-CA-CB			VAL		111.5		2.2
CB-CA-C			VAL		111.4		1.9
CA-CB-CG1		VAL		110.9		1.5
CA-CB-CG2		VAL		110.9		1.5
CG1-CB-CG2		VAL		110.9		1.6
N-CA-C			VAL		111.0		2.7
CA-C-O			VAL		120.1		2.1
-

Non-bonded distance     Minimum Dist    Tolerance
C-C                     3.4             1.5
C-N                     3.25            1.5
C-S                     3.5             1.5
C-O                     3.22            1.5
N-N                     3.1             1.5
N-S                     3.35            1.5
N-O                     3.07            1.5
O-S                     3.32            1.5
O-O                     3.04            1.5
S-S                     2.03            1.0
-

"""


_ExchangeAtom = tuple[str, str, str, str]


class AlphaFold2AmberRelaxation:
    r"""
    Restrained Amber minimization used by released AlphaFold 2 inference.

    Args:
        max_iterations: Maximum L-BFGS iterations per minimization. ``0`` leaves
            the iteration count unlimited.
        tolerance: OpenMM minimization force tolerance in kcal/(mol nm).
        stiffness: Heavy-atom restraint stiffness in kcal/(mol angstrom^2).
        exclude_residues: Zero-based residues excluded from the initial restraints.
        max_outer_iterations: Maximum violation-informed minimization iterations.
    """

    def __init__(
        self,
        *,
        max_iterations: int = 0,
        tolerance: float = 2.39,
        stiffness: float = 10.0,
        exclude_residues: Sequence[int] = (),
        max_outer_iterations: int = 3,
    ) -> None:
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.stiffness = stiffness
        self.exclude_residues = tuple(exclude_residues)
        self.max_outer_iterations = max_outer_iterations

    def relax(
        self,
        structure: Structure,
        *,
        platform: str = "CPU",
        platform_properties: Mapping[str, str] | None = None,
    ) -> AlphaFold2RelaxationResult:
        r"""
        Relax one decoded monomer structure.

        Args:
            structure: Unrelaxed standard linear AlphaFold 2 monomer prediction.
                Actual canonical heavy connectivity must match the standard sequence;
                nicks, cycles and additional links are rejected. Hydrogen counts
                and formal charges must be known. PDBFixer supplies
                missing heavy-atom coordinates and pH 7.0 hydrogens for Amber99SB
                minimization without altering the canonical heavy-atom connectivity.
                When the force-field protonation or net charge differs from
                ``structure.system``, only relaxed heavy-atom coordinates are written back
                onto the source chemical system and ``protonation_changed`` is ``True``.
            platform: Exact OpenMM platform name, such as ``"CPU"`` or ``"CUDA"``.
            platform_properties: Properties passed directly to the selected OpenMM
                platform.

        Returns:
            Relaxed structure, energies, displacement, and per-residue violations.
        """
        residue_types = _standard_linear_protein(structure.system)
        _known_protonation(structure.system)
        source_pdb, locations = _structure_pdb(structure)
        chemistry = _relaxation_chemistry(structure.system, locations)
        pdb_string = _clean_pdb(source_pdb)
        excluded = set(self.exclude_residues)
        final: _MinimizationResult | None = None
        violations = np.ones(len(residue_types), dtype=np.float32)
        num_iterations = 0
        while bool(violations.any()) and num_iterations < self.max_outer_iterations:
            final = _minimize(
                pdb_string,
                max_iterations=self.max_iterations,
                tolerance=self.tolerance,
                stiffness=self.stiffness,
                exclude_residues=excluded,
                platform=platform,
                platform_properties=platform_properties,
                chemistry=chemistry,
            )
            relaxed = _structure_from_openmm(
                structure,
                final.topology,
                final.positions,
                locations,
                include_hydrogens=not final.protonation_changed,
            )
            violations = alphafold2_structural_violations(relaxed)
            excluded.update(np.flatnonzero(violations).tolist())
            relaxed_pdb, _ = _structure_pdb(relaxed)
            pdb_string = _clean_pdb(relaxed_pdb)
            num_iterations += 1
        if final is None:
            fail("value_invalid", RequestRef("max_outer_iterations", str(self.max_outer_iterations)))
        relaxed = _structure_from_openmm(
            structure,
            final.topology,
            final.positions,
            locations,
            include_hydrogens=not final.protonation_changed,
        )
        displacement = final.initial_positions - final.positions
        rmsd = float(np.sqrt(np.square(displacement).sum() / len(displacement)))
        return AlphaFold2RelaxationResult(
            structure=relaxed,
            structural_violations=violations,
            initial_energy=final.initial_energy,
            final_energy=final.final_energy,
            rmsd=rmsd,
            num_iterations=num_iterations,
            protonation_changed=final.protonation_changed,
            force_field_net_charge=final.force_field_net_charge,
        )


def alphafold2_structural_violations(structure: Structure) -> NDArray[Any]:
    r"""
    Return AlphaFold 2's hard structural-violation mask for one monomer.

    The mask combines peptide bond/angle violations, between-residue clashes, and within-residue bond, angle, and
    clash violations. Its row order follows the monomer's component order. A chemistry other than one standard linear
    protein chain is refused before the linear-neighbour terms are computed.

    Args:
        structure: Standard linear monomer structure to evaluate.

    Returns:
        Per-residue float32 violation indicator mask.
    """
    system = structure.system
    residue_type_indices = _standard_linear_protein(system)
    ids = system.text("component", system.component_symbol).tolist()
    names = system.reference_atom_names().tolist()
    pointer = system.component_atom_ptr
    coordinates = torch.from_numpy(structure.coordinates.copy())
    coordinate_mask = structure.coordinate_mask
    positions = torch.zeros(len(ids), 14, 3, dtype=coordinates.dtype)
    exists = torch.zeros(len(ids), 14, dtype=torch.bool)
    for residue, component_id in enumerate(ids):
        slots = residue_constants.AMINO_ACID_ATOM14_NAMES[component_id]
        for atom in range(int(pointer[residue]), int(pointer[residue + 1])):
            if names[atom] in slots and coordinate_mask[atom]:
                slot = slots.index(names[atom])
                positions[residue, slot] = coordinates[atom]
                exists[residue, slot] = True
    residue_types = torch.from_numpy(residue_type_indices)
    connection = _connection_violations(positions, exists, residue_types)
    between = _between_residue_clashes(positions, exists, residue_types)
    within = _within_residue_violations(positions, exists, residue_types)
    return torch.stack((connection, between, within)).any(dim=0).to(dtype=positions.dtype).numpy()


def _standard_linear_protein(system: MolecularSystem) -> NDArray[np.int64]:
    r"""Validate one linear chain of standard amino acids and return its residue-type indices."""
    s = system.arrays()
    count = len(s["component_symbol"])
    if len(s["instance_symbol"]) != 1:
        fail("model_capacity", RequestRef("instances", str(len(s["instance_symbol"]))))
    classes = token_classes(system)
    residue_types = residue_constants.AMINO_ACID_TYPE_BY_TOKEN[classes.token]
    standard = (residue_types < residue_constants.NUM_AMINO_ACID_TYPES) & (classes.encoding == Encoding.EXACT)
    if not standard.all():
        fail("model_capacity", StructureRef(instance=0, component=int(np.flatnonzero(~standard)[0])))
    complete = s["component_topology_complete"] & s["component_heavy_atoms_complete"]
    complete &= s["instance_connections_complete"][0]
    if not complete.all():
        fail("prepare_incomplete_topology", StructureRef(instance=0, component=int(np.flatnonzero(~complete)[0])))
    owner = pointer_to_index(s["component_atom_ptr"])
    names = system.reference_atom_names()
    first, second = s["edge_index"].astype(np.int64)
    between = owner[first] != owner[second]
    first, second = first[between], second[between]
    earlier = np.where(owner[first] < owner[second], first, second)
    later = np.where(owner[first] < owner[second], second, first)
    peptide = (owner[later] == owner[earlier] + 1) & (names[earlier] == "C") & (names[later] == "N")
    chain = peptide.all() and np.array_equal(np.sort(owner[earlier]), np.arange(count - 1))
    if not chain or len(s["external_atom"]):
        fail("model_capacity", RequestRef("relaxation", "a protein graph other than one linear chain"))
    return residue_types


def _known_protonation(system: MolecularSystem) -> None:
    r"""Require known hydrogens, formal charges, and implicit hydrogens across the system."""
    s = system.arrays()
    complete = system.component_hydrogens_complete
    if not complete.all():
        fail("prepare_incomplete_topology", StructureRef(instance=0, component=int(np.flatnonzero(~complete)[0])))
    for column in ("formal_charge", "implicit_hydrogens"):  # a canonical zero is never compared as a value
        unknown = ~known(s[f"{column}_state"])
        if unknown.any():
            fail("prepare_unknown_feature", StructureRef(atom=int(np.flatnonzero(unknown)[0])), column=column)


@cache
def _atom14_bounds() -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    lines = iter(_STEREOCHEMICAL_PROPS.strip().splitlines())
    next(lines)
    bonds: dict[str, list[_Bond]] = {}
    for line in lines:
        if line.strip() == "-":
            break
        bond_atoms, residue, bond_length, bond_stddev = line.split()
        atom1, atom2 = bond_atoms.split("-")
        bonds.setdefault(residue, []).append(_Bond(atom1, atom2, float(bond_length), float(bond_stddev)))
    next(lines)
    next(lines)
    angles: dict[str, list[tuple[str, str, str, float, float]]] = {}
    for line in lines:
        if line.strip() == "-":
            break
        angle_atoms, residue, degrees, stddev_degrees = line.split()
        atom1, atom2, atom3 = angle_atoms.split("-")
        angles.setdefault(residue, []).append(
            (
                atom1,
                atom2,
                atom3,
                math.radians(float(degrees)),
                math.radians(float(stddev_degrees)),
            )
        )

    lower = np.zeros((21, 14, 14), dtype=np.float32)
    upper = np.zeros((21, 14, 14), dtype=np.float32)
    for residue_type, one_letter in enumerate(residue_constants.AMINO_ACID_ONE_LETTER_CODES):
        residue = residue_constants.AMINO_ACID_ONE_TO_THREE[one_letter]
        atom_names = residue_constants.AMINO_ACID_ATOM14_NAMES[residue]
        for atom1_index, atom1 in enumerate(atom_names):
            if not atom1:
                continue
            for atom2_index, atom2 in enumerate(atom_names):
                if not atom2 or atom1_index == atom2_index:
                    continue
                lower[residue_type, atom1_index, atom2_index] = (
                    _VAN_DER_WAALS_RADIUS[atom1[0]] + _VAN_DER_WAALS_RADIUS[atom2[0]] - 1.5
                )
                upper[residue_type, atom1_index, atom2_index] = 1e10

        bond_by_atoms = {frozenset((bond.atom1, bond.atom2)): bond for bond in bonds[residue]}
        bounded = list(bonds[residue])
        for atom1, atom2, atom3, angle, angle_stddev in angles[residue]:
            bond1 = bond_by_atoms[frozenset((atom1, atom2))]
            bond2 = bond_by_atoms[frozenset((atom2, atom3))]
            length = math.sqrt(bond1.length**2 + bond2.length**2 - 2.0 * bond1.length * bond2.length * math.cos(angle))
            scale = 0.5 / length
            derivative_angle = 2.0 * bond1.length * bond2.length * math.sin(angle) * scale
            derivative_bond1 = (2.0 * bond1.length - 2.0 * bond2.length * math.cos(angle)) * scale
            derivative_bond2 = (2.0 * bond2.length - 2.0 * bond1.length * math.cos(angle)) * scale
            stddev = math.sqrt(
                (derivative_angle * angle_stddev) ** 2
                + (derivative_bond1 * bond1.stddev) ** 2
                + (derivative_bond2 * bond2.stddev) ** 2
            )
            bounded.append(_Bond(atom1, atom3, length, stddev))
        for bond in bounded:
            atom1_index = atom_names.index(bond.atom1)
            atom2_index = atom_names.index(bond.atom2)
            lower_bound = bond.length - 12.0 * bond.stddev
            upper_bound = bond.length + 12.0 * bond.stddev
            lower[residue_type, atom1_index, atom2_index] = lower_bound
            lower[residue_type, atom2_index, atom1_index] = lower_bound
            upper[residue_type, atom1_index, atom2_index] = upper_bound
            upper[residue_type, atom2_index, atom1_index] = upper_bound
    return lower, upper


def _connection_violations(positions: Tensor, exists: Tensor, residue_types: Tensor) -> Tensor:
    num_residues = positions.shape[0]
    this_ca = positions[:-1, 1]
    this_c = positions[:-1, 2]
    next_n = positions[1:, 0]
    next_ca = positions[1:, 1]
    c_n_length = torch.sqrt(1e-6 + torch.square(this_c - next_n).sum(dim=-1))
    is_proline = residue_types[1:] == residue_constants.AMINO_ACID_ONE_LETTER_CODES.index("P")
    expected_length = torch.where(is_proline, _C_N_LENGTH[1], _C_N_LENGTH[0])
    length_stddev = torch.where(is_proline, _C_N_STDDEV[1], _C_N_STDDEV[0])
    c_n = (
        exists[:-1, 2]
        & exists[1:, 0]
        & (torch.sqrt(1e-6 + torch.square(c_n_length - expected_length)) > 12.0 * length_stddev)
    )

    ca_c_length = torch.sqrt(1e-6 + torch.square(this_ca - this_c).sum(dim=-1))
    n_ca_length = torch.sqrt(1e-6 + torch.square(next_n - next_ca).sum(dim=-1))
    c_ca_unit = (this_ca - this_c) / ca_c_length[:, None]
    c_n_unit = (next_n - this_c) / c_n_length[:, None]
    n_ca_unit = (next_ca - next_n) / n_ca_length[:, None]
    ca_c_n = (
        exists[:-1, 1]
        & exists[:-1, 2]
        & exists[1:, 0]
        & (torch.sqrt(1e-6 + torch.square((c_ca_unit * c_n_unit).sum(dim=-1) - _CA_C_N_COSINE)) > 12.0 * _CA_C_N_STDDEV)
    )
    c_n_ca = (
        exists[:-1, 2]
        & exists[1:, 0]
        & exists[1:, 1]
        & (
            torch.sqrt(1e-6 + torch.square(((-c_n_unit) * n_ca_unit).sum(dim=-1) - _C_N_CA_COSINE))
            > 12.0 * _C_N_CA_STDDEV
        )
    )
    pair_violations = c_n | ca_c_n | c_n_ca
    per_residue = torch.zeros(num_residues, dtype=torch.bool)
    per_residue[:-1] |= pair_violations
    per_residue[1:] |= pair_violations
    return per_residue


@cache
def _atom14_radii() -> Tensor:
    radius_by_residue_type = torch.zeros(21, 14)
    for residue_type, one_letter in enumerate(residue_constants.AMINO_ACID_ONE_LETTER_CODES):
        component_id = residue_constants.AMINO_ACID_ONE_TO_THREE[one_letter]
        for atom_index, atom_name in enumerate(residue_constants.AMINO_ACID_ATOM14_NAMES[component_id]):
            if atom_name:
                radius_by_residue_type[residue_type, atom_index] = _VAN_DER_WAALS_RADIUS[atom_name[0]]
    return radius_by_residue_type


def _between_residue_clashes(positions: Tensor, exists: Tensor, residue_types: Tensor) -> Tensor:
    r"""Check heavy-atom overlaps between non-bonded residues in a linear chain."""
    num_residues = positions.shape[0]
    distances = torch.sqrt(
        1e-10 + torch.square(positions[:, None, :, None, :] - positions[None, :, None, :, :]).sum(dim=-1)
    )
    residue_index = torch.arange(num_residues)
    valid = (
        exists[:, None, :, None]
        & exists[None, :, None, :]
        & (residue_index[:, None, None, None] < residue_index[None, :, None, None])
    )
    radii = _atom14_radii()[residue_types] * exists
    neighbour = residue_index[:, None] + 1 == residue_index[None, :]
    c_n_bond = torch.zeros_like(valid)
    c_n_bond[:, :, 2, 0] = neighbour
    valid &= ~c_n_bond
    lower_bound = radii[:, None, :, None] + radii[None, :, None, :]
    clashes = valid & (distances < lower_bound - 1.5)
    per_atom = clashes.any(dim=(0, 2)) | clashes.any(dim=(1, 3))
    return per_atom.any(dim=-1)


def _within_residue_violations(positions: Tensor, exists: Tensor, residue_types: Tensor) -> Tensor:
    lower, upper = _atom14_bounds()
    lower_bound = torch.from_numpy(lower)[residue_types]
    upper_bound = torch.from_numpy(upper)[residue_types]
    distances = torch.sqrt(1e-10 + torch.square(positions[:, :, None, :] - positions[:, None, :, :]).sum(dim=-1))
    valid = ~torch.eye(14, dtype=torch.bool)[None] & exists[:, :, None] & exists[:, None, :]
    violations = valid & ((distances < lower_bound) | (distances > upper_bound))
    return (violations.any(dim=1) | violations.any(dim=2)).any(dim=-1)


def _structure_pdb(structure: Structure) -> tuple[str, dict[int, tuple[str, str, str]]]:
    r"""The placed heavy atoms as a PDB exchange file, and the (chain, number, insertion) address of each component."""
    system = structure.system
    s = system.arrays()
    count = len(s["component_symbol"])
    if count > 9999:
        fail("model_capacity", RequestRef("residues", str(count)), limit=9999)
    preferred = str(system.text("instance", s["instance_symbol"])[0])
    chain_id = preferred if len(preferred) == 1 and preferred.isalnum() else "A"
    ids = system.text("component", s["component_symbol"]).tolist()
    names = system.reference_atom_names().tolist()
    occupancy = np.where(known(structure.occupancy_state), structure.occupancy, 1.0)
    b_factor = np.where(known(structure.b_factor_state), structure.b_factor, 0.0)
    lines: list[str] = []
    locations: dict[int, tuple[str, str, str]] = {}
    serial = 0
    for component in range(count):
        # OpenMM addresses this temporary exchange file by chain/number/insertion. Use unique local addresses and keep
        # their component mapping; source author identifiers can repeat or be non-numeric and stay on the Structure.
        number = component + 1
        locations[component] = (chain_id, str(number), "")
        for atom in range(int(s["component_atom_ptr"][component]), int(s["component_atom_ptr"][component + 1])):
            atomic_number = int(s["atomic_number"][atom])
            if atomic_number == 1 or not structure.coordinate_mask[atom]:
                continue
            serial += 1
            element = ELEMENTS[atomic_number].upper()
            name = names[atom][:4]
            if len(name) < 4:
                name = f" {name:<3}" if len(element) == 1 and not name[0].isdigit() else f"{name:<4}"
            charge = int(s["formal_charge"][atom])
            charge_text = "  " if charge == 0 or abs(charge) > 9 else f"{abs(charge)}{'+' if charge > 0 else '-'}"
            x, y, z = structure.coordinates[atom].tolist()
            lines.append(
                f"ATOM  {serial:>5} {name} {ids[component][:3]:>3} {chain_id}{number:>4}    "
                f"{x:>8.3f}{y:>8.3f}{z:>8.3f}{occupancy[atom]:>6.2f}{b_factor[atom]:>6.2f}          "
                f"{element:>2}{charge_text:>2}"
            )
    lines.append("END")
    return "\n".join(lines) + "\n", locations


def _clean_pdb(pdb_string: str) -> str:
    import pdbfixer
    from openmm import app

    fixer = pdbfixer.PDBFixer(pdbfile=io.StringIO(pdb_string))
    fixer.findMissingResidues()
    fixer.findMissingAtoms()
    fixer.addMissingAtoms(seed=0)
    fixer.addMissingHydrogens()
    output = io.StringIO()
    app.PDBFile.writeFile(fixer.topology, fixer.positions, output, keepIds=True)
    return output.getvalue()


def _relaxation_chemistry(system: MolecularSystem, locations: dict[int, tuple[str, str, str]]) -> _RelaxationChemistry:
    r"""Extract canonical heavy-atom bonds, hydrogen counts, and net formal charge."""
    s = system.arrays()
    owner = pointer_to_index(s["component_atom_ptr"])
    names = system.reference_atom_names().tolist()
    heavy = s["atomic_number"] != 1
    addresses = {int(atom): (*locations[int(owner[atom])], names[atom]) for atom in np.flatnonzero(heavy)}
    hydrogens = s["implicit_hydrogens"].astype(np.int64)
    first, second = s["edge_index"].astype(np.int64)
    np.add.at(hydrogens, first[heavy[first] & ~heavy[second]], 1)
    np.add.at(hydrogens, second[heavy[second] & ~heavy[first]], 1)
    edges = frozenset(
        frozenset((addresses[a], addresses[b]))
        for a, b in zip(first.tolist(), second.tolist())
        if a in addresses and b in addresses
    )
    counts = {address: int(hydrogens[atom]) for atom, address in addresses.items()}
    return _RelaxationChemistry(edges, counts, int(s["formal_charge"].astype(np.int64).sum()))


def _check_openmm_chemistry(topology, chemistry: _RelaxationChemistry) -> bool:
    def address(atom) -> _ExchangeAtom:
        return atom.residue.chain.id, atom.residue.id, atom.residue.insertionCode.strip(), atom.name

    heavy_bonds = set()
    hydrogens = {address(atom): 0 for atom in topology.atoms() if atom.element.atomic_number != 1}
    for first, second in topology.bonds():
        if first.element.atomic_number == 1:
            hydrogens[address(second)] += 1
        elif second.element.atomic_number == 1:
            hydrogens[address(first)] += 1
        else:
            heavy_bonds.add(frozenset((address(first), address(second))))
    if heavy_bonds != chemistry.heavy_bonds:
        fail("model_capacity", RequestRef("relaxation", "the force-field topology changes the heavy-atom connectivity"))
    return hydrogens == chemistry.hydrogens


def _minimize(
    pdb_string: str,
    *,
    max_iterations: int,
    tolerance: float,
    stiffness: float,
    exclude_residues: set[int],
    platform: str,
    platform_properties: Mapping[str, str] | None,
    chemistry: _RelaxationChemistry,
) -> _MinimizationResult:
    import openmm
    from openmm import app, unit

    pdb = app.PDBFile(io.StringIO(pdb_string))
    hydrogens_match = _check_openmm_chemistry(pdb.topology, chemistry)
    force_field = app.ForceField("amber99sb.xml")
    system = force_field.createSystem(pdb.topology, constraints=app.HBonds)
    nonbonded = next(force for force in system.getForces() if isinstance(force, openmm.NonbondedForce))
    net_charge = float(
        sum(
            nonbonded.getParticleParameters(index)[0].value_in_unit(unit.elementary_charge)
            for index in range(nonbonded.getNumParticles())
        )
    )
    charge_matches = bool(np.isclose(net_charge, chemistry.formal_charge, rtol=0.0, atol=1e-4))
    protonation_changed = not (hydrogens_match and charge_matches)
    if stiffness > 0.0:
        force = openmm.CustomExternalForce("0.5 * k * ((x-x0)^2 + (y-y0)^2 + (z-z0)^2)")
        force.addGlobalParameter("k", stiffness * unit.kilocalories_per_mole / unit.angstroms**2)
        for parameter in ("x0", "y0", "z0"):
            force.addPerParticleParameter(parameter)
        for atom_index, atom in enumerate(pdb.topology.atoms()):
            if atom.residue.index not in exclude_residues and atom.element.name != "hydrogen":
                force.addParticle(atom_index, pdb.positions[atom_index])
        system.addForce(force)

    integrator = openmm.LangevinIntegrator(0, 0.01, 0.0)
    selected_platform = openmm.Platform.getPlatformByName(platform)
    if platform_properties is None:
        simulation = app.Simulation(pdb.topology, system, integrator, selected_platform)
    else:
        simulation = app.Simulation(
            pdb.topology,
            system,
            integrator,
            selected_platform,
            dict(platform_properties),
        )
    simulation.context.setPositions(pdb.positions)
    initial = simulation.context.getState(getEnergy=True, getPositions=True)
    simulation.minimizeEnergy(
        maxIterations=max_iterations,
        tolerance=tolerance * unit.kilocalories_per_mole / unit.nanometer,
    )
    final = simulation.context.getState(getEnergy=True, getPositions=True)
    positions = final.getPositions(asNumpy=True)
    return _MinimizationResult(
        topology=simulation.topology,
        positions=np.asarray(positions.value_in_unit(unit.angstroms)),
        initial_positions=np.asarray(initial.getPositions(asNumpy=True).value_in_unit(unit.angstroms)),
        initial_energy=float(initial.getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole)),
        final_energy=float(final.getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole)),
        protonation_changed=protonation_changed,
        force_field_net_charge=net_charge,
    )


def _structure_from_openmm(
    source: Structure,
    topology: _OpenMMTopology,
    positions: NDArray,
    locations: dict[int, tuple[str, str, str]],
    *,
    include_hydrogens: bool,
) -> Structure:
    r"""Write relaxed OpenMM coordinates back onto the canonical source structure."""
    system = source.system
    names = system.reference_atom_names().tolist()
    pointer = system.component_atom_ptr
    atom_by_address = {
        (*address, names[atom]): atom
        for component, address in locations.items()
        for atom in range(int(pointer[component]), int(pointer[component + 1]))
    }
    atoms, coordinates = [], []
    for openmm_atom, coordinate in zip(topology.atoms(), positions, strict=True):
        if not include_hydrogens and openmm_atom.element.atomic_number == 1:
            continue
        residue = openmm_atom.residue
        atom = atom_by_address.get((residue.chain.id, residue.id, residue.insertionCode.strip(), openmm_atom.name))
        if atom is not None:
            atoms.append(atom)
            coordinates.append(coordinate)
    every = np.ones(len(names), dtype=bool)
    relaxed, _ = replace_coordinates(
        source,
        np.array(atoms, dtype=np.int64),
        np.array(coordinates, dtype=np.float64).reshape(-1, 3),
        scope=every,
        evidence=CoordinateEvidence.PREDICTED,
    )
    return relaxed


@dataclass(frozen=True)
class _Bond:
    r"""Stereochemical heavy-atom bond length expectation and standard deviation."""

    atom1: str
    atom2: str
    length: float
    stddev: float


@dataclass(frozen=True)
class _RelaxationChemistry:
    r"""Reference heavy-atom bond graph, hydrogen counts, and net formal charge."""

    heavy_bonds: frozenset[frozenset[_ExchangeAtom]]
    hydrogens: dict[_ExchangeAtom, int]
    formal_charge: int


@dataclass(frozen=True)
class _MinimizationResult:
    r"""OpenMM topology, initial and minimized coordinates, potential energies, and protonation status."""

    topology: _OpenMMTopology
    positions: NDArray
    initial_positions: NDArray
    initial_energy: float
    final_energy: float
    protonation_changed: bool
    force_field_net_charge: float


class _OpenMMElement(Protocol):
    r"""Structural protocol for an OpenMM topology element."""

    atomic_number: int


class _OpenMMChain(Protocol):
    r"""Structural protocol for an OpenMM topology chain."""

    id: str


class _OpenMMResidue(Protocol):
    r"""Structural protocol for an OpenMM topology residue."""

    chain: _OpenMMChain
    id: str
    insertionCode: str


class _OpenMMAtom(Protocol):
    r"""Structural protocol for an OpenMM topology atom."""

    residue: _OpenMMResidue
    element: _OpenMMElement
    name: str


class _OpenMMTopology(Protocol):
    r"""Structural protocol for an OpenMM topology."""

    def atoms(self) -> Iterator[_OpenMMAtom]: ...


@dataclass(eq=False)
class AlphaFold2RelaxationResult:
    r"""
    One relaxed AlphaFold 2 structure and its minimization values.

    Attributes:
        structure: Relaxed canonical structure, including any canonical atoms
            materialized by PDBFixer. When ``protonation_changed`` is ``True``,
            only relaxed heavy-atom coordinates are written back and source
            hydrogen rows remain unplaced.
        structural_violations: Per-residue post-relaxation violation mask.
        initial_energy: Initial Amber potential energy in kcal/mol on the
            OpenMM force-field topology.
        final_energy: Final Amber potential energy in kcal/mol on the OpenMM
            force-field topology.
        rmsd: All-atom displacement from the final minimization start in angstroms
            on the OpenMM force-field topology.
        num_iterations: Number of violation-informed minimization iterations.
        protonation_changed: Whether PDBFixer/Amber99SB pH 7.0 hydrogen counts
            or net charge differed from ``structure.system``.
        force_field_net_charge: Net charge in elementary charges of the OpenMM
            Amber99SB topology used for minimization.
    """

    structure: Structure
    structural_violations: NDArray[np.float32]
    initial_energy: float
    final_energy: float
    rmsd: float
    num_iterations: int
    protonation_changed: bool = False
    force_field_net_charge: float = 0.0
