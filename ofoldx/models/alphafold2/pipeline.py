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

import operator
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal, TypeVar, cast

import numpy as np
import torch
from torch import Tensor

from ...data.molecular import ComponentRef
from ...data.structure import Structure
from ...errors import RequestRef, fail
from ...metrics import categorical_expectation, plddt_from_logits
from ...msa import MSA, MsaCollection
from ...pipelines import ComponentSpec, CompositePipeline, FoldPipeline, ModelPipeline, resolve_generator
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
from .relax import AlphaFold2AmberRelaxation, AlphaFold2RelaxationResult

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

    @torch.inference_mode()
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

    @torch.inference_mode()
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

    @torch.inference_mode()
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
        ComponentSpec("model_1", "model_1", AlphaFold2Pipeline),
        ComponentSpec("model_2", "model_2", AlphaFold2Pipeline),
        ComponentSpec("model_3", "model_3", AlphaFold2Pipeline),
        ComponentSpec("model_4", "model_4", AlphaFold2Pipeline),
        ComponentSpec("model_5", "model_5", AlphaFold2Pipeline),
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
