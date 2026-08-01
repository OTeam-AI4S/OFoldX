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

r"""Pipelines for Boltz-2."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import cast

import numpy as np
import torch
from torch import Tensor

from ...data.molecular import AtomSite, ComponentRef
from ...data.structure import Structure
from ...data.tokenization import TOKEN_INDEX
from ...msa import MSA, MsaCollection
from ...pipelines import (
    ComponentSpec,
    CompositePipeline,
    FoldPipeline,
    ModelPipeline,
    ScorePipeline,
    resolve_generator,
)
from ...results import FoldPrediction, FoldResult, Metric, PairMetric, Score, ScoreResult, floating_numpy
from ...templates import Template
from ..preparation import PreparedInput, decode_coordinates
from .model import (
    Boltz2AffinityModel,
    Boltz2AffinityScoreOutput,
    Boltz2Contact,
    Boltz2Input,
    Boltz2Model,
    Boltz2Pocket,
    Boltz2SamplingOutput,
    Boltz2Template,
)
from .processor import Boltz2AffinityProcessor, Boltz2Processor

_HIGHER = ("mean_plddt", "complex_iplddt", "ptm", "iptm", "ligand_iptm", "protein_iptm", "confidence_score")
_LOWER = ("complex_pde", "complex_ipde")
_DESIGN_HIGHER = (
    "design_to_target_iptm",
    "design_residue_iptm",
    "design_iptm",
    "design_iiptm",
    "target_ptm",
    "design_ptm",
    "design_ipsae_min",
    "design_to_target_ipsae",
    "target_to_design_ipsae",
)
_DESIGN_LOWER = ("interaction_pae", "min_interaction_pae", "min_design_to_target_pae")
_AFFINITY_VALUES = ("affinity_value", "affinity_value1", "affinity_value2")
_AFFINITY_PROBABILITIES = (
    "affinity_probability_binary",
    "affinity_probability_binary1",
    "affinity_probability_binary2",
)


class Boltz2Pipeline(ModelPipeline[Boltz2Model, Boltz2Processor], FoldPipeline):
    r"""Structure prediction pipeline for Boltz-2."""

    model_architecture = "boltz2"

    @property
    def supports_msa(self) -> bool:
        return True

    @property
    def supports_templates(self) -> bool:
        return self.model.config.template is not None

    @property
    def supports_sampling_steps(self) -> bool:
        return True

    def prepare(
        self,
        structure: Structure,
        *,
        msa: Mapping[str, MSA] | MsaCollection | None = None,
        templates: Sequence[Template | Boltz2Template] = (),
        designed_positions: Sequence[ComponentRef] = (),
        self_template: Sequence[ComponentRef] = (),
        contacts: Sequence[Boltz2Contact] = (),
        pockets: Sequence[Boltz2Pocket] = (),
        method: str = "x-ray diffraction",
        generator: torch.Generator | np.random.Generator | None = None,
    ) -> PreparedInput[Boltz2Input]:
        r"""
        Prepare one structure for Boltz-2.

        Args:
            structure: Target structure.
            msa: Optional MSA pools by instance or an exact plan.
            templates: Template evidence aligned to the target's protein chains. Each template supplies one model row.
                When the learned template embedder is disabled, templates must be explicitly forced to provide
                coordinate guidance.
            designed_positions: Components selected by the calling design protocol.
            self_template: Components whose own coordinates form one more learned template row.
            contacts: Pairwise contact conditions.
            pockets: Binder-to-pocket conditions.
            method: Experimental method used to condition the model.
            generator: PyTorch or NumPy generator for reference-position augmentation.

        Returns:
            The prepared model input and its target correspondence.

        Notes:
            Reference conformer augmentation uses its own mask, independently of observed coordinates.
        """
        return self.processor.prepare_input(
            structure,
            msa=msa,
            templates=templates,
            designed_positions=designed_positions,
            self_template=self_template,
            contacts=contacts,
            pockets=pockets,
            method=method,
            generator=generator,
        )

    def forward(
        self,
        prepared: PreparedInput[Boltz2Input],
        *,
        num_samples: int = 1,
        num_recycles: int | None = None,
        num_sampling_steps: int | None = None,
        sample_chunk_size: int | None = None,
        msa_max_depth: int | None = None,
        step_scale: float | None = None,
        max_parallel_samples: int | None = None,
        compute_confidence: bool = True,
        use_potentials: bool = False,
        feynman_kac: bool = False,
        physical_guidance: bool = False,
        contact_guidance: bool = True,
        num_particles: int = 3,
        feynman_kac_lambda: float = 4.0,
        feynman_kac_resampling_interval: int = 3,
        num_guidance_steps: int = 20,
        generator: torch.Generator | None = None,
    ) -> Boltz2SamplingOutput:
        r"""Return raw model outputs for the prepared input."""
        return self.model.sample(
            prepared.features,
            num_samples=num_samples,
            num_recycles=num_recycles,
            num_sampling_steps=num_sampling_steps,
            sample_chunk_size=sample_chunk_size,
            msa_max_depth=msa_max_depth,
            step_scale=step_scale,
            max_parallel_samples=max_parallel_samples,
            compute_confidence=compute_confidence,
            use_potentials=use_potentials,
            feynman_kac=feynman_kac,
            physical_guidance=physical_guidance,
            contact_guidance=contact_guidance,
            num_particles=num_particles,
            feynman_kac_lambda=feynman_kac_lambda,
            feynman_kac_resampling_interval=feynman_kac_resampling_interval,
            num_guidance_steps=num_guidance_steps,
            generator=generator,
        )

    def postprocess(self, prepared: PreparedInput[Boltz2Input], output: Boltz2SamplingOutput) -> FoldResult:
        r"""
        Decode structures and confidence from raw model outputs.

        Notes:
            Prepared atom correspondences place coordinates on the target in a new frame. Confidence values use the
            prepared token axis or the chain axis of instances with tokens. Inputs with designated positions also
            receive design scores.
        """
        samples = output.coordinates[0].detach().cpu().double().numpy()
        token_axis, chain_axis, chains = _axes(prepared)

        def per_sample(name: str) -> np.ndarray | None:
            value: Tensor | None = getattr(output, name)
            return None if value is None else floating_numpy(value[0])

        plddt, resolved, pae, pde = (per_sample(name) for name in ("plddt", "resolved_probability", "pae", "pde"))
        raw_chain_pair_iptm = per_sample("chain_pair_iptm")
        chain_pair_iptm = None if raw_chain_pair_iptm is None else raw_chain_pair_iptm[:, chains][:, :, chains]
        higher = (*_HIGHER, *(_DESIGN_HIGHER if bool(prepared.features.design_mask.any()) else ()))
        lower = (*_LOWER, *(_DESIGN_LOWER if bool(prepared.features.design_mask.any()) else ()))
        scores = {name: per_sample(name) for name in (*higher, *lower)}
        predictions = []
        for index, sample in enumerate(samples):
            structure, _ = decode_coordinates(prepared, sample)
            sample_scores = {
                name: Score(
                    float(value[index]),
                    unit="angstrom" if name in lower else None,
                    preferred="lower" if name in lower else "higher",
                )
                for name, value in scores.items()
                if value is not None
            }
            metrics = {
                name: Metric(values=value[index], axis=token_axis)
                for name, value in (("plddt", plddt), ("resolved_probability", resolved))
                if value is not None
            }
            pair_metrics = {
                name: PairMetric(values=value[index], row_axis=token_axis, column_axis=token_axis, unit="angstrom")
                for name, value in (("pae", pae), ("pde", pde))
                if value is not None
            }
            if chain_pair_iptm is not None:
                pair_metrics["chain_pair_iptm"] = PairMetric(
                    values=chain_pair_iptm[index], row_axis=chain_axis, column_axis=chain_axis
                )
            predictions.append(FoldPrediction(structure, sample_scores, metrics, pair_metrics))
        return FoldResult(predictions=tuple(predictions))

    def fold(
        self,
        structure: Structure,
        *,
        msa: Mapping[str, MSA] | MsaCollection | None = None,
        templates: Sequence[Template | Boltz2Template] = (),
        designed_positions: Sequence[ComponentRef] = (),
        self_template: Sequence[ComponentRef] = (),
        contacts: Sequence[Boltz2Contact] = (),
        pockets: Sequence[Boltz2Pocket] = (),
        method: str = "x-ray diffraction",
        num_samples: int = 1,
        num_recycles: int | None = None,
        num_sampling_steps: int | None = None,
        sample_chunk_size: int | None = None,
        msa_max_depth: int | None = None,
        step_scale: float | None = None,
        max_parallel_samples: int | None = None,
        use_potentials: bool = False,
        feynman_kac: bool = False,
        physical_guidance: bool = False,
        contact_guidance: bool = True,
        num_particles: int = 3,
        feynman_kac_lambda: float = 4.0,
        feynman_kac_resampling_interval: int = 3,
        num_guidance_steps: int = 20,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> FoldResult:
        r"""
        Predict structures for the target with Boltz-2.

        Args:
            structure: Target structure. The model uses the supplied chemistry.
            msa: Optional MSA pools by instance or an exact plan.
            templates: Template evidence aligned to the target's protein chains. Each template supplies one model row.
                When the learned template embedder is disabled, templates must be explicitly forced to provide
                coordinate guidance.
            designed_positions: Components designed by the calling protocol (adds the design scores).
            self_template: Components whose own coordinates form one more learned template row.
            contacts: Pairwise contact conditions.
            pockets: Binder-to-pocket conditions.
            method: Experimental method used to condition the model.
            num_samples: Number of coordinate samples. Defaults to one.
            num_recycles: Number of trunk passes, including the initial pass. ``None`` uses the configured value.
            num_sampling_steps: Number of diffusion steps. ``None`` uses the configured value.
            msa_max_depth: Optional rows independently sampled for each MSA-module invocation.
            step_scale: Optional scale on each reverse-diffusion Euler update.
            max_parallel_samples: Maximum samples evaluated by one denoiser call.
            use_potentials: Enable the released Feynman--Kac and physical-guidance preset.
            feynman_kac: Whether to use particle resampling.
            physical_guidance: Whether to apply physical-potential gradients.
            contact_guidance: Whether forced contact, pocket and template conditions apply their potential gradients.
            num_particles: Number of particles per requested sample under Feynman--Kac steering.
            feynman_kac_lambda: Energy-log-weight scale used for particle resampling.
            feynman_kac_resampling_interval: Reverse-diffusion step interval between particle resampling operations.
            num_guidance_steps: Gradient updates applied at each guided reverse-diffusion step.
            seed: Optional seed for preparation and coordinate sampling. Mutually exclusive with ``generator``.
            generator: Optional generator for preparation and coordinate sampling. Mutually exclusive with ``seed``.

        Returns:
            Predictions in sampling order, decoded onto the target in a new coordinate frame. Unpredicted atoms have
                unavailable coordinates. Coordinates, PAE, and PDE are in angstroms. pLDDT is on the ``0--100`` scale.
        """
        sampling = resolve_generator(device=self.processor.device, seed=seed, generator=generator)
        preparation = (
            np.random.default_rng(sampling.initial_seed()) if sampling is not None and seed is not None else generator
        )
        prepared = self.prepare(
            structure,
            msa=msa,
            templates=templates,
            designed_positions=designed_positions,
            self_template=self_template,
            contacts=contacts,
            pockets=pockets,
            method=method,
            generator=preparation,
        )
        output = self.forward(
            prepared,
            num_samples=num_samples,
            num_recycles=num_recycles,
            num_sampling_steps=num_sampling_steps,
            sample_chunk_size=sample_chunk_size,
            msa_max_depth=msa_max_depth,
            step_scale=step_scale,
            max_parallel_samples=max_parallel_samples,
            use_potentials=use_potentials,
            feynman_kac=feynman_kac,
            physical_guidance=physical_guidance,
            contact_guidance=contact_guidance,
            num_particles=num_particles,
            feynman_kac_lambda=feynman_kac_lambda,
            feynman_kac_resampling_interval=feynman_kac_resampling_interval,
            num_guidance_steps=num_guidance_steps,
            generator=sampling,
        )
        return self.postprocess(prepared, output)


class Boltz2AffinityScorePipeline(ModelPipeline[Boltz2AffinityModel, Boltz2AffinityProcessor], ScorePipeline):
    r"""Affinity scoring pipeline for one folded protein-ligand complex."""

    model_architecture = "boltz2_affinity"

    def prepare(
        self,
        structure: Structure,
        *,
        ligand: str | None = None,
        msa: Mapping[str, MSA] | MsaCollection | None = None,
        contacts: Sequence[Boltz2Contact] = (),
        pockets: Sequence[Boltz2Pocket] = (),
        method: str = "other",
        generator: torch.Generator | np.random.Generator | None = None,
    ) -> PreparedInput[Boltz2Input]:
        r"""
        Prepare the ligand-centred crop of one folded protein-ligand complex for affinity scoring.

        Args:
            structure: The folded complex.
            ligand: Instance of the ligand to score. May be omitted when the structure holds exactly one ligand.
            msa: Optional MSA pools by instance, or an exact plan.
            contacts: Pairwise contact conditions.
            pockets: Binder-to-pocket conditions.
            method: Experimental method used to condition the model.
            generator: PyTorch or NumPy generator for reference-position augmentation.

        Returns:
            The prepared model input for the affinity crop and its correspondence to the full target.
        """
        return self.processor.prepare_input(
            structure,
            ligand=ligand,
            msa=msa,
            contacts=contacts,
            pockets=pockets,
            method=method,
            generator=generator,
        )

    def forward(
        self,
        prepared: PreparedInput[Boltz2Input],
        *,
        num_samples: int = 5,
        num_recycles: int | None = None,
        num_sampling_steps: int | None = None,
        sample_chunk_size: int | None = None,
        msa_max_depth: int | None = None,
        step_scale: float | None = None,
        molecular_weight_correction: bool = False,
        generator: torch.Generator | None = None,
    ) -> Boltz2AffinityScoreOutput:
        r"""Return raw model outputs for the prepared input."""
        return self.model.score(
            prepared.features,
            num_samples=num_samples,
            num_recycles=num_recycles,
            num_sampling_steps=num_sampling_steps,
            sample_chunk_size=sample_chunk_size,
            msa_max_depth=msa_max_depth,
            step_scale=step_scale,
            molecular_weight_correction=molecular_weight_correction,
            generator=generator,
        )

    def postprocess(self, prepared: PreparedInput[Boltz2Input], output: Boltz2AffinityScoreOutput) -> ScoreResult:
        r"""
        Decode the selected affinity-pass sample and scope its scores to the ligand instance.

        Returns:
            The affinity pass's selected structure, decoded onto the complex, and its affinity scores.
        """
        selected = int(output.selected_sample_index[0])
        coordinates = output.structure.coordinates[0, selected].detach().cpu().double().numpy()
        structure, _ = decode_coordinates(prepared, coordinates)
        affinity = output.affinity
        tokens = np.flatnonzero(cast(Tensor, prepared.features.affinity_token_mask)[0].cpu().numpy())
        scope = frozenset(
            {
                prepared.context.structure.system.component_refs(
                    prepared.context.slots.layout.token_component[tokens[:1]]
                )[0].instance
            }
        )

        def value(name: str) -> float:
            return float(getattr(affinity, name)[0, 0, 0])

        scores = {
            **{
                name: Score(value(name), unit="log10(IC50/µM)", preferred="lower", scope=scope)
                for name in _AFFINITY_VALUES
            },
            **{name: Score(value(name), preferred="higher", scope=scope) for name in _AFFINITY_PROBABILITIES},
        }
        return ScoreResult(target=structure, scores=scores)

    def score(
        self,
        structure: Structure,
        *,
        ligand: str | None = None,
        msa: Mapping[str, MSA] | MsaCollection | None = None,
        contacts: Sequence[Boltz2Contact] = (),
        pockets: Sequence[Boltz2Pocket] = (),
        method: str = "other",
        num_samples: int = 5,
        num_recycles: int | None = None,
        num_sampling_steps: int | None = None,
        sample_chunk_size: int | None = None,
        msa_max_depth: int | None = None,
        step_scale: float | None = None,
        molecular_weight_correction: bool = False,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> ScoreResult:
        r"""
        Score affinity for one already folded protein-ligand complex.

        Args:
            structure: The folded complex.
            ligand: Instance of the ligand to score; may be omitted when the structure holds exactly one ligand.
            msa: Optional MSA pools by instance, or an exact plan.
            contacts: Pairwise contact conditions.
            pockets: Binder-to-pocket conditions.
            method: Experimental method used to condition the model.
            num_samples: Number of affinity-pass coordinate samples.
            num_recycles: Number of affinity trunk passes, including the initial pass. ``None`` uses the configured
                value.
            num_sampling_steps: Number of affinity-pass diffusion transitions.
            msa_max_depth: Optional rows independently sampled for every MSA-module invocation.
            step_scale: Optional reverse-diffusion Euler-step scale.
            molecular_weight_correction: Whether to apply molecular-weight calibration (needs the ligand's weight,
                known only for a determined ligand graph).
            seed: Optional seed for reference-position augmentation and scoring; mutually exclusive with
                ``generator``.
            generator: Optional generator for preparation and scoring, mutually exclusive with ``seed``.

        Returns:
            The affinity pass's selected structure, decoded onto the complex, and its affinity scores.
        """
        sampling = resolve_generator(device=self.processor.device, seed=seed, generator=generator)
        preparation = (
            np.random.default_rng(sampling.initial_seed()) if sampling is not None and seed is not None else generator
        )
        prepared = self.prepare(
            structure,
            ligand=ligand,
            msa=msa,
            contacts=contacts,
            pockets=pockets,
            method=method,
            generator=preparation,
        )
        output = self.forward(
            prepared,
            num_samples=num_samples,
            num_recycles=num_recycles,
            num_sampling_steps=num_sampling_steps,
            sample_chunk_size=sample_chunk_size,
            msa_max_depth=msa_max_depth,
            step_scale=step_scale,
            molecular_weight_correction=molecular_weight_correction,
            generator=sampling,
        )
        return self.postprocess(prepared, output)


class Boltz2AffinityPipeline(CompositePipeline, ScorePipeline):
    r"""
    Structure prediction and affinity scoring pipeline for Boltz-2.

    Args:
        affinity_scorer: Independently deployable affinity-scoring stage.
        folder: Independently deployable structure-prediction stage.

    Notes:
        Preparation retains the folding features, evidence, and generator reused to augment reference positions
        for the affinity pass. Execution folds the complex, selects its highest-confidence structure, and scores
        that structure with the affinity child. The sampling generator advances through both passes.

        The folder and affinity scorer are saved in ``structure/`` and ``affinity/``, respectively. Each child retains
        its concrete pipeline identity when the composition is saved and loaded.
    """

    component_layout = (
        ComponentSpec("affinity_scorer", "affinity"),
        ComponentSpec("folder", "structure"),
    )

    def __init__(self, *, affinity_scorer: Boltz2AffinityScorePipeline, folder: Boltz2Pipeline) -> None:
        super().__init__({"affinity_scorer": affinity_scorer, "folder": folder})

    @property
    def affinity_scorer(self) -> Boltz2AffinityScorePipeline:
        return cast(Boltz2AffinityScorePipeline, self.components["affinity_scorer"])

    @property
    def folder(self) -> Boltz2Pipeline:
        return cast(Boltz2Pipeline, self.components["folder"])

    def prepare(
        self,
        structure: Structure,
        *,
        ligand: str | None = None,
        msa: Mapping[str, MSA] | MsaCollection | None = None,
        templates: Sequence[Template | Boltz2Template] = (),
        contacts: Sequence[Boltz2Contact] = (),
        pockets: Sequence[Boltz2Pocket] = (),
        method: str = "x-ray diffraction",
        generator: torch.Generator | np.random.Generator | None = None,
    ) -> Boltz2AffinityPipelineInput:
        r"""
        Prepare the folding pass.

        Args:
            structure: The complex to fold and score.
            ligand: Instance of the ligand to score. May be omitted when the structure holds exactly one ligand.
            msa: Optional MSA pools by instance, or an exact plan, used by both passes.
            templates: Protein templates of the structure pass.
            contacts: Pairwise contact conditions of both passes.
            pockets: Binder-to-pocket conditions of both passes.
            method: Experimental method of the structure pass.
            generator: PyTorch or NumPy generator for reference-position augmentation.

        Returns:
            The prepared folding input and the evidence reused by the affinity pass.
        """
        fold_input = self.folder.prepare(
            structure,
            msa=msa,
            templates=templates,
            contacts=contacts,
            pockets=pockets,
            method=method,
            generator=generator,
        )
        return Boltz2AffinityPipelineInput(fold_input, msa, ligand, contacts, pockets, generator)

    def forward(
        self,
        prepared: Boltz2AffinityPipelineInput,
        *,
        num_samples: int = 1,
        num_recycles: int | None = None,
        num_sampling_steps: int | None = None,
        step_scale: float | None = None,
        max_parallel_samples: int | None = None,
        use_potentials: bool = False,
        feynman_kac: bool = False,
        physical_guidance: bool = False,
        contact_guidance: bool = True,
        num_particles: int = 3,
        feynman_kac_lambda: float = 4.0,
        feynman_kac_resampling_interval: int = 3,
        num_guidance_steps: int = 20,
        num_affinity_samples: int = 5,
        num_affinity_recycles: int | None = None,
        num_affinity_sampling_steps: int | None = None,
        affinity_step_scale: float | None = None,
        msa_max_depth: int | None = None,
        molecular_weight_correction: bool = False,
        generator: torch.Generator | None = None,
    ) -> Boltz2AffinityPipelineOutput:
        r"""
        Predict structures, select the most confident, and score the selected complex.

        Returns:
            Folding predictions in descending confidence order and the result of the affinity pass.
        """
        fold_output = self.folder.forward(
            prepared.fold_input,
            num_samples=num_samples,
            num_recycles=num_recycles,
            num_sampling_steps=num_sampling_steps,
            msa_max_depth=msa_max_depth,
            step_scale=step_scale,
            max_parallel_samples=max_parallel_samples,
            use_potentials=use_potentials,
            feynman_kac=feynman_kac,
            physical_guidance=physical_guidance,
            contact_guidance=contact_guidance,
            num_particles=num_particles,
            feynman_kac_lambda=feynman_kac_lambda,
            feynman_kac_resampling_interval=feynman_kac_resampling_interval,
            num_guidance_steps=num_guidance_steps,
            generator=generator,
        )
        fold_result = self.folder.postprocess(prepared.fold_input, fold_output)
        structure_predictions = tuple(
            sorted(fold_result.predictions, key=lambda p: p.scores["confidence_score"].value, reverse=True)
        )
        affinity_prepared = self.affinity_scorer.prepare(
            structure_predictions[0].structure,
            ligand=prepared.ligand,
            msa=prepared.msa,
            contacts=prepared.contacts,
            pockets=prepared.pockets,
            generator=prepared.generator,
        )
        affinity_output = self.affinity_scorer.forward(
            affinity_prepared,
            num_samples=num_affinity_samples,
            num_recycles=num_affinity_recycles,
            num_sampling_steps=num_affinity_sampling_steps,
            msa_max_depth=msa_max_depth,
            step_scale=affinity_step_scale,
            molecular_weight_correction=molecular_weight_correction,
            generator=generator,
        )
        affinity = self.affinity_scorer.postprocess(affinity_prepared, affinity_output)
        return Boltz2AffinityPipelineOutput(structure_predictions=structure_predictions, affinity=affinity)

    def postprocess(
        self, prepared: Boltz2AffinityPipelineInput, output: Boltz2AffinityPipelineOutput
    ) -> Boltz2AffinityResult:
        r"""
        Assemble the ranked structures and the scoped affinity scores.

        Returns:
            Folding predictions in descending confidence order, the selected structure returned by the affinity pass,
                and its scores and metrics.
        """
        return Boltz2AffinityResult(
            target=output.affinity.target,
            structure_predictions=output.structure_predictions,
            scores=output.affinity.scores,
            metrics=output.affinity.metrics,
        )

    def score(
        self,
        structure: Structure,
        *,
        ligand: str | None = None,
        msa: Mapping[str, MSA] | MsaCollection | None = None,
        templates: Sequence[Template | Boltz2Template] = (),
        contacts: Sequence[Boltz2Contact] = (),
        pockets: Sequence[Boltz2Pocket] = (),
        method: str = "x-ray diffraction",
        num_samples: int = 1,
        num_recycles: int | None = None,
        num_sampling_steps: int | None = None,
        step_scale: float | None = None,
        max_parallel_samples: int | None = None,
        use_potentials: bool = False,
        feynman_kac: bool = False,
        physical_guidance: bool = False,
        contact_guidance: bool = True,
        num_particles: int = 3,
        feynman_kac_lambda: float = 4.0,
        feynman_kac_resampling_interval: int = 3,
        num_guidance_steps: int = 20,
        num_affinity_samples: int = 5,
        num_affinity_recycles: int | None = None,
        num_affinity_sampling_steps: int | None = None,
        affinity_step_scale: float | None = None,
        msa_max_depth: int | None = None,
        molecular_weight_correction: bool = False,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> Boltz2AffinityResult:
        r"""
        Predict candidate structures and score protein-ligand affinity on the most confident one.

        Args:
            structure: The complex to fold and score.
            ligand: Instance of the ligand to score; may be omitted when the structure holds exactly one ligand.
            msa: Optional MSA pools by instance, or an exact plan, used by both passes.
            templates: Protein templates of the structure pass.
            contacts: Pairwise contact conditions of both passes.
            pockets: Binder-to-pocket conditions of both passes.
            method: Experimental method of the structure pass.
            num_samples: Number of structure-pass samples.
            num_recycles: Number of structure trunk passes, including the initial pass. ``None`` uses the configured
                value.
            num_sampling_steps: Number of structure-pass diffusion transitions.
            step_scale: Optional structure-pass Euler-step scale.
            max_parallel_samples: Maximum structure-pass samples evaluated by one denoiser call.
            use_potentials: Enable the released structure-pass Feynman--Kac and physical-guidance preset.
            feynman_kac: Whether the structure pass uses particle resampling.
            physical_guidance: Whether the structure pass applies physical-potential gradients.
            contact_guidance: Whether forced structure-pass conditions apply their potential gradients.
            num_particles: Number of structure-pass particles per requested sample.
            feynman_kac_lambda: Structure-pass Feynman--Kac energy-log-weight scale.
            feynman_kac_resampling_interval: Structure-pass step interval between particle resampling operations.
            num_guidance_steps: Gradient updates at each guided structure-pass step.
            num_affinity_samples: Number of affinity-pass samples.
            num_affinity_recycles: Number of affinity trunk passes, including the initial pass. ``None`` uses the
                configured value.
            num_affinity_sampling_steps: Number of affinity-pass diffusion transitions.
            affinity_step_scale: Optional affinity-pass Euler-step scale.
            msa_max_depth: Optional rows independently sampled for every MSA-module invocation of both passes.
            molecular_weight_correction: Whether to apply molecular-weight calibration.
            seed: Optional seed shared by preparation and both passes; mutually exclusive with ``generator``.
            generator: Optional generator for preparation and both passes, mutually exclusive with ``seed``.

        Returns:
            Structure-pass predictions sorted by descending confidence, the affinity pass's selected structure, and
                affinity scores (``log10(IC50 / micromolar)``; binder probabilities in ``[0, 1]``).
        """
        sampling = resolve_generator(device=self.folder.processor.device, seed=seed, generator=generator)
        preparation = (
            np.random.default_rng(sampling.initial_seed()) if sampling is not None and seed is not None else generator
        )
        prepared = self.prepare(
            structure,
            ligand=ligand,
            msa=msa,
            templates=templates,
            contacts=contacts,
            pockets=pockets,
            method=method,
            generator=preparation,
        )
        output = self.forward(
            prepared,
            num_samples=num_samples,
            num_recycles=num_recycles,
            num_sampling_steps=num_sampling_steps,
            step_scale=step_scale,
            max_parallel_samples=max_parallel_samples,
            use_potentials=use_potentials,
            feynman_kac=feynman_kac,
            physical_guidance=physical_guidance,
            contact_guidance=contact_guidance,
            num_particles=num_particles,
            feynman_kac_lambda=feynman_kac_lambda,
            feynman_kac_resampling_interval=feynman_kac_resampling_interval,
            num_guidance_steps=num_guidance_steps,
            num_affinity_samples=num_affinity_samples,
            num_affinity_recycles=num_affinity_recycles,
            num_affinity_sampling_steps=num_affinity_sampling_steps,
            affinity_step_scale=affinity_step_scale,
            msa_max_depth=msa_max_depth,
            molecular_weight_correction=molecular_weight_correction,
            generator=sampling,
        )
        return self.postprocess(prepared, output)


def _axes(
    prepared: PreparedInput[Boltz2Input],
) -> tuple[tuple[ComponentRef | AtomSite, ...], tuple[str, ...], np.ndarray]:
    r"""Return the prepared token axis, the chain axis of instances with tokens, and their system indices."""
    system = prepared.context.structure.system
    layout = prepared.context.slots.layout
    pointer = system.instance_component_ptr
    counts = np.bincount(layout.token_component, minlength=len(system.component_symbol))
    atomic = (counts[layout.token_component] > 1) | (layout.token_class == TOKEN_INDEX["OTHER"])
    refs = system.component_refs(layout.token_component)
    names = system.text("atom", system.atom_symbol[layout.token_centre_atom]).tolist()
    axis = tuple(
        AtomSite(ref.instance, ref.component, name) if atom else ref
        for ref, name, atom in zip(refs, names, atomic.tolist())
    )
    instances = np.unique(np.searchsorted(pointer, layout.token_component, side="right") - 1)
    return axis, tuple(system.text("instance", system.instance_symbol[instances]).tolist()), instances


@dataclass(eq=False)
class Boltz2AffinityPipelineInput:
    r"""
    The prepared folding pass and the evidence the affinity pass reuses.

    Attributes:
        fold_input: The prepared folding task.
        msa: Alignment evidence reused for the selected structure.
        ligand: Ligand instance scored.
        contacts: Pairwise contact conditions of both passes.
        pockets: Pocket conditions of both passes.
        generator: Stream for reference-position augmentation in both passes.
    """

    fold_input: PreparedInput[Boltz2Input]
    msa: Mapping[str, MSA] | MsaCollection | None
    ligand: str | None
    contacts: Sequence[Boltz2Contact]
    pockets: Sequence[Boltz2Pocket]
    generator: torch.Generator | np.random.Generator | None


@dataclass(eq=False)
class Boltz2AffinityPipelineOutput:
    r"""
    Ranked folding predictions and affinity scores for the selected structure.

    Attributes:
        structure_predictions: Predictions in stable descending confidence order.
        affinity: Scores and selected target from the affinity pass.
    """

    structure_predictions: tuple[FoldPrediction, ...]
    affinity: ScoreResult


@dataclass(eq=False)
class Boltz2AffinityResult:
    r"""
    One two-stage Boltz-2 affinity result.

    Attributes:
        target: Selected structure returned by the affinity pass.
        structure_predictions: First-stage predictions in descending confidence order.
        scores: Scalar affinity scores keyed by stable scientific names.
        metrics: Affinity metrics keyed by stable scientific names.
    """

    target: Structure
    structure_predictions: tuple[FoldPrediction, ...]
    scores: dict[str, Score] = field(default_factory=dict)
    metrics: dict[str, Metric] = field(default_factory=dict)
