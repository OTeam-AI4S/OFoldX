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

r"""Pipelines for Boltz-1."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import torch
from torch import Tensor

from ...data.molecular import AtomSite, ComponentRef
from ...data.structure import Structure
from ...data.tokenization import TOKEN_INDEX
from ...metrics import resolved_probability_from_logits
from ...msa import MSA, MsaCollection
from ...pipelines import FoldPipeline, ModelPipeline, resolve_generator
from ...results import FoldPrediction, FoldResult, Metric, PairMetric, Score, floating_numpy
from ..preparation import PreparedInput, decode_coordinates
from .model import Boltz1Input, Boltz1Model, Boltz1Pocket, Boltz1SamplingOutput
from .processor import Boltz1Processor

_HIGHER = ("mean_plddt", "complex_iplddt", "ptm", "iptm", "ligand_iptm", "protein_iptm", "confidence_score")
_LOWER = ("complex_pde", "complex_ipde")


class Boltz1Pipeline(ModelPipeline[Boltz1Model, Boltz1Processor], FoldPipeline):
    r"""Structure prediction pipeline for Boltz-1."""

    model_architecture = "boltz1"

    @property
    def supports_msa(self) -> bool:
        return bool(self.model.config.use_msa)

    @property
    def supports_sampling_steps(self) -> bool:
        return True

    def prepare(
        self,
        structure: Structure,
        *,
        msa: Mapping[str, MSA] | MsaCollection | None = None,
        pocket: Boltz1Pocket | None = None,
        generator: torch.Generator | np.random.Generator | None = None,
    ) -> PreparedInput[Boltz1Input]:
        r"""
        Prepare one structure for Boltz-1.

        Args:
            structure: Target structure.
            msa: Optional MSA pools by instance or an exact plan.
            pocket: Optional binder-to-pocket condition.
            generator: PyTorch or NumPy generator for reference-position augmentation.

        Returns:
            The prepared model input and its target correspondence.

        Notes:
            Reference conformer augmentation uses its own mask, independently of observed coordinates.
        """
        return self.processor.prepare_input(structure, msa=msa, pocket=pocket, generator=generator)

    def forward(
        self,
        prepared: PreparedInput[Boltz1Input],
        *,
        num_samples: int = 1,
        num_recycles: int | None = None,
        num_sampling_steps: int | None = None,
        sample_chunk_size: int | None = None,
        msa_max_depth: int | None = None,
        step_scale: float | None = None,
        compute_confidence: bool = True,
        use_potentials: bool = False,
        feynman_kac: bool = False,
        physical_guidance: bool = False,
        num_particles: int = 3,
        feynman_kac_lambda: float = 4.0,
        feynman_kac_resampling_interval: int = 3,
        num_guidance_steps: int = 20,
        generator: torch.Generator | None = None,
    ) -> Boltz1SamplingOutput:
        r"""Return raw model outputs for the prepared input."""
        return self.model.sample(
            prepared.features,
            num_samples=num_samples,
            num_recycles=num_recycles,
            num_sampling_steps=num_sampling_steps,
            sample_chunk_size=sample_chunk_size,
            msa_max_depth=msa_max_depth,
            step_scale=step_scale,
            compute_confidence=compute_confidence,
            use_potentials=use_potentials,
            feynman_kac=feynman_kac,
            physical_guidance=physical_guidance,
            num_particles=num_particles,
            feynman_kac_lambda=feynman_kac_lambda,
            feynman_kac_resampling_interval=feynman_kac_resampling_interval,
            num_guidance_steps=num_guidance_steps,
            generator=generator,
        )

    def postprocess(self, prepared: PreparedInput[Boltz1Input], output: Boltz1SamplingOutput) -> FoldResult:
        r"""
        Decode structures and confidence from raw model outputs.

        Notes:
            Prepared atom correspondences place coordinates on the target in a new frame. Confidence values use the
            prepared token axis or the chain axis of instances with tokens.
        """
        samples = output.coordinates[0].detach().cpu().double().numpy()
        token_axis, chain_axis = _axes(prepared)

        def per_sample(name: str) -> np.ndarray | None:
            value: Tensor | None = getattr(output, name)
            return None if value is None else floating_numpy(value[0])

        scores = {name: per_sample(name) for name in (*_HIGHER, *_LOWER)}
        plddt, pae, pde, chain_pair_iptm = (per_sample(name) for name in ("plddt", "pae", "pde", "chain_pair_iptm"))
        resolved = (
            None
            if output.resolved_logits is None
            else floating_numpy(resolved_probability_from_logits(output.resolved_logits[0].detach().cpu()))
        )
        predictions = []
        for index, sample in enumerate(samples):
            structure, _ = decode_coordinates(prepared, sample)
            sample_scores = {
                name: Score(
                    float(values[index]),
                    unit="angstrom" if name in _LOWER else None,
                    preferred="lower" if name in _LOWER else "higher",
                )
                for name, values in scores.items()
                if values is not None
            }
            metrics = {
                name: Metric(values=values[index], axis=token_axis)
                for name, values in (("plddt", plddt), ("resolved_probability", resolved))
                if values is not None
            }
            pair_metrics = {
                name: PairMetric(values=values[index], row_axis=token_axis, column_axis=token_axis, unit="angstrom")
                for name, values in (("pae", pae), ("pde", pde))
                if values is not None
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
        pocket: Boltz1Pocket | None = None,
        num_samples: int = 1,
        num_recycles: int | None = None,
        num_sampling_steps: int | None = None,
        sample_chunk_size: int | None = None,
        msa_max_depth: int | None = None,
        step_scale: float | None = None,
        use_potentials: bool = False,
        feynman_kac: bool = False,
        physical_guidance: bool = False,
        num_particles: int = 3,
        feynman_kac_lambda: float = 4.0,
        feynman_kac_resampling_interval: int = 3,
        num_guidance_steps: int = 20,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> FoldResult:
        r"""
        Predict structures for the target with Boltz-1.

        Args:
            structure: Target structure. The model uses the supplied chemistry.
            msa: Optional MSA pools by instance or an exact plan.
            pocket: Optional binder-to-pocket condition.
            num_samples: Number of coordinate samples. Defaults to one.
            num_recycles: Number of trunk passes, including the initial pass. ``None`` uses the configured value.
            num_sampling_steps: Number of diffusion steps. ``None`` uses the configured value.
            msa_max_depth: Optional rows independently sampled for each MSA-module invocation.
            step_scale: Optional scale on each reverse-diffusion Euler update.
            use_potentials: Enable the released Feynman--Kac and physical-guidance preset.
            feynman_kac: Whether to use particle resampling.
            physical_guidance: Whether to apply physical-potential gradients.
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
        prepared = self.prepare(structure, msa=msa, pocket=pocket, generator=preparation)
        output = self.forward(
            prepared,
            num_samples=num_samples,
            num_recycles=num_recycles,
            num_sampling_steps=num_sampling_steps,
            sample_chunk_size=sample_chunk_size,
            msa_max_depth=msa_max_depth,
            step_scale=step_scale,
            use_potentials=use_potentials,
            feynman_kac=feynman_kac,
            physical_guidance=physical_guidance,
            num_particles=num_particles,
            feynman_kac_lambda=feynman_kac_lambda,
            feynman_kac_resampling_interval=feynman_kac_resampling_interval,
            num_guidance_steps=num_guidance_steps,
            generator=sampling,
        )
        return self.postprocess(prepared, output)


def _axes(prepared: PreparedInput[Boltz1Input]) -> tuple[tuple[ComponentRef | AtomSite, ...], tuple[str, ...]]:
    r"""Return the prepared token axis and the chain axis of instances with tokens."""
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
    return axis, tuple(system.text("instance", system.instance_symbol[instances]).tolist())
