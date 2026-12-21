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

r"""Pipelines for BioEmu2."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from ...chemistry.definitions import ChemicalComponent, ComponentLibrary
from ...errors import RequestRef, fail
from ...msa import MSA, MsaCollection
from ...pipelines import FoldPipeline, ModelPipeline, resolve_generator
from ...pipelines.input import StructureInput, resolve_structure_input
from ...results import FoldPrediction, FoldResult
from ..preparation import PreparedInput, decode_coordinates
from .model import BioEmu2Input, BioEmu2Model, BioEmu2SamplingOutput
from .processor import BioEmu2Contact, BioEmu2Processor


class BioEmu2Pipeline(ModelPipeline[BioEmu2Model, BioEmu2Processor], FoldPipeline):
    r"""
    All-atom structure prediction and equilibrium sampling pipeline for BioEmu2.

    Notes:
        Preparation accepts an OFoldX structure, polymer sequence, recipe, or inline recipe
        description resolved with ``resolve_structure_input``. Protein, RNA, DNA, ligand,
        and branched components are supported. Optional MSAs, contact conditions, and
        method/mode conditioning are encoded as canonical 72-class features.

        ``mode="equilibrium"`` selects upstream ``md`` method conditioning and
        ``step_scale=1.0``; ``mode="structure"`` selects ``non-md`` method conditioning and
        ``step_scale=1.5``. Per-call ``step_scale`` overrides the mode default.
    """

    model_architecture = "bioemu2"

    @property
    def supports_msa(self) -> bool:
        r"""Whether this workflow accepts MSA evidence."""
        return True

    @property
    def supports_sampling_steps(self) -> bool:
        r"""Whether ``fold`` accepts per-call ``num_sampling_steps``."""
        return True

    def prepare(
        self,
        structure: StructureInput,
        *,
        msa: Mapping[str, MSA] | MsaCollection | None = None,
        contacts: Sequence[BioEmu2Contact] = (),
        mode: str = "equilibrium",
        method: str | int | None = None,
        system_id: str | None = None,
        library: ComponentLibrary | None = None,
        components: Mapping[str, ChemicalComponent] | None = None,
    ) -> PreparedInput[BioEmu2Input]:
        r"""
        Prepare one biomolecular system for BioEmu2.

        Args:
            structure: Target structure, polymer sequence(s), recipe, inline recipe, or path
                resolved with ``resolve_structure_input``.
            msa: Optional MSA pools by instance or an exact alignment plan.
            contacts: Pairwise residue or atom-token contact conditions.
            mode: Sampling mode used for method conditioning: ``"equilibrium"`` or
                ``"structure"``.
            method: Optional experimental-method or sampling-mode name, or integer id,
                overriding ``mode`` for the method-conditioning feature.
            system_id: Optional identifier retained with the prepared features.
            library: Component definitions used to build structures from sequences or recipes.
            components: Caller component definitions used to build structures from recipes.

        Returns:
            The prepared model input and its target correspondence.
        """
        resolved, _ = resolve_structure_input(structure, library=library, components=components)
        return self.processor.prepare_input(
            resolved,
            msa=msa,
            contacts=contacts,
            mode=mode,
            method=method,
            system_id=system_id,
            library=library,
        )

    def forward(
        self,
        prepared: PreparedInput[BioEmu2Input],
        *,
        num_samples: int = 1,
        num_sampling_steps: int | None = None,
        step_scale: float | None = None,
        noise_scale: float | None = None,
        rho: float | None = None,
        mode: str | None = None,
        sample_chunk_size: int | None = None,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> BioEmu2SamplingOutput:
        r"""
        Run BioEmu2 reverse diffusion on a prepared system.

        Args:
            prepared: Prepared input returned by :meth:`prepare`.
            num_samples: Number of independent structures to sample.
            num_sampling_steps: Optional number of reverse-diffusion steps.
            step_scale: Optional step-size multiplier overriding the mode default.
            noise_scale: Optional scale of the stochastic churn noise.
            rho: Optional EDM schedule exponent.
            mode: Optional sampling mode selecting the default ``step_scale``.
            sample_chunk_size: Maximum number of samples denoised together.
            seed: Optional base seed, mutually exclusive with ``generator``.
            generator: Optional PyTorch generator, mutually exclusive with ``seed``.

        Returns:
            Raw sampled coordinates and reusable trunk outputs.
        """
        torch_generator = resolve_generator(device=self.processor.device, seed=seed, generator=generator)
        output = self.model.sample(
            prepared.features,
            num_samples=num_samples,
            num_sampling_steps=num_sampling_steps,
            step_scale=step_scale,
            noise_scale=noise_scale,
            rho=rho,
            mode=mode,
            sample_chunk_size=sample_chunk_size,
            generator=torch_generator,
        )
        output.metadata = {**output.metadata, "seed": seed}
        return output

    def postprocess(
        self,
        prepared: PreparedInput[BioEmu2Input],
        output: BioEmu2SamplingOutput,
    ) -> BioEmu2FoldResult:
        r"""
        Decode sampled coordinates onto the prepared target.

        Args:
            prepared: Prepared input whose slot correspondence maps coordinates to the target.
            output: Raw sampling output.

        Returns:
            Generated structures in sampling order with provenance metadata.
        """
        features = prepared.features
        if features.token_mask.shape[0] != 1:
            fail(
                "value_invalid",
                RequestRef("prepared", str(features.token_mask.shape[0])),
                invariant="single_system_result",
            )
        num_slots = len(prepared.context.slots.atom)
        atom_valid = features.atom_pad_mask[0].detach().cpu().numpy().astype(bool)
        if atom_valid.shape[0] < num_slots:
            fail(
                "value_invalid",
                RequestRef("atom_pad_mask", str(atom_valid.shape[0])),
                expected=f">= {num_slots}",
            )
        samples = output.coordinates[0].detach().cpu().double().numpy()
        predictions: list[FoldPrediction] = []
        for sample in samples:
            coordinates = np.asarray(sample[:num_slots], dtype=np.float64)
            valid = atom_valid[:num_slots] & np.isfinite(coordinates).all(axis=-1)
            if bool(valid.any()):
                coordinates = coordinates - coordinates[valid].mean(axis=0, keepdims=True)
            structure, _ = decode_coordinates(prepared, coordinates, valid=valid)
            predictions.append(FoldPrediction(structure=structure))
        metadata = dict(output.metadata)
        metadata["num_samples"] = output.num_samples
        return BioEmu2FoldResult(predictions=tuple(predictions), metadata=metadata)

    def fold(
        self,
        structure: StructureInput,
        *,
        msa: Mapping[str, MSA] | MsaCollection | None = None,
        contacts: Sequence[BioEmu2Contact] = (),
        mode: str = "equilibrium",
        method: str | int | None = None,
        num_samples: int = 1,
        num_sampling_steps: int | None = None,
        step_scale: float | None = None,
        noise_scale: float | None = None,
        rho: float | None = None,
        sample_chunk_size: int | None = None,
        system_id: str | None = None,
        library: ComponentLibrary | None = None,
        components: Mapping[str, ChemicalComponent] | None = None,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> BioEmu2FoldResult:
        r"""
        Predict or sample structures for the target with BioEmu2.

        Args:
            structure: Target structure, polymer sequence(s), recipe, inline recipe, or path
                resolved with ``resolve_structure_input``.
            msa: Optional MSA pools by instance or an exact alignment plan.
            contacts: Pairwise residue or atom-token contact conditions.
            mode: Sampling mode: ``"equilibrium"`` for ensemble sampling or
                ``"structure"`` for structure prediction.
            method: Optional experimental-method or sampling-mode name, or integer id,
                overriding ``mode`` for method conditioning.
            num_samples: Number of structures to sample.
            num_sampling_steps: Optional number of reverse-diffusion steps.
            step_scale: Optional step-size multiplier overriding the mode default.
            noise_scale: Optional scale of the stochastic churn noise.
            rho: Optional EDM schedule exponent.
            sample_chunk_size: Maximum number of samples denoised together.
            system_id: Optional identifier retained with the prepared features.
            library: Component definitions used to build structures from sequences or recipes.
            components: Caller component definitions used to build structures from recipes.
            seed: Optional base seed, mutually exclusive with ``generator``.
            generator: Optional PyTorch generator, mutually exclusive with ``seed``.

        Returns:
            Decoded structures in sampling order with provenance metadata.
        """
        prepared = self.prepare(
            structure,
            msa=msa,
            contacts=contacts,
            mode=mode,
            method=method,
            system_id=system_id,
            library=library,
            components=components,
        )
        output = self.forward(
            prepared,
            num_samples=num_samples,
            num_sampling_steps=num_sampling_steps,
            step_scale=step_scale,
            noise_scale=noise_scale,
            rho=rho,
            mode=mode,
            sample_chunk_size=sample_chunk_size,
            seed=seed,
            generator=generator,
        )
        return self.postprocess(prepared, output)


@dataclass(eq=False)
class BioEmu2FoldResult(FoldResult):
    r"""
    Structures generated by BioEmu2.

    Attributes:
        predictions: Decoded structures in generation order.
        metadata: Sampling mode, step schedule, chunking, and seed provenance.
    """

    metadata: dict[str, Any] = field(default_factory=dict)
