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

r"""Pipelines for Protenix."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NamedTuple, TypeVar

import numpy as np
import torch
from numpy.typing import NDArray

from ...data.molecular import AtomSite, ComponentRef
from ...data.structure import Structure
from ...data.validation import pointer_to_index
from ...msa import MSA, MsaCollection
from ...pipelines import FoldPipeline, ModelPipeline, resolve_generator
from ...results import FoldPrediction, FoldResult, Metric, PairMetric, Score, floating_numpy
from ...templates import Template
from ..base import Processor
from ..preparation import PreparedInput, decode_coordinates
from .model import (
    ProtenixAtomContact,
    ProtenixConstraintModel,
    ProtenixInput,
    ProtenixModel,
    ProtenixPocket,
    ProtenixSamplingOutput,
    ProtenixStructureConditionModel,
    ProtenixTfgGuidance,
    ProtenixTokenContact,
    protenix_confidence_summary,
)
from .processor import (
    ProtenixConstraintProcessor,
    ProtenixProcessor,
    ProtenixStructureConditionProcessor,
)

_ATOM_METRICS = ("plddt", "resolved_probability")
_CHAIN_METRICS = ("chain_plddt", "chain_ptm", "chain_mean_partner_iptm", "chain_gpde")
_TOKEN_PAIRS = ("pae", "pde")
_CHAIN_PAIRS = (
    "chain_pair_complex_iptm",
    "chain_pair_mean_partner_iptm",
    "chain_pair_gpde",
    "chain_pair_plddt",
    "chain_pair_pae_mean",
    "chain_pair_pae_min",
)
_ANGSTROM = frozenset(("chain_gpde", "pae", "pde", "chain_pair_gpde", "chain_pair_pae_mean", "chain_pair_pae_min"))
_PER_SAMPLE = (*_ATOM_METRICS, *_CHAIN_METRICS, *_TOKEN_PAIRS, *_CHAIN_PAIRS)


_ModelT = TypeVar("_ModelT", bound=ProtenixModel)
_ProcessorT = TypeVar("_ProcessorT", bound=Processor)


class _ProtenixPipelineBase(ModelPipeline[_ModelT, _ProcessorT], FoldPipeline):
    r"""Common inference and result decoding for Protenix folding."""

    @property
    def supports_msa(self) -> bool:
        return True

    @property
    def supports_sampling_steps(self) -> bool:
        return True

    def forward(
        self,
        prepared: ProtenixPipelineInput,
        *,
        num_samples: int | None = 5,
        num_recycles: int | None = None,
        num_sampling_steps: int | None = None,
        sample_chunk_size: int | None = None,
        churn_rate: float | None = None,
        step_scale: float | None = None,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> ProtenixSamplingOutput:
        r"""
        Return raw model outputs for the prepared input.

        Notes:
            Sampling uses the guidance retained during preparation.
        """
        torch_generator = resolve_generator(device=self.processor.device, seed=seed, generator=generator)
        return self.model.sample(
            prepared.prepared.features,
            num_samples=5 if num_samples is None else num_samples,
            num_recycles=num_recycles,
            num_sampling_steps=num_sampling_steps,
            sample_chunk_size=sample_chunk_size,
            churn_rate=churn_rate,
            step_scale=step_scale,
            tfg_guidance=prepared.tfg_guidance,
            generator=torch_generator,
        )

    def postprocess(self, prepared: ProtenixPipelineInput, output: ProtenixSamplingOutput) -> FoldResult:
        r"""
        Decode structures and confidence from raw model outputs.

        Notes:
            Prepared atom correspondences place coordinates on the target in a new frame. Confidence values use the
            prepared atom, token and chain axes. Ranking is ``0.8 * ipTM + 0.2 * pTM - 100 * has_clash``.
            The ipTM term contributes zero for a single chain.
        """
        prepared_input = prepared.prepared
        model_input = prepared_input.features
        atom_valid = model_input.atom_mask[0].detach().cpu().numpy().astype(bool)
        token_valid = model_input.token_mask[0].detach().cpu().numpy().astype(bool)
        samples = output.coordinates[0].detach().cpu().double().numpy()
        decoded = [decode_coordinates(prepared_input, sample, valid=atom_valid)[0] for sample in samples]
        confidence = protenix_confidence_summary(output, model_input, backend=self.model.backend)
        atom_axis, token_axis, chain_axis = _axes(prepared_input, atom_valid, token_valid)
        contact = floating_numpy(confidence["contact_probability"])
        predictions = []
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
                name: PairMetric(values=value[name], row_axis=token_axis, column_axis=token_axis, unit="angstrom")
                for name in _TOKEN_PAIRS
            }
            pair_metrics["contact_probs"] = PairMetric(values=contact, row_axis=token_axis, column_axis=token_axis)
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
        return FoldResult(predictions=tuple(predictions))


class ProtenixPipeline(_ProtenixPipelineBase[ProtenixModel, ProtenixProcessor]):
    r"""
    Structure prediction pipeline for Protenix.

    Notes:
        The Protenix pipelines prepare ``ProtenixPipelineInput``, which retains the prepared task and
        its training-free guidance policy. Set ``tfg_guidance`` during preparation; forward execution uses that saved
        policy, and postprocessing decodes the retained task. A supplied PyTorch generator advances through
        reference-position augmentation, constraint draws and sampling.

        Template-enabled models accept aligned protein templates and RNA MSA evidence. Constraint models accept
        atom contacts, token contacts, pockets, and substructures. The mini structure-conditioned checkpoint
        aligns representative-atom coordinates and applies a noisy-structure pair update on each recycle.

        Per-call ``num_recycles``, ``num_sampling_steps``, ``churn_rate``, and ``step_scale`` override the saved
        checkpoint configuration; ``None`` preserves it. Ranking is ``0.8 * ipTM + 0.2 * pTM - 100 * has_clash``
        with a zero ipTM contribution for a single chain.
    """

    model_architecture = "protenix"

    @property
    def supports_templates(self) -> bool:
        return self.model.config.template is not None

    def prepare(
        self,
        structure: Structure,
        *,
        msa: Mapping[str, MSA] | MsaCollection | None = None,
        templates: Sequence[Template] = (),
        tfg_guidance: ProtenixTfgGuidance | None = None,
        generator: torch.Generator | np.random.Generator | None = None,
    ) -> ProtenixPipelineInput:
        r"""
        Prepare one structure for Protenix.

        Args:
            structure: Target structure.
            msa: Optional MSA pools by instance or an exact plan.
            templates: Template evidence aligned to the target's protein chains.
            tfg_guidance: Optional training-free guidance for sampling.
            generator: PyTorch or NumPy generator for reference-position augmentation.

        Returns:
            The prepared model input and its target correspondence, together with the sampling guidance.

        Notes:
            Represented atoms require known elements and formal charges. MSA profiles and deletion means use unique
            unpaired rows. B, Z and U read as D, E and C for protein MSAs, and J and O read as X. Short chains use
            their query only, and otherwise all-gap non-protein rows contain the query.

            Token bonds include covalent edges other than neighboring chain junctions.
        """
        prepared = self.processor.prepare_input(
            structure,
            msa=msa,
            templates=templates,
            tfg_guidance=tfg_guidance is not None,
            generator=generator,
        )
        return ProtenixPipelineInput(prepared, tfg_guidance)

    def fold(
        self,
        structure: Structure,
        *,
        msa: Mapping[str, MSA] | MsaCollection | None = None,
        templates: Sequence[Template] = (),
        num_samples: int | None = 5,
        num_recycles: int | None = None,
        num_sampling_steps: int | None = None,
        sample_chunk_size: int | None = None,
        churn_rate: float | None = None,
        step_scale: float | None = None,
        tfg_guidance: ProtenixTfgGuidance | None = None,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> FoldResult:
        r"""
        Predict structures for the target with Protenix.

        Args:
            structure: Target structure.
            msa: Optional MSA pools by instance or an exact plan.
            templates: Template evidence aligned to the target's protein chains.
            num_samples: Number of coordinate samples. ``None`` uses five.
            num_recycles: Number of trunk passes, including the initial pass. ``None`` uses the configured value.
            num_sampling_steps: Number of diffusion steps. ``None`` uses the configured value.
            churn_rate: Per-call extra-noise fraction. ``None`` uses the configured value.
            step_scale: Per-call solver-step multiplier. ``None`` uses the configured value.
            tfg_guidance: Training-free chemical guidance. ``None`` disables it. ``ProtenixTfgGuidance()`` uses the
                released enabled defaults.
            seed: Optional seed for preparation and coordinate sampling. Mutually exclusive with ``generator``.
            generator: Optional generator for preparation and coordinate sampling. Mutually exclusive with ``seed``.

        Returns:
            Predictions in sampling order, decoded onto the target in a new coordinate frame. Unpredicted atoms have
                unavailable coordinates. Coordinates, PAE, and PDE are in angstroms. pLDDT is on the ``0--100`` scale.
                gPDE is in angstroms.
        """
        sampling = resolve_generator(device=self.processor.device, seed=seed, generator=generator)
        preparation = (
            np.random.default_rng(sampling.initial_seed()) if sampling is not None and seed is not None else generator
        )
        prepared = self.prepare(
            structure,
            msa=msa,
            templates=templates,
            tfg_guidance=tfg_guidance,
            generator=preparation,
        )
        output = self.forward(
            prepared,
            num_samples=num_samples,
            num_recycles=num_recycles,
            num_sampling_steps=num_sampling_steps,
            sample_chunk_size=sample_chunk_size,
            churn_rate=churn_rate,
            step_scale=step_scale,
            generator=sampling,
        )
        return self.postprocess(prepared, output)


class ProtenixStructureConditionPipeline(
    _ProtenixPipelineBase[ProtenixStructureConditionModel, ProtenixStructureConditionProcessor]
):
    r"""Structure prediction pipeline for Protenix with coordinate conditioning."""

    model_architecture = "protenix_structure_condition"

    def prepare(
        self,
        structure: Structure,
        *,
        msa: Mapping[str, MSA] | MsaCollection | None = None,
        structure_condition: Structure | None = None,
        tfg_guidance: ProtenixTfgGuidance | None = None,
        generator: torch.Generator | np.random.Generator | None = None,
    ) -> ProtenixPipelineInput:
        r"""
        Prepare one structure for Protenix with coordinate conditioning.

        Args:
            structure: Target structure.
            msa: Optional MSA pools by instance or an exact plan.
            structure_condition: Optional representative-atom coordinates for conditioning.
            tfg_guidance: Optional training-free guidance for sampling.
            generator: PyTorch or NumPy generator for reference-position augmentation.

        Returns:
            The prepared model input and its target correspondence, together with the sampling guidance.
        """
        prepared = self.processor.prepare_input(
            structure,
            msa=msa,
            structure_condition=structure_condition,
            tfg_guidance=tfg_guidance is not None,
            generator=generator,
        )
        return ProtenixPipelineInput(prepared, tfg_guidance)

    def fold(
        self,
        structure: Structure,
        *,
        msa: Mapping[str, MSA] | MsaCollection | None = None,
        structure_condition: Structure | None = None,
        num_samples: int | None = 5,
        num_recycles: int | None = None,
        num_sampling_steps: int | None = None,
        sample_chunk_size: int | None = None,
        churn_rate: float | None = None,
        step_scale: float | None = None,
        tfg_guidance: ProtenixTfgGuidance | None = None,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> FoldResult:
        r"""
        Predict structures for the target with Protenix coordinate conditioning.

        Args:
            structure: Target structure.
            msa: Optional MSA pools by instance or an exact plan.
            structure_condition: Optional representative-atom coordinates for conditioning.
            num_samples: Number of coordinate samples. ``None`` uses five.
            num_recycles: Number of trunk passes, including the initial pass. ``None`` uses the configured value.
            num_sampling_steps: Number of diffusion steps. ``None`` uses the configured value.
            churn_rate: Per-call extra-noise fraction. ``None`` uses the configured value.
            step_scale: Per-call solver-step multiplier. ``None`` uses the configured value.
            tfg_guidance: Training-free chemical guidance. ``None`` disables it. ``ProtenixTfgGuidance()`` uses the
                released enabled defaults.
            seed: Optional seed for preparation and coordinate sampling. Mutually exclusive with ``generator``.
            generator: Optional generator for preparation and coordinate sampling. Mutually exclusive with ``seed``.

        Returns:
            Predictions in sampling order, decoded onto the target in a new coordinate frame. Unpredicted atoms have
                unavailable coordinates. Coordinates, PAE, and PDE are in angstroms. pLDDT is on the ``0--100`` scale.
                gPDE is in angstroms.
        """
        sampling = resolve_generator(device=self.processor.device, seed=seed, generator=generator)
        preparation = (
            np.random.default_rng(sampling.initial_seed()) if sampling is not None and seed is not None else generator
        )
        prepared = self.prepare(
            structure,
            msa=msa,
            structure_condition=structure_condition,
            tfg_guidance=tfg_guidance,
            generator=preparation,
        )
        output = self.forward(
            prepared,
            num_samples=num_samples,
            num_recycles=num_recycles,
            num_sampling_steps=num_sampling_steps,
            sample_chunk_size=sample_chunk_size,
            churn_rate=churn_rate,
            step_scale=step_scale,
            generator=sampling,
        )
        return self.postprocess(prepared, output)


class ProtenixConstraintPipeline(_ProtenixPipelineBase[ProtenixConstraintModel, ProtenixConstraintProcessor]):
    r"""Structure prediction pipeline for Protenix with structural constraints."""

    model_architecture = "protenix_constraint"

    def prepare(
        self,
        structure: Structure,
        *,
        msa: Mapping[str, MSA] | MsaCollection | None = None,
        atom_contacts: Sequence[ProtenixAtomContact] = (),
        token_contacts: Sequence[ProtenixTokenContact] = (),
        pocket: ProtenixPocket | None = None,
        substructure: Structure | None = None,
        substructure_coordinate_noise_scale: float = 0.0,
        tfg_guidance: ProtenixTfgGuidance | None = None,
        generator: torch.Generator | np.random.Generator | None = None,
    ) -> ProtenixPipelineInput:
        r"""
        Prepare one structure for Protenix with structural constraints.

        Args:
            structure: Target structure.
            msa: Optional MSA pools by instance or an exact plan.
            atom_contacts: Upper bounds between exact atoms.
            token_contacts: Upper bounds between token endpoints.
            pocket: Optional directed binder-to-residue condition.
            substructure: Optional token-center coordinates for the distance condition.
            substructure_coordinate_noise_scale: Standard deviation of substructure coordinate noise in angstroms.
            tfg_guidance: Optional training-free guidance for sampling.
            generator: PyTorch or NumPy generator for augmentation and constraint draws.

        Returns:
            The prepared model input and its target correspondence, together with the sampling guidance.
        """
        prepared = self.processor.prepare_input(
            structure,
            msa=msa,
            atom_contacts=atom_contacts,
            token_contacts=token_contacts,
            pocket=pocket,
            substructure=substructure,
            substructure_coordinate_noise_scale=substructure_coordinate_noise_scale,
            tfg_guidance=tfg_guidance is not None,
            generator=generator,
        )
        return ProtenixPipelineInput(prepared, tfg_guidance)

    def fold(
        self,
        structure: Structure,
        *,
        msa: Mapping[str, MSA] | MsaCollection | None = None,
        atom_contacts: Sequence[ProtenixAtomContact] = (),
        token_contacts: Sequence[ProtenixTokenContact] = (),
        pocket: ProtenixPocket | None = None,
        substructure: Structure | None = None,
        substructure_coordinate_noise_scale: float = 0.0,
        num_samples: int | None = 5,
        num_recycles: int | None = None,
        num_sampling_steps: int | None = None,
        sample_chunk_size: int | None = None,
        churn_rate: float | None = None,
        step_scale: float | None = None,
        tfg_guidance: ProtenixTfgGuidance | None = None,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> FoldResult:
        r"""
        Predict structures for the target with Protenix structural constraints.

        Args:
            structure: Target structure.
            msa: Optional MSA pools by instance or an exact plan.
            atom_contacts: Upper bounds between exact atoms.
            token_contacts: Upper bounds between token endpoints.
            pocket: Optional directed binder-to-residue condition.
            substructure: Optional token-center coordinates for the distance condition.
            substructure_coordinate_noise_scale: Standard deviation of substructure coordinate noise in angstroms.
            num_samples: Number of coordinate samples. ``None`` uses five.
            num_recycles: Number of trunk passes, including the initial pass. ``None`` uses the configured value.
            num_sampling_steps: Number of diffusion steps. ``None`` uses the configured value.
            churn_rate: Per-call extra-noise fraction. ``None`` uses the configured value.
            step_scale: Per-call solver-step multiplier. ``None`` uses the configured value.
            tfg_guidance: Training-free chemical guidance. ``None`` disables it. ``ProtenixTfgGuidance()`` uses the
                released enabled defaults.
            seed: Optional seed for preparation and coordinate sampling. Mutually exclusive with ``generator``.
            generator: Optional generator for preparation and coordinate sampling. Mutually exclusive with ``seed``.

        Returns:
            Predictions in sampling order, decoded onto the target in a new coordinate frame. Unpredicted atoms have
                unavailable coordinates. Coordinates, PAE, and PDE are in angstroms. pLDDT is on the ``0--100`` scale.
                gPDE is in angstroms.
        """
        sampling = resolve_generator(device=self.processor.device, seed=seed, generator=generator)
        preparation = (
            np.random.default_rng(sampling.initial_seed()) if sampling is not None and seed is not None else generator
        )
        prepared = self.prepare(
            structure,
            msa=msa,
            atom_contacts=atom_contacts,
            token_contacts=token_contacts,
            pocket=pocket,
            substructure=substructure,
            substructure_coordinate_noise_scale=substructure_coordinate_noise_scale,
            tfg_guidance=tfg_guidance,
            generator=preparation,
        )
        output = self.forward(
            prepared,
            num_samples=num_samples,
            num_recycles=num_recycles,
            num_sampling_steps=num_sampling_steps,
            sample_chunk_size=sample_chunk_size,
            churn_rate=churn_rate,
            step_scale=step_scale,
            generator=sampling,
        )
        return self.postprocess(prepared, output)


def _axes(
    prepared: PreparedInput[ProtenixInput], atom_valid: NDArray[np.bool_], token_valid: NDArray[np.bool_]
) -> tuple[tuple[AtomSite, ...], tuple[ComponentRef | AtomSite, ...], tuple[str, ...]]:
    r"""
    The axes of the confidence values: the valid slot atoms, the valid tokens (a residue token is its component, an
    atom token its atom) and the chains (the instances of the valid tokens, in system order).
    """
    system = prepared.context.structure.system
    layout = prepared.context.slots.layout
    owner = pointer_to_index(system.component_atom_ptr)

    def sites(atoms: NDArray[np.int64]) -> list[AtomSite]:
        names = system.text("atom", system.atom_symbol[atoms]).tolist()
        return [AtomSite(r.instance, r.component, n) for r, n in zip(system.component_refs(owner[atoms]), names)]

    centres = sites(layout.token_centre_atom)
    refs = system.component_refs(layout.token_component)
    tokens = [ref if residue else site for ref, site, residue in zip(refs, centres, layout.token_is_residue.tolist())]
    instance = pointer_to_index(system.instance_component_ptr)[layout.token_component[token_valid]]
    chains = system.text("instance", system.instance_symbol[np.unique(instance)]).tolist()
    return (
        tuple(sites(prepared.context.slots.atom[atom_valid])),
        tuple(t for t, valid in zip(tokens, token_valid.tolist()) if valid),
        tuple(chains),
    )


class ProtenixPipelineInput(NamedTuple):
    r"""One prepared task and the training-free guidance retained for sampling."""

    prepared: PreparedInput[ProtenixInput]
    tfg_guidance: ProtenixTfgGuidance | None
