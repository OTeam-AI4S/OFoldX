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

r"""Pipelines for OFoldNA."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NamedTuple

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from ...data.molecular import AtomSite, ComponentRef
from ...data.structure import Structure
from ...data.validation import pointer_to_index
from ...msa import MSA, MsaCollection
from ...pipelines import FoldPipeline, ModelPipeline, resolve_generator
from ...pipelines.generator import resolve_generators
from ...results import FoldPrediction, FoldResult, Metric, PairMetric, Score, floating_numpy
from ...templates import Template
from ..preparation import PreparedInput, decode_coordinates
from .model import OFoldNAInput, OFoldNAModel, OFoldNASamplingOutput, OFoldNATfgGuidance, ofoldna_confidence_summary
from .processor import OFoldNAProcessor, atom_tokens

_ATOM_METRICS = ("plddt", "resolved_probability")
_CHAIN_METRICS = ("chain_plddt", "chain_ptm", "chain_mean_partner_iptm", "chain_gpde")
_TOKEN_PAIRS = ("pae", "pde")
_CHAIN_PAIRS = ("chain_pair_complex_iptm", "chain_pair_mean_partner_iptm", "chain_pair_gpde", "chain_pair_plddt")
_ANGSTROM = frozenset(("chain_gpde", "pae", "pde", "chain_pair_gpde"))
_PER_SAMPLE = (*_ATOM_METRICS, *_CHAIN_METRICS, *_TOKEN_PAIRS, *_CHAIN_PAIRS)


class OFoldNAPipeline(ModelPipeline[OFoldNAModel, OFoldNAProcessor], FoldPipeline):
    r"""Structure prediction pipeline for OFoldNA."""

    model_architecture = "ofoldna"

    @property
    def supports_msa(self) -> bool:
        return True

    @property
    def supports_templates(self) -> bool:
        return True

    @property
    def supports_sampling_steps(self) -> bool:
        return True

    def prepare(
        self,
        structure: Structure,
        *,
        msa: Mapping[str, MSA] | MsaCollection | None = None,
        templates: Sequence[Template] = (),
        secondary_structure: str | Mapping[str, str] | Tensor | None = None,
        secondary_structure_mask: Tensor | None = None,
        tfg_guidance: OFoldNATfgGuidance | None = None,
        generator: np.random.Generator | None = None,
    ) -> OFoldNAPipelineInput:
        r"""
        Prepare one structure for OFoldNA.

        Args:
            structure: Target structure.
            msa: Optional MSA pools by instance or an exact plan.
            templates: Template evidence aligned to the target's protein chains.
            secondary_structure: Dot-bracket notation, notation by instance, or pair maps on the prepared token axis.
            secondary_structure_mask: Valid-token mask for numerical pair maps.
            tfg_guidance: Optional training-free guidance for sampling.
            generator: Optional NumPy generator for reference-position augmentation.

        Returns:
            The prepared model input and its target correspondence, together with the sampling guidance.
        """
        prepared = self.processor.prepare_input(
            structure,
            msa=msa,
            templates=templates,
            secondary_structure=secondary_structure,
            secondary_structure_mask=secondary_structure_mask,
            tfg_guidance=tfg_guidance,
            generator=generator,
        )
        return OFoldNAPipelineInput(prepared, tfg_guidance)

    def forward(
        self,
        prepared: OFoldNAPipelineInput,
        *,
        num_samples: int | None = 5,
        num_recycles: int | None = None,
        num_sampling_steps: int | None = None,
        sample_chunk_size: int | None = None,
        churn_rate: float | None = None,
        step_scale: float | None = None,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> OFoldNASamplingOutput:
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

    def postprocess(self, prepared: OFoldNAPipelineInput, output: OFoldNASamplingOutput) -> FoldResult:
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
        confidence = ofoldna_confidence_summary(output, model_input, backend=self.model.backend)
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

    def fold(
        self,
        structure: Structure,
        *,
        msa: Mapping[str, MSA] | MsaCollection | None = None,
        templates: Sequence[Template] = (),
        secondary_structure: str | Mapping[str, str] | Tensor | None = None,
        secondary_structure_mask: Tensor | None = None,
        num_samples: int | None = 5,
        num_recycles: int | None = None,
        num_sampling_steps: int | None = None,
        sample_chunk_size: int | None = None,
        churn_rate: float | None = None,
        step_scale: float | None = None,
        tfg_guidance: OFoldNATfgGuidance | None = None,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> FoldResult:
        r"""
        Predict structures for the target with OFoldNA.

        Args:
            structure: Target structure.
            msa: Optional MSA pools by instance or an exact plan.
            templates: Template evidence aligned to the target's protein chains.
            secondary_structure: Dot-bracket notation, notation by instance, or pair maps on the prepared token axis.
            secondary_structure_mask: Valid-token mask for numerical pair maps.
            num_samples: Number of coordinate samples. ``None`` uses five.
            num_recycles: Number of trunk passes, including the initial pass. ``None`` uses the configured value.
            num_sampling_steps: Number of diffusion steps. ``None`` uses the configured value.
            churn_rate: Per-call extra-noise fraction. ``None`` uses the configured value.
            step_scale: Per-call solver-step multiplier. ``None`` uses the configured value.
            tfg_guidance: Training-free chemical guidance. ``None`` disables it. ``OFoldNATfgGuidance()`` uses the
                released enabled defaults.
            seed: Optional seed for preparation and coordinate sampling. Mutually exclusive with ``generator``.
            generator: Optional generator for preparation and coordinate sampling. Mutually exclusive with ``seed``.

        Returns:
            Predictions in sampling order, decoded onto the target in a new coordinate frame. Unpredicted atoms have
                unavailable coordinates. Coordinates, PAE, and PDE are in angstroms. pLDDT is on the ``0--100`` scale.
                gPDE is in angstroms.
        """
        torch_generator, numpy_generator = resolve_generators(
            device=self.processor.device,
            seed=seed,
            generator=generator,
            random_preparation=self.processor.config.augment_reference_positions,
        )
        prepared = self.prepare(
            structure,
            msa=msa,
            templates=templates,
            secondary_structure=secondary_structure,
            secondary_structure_mask=secondary_structure_mask,
            tfg_guidance=tfg_guidance,
            generator=numpy_generator,
        )
        output = self.forward(
            prepared,
            num_samples=num_samples,
            num_recycles=num_recycles,
            num_sampling_steps=num_sampling_steps,
            sample_chunk_size=sample_chunk_size,
            churn_rate=churn_rate,
            step_scale=step_scale,
            generator=torch_generator,
        )
        return self.postprocess(prepared, output)


def _axes(
    prepared: PreparedInput[OFoldNAInput], atom_valid: NDArray[np.bool_], token_valid: NDArray[np.bool_]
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

    atomic = atom_tokens(layout)
    centres = sites(layout.token_centre_atom)
    refs = system.component_refs(layout.token_component)
    tokens = [centre if atom else ref for centre, ref, atom in zip(centres, refs, atomic.tolist())]
    instance = pointer_to_index(system.instance_component_ptr)[layout.token_component[token_valid]]
    chains = system.text("instance", system.instance_symbol[np.unique(instance)]).tolist()
    return (
        tuple(sites(prepared.context.slots.atom[atom_valid])),
        tuple(t for t, valid in zip(tokens, token_valid.tolist()) if valid),
        tuple(chains),
    )


class OFoldNAPipelineInput(NamedTuple):
    r"""One prepared task and the training-free guidance retained for sampling."""

    prepared: PreparedInput[OFoldNAInput]
    tfg_guidance: OFoldNATfgGuidance | None
