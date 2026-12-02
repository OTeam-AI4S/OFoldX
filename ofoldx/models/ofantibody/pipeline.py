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

r"""Pipelines for OFAntibody."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import torch
from numpy.typing import NDArray

from ...chemistry.definitions import ComponentLibrary
from ...data.molecular import AtomSite, ComponentRef
from ...data.structure import CoordinateEvidence, Structure
from ...msa import MSA, MsaCollection
from ...pipelines import PairedPipeline, resolve_generator
from ...pipelines.base import task_call
from ...results import FoldPrediction, Metric, PairMetric, Score, best, floating_numpy
from ..conditions import Hotspot
from ..design import PositionSelection
from ..preparation import PreparedInput, decode_coordinates
from ..protenix.model import protenix_confidence_summary
from .config import OFAntibodyHeadName, OFAntibodyTemplateMode
from .model import OFAntibodyInput, OFAntibodyModel, OFAntibodySamplingOutput
from .processor import OFAntibodyProcessor, atom_tokens

_ATOM_METRICS = ("plddt", "resolved_probability")
_CHAIN_METRICS = ("chain_plddt", "chain_ptm", "chain_mean_partner_iptm", "chain_gpde")
_TOKEN_PAIRS = ("pae", "pde")
_CHAIN_PAIRS = ("chain_pair_complex_iptm", "chain_pair_mean_partner_iptm", "chain_pair_gpde", "chain_pair_plddt")
_ANGSTROM = frozenset(("chain_gpde", "pae", "pde", "chain_pair_gpde"))
_PER_SAMPLE = (*_ATOM_METRICS, *_CHAIN_METRICS, *_TOKEN_PAIRS, *_CHAIN_PAIRS)


class OFAntibodyBackbonePipeline(PairedPipeline[OFAntibodyModel, OFAntibodyProcessor]):
    r"""CDR backbone design and docking pipeline for OFAntibody."""

    task = "design"

    model_architecture = "ofantibody"

    def prepare(
        self,
        structure: Structure,
        *,
        design: PositionSelection = PositionSelection(),
        msa: Mapping[str, MSA] | MsaCollection | None = None,
        hotspots: Sequence[Hotspot] = (),
        structure_groups: Mapping[str, int] | None = None,
        arm_routes: Mapping[str, int] | None = None,
        template: OFAntibodyTemplateMode | None = None,
        filter_by_occupancy: bool = True,
        library: ComponentLibrary | None = None,
        generator: np.random.Generator | None = None,
    ) -> PreparedInput[OFAntibodyInput]:
        r"""
        Prepare one structure for OFAntibody.

        Args:
            structure: Complex containing conditioned antigen/framework residues and CDR placeholders.
            design: CDR protein positions to generate.
            msa: Optional MSA pools by instance or an exact plan.
            hotspots: Antigen epitope residue/atom hotspot annotations.
            structure_groups: Optional mapping from instance ID to positive integer structure group.
            arm_routes: Optional mapping from instance ID to integer route ID. Requires ``multi_class=True``.
            template: Optional per-call override of ``"rigid"`` or ``"flex"`` framework distogram mode.
            filter_by_occupancy: Whether atoms with a known occupancy at or below zero are treated as unobserved.
            library: Optional CCD library override for ``GLY`` backbone reference coordinates.
            generator: Optional NumPy generator for reference-position augmentation.

        Returns:
            The prepared model input and its target correspondence.

        Raises:
            InvalidRequestError: Nonempty ``arm_routes`` are supplied when ``multi_class=False``.
        """
        return self.processor.prepare_input(
            structure,
            design=design,
            msa=msa,
            hotspots=hotspots,
            structure_groups=structure_groups,
            arm_routes=arm_routes,
            template=template,
            filter_by_occupancy=filter_by_occupancy,
            library=library,
            generator=generator,
        )

    def forward(
        self,
        prepared: PreparedInput[OFAntibodyInput],
        *,
        num_candidates: int = 1,
        num_recycles: int | None = None,
        num_sampling_steps: int | None = None,
        sample_chunk_size: int | None = None,
        churn_rate: float | None = None,
        noise_scale: float | None = None,
        step_scale: float | None = None,
        decode_head: OFAntibodyHeadName | None = None,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> OFAntibodySamplingOutput:
        r"""Return raw model outputs for the prepared input."""
        torch_generator = resolve_generator(device=self.processor.device, seed=seed, generator=generator)
        return self.model.sample(
            prepared.features,
            num_samples=1 if num_candidates is None else num_candidates,
            num_recycles=num_recycles,
            num_sampling_steps=num_sampling_steps,
            sample_chunk_size=sample_chunk_size,
            churn_rate=churn_rate,
            noise_scale=noise_scale,
            step_scale=step_scale,
            decode_head=decode_head,
            generator=torch_generator,
        )

    def postprocess(
        self,
        prepared: PreparedInput[OFAntibodyInput],
        output: OFAntibodySamplingOutput,
    ) -> OFAntibodyBackboneResult:
        r"""
        Decode structures and confidence from raw model outputs.

        Notes:
            Prepared atom correspondences place coordinates on the target in a new frame. Confidence values use the
            prepared atom, token and chain axes. Ranking is ``0.8 * ipTM + 0.2 * pTM - 100 * has_clash``.
        """
        model_input = prepared.features
        atom_valid = model_input.atom_mask[0].detach().cpu().numpy().astype(bool)
        token_valid = model_input.token_mask[0].detach().cpu().numpy().astype(bool)
        samples = output.coordinates[0].detach().cpu().double().numpy()
        decoded = [
            decode_coordinates(prepared, sample, valid=atom_valid, evidence=CoordinateEvidence.GENERATED)[0]
            for sample in samples
        ]
        confidence = protenix_confidence_summary(output, cast(Any, model_input), backend=self.model.backend)
        atom_axis, token_axis, chain_axis = _axes(prepared, atom_valid, token_valid)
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
        return OFAntibodyBackboneResult(
            predictions=tuple(predictions),
            generated_components=generated_components(prepared),
        )

    def design(
        self,
        structure: Structure,
        *,
        design: PositionSelection = PositionSelection(),
        msa: Mapping[str, MSA] | MsaCollection | None = None,
        hotspots: Sequence[Hotspot] = (),
        structure_groups: Mapping[str, int] | None = None,
        arm_routes: Mapping[str, int] | None = None,
        template: OFAntibodyTemplateMode | None = None,
        filter_by_occupancy: bool = True,
        library: ComponentLibrary | None = None,
        num_candidates: int = 1,
        num_recycles: int | None = None,
        num_sampling_steps: int | None = None,
        sample_chunk_size: int | None = None,
        churn_rate: float | None = None,
        noise_scale: float | None = None,
        step_scale: float | None = None,
        decode_head: OFAntibodyHeadName | None = None,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> OFAntibodyBackboneResult:
        r"""
        Generate docked antigen--antibody CDR backbone candidates and confidence scores.

        Args:
            structure: Complex containing conditioned antigen/framework residues and CDR placeholders.
            design: CDR protein positions to generate.
            msa: Optional MSA pools by instance or an exact plan.
            hotspots: Antigen epitope residue/atom hotspot annotations.
            structure_groups: Optional mapping from instance ID to positive integer structure group.
            arm_routes: Optional mapping from instance ID to integer route ID. Requires ``multi_class=True``.
            template: Optional per-call override of ``"rigid"`` or ``"flex"`` framework distogram mode.
            filter_by_occupancy: Whether atoms with a known occupancy at or below zero are treated as unobserved.
            library: Optional CCD library override for ``GLY`` backbone reference coordinates.
            num_candidates: Number of backbone candidates.
            num_recycles: Number of trunk passes, including the initial pass. ``None`` uses the configured value.
            num_sampling_steps: Number of diffusion steps. ``None`` uses the model configuration.
            sample_chunk_size: Maximum number of samples denoised simultaneously.
            churn_rate: Per-call extra-noise fraction. ``None`` uses the model configuration.
            noise_scale: Per-call churn noise multiplier. ``None`` uses the model configuration.
            step_scale: Per-call solver-step multiplier. ``None`` uses the configured noise-dependent step scale.
            decode_head: Diffusion head. ``None`` uses ``config.denoiser.default_head``.
            seed: Optional seed for preparation and coordinate sampling. Mutually exclusive with ``generator``.
            generator: Optional generator advanced by coordinate sampling. Mutually exclusive with ``seed``.

        Returns:
            Generation-ordered predictions decoded onto the target and the generated CDR component references.
                Coordinates, PAE, PDE, and gPDE are in angstroms. pLDDT is on the ``0--100`` scale.

        Raises:
            InvalidRequestError: Nonempty ``arm_routes`` are supplied when ``multi_class=False``.
        """
        torch_generator = resolve_generator(device=self.processor.device, seed=seed, generator=generator)
        numpy_generator = (
            np.random.default_rng(cast(torch.Generator, torch_generator).initial_seed()) if seed is not None else None
        )
        prepared = self.prepare(
            structure,
            design=design,
            msa=msa,
            hotspots=hotspots,
            structure_groups=structure_groups,
            arm_routes=arm_routes,
            template=template,
            filter_by_occupancy=filter_by_occupancy,
            library=library,
            generator=numpy_generator,
        )
        output = self.forward(
            prepared,
            num_candidates=num_candidates,
            num_recycles=num_recycles,
            num_sampling_steps=num_sampling_steps,
            sample_chunk_size=sample_chunk_size,
            churn_rate=churn_rate,
            noise_scale=noise_scale,
            step_scale=step_scale,
            decode_head=decode_head,
            generator=torch_generator,
        )
        return self.postprocess(prepared, output)

    __call__ = task_call(design)


def generated_components(prepared: PreparedInput[OFAntibodyInput]) -> tuple[ComponentRef, ...]:
    r"""Component references of the CDR residues generated by ``prepared``."""
    tokens = (prepared.features.design_features[0, :, 0] > 0).detach().cpu().numpy()
    indices = np.unique(prepared.context.slots.layout.token_component[tokens])
    return tuple(prepared.context.structure.system.component_refs(indices))


def _axes(
    prepared: PreparedInput[OFAntibodyInput], atom_valid: NDArray[np.bool_], token_valid: NDArray[np.bool_]
) -> tuple[tuple[AtomSite, ...], tuple[ComponentRef | AtomSite, ...], tuple[str, ...]]:
    r"""
    The axes of the confidence values: the valid slot atoms, the valid tokens (a residue token is its component, an
    atom token its atom) and the chains (the instances of the valid tokens, in system order).
    """
    system = prepared.context.structure.system
    layout = prepared.context.slots.layout
    owner = np.repeat(np.arange(len(system.component_symbol)), np.diff(system.component_atom_ptr))

    def sites(atoms: NDArray[np.int64]) -> list[AtomSite]:
        names = system.text("atom", system.atom_symbol[atoms]).tolist()
        return [AtomSite(r.instance, r.component, n) for r, n in zip(system.component_refs(owner[atoms]), names)]

    atomic = atom_tokens(layout)
    centres = sites(layout.token_centre_atom)
    refs = system.component_refs(layout.token_component)
    tokens = [centre if atom else ref for centre, ref, atom in zip(centres, refs, atomic.tolist())]
    instance = np.searchsorted(system.instance_component_ptr, layout.token_component[token_valid], side="right") - 1
    chains = system.text("instance", system.instance_symbol[np.unique(instance)]).tolist()
    return (
        tuple(sites(prepared.context.slots.atom[atom_valid])),
        tuple(t for t, valid in zip(tokens, token_valid.tolist()) if valid),
        tuple(chains),
    )


@dataclass(eq=False)
class OFAntibodyBackboneResult:
    r"""
    Docked antigen--antibody backbone candidates and confidence summaries in sampling order.

    Attributes:
        predictions: Decoded docked complex structures paired with confidence scores and metrics.
        generated_components: CDR residue component references whose backbones were generated.
    """

    predictions: tuple[FoldPrediction, ...]
    generated_components: tuple[ComponentRef, ...]

    @property
    def candidates(self) -> tuple[Structure, ...]:
        r"""Decoded docked ``Structure`` objects in sampling order."""
        return tuple(prediction.structure for prediction in self.predictions)

    @property
    def best(self) -> FoldPrediction:
        r"""Highest-ranked sample under ``ranking_score = 0.8 * iptm + 0.2 * ptm - 100 * has_clash``."""
        return best(self.predictions, "ranking_score")
