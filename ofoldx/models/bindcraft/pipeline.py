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

r"""Pipelines for BindCraft."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from os import PathLike
from typing import Any, Literal, cast

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from ...chemistry.construction import PolymerSequence
from ...chemistry.definitions import ComponentLibrary, configured_library
from ...data.structure import CoordinateEvidence, Structure
from ...data.tokenization import STANDARD_AMINO_ACID_TOKEN_IDS, TOKENS
from ...errors import RequestRef, fail
from ...metrics.secondary_structure import backbone_secondary_structure, secondary_structure_fractions
from ...pipelines import DesignPipeline, ModelPipeline, resolve_generator
from ...pipelines.input import resolve_polymer_input
from ...results import DesignResult, Metric, Score, best, floating_numpy
from ..conditions import Hotspot, PlacementSpec
from ..design import DesignPolicy, DesignRecord, produce_design
from ..preparation import PreparedInput, decode_coordinates
from .config import BindCraftAdvancedConfig, BindCraftFilterConfig, BindCraftStageConfig
from .model import BindCraftInput, BindCraftModel, BindCraftObjective, BindCraftOutput
from .processor import BINDCRAFT_LAYOUT, GENERATED_ATOMS, BindCraftProcessor, from_binder

_BACKBONE_ATOMS = tuple(GENERATED_ATOMS)
_BACKBONE_INDEX = {name: index for index, name in enumerate(_BACKBONE_ATOMS)}
# Sequence design and sampling are restricted to the canonical standard amino-acid token IDs.
_STANDARD_AMINO_ACID_MASK = np.zeros(len(TOKENS), dtype=bool)
_STANDARD_AMINO_ACID_MASK[list(STANDARD_AMINO_ACID_TOKEN_IDS)] = True
_HYDROPHOBIC_AA = frozenset("ACFILMPVWY")
_POLAR_AA = frozenset("CDEHKNQRSTWY")
_FILTER_AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
_AA_MASS = {
    "A": 71.0788,
    "C": 103.1388,
    "D": 115.0886,
    "E": 129.1155,
    "F": 147.1766,
    "G": 57.0519,
    "H": 137.1411,
    "I": 113.1594,
    "K": 128.1741,
    "L": 113.1594,
    "M": 131.1926,
    "N": 114.1038,
    "P": 97.1167,
    "Q": 128.1307,
    "R": 156.1875,
    "S": 87.0782,
    "T": 101.1051,
    "V": 99.1326,
    "W": 186.2132,
    "Y": 163.1760,
}
_WATER_MASS = 18.01524
_WEIGHT_OVERRIDES = {
    "weights_plddt": "plddt",
    "weights_pae_intra": "pae_intra",
    "weights_pae_inter": "pae_inter",
    "weights_con_intra": "contact_intra",
    "weights_con_inter": "contact_inter",
    "weights_helicity": "helicity",
    "weights_iptm": "interface_ptm",
    "weights_rg": "radius_of_gyration",
    "weights_termini_loss": "termini",
}
_SCORE_SPECS: dict[str, tuple[str | None, Literal["higher", "lower"]]] = {
    "pLDDT": ("0-1", "higher"),
    "pTM": ("0-1", "higher"),
    "i_pTM": ("0-1", "higher"),
    "pAE": ("angstrom", "lower"),
    "i_pAE": ("angstrom", "lower"),
    "i_pLDDT": ("0-1", "higher"),
    "ss_pLDDT": ("0-1", "higher"),
    "Unrelaxed_Clashes": ("count", "lower"),
    "Relaxed_Clashes": ("count", "lower"),
    "Binder_Energy_Score": (None, "lower"),
    "Surface_Hydrophobicity": ("0-1", "lower"),
    "ShapeComplementarity": ("0-1", "higher"),
    "PackStat": ("0-1", "higher"),
    "dG": (None, "lower"),
    "dSASA": ("angstrom^2", "higher"),
    "dG/dSASA": (None, "lower"),
    "Interface_SASA_%": ("%", "higher"),
    "Interface_Hydrophobicity": ("%", "higher"),
    "n_InterfaceResidues": ("count", "higher"),
    "n_InterfaceHbonds": ("count", "higher"),
    "InterfaceHbondsPercentage": ("%", "higher"),
    "n_InterfaceUnsatHbonds": ("count", "lower"),
    "InterfaceUnsatHbondsPercentage": ("%", "lower"),
    "Interface_Helix%": ("%", "higher"),
    "Interface_BetaSheet%": ("%", "higher"),
    "Interface_Loop%": ("%", "lower"),
    "Binder_Helix%": ("%", "higher"),
    "Binder_BetaSheet%": ("%", "higher"),
    "Binder_Loop%": ("%", "lower"),
    "Hotspot_RMSD": ("angstrom", "lower"),
    "Target_RMSD": ("angstrom", "lower"),
    "Binder_pLDDT": ("0-1", "higher"),
    "Binder_pTM": ("0-1", "higher"),
    "Binder_pAE": ("angstrom", "lower"),
    "Binder_RMSD": ("angstrom", "lower"),
}


class BindCraftPipeline(ModelPipeline[BindCraftModel, BindCraftProcessor], DesignPipeline):
    r"""
    BindCraft de novo binder design pipeline.

    The model input is one target with a generated protein binder. Preparation, sequence features,
    sequence logits, trajectories, and realized candidates use the canonical 72-class token
    vocabulary, while binder sampling operates on the standard amino acids. Hallucination optimizes
    binder sequence logits and backbone coordinates through the BindCraft objective using logits,
    softmax, straight-through one-hot, greedy mutation, and Metropolis-Hastings stages according to
    ``config.advanced.design_algorithm``. Trajectories that pass pLDDT, clash, and contact gates
    are redesigned with the model sequence head as an in-family ProteinMPNN surrogate, validated
    on complex and binder monomer predictions, filtered, ranked, and realized through
    ``produce_design``.

    Notes:
        Interface energies and packing scores are transparent geometric approximations computed
        from the modelled four-atom backbone and do not use PyRosetta.
    """

    model_architecture = "bindcraft"

    def prepare(
        self,
        structure: Structure | PolymerSequence | Sequence[PolymerSequence] | str | PathLike[str] | None = None,
        *,
        placement: PlacementSpec | None = None,
        length: int | None = None,
        conditions: Sequence[Hotspot] = (),
        library: ComponentLibrary | None = None,
    ) -> PreparedInput[BindCraftInput]:
        r"""
        Prepare the target and generated binder input.

        Args:
            structure: Target structure or a protein input resolvable to an unobserved target.
            placement: Target spans followed by one fixed-length generated binder. When omitted, the
                configured chains and ``length`` (or the minimum configured length) are used.
            length: Explicit binder length used only when ``placement`` is omitted.
            conditions: Target hotspot conditions.
            library: Chemical definitions used to build the generated binder.

        Returns:
            Prepared input carrying the model tensors, canonical target, slots, regeneration
            scope, preparation record, and processor specification.
        """
        resolved = None if structure is None else resolve_polymer_input(structure, library=library)
        if placement is None:
            binder_length = self.model.config.target.lengths[0] if length is None else int(length)
            targets: list[tuple[str, list[tuple[int, int]]]] = []
            if resolved is not None:
                system = resolved.system
                available = system.symbols()["instance"]
                chains = [name.strip() for name in self.model.config.target.chains.split(",") if name.strip()]
                if not chains:
                    chains = list(available)
                pointer = system.instance_component_ptr
                for chain in chains:
                    if chain not in available:
                        continue
                    index = int(system.instance_index([chain])[0])
                    count = int(pointer[index + 1] - pointer[index])
                    if count > 0:
                        targets.append((chain, [(0, count)]))
            placement = from_binder(binder_length, targets)
        return self.processor.prepare_input(
            resolved,
            placement=placement,
            conditions=conditions,
            library=library,
        )

    def forward(
        self,
        prepared: PreparedInput[BindCraftInput],
        *,
        num_trajectories: int = 1,
        stage_overrides: Mapping[str, Any] | None = None,
        advanced_overrides: Mapping[str, Any] | None = None,
        helicity: float | None = None,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> BindCraftForwardOutput:
        r"""
        Run hallucination trajectories and validate sampled binder sequences.

        Args:
            prepared: Prepared target and binder input.
            num_trajectories: Number of independent hallucination trajectories.
            stage_overrides: Optional per-call overrides for
                [`BindCraftStageConfig`][ofoldx.models.bindcraft.config.BindCraftStageConfig]
                fields such as iteration counts and pLDDT/clash/contact thresholds.
            advanced_overrides: Optional per-call overrides for advanced iteration and algorithm
                fields; the configured model object is not mutated.
            helicity: Optional explicit helicity objective weight.
            seed: Optional integer seed for stochastic sampling, mutually exclusive with ``generator``.
            generator: Optional caller-owned PyTorch random generator.

        Returns:
            Trajectories and validated sequence candidates in generation order.
        """
        if num_trajectories < 1:
            fail("value_invalid", RequestRef("num_trajectories", str(num_trajectories)), minimum=1)
        stages = self._resolve_stage_config(stage_overrides)
        advanced = self._resolve_advanced_config(advanced_overrides)
        weights = self._objective_weight_overrides(advanced_overrides)
        device = prepared.features.residue_mask.device
        generator = resolve_generator(device=device, seed=seed, generator=generator)
        trajectories: list[BindCraftTrajectory] = []
        sequences: list[BindCraftSequenceCandidate] = []
        design_mask = prepared.features.design_features[0, :, 0].detach() > 0.5
        binder_indices = torch.nonzero(design_mask, as_tuple=False).flatten()
        if binder_indices.numel() == 0:
            fail("request_invalid_positions", RequestRef("placement", "binder"))
        binder_np = binder_indices.detach().cpu().numpy().astype(np.int64)
        for trajectory_index in range(num_trajectories):
            trajectory = self._trajectory(
                prepared,
                binder_indices=binder_indices,
                binder_np=binder_np,
                stages=stages,
                advanced=advanced,
                weights=weights,
                helicity=helicity,
                generator=generator,
            )
            trajectories.append(trajectory)
            if trajectory.terminated:
                continue
            candidates = self._sequence_candidates(
                prepared,
                trajectory=trajectory,
                trajectory_index=trajectory_index,
                binder_indices=binder_indices,
                binder_np=binder_np,
                stages=stages,
                advanced=advanced,
                generator=generator,
            )
            sequences.extend(candidates)
        return BindCraftForwardOutput(trajectories=tuple(trajectories), sequences=tuple(sequences))

    def postprocess(
        self,
        prepared: PreparedInput[BindCraftInput],
        output: BindCraftForwardOutput,
        *,
        library: ComponentLibrary | None = None,
        apply_filters: bool = True,
        filters: BindCraftFilterConfig | None = None,
        policy: DesignPolicy | None = None,
    ) -> BindCraftDesignResult:
        r"""
        Filter, rank, realize, and record validated designs.

        Args:
            prepared: Prepared target and binder input that produced ``output``.
            output: Raw trajectories and validated sequence candidates from ``forward``.
            library: Chemical definitions used to construct designed residues.
            apply_filters: Whether configured BindCraft filters reject candidates.
            filters: Optional filter table overriding the model configuration for this call.
            policy: Optional realization policy; defaults to allowing unknown classes.

        Returns:
            Accepted candidates sorted descending by ``Average_i_pTM`` together with their design
            records and trajectories.
        """
        table = self.model.config.filters if filters is None else filters
        library = configured_library() if library is None else library
        realization_policy = DesignPolicy(allow_unknown=True) if policy is None else policy
        accepted: list[BindCraftSequenceCandidate] = []
        accepted_per_trajectory: dict[int, int] = {}
        per_trajectory_limit = self.model.config.advanced.max_mpnn_sequences
        for candidate in output.sequences:
            failures = check_filters(candidate.statistics, table) if apply_filters else []
            if failures:
                continue
            count = accepted_per_trajectory.get(candidate.trajectory_index, 0)
            if count >= per_trajectory_limit:
                continue
            accepted_per_trajectory[candidate.trajectory_index] = count + 1
            accepted.append(candidate)
        accepted.sort(
            key=lambda candidate: -_statistics_value(candidate.statistics, "Average_i_pTM"),
        )
        design_mask = prepared.features.design_features[0, :, 0].detach().cpu().numpy() > 0.5
        token_component = prepared.context.slots.layout.token_component
        positions = token_component[design_mask].astype(np.int64)
        candidates: list[BindCraftDesignCandidate] = []
        records: list[DesignRecord] = []
        for sequence_candidate in accepted:
            target, record = self._realise(
                prepared,
                sequence_candidate=sequence_candidate,
                design_mask=design_mask,
                positions=positions,
                library=library,
                policy=realization_policy,
            )
            candidates.append(
                BindCraftDesignCandidate(
                    target=target,
                    scores=_candidate_scores(sequence_candidate),
                    sequence=sequence_candidate.sequence,
                    record=record,
                    trajectory_index=sequence_candidate.trajectory_index,
                    metrics={
                        "plddt": Metric(
                            values=sequence_candidate.plddt,
                            axis=prepared.context.structure.system.component_refs(token_component),
                            unit="0-1",
                        )
                    },
                    notes=sequence_candidate.notes,
                )
            )
            records.append(record)
        return BindCraftDesignResult(
            candidates=cast(Any, tuple(candidates)),
            records=tuple(records),
            trajectories=output.trajectories,
        )

    def design(
        self,
        structure: Structure | PolymerSequence | Sequence[PolymerSequence] | str | PathLike[str] | None = None,
        *,
        placement: PlacementSpec | None = None,
        length: int | None = None,
        conditions: Sequence[Hotspot] = (),
        library: ComponentLibrary | None = None,
        num_trajectories: int = 1,
        stage_overrides: Mapping[str, Any] | None = None,
        advanced_overrides: Mapping[str, Any] | None = None,
        helicity: float | None = None,
        apply_filters: bool = True,
        filters: BindCraftFilterConfig | None = None,
        policy: DesignPolicy | None = None,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> BindCraftDesignResult:
        r"""
        Design binders for a target with BindCraft.

        Args:
            structure: Target structure or protein input; ``None`` designs a binder without a target.
            placement: Target spans followed by one generated binder of fixed length.
            length: Binder length used when ``placement`` is omitted.
            conditions: Target hotspot conditions.
            library: Chemical definitions used for preparation and realization.
            num_trajectories: Number of independent hallucination trajectories.
            stage_overrides: Per-call overrides for stage iteration counts and gates.
            advanced_overrides: Per-call overrides for advanced algorithm settings.
            helicity: Optional explicit helicity objective weight.
            apply_filters: Whether configured filters reject designs.
            filters: Optional filter table override.
            policy: Optional realization policy.
            seed: Optional integer seed for stochastic sampling.
            generator: Optional caller-owned random generator.

        Returns:
            Ranked accepted designs, their records, and every trajectory.
        """
        prepared = self.prepare(
            structure,
            placement=placement,
            length=length,
            conditions=conditions,
            library=library,
        )
        output = self.forward(
            prepared,
            num_trajectories=num_trajectories,
            stage_overrides=stage_overrides,
            advanced_overrides=advanced_overrides,
            helicity=helicity,
            seed=seed,
            generator=generator,
        )
        return self.postprocess(
            prepared,
            output,
            library=library,
            apply_filters=apply_filters,
            filters=filters,
            policy=policy,
        )

    # ------------------------------------------------------------------
    # Hallucination trajectory
    # ------------------------------------------------------------------
    def _trajectory(
        self,
        prepared: PreparedInput[BindCraftInput],
        *,
        binder_indices: Tensor,
        binder_np: NDArray[np.int64],
        stages: BindCraftStageConfig,
        advanced: BindCraftAdvancedConfig,
        weights: Mapping[str, float] | None,
        helicity: float | None,
        generator: torch.Generator | None,
    ) -> BindCraftTrajectory:
        base = prepared.features
        dtype = base.backbone_coordinates.dtype
        device = base.backbone_coordinates.device
        length = int(binder_np.size)
        helicity_value = self._resolve_helicity(advanced, helicity, generator)
        coords_initial = base.backbone_coordinates[0, binder_indices].detach().clone().to(dtype)
        coords = coords_initial.detach().clone().requires_grad_(True)
        # Start from the model's own sequence distribution at the placed initial binder backbone.
        allowed_aa, _ = _amino_acid_support(advanced.omit_aas)
        if not allowed_aa.any():
            fail(
                "value_invalid",
                RequestRef("omit_aas", str(advanced.omit_aas)),
                reason="all_amino_acids_omitted",
            )
        allowed_aa_tensor = torch.from_numpy(allowed_aa).to(device=device)
        initial_output = self._infer(prepared, num_recycles=advanced.num_recycles_design)
        initial_probs = initial_output.sequence_probabilities[0, binder_indices].detach()
        initial_probs = initial_probs.masked_fill(~allowed_aa_tensor, 0.0)
        initial_probs = initial_probs / initial_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        initial_logits = torch.where(
            allowed_aa_tensor,
            torch.log(initial_probs.clamp_min(1e-6)),
            torch.full_like(initial_probs, -1e9),
        ).to(dtype)
        logits = initial_logits.detach().clone().requires_grad_(True)
        optimizer = torch.optim.Adam(
            [
                {"params": [logits], "lr": 0.12},
                {"params": [coords], "lr": 0.05},
            ]
        )
        steps: list[BindCraftTrajectoryStep] = []
        best_loss = math.inf
        best_metrics: dict[str, float] | None = None
        best_tokens: NDArray[np.int64] | None = None
        best_probabilities: NDArray[np.float64] | None = None
        best_coords_input: Tensor | None = None
        stage_names: list[str] = []
        terminated = False
        termination = ""
        termination_label = ""
        num_recycles = int(advanced.num_recycles_design)

        def record_step(
            stage: str,
            iteration: int,
            loss_value: float,
            metrics: dict[str, float],
            probs: Tensor,
            tokens: NDArray[np.int64],
            input_coords: Tensor,
            *,
            accepted: bool = True,
        ) -> None:
            nonlocal best_loss, best_metrics, best_tokens, best_probabilities, best_coords_input
            entropy = float(
                -(probs.detach().clamp_min(1e-8) * torch.log(probs.detach().clamp_min(1e-8))).sum(dim=-1).mean()
            )
            steps.append(
                BindCraftTrajectoryStep(
                    stage=stage,
                    iteration=iteration,
                    loss=float(loss_value),
                    plddt=metrics["plddt"],
                    ptm=metrics["ptm"],
                    interface_ptm=metrics["interface_ptm"],
                    pae_intra=metrics["pae_intra"],
                    pae_inter=metrics["pae_inter"],
                    contact_intra=metrics["contact_intra"],
                    contact_inter=metrics["contact_inter"],
                    helicity=metrics["helicity"],
                    radius_of_gyration=metrics["radius_of_gyration"],
                    termini=metrics["termini"],
                    entropy=entropy,
                    accepted=accepted,
                )
            )
            if accepted and float(loss_value) < best_loss:
                best_loss = float(loss_value)
                best_metrics = dict(metrics)
                best_tokens = np.asarray(tokens, dtype=np.int64).copy()
                best_probabilities = probs.detach().to(device="cpu", dtype=torch.float64).numpy().copy()
                best_coords_input = input_coords.detach().clone()

        # Baseline evaluation of the initial state.
        initial_tokens = initial_logits.argmax(dim=-1).detach().cpu().numpy()
        baseline_probs = torch.softmax(initial_logits.masked_fill(~allowed_aa_tensor, -1e9), dim=-1)
        baseline_metrics, baseline_loss = self._evaluate_state(
            prepared,
            binder_indices=binder_indices,
            probs=baseline_probs.detach(),
            coords=coords.detach(),
            helicity=helicity_value,
            weights=weights,
            advanced=advanced,
            num_recycles=num_recycles,
        )
        record_step("initial", 0, baseline_loss, baseline_metrics, baseline_probs, initial_tokens, coords.detach())

        def run_soft_stage(
            stage: str,
            iterations: int,
            temperature: float,
            *,
            mode: Literal["soft", "hard"] = "soft",
            gate_threshold: float | None = None,
            gate_label: str = "",
        ) -> bool:
            nonlocal terminated, termination, termination_label
            if iterations <= 0:
                return True
            stage_names.append(stage)
            stage_best_plddt = -math.inf
            stage_best_loss = math.inf
            for iteration in range(1, iterations + 1):
                p = torch.softmax(
                    logits.masked_fill(~allowed_aa_tensor, -1e9) / max(float(temperature), 1e-6),
                    dim=-1,
                )
                if mode == "hard":
                    hard = torch.zeros_like(p)
                    hard.scatter_(-1, p.argmax(dim=-1, keepdim=True), 1.0)
                    sequence_features = hard - p.detach() + p
                else:
                    sequence_features = p
                model_input = _bindcraft_input(base, binder_indices, sequence_features, coords)
                output = self.model(model_input, num_recycles=num_recycles)
                objective = self.model.objective(
                    model_input,
                    output,
                    helicity_weight=helicity_value,
                    weights=weights,
                    advanced=advanced,
                )
                loss = objective.loss
                loss_value = float(loss.detach())
                metrics = _objective_metrics(output, objective, binder_indices)
                tokens = sequence_features.detach().argmax(dim=-1).cpu().numpy()
                record_step(stage, iteration, loss_value, metrics, p, tokens, coords)
                if metrics["plddt"] > stage_best_plddt:
                    stage_best_plddt = metrics["plddt"]
                if loss_value < stage_best_loss:
                    stage_best_loss = loss_value
                if iteration < iterations:
                    self._gradient_step(
                        loss, logits=logits, coords=coords, coords_initial=coords_initial, optimizer=optimizer
                    )
            if gate_threshold is not None and stage_best_plddt <= float(gate_threshold):
                terminated = True
                termination = "LowConfidence"
                termination_label = gate_label
            return not terminated

        def run_greedy(iterations: int) -> None:
            if iterations <= 0:
                return
            stage_names.append("greedy")
            current_tokens = (
                best_tokens.copy() if best_tokens is not None else initial_logits.argmax(dim=-1).detach().cpu().numpy()
            )
            current_probs = _one_hot_probabilities(current_tokens, dtype=dtype, device=device)
            current_coords = (
                best_coords_input.detach().clone() if best_coords_input is not None else coords_initial.detach().clone()
            )
            current_metrics, current_loss = self._evaluate_state(
                prepared,
                binder_indices=binder_indices,
                probs=current_probs,
                coords=current_coords,
                helicity=helicity_value,
                weights=weights,
                advanced=advanced,
                num_recycles=num_recycles,
            )
            tries = max(1, math.ceil(length * (float(advanced.greedy_percentage) / 100.0)))
            for iteration in range(1, iterations + 1):
                proposal = self._pssm_proposal(
                    prepared,
                    binder_indices=binder_indices,
                    tokens=current_tokens,
                    coords=current_coords,
                    helicity=helicity_value,
                    weights=weights,
                    advanced=advanced,
                    num_recycles=num_recycles,
                    dtype=dtype,
                    device=device,
                )
                positions = self._sample_positions(length, tries, generator)
                accepted = False
                best_proposal_tokens = current_tokens
                best_proposal_probs = current_probs
                best_proposal_metrics = current_metrics
                best_proposal_loss = current_loss
                for position in positions:
                    p = proposal[position].masked_fill(~allowed_aa_tensor, 0.0).clone()
                    p[current_tokens[position]] = 0.0
                    total = float(p.sum())
                    if total <= 1e-8:
                        continue
                    p = p / total
                    if generator is not None and generator.device != p.device:
                        choice = int(torch.multinomial(p.to(generator.device), 1, generator=generator).item())
                    else:
                        choice = int(torch.multinomial(p, 1, generator=generator).item())
                    candidate_tokens = current_tokens.copy()
                    candidate_tokens[position] = choice
                    candidate_probs = _one_hot_probabilities(candidate_tokens, dtype=dtype, device=device)
                    candidate_metrics, candidate_loss = self._evaluate_state(
                        prepared,
                        binder_indices=binder_indices,
                        probs=candidate_probs,
                        coords=current_coords,
                        helicity=helicity_value,
                        weights=weights,
                        advanced=advanced,
                        num_recycles=num_recycles,
                    )
                    if candidate_loss < best_proposal_loss - 1e-9:
                        accepted = True
                        best_proposal_tokens = candidate_tokens
                        best_proposal_probs = candidate_probs
                        best_proposal_metrics = candidate_metrics
                        best_proposal_loss = candidate_loss
                        current_tokens = candidate_tokens
                        current_probs = candidate_probs
                        current_metrics = candidate_metrics
                        current_loss = candidate_loss
                record_step(
                    "greedy",
                    iteration,
                    best_proposal_loss,
                    best_proposal_metrics,
                    best_proposal_probs,
                    best_proposal_tokens,
                    current_coords,
                    accepted=accepted or iteration == 1,
                )

        def run_mcmc(iterations: int) -> None:
            if iterations <= 0:
                return
            stage_names.append("mcmc")
            current_tokens = (
                best_tokens.copy() if best_tokens is not None else initial_logits.argmax(dim=-1).detach().cpu().numpy()
            )
            current_probs = _one_hot_probabilities(current_tokens, dtype=dtype, device=device)
            current_coords = (
                best_coords_input.detach().clone() if best_coords_input is not None else coords_initial.detach().clone()
            )
            current_metrics, current_loss = self._evaluate_state(
                prepared,
                binder_indices=binder_indices,
                probs=current_probs,
                coords=current_coords,
                helicity=helicity_value,
                weights=weights,
                advanced=advanced,
                num_recycles=num_recycles,
            )
            tries = max(1, math.ceil(length * (float(advanced.greedy_percentage) / 100.0)))
            half_life = max(1.0, round(float(advanced.greedy_iterations) / 5.0))
            allowed_tokens = [int(token) for token in np.flatnonzero(allowed_aa)]
            for iteration in range(1, iterations + 1):
                candidate_tokens = current_tokens.copy()
                positions = self._sample_positions(length, tries, generator)
                for position in positions:
                    choices = [token for token in allowed_tokens if token != int(current_tokens[position])]
                    if not choices:
                        continue
                    choice = int(
                        torch.randint(
                            len(choices),
                            (),
                            generator=generator,
                            device=None if generator is None else generator.device,
                        ).item()
                    )
                    candidate_tokens[position] = choices[choice]
                candidate_probs = _one_hot_probabilities(candidate_tokens, dtype=dtype, device=device)
                candidate_metrics, candidate_loss = self._evaluate_state(
                    prepared,
                    binder_indices=binder_indices,
                    probs=candidate_probs,
                    coords=current_coords,
                    helicity=helicity_value,
                    weights=weights,
                    advanced=advanced,
                    num_recycles=num_recycles,
                )
                temperature = 0.01 * (0.5 ** ((iteration - 1) / half_life))
                delta = candidate_loss - current_loss
                accepted = delta <= 0.0
                if not accepted and temperature > 0.0:
                    accept_prob = math.exp(-min(delta / temperature, 700.0))
                    accepted = (
                        float(
                            torch.rand(
                                (),
                                generator=generator,
                                device=None if generator is None else generator.device,
                            ).item()
                        )
                        < accept_prob
                    )
                if accepted:
                    current_tokens = candidate_tokens
                    current_probs = candidate_probs
                    current_metrics = candidate_metrics
                    current_loss = candidate_loss
                record_step(
                    "mcmc",
                    iteration,
                    current_loss,
                    current_metrics,
                    current_probs,
                    current_tokens,
                    current_coords,
                    accepted=accepted,
                )

        algorithm = advanced.design_algorithm
        gate_passed = True
        if algorithm == "4stage":
            gate_passed = run_soft_stage(
                "logits",
                int(stages.stage1_iterations),
                float(stages.stage1_e_soft),
                gate_threshold=float(stages.stage1_plddt_threshold),
                gate_label="Trajectory_logits_pLDDT",
            )
            if gate_passed:
                # Beta-sheeted trajectories receive extra soft/temp iterations and design recycling.
                beta_sheet = False
                if best_coords_input is not None and length >= 1:
                    current_coords = best_coords_input.detach().clone()
                    final_probe = self._infer_with_sequence(
                        prepared,
                        binder_indices=binder_indices,
                        tokens=best_tokens if best_tokens is not None else initial_tokens,
                        coords=current_coords,
                        num_recycles=num_recycles,
                    )
                    probe_backbone = floating_numpy(final_probe.backbone_coordinates[0, binder_indices]).astype(
                        np.float64
                    )
                    assignments = _secondary_structure(probe_backbone, "A" * length)
                    sheet_fraction = secondary_structure_fractions(cast(Sequence[str], assignments))["sheet"]
                    beta_sheet = sheet_fraction * 100.0 > float(stages.beta_sheet_threshold)
                extra_soft = int(advanced.optimise_beta_extra_soft) if advanced.optimise_beta and beta_sheet else 0
                extra_temp = int(advanced.optimise_beta_extra_temp) if advanced.optimise_beta and beta_sheet else 0
                if advanced.optimise_beta and beta_sheet:
                    num_recycles = int(advanced.optimise_beta_recycles_design)
                remaining_logits = max(0, int(advanced.soft_iterations) - int(stages.stage1_iterations))
                if remaining_logits + extra_soft > 0:
                    gate_passed = run_soft_stage(
                        "logits",
                        remaining_logits + extra_soft,
                        float(stages.logits_e_soft),
                    )
                if gate_passed and int(advanced.temporary_iterations) + extra_temp > 0:
                    gate_passed = run_soft_stage(
                        "softmax",
                        int(advanced.temporary_iterations) + extra_temp,
                        float(stages.softmax_e_temp),
                        gate_threshold=float(stages.softmax_plddt_threshold),
                        gate_label="Trajectory_softmax_pLDDT",
                    )
                if gate_passed and int(advanced.hard_iterations) > 0:
                    gate_passed = run_soft_stage(
                        "one_hot",
                        int(advanced.hard_iterations),
                        float(stages.hard_temp),
                        mode="hard",
                        gate_threshold=float(stages.hard_plddt_threshold),
                        gate_label="Trajectory_one-hot_pLDDT",
                    )
                if gate_passed and int(advanced.greedy_iterations) > 0:
                    run_greedy(int(advanced.greedy_iterations))
        elif algorithm == "3stage":
            run_soft_stage("logits", int(advanced.soft_iterations), float(stages.logits_e_soft))
            if not terminated:
                run_soft_stage("softmax", int(advanced.temporary_iterations), float(stages.softmax_e_temp))
            if not terminated:
                run_soft_stage("one_hot", int(advanced.hard_iterations), float(stages.hard_temp), mode="hard")
        elif algorithm == "2stage":
            run_soft_stage("logits", int(advanced.soft_iterations), float(stages.logits_e_soft))
            if not terminated:
                run_greedy(int(advanced.greedy_iterations))
        elif algorithm == "greedy":
            run_greedy(int(advanced.greedy_iterations))
        elif algorithm == "mcmc":
            run_mcmc(int(advanced.greedy_iterations))
        else:  # pragma: no cover - validated by BindCraftAdvancedConfig
            fail("value_invalid", RequestRef("design_algorithm", str(algorithm)))

        if best_tokens is None:
            best_tokens = initial_tokens
            best_probabilities = initial_probs.detach().cpu().double().numpy()
            best_coords_input = coords_initial.detach().clone()
            best_metrics = baseline_metrics
        final_tokens = np.asarray(best_tokens, dtype=np.int64)
        final_coords_input = (
            best_coords_input.detach().to(device=device, dtype=dtype)
            if best_coords_input is not None
            else coords_initial.detach().clone()
        )
        final_output = self._infer_with_sequence(
            prepared,
            binder_indices=binder_indices,
            tokens=final_tokens,
            coords=final_coords_input,
            num_recycles=num_recycles,
        )
        final_binder_backbone = floating_numpy(final_output.backbone_coordinates[0, binder_indices]).astype(np.float64)
        final_binder_plddt = float(final_output.plddt[0, binder_indices].detach().mean().item())
        final_sequence = "".join(TOKENS[int(token)] for token in final_tokens)
        final_assignments = _secondary_structure(final_binder_backbone, final_sequence)
        full_backbone = floating_numpy(final_output.backbone_coordinates[0]).astype(np.float64)
        design_mask = _design_mask_array(prepared)
        chain_index = prepared.features.chain_index[0].detach().cpu().numpy()
        residue_index = prepared.features.residue_index[0].detach().cpu().numpy()
        clashes = _ca_clash_count(
            full_backbone[:, 1, :],
            chain_index,
            residue_index,
            cutoff=float(stages.clash_cutoff),
        )
        base_atom_mask = base.backbone_mask[0].detach().cpu().numpy().astype(bool)
        interface = _interface_geometry(
            final_binder_backbone,
            None,
            None,
            float(stages.interface_contact_cutoff),
            binder_atom_mask=base_atom_mask[binder_np],
            target_backbone=full_backbone[~design_mask],
            target_atom_mask=base_atom_mask[~design_mask],
        )
        interface_residues = tuple(int(i) for i in np.flatnonzero(interface["binder_interface"]))
        if not terminated:
            if clashes > 0:
                terminated = True
                termination = "Clashing"
                termination_label = "Trajectory_Clashes"
            elif final_binder_plddt < float(stages.trajectory_plddt_threshold):
                terminated = True
                termination = "LowConfidence"
                termination_label = "Trajectory_final_pLDDT"
            elif len(interface_residues) < int(stages.min_interface_contacts):
                terminated = True
                termination = "LowConfidence"
                termination_label = "Trajectory_Contacts"
        # Metrics from the final evaluated structure.
        pae = floating_numpy(final_output.pae[0]).astype(np.float64)
        target_mask = ~design_mask
        inter = (design_mask[:, None] & target_mask[None, :]) | (target_mask[:, None] & design_mask[None, :])
        probabilities = floating_numpy(final_output.sequence_probabilities[0, binder_indices]).astype(np.float64)
        return BindCraftTrajectory(
            steps=tuple(steps),
            tokens=final_tokens.copy(),
            sequence=final_sequence,
            probabilities=probabilities,
            coordinates=final_binder_backbone,
            plddt=final_binder_plddt,
            ptm=float(final_output.ptm[0].item()),
            interface_ptm=float(final_output.interface_ptm[0].item()),
            pae=float(pae.mean()) if pae.size else 0.0,
            interface_pae=float(pae[inter].mean()) if inter.any() else 0.0,
            secondary_structure="".join(final_assignments.tolist()),
            clashes=int(clashes),
            interface_residues=interface_residues,
            terminated=terminated,
            termination=termination,
            termination_label=termination_label,
            stages=tuple(stage_names),
        )

    def _resolve_stage_config(self, overrides: Mapping[str, Any] | None) -> BindCraftStageConfig:
        stage = self.model.config.stages
        if not overrides:
            return stage
        resolved = stage.copy()
        for name, value in overrides.items():
            if not hasattr(resolved, name):
                fail("value_invalid", RequestRef("stage_overrides", str(name)))
            setattr(resolved, name, value)
        return resolved

    def _resolve_advanced_config(self, overrides: Mapping[str, Any] | None) -> BindCraftAdvancedConfig:
        advanced = self.model.config.advanced
        if not overrides:
            return advanced
        resolved = advanced.copy()
        for name, value in overrides.items():
            if not hasattr(resolved, name):
                fail("value_invalid", RequestRef("advanced_overrides", str(name)))
            setattr(resolved, name, value)
        resolved.validate()
        return resolved

    @staticmethod
    def _objective_weight_overrides(overrides: Mapping[str, Any] | None) -> dict[str, float] | None:
        if not overrides:
            return None
        mapped = {target: float(overrides[name]) for name, target in _WEIGHT_OVERRIDES.items() if name in overrides}
        return mapped or None

    def _resolve_helicity(
        self,
        advanced: BindCraftAdvancedConfig,
        helicity: float | None,
        generator: torch.Generator | None,
    ) -> float:
        if helicity is not None:
            return float(helicity)
        if advanced.random_helicity:
            value = float(
                torch.rand(
                    (),
                    generator=generator,
                    device=None if generator is None else generator.device,
                ).item()
            )
            return round(-3.0 + 4.0 * value, 2)
        weight = float(advanced.weights_helicity)
        return weight if weight != 0.0 else 0.0

    def _gradient_step(
        self,
        loss: Tensor,
        *,
        logits: Tensor,
        coords: Tensor,
        coords_initial: Tensor,
        optimizer: torch.optim.Optimizer,
    ) -> None:
        gradients = torch.autograd.grad(loss, (logits, coords), allow_unused=True)
        logits_grad = gradients[0]
        coords_grad = gradients[1]
        logits.grad = torch.zeros_like(logits) if logits_grad is None else logits_grad.detach()
        coords.grad = torch.zeros_like(coords) if coords_grad is None else coords_grad.detach()
        torch.nn.utils.clip_grad_norm_([logits, coords], max_norm=5.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            logits.clamp_(-10.0, 10.0)
            delta = coords - coords_initial
            norm = torch.linalg.vector_norm(delta, dim=-1, keepdim=True).clamp_min(1e-8)
            scale = torch.clamp(self.model.config.coordinate_scale / norm, max=1.0)
            coords.copy_(coords_initial + delta * scale)

    def _infer(
        self,
        prepared: PreparedInput[BindCraftInput],
        *,
        num_recycles: int,
        binder_indices: Tensor | None = None,
        probs: Tensor | None = None,
        coords: Tensor | None = None,
    ) -> BindCraftOutput:
        base = prepared.features
        if binder_indices is not None and probs is not None and coords is not None:
            model_input = _bindcraft_input(base, binder_indices, probs, coords)
        else:
            model_input = base
        with torch.no_grad():
            return self.model(model_input, num_recycles=num_recycles)

    def _infer_with_sequence(
        self,
        prepared: PreparedInput[BindCraftInput],
        *,
        binder_indices: Tensor,
        tokens: NDArray[np.int64],
        coords: Tensor,
        num_recycles: int,
    ) -> BindCraftOutput:
        base = prepared.features
        dtype = base.sequence_features.dtype
        device = base.sequence_features.device
        token_ids = np.asarray(tokens, dtype=np.int64)
        probs = _one_hot_probabilities(token_ids, dtype=dtype, device=device)
        return self._infer(
            prepared,
            num_recycles=num_recycles,
            binder_indices=binder_indices,
            probs=probs,
            coords=coords,
        )

    def _evaluate_state(
        self,
        prepared: PreparedInput[BindCraftInput],
        *,
        binder_indices: Tensor,
        probs: Tensor,
        coords: Tensor,
        helicity: float,
        weights: Mapping[str, float] | None,
        advanced: BindCraftAdvancedConfig,
        num_recycles: int,
    ) -> tuple[dict[str, float], float]:
        base = prepared.features
        model_input = _bindcraft_input(base, binder_indices, probs.detach(), coords.detach())
        with torch.no_grad():
            output = self.model(model_input, num_recycles=num_recycles)
            objective = self.model.objective(
                model_input,
                output,
                helicity_weight=helicity,
                weights=weights,
                advanced=advanced,
            )
            metrics = _objective_metrics(output, objective, binder_indices)
            return metrics, float(objective.loss.item())

    def _pssm_proposal(
        self,
        prepared: PreparedInput[BindCraftInput],
        *,
        binder_indices: Tensor,
        tokens: NDArray[np.int64],
        coords: Tensor,
        helicity: float,
        weights: Mapping[str, float] | None,
        advanced: BindCraftAdvancedConfig,
        num_recycles: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> Tensor:
        base = prepared.features
        one_hot = _one_hot_probabilities(tokens, dtype=dtype, device=device)
        support = torch.from_numpy(_STANDARD_AMINO_ACID_MASK).to(device=device)
        logits = torch.log(one_hot.clamp_min(1e-6)).detach().clone()
        logits = logits.masked_fill(~support, -1e9).requires_grad_(True)
        model_input = _bindcraft_input(base, binder_indices, torch.softmax(logits, dim=-1), coords.detach())
        output = self.model(model_input, num_recycles=num_recycles)
        objective = self.model.objective(
            model_input,
            output,
            helicity_weight=helicity,
            weights=weights,
            advanced=advanced,
        )
        gradient = torch.autograd.grad(objective.loss, logits, allow_unused=True)[0]
        if gradient is None:
            gradient = torch.zeros_like(logits)
        proposal = torch.softmax((-gradient.detach() / 0.1).masked_fill(~support, -torch.inf), dim=-1)
        return proposal

    def _sample_positions(
        self,
        length: int,
        count: int,
        generator: torch.Generator | None,
    ) -> list[int]:
        count = min(length, max(1, count))
        if generator is not None:
            order = torch.randperm(length, generator=generator, device=generator.device)
        else:
            order = torch.randperm(length)
        return [int(i) for i in order[:count].tolist()]

    # ------------------------------------------------------------------
    # Sequence design and validation
    # ------------------------------------------------------------------
    def _sequence_candidates(
        self,
        prepared: PreparedInput[BindCraftInput],
        *,
        trajectory: BindCraftTrajectory,
        trajectory_index: int,
        binder_indices: Tensor,
        binder_np: NDArray[np.int64],
        stages: BindCraftStageConfig,
        advanced: BindCraftAdvancedConfig,
        generator: torch.Generator | None,
    ) -> list[BindCraftSequenceCandidate]:
        base = prepared.features
        device = base.sequence_features.device
        length = int(binder_np.size)
        sequence_tokens = np.asarray(trajectory.tokens, dtype=np.int64)
        probabilities = trajectory.probabilities.astype(np.float64)
        temperature = max(float(advanced.sampling_temp), 1e-4)
        logits = np.log(np.clip(probabilities, 1e-8, None)) / temperature
        allowed, omit_letters = _amino_acid_support(advanced.omit_aas)
        if not allowed.any():
            fail("value_invalid", RequestRef("omit_aas", str(advanced.omit_aas)), reason="all_amino_acids_omitted")
        logits = np.where(allowed[None, :], logits, -np.inf)
        logits -= logits.max(axis=-1, keepdims=True)
        sampling_probs = np.exp(logits)
        sampling_probs /= np.maximum(sampling_probs.sum(axis=-1, keepdims=True), 1e-12)
        interface_set = set(trajectory.interface_residues)
        sampled: list[tuple[float, float, float, NDArray[np.int64]]] = []
        if advanced.enable_mpnn:
            seen: set[str] = set()
            for _ in range(int(advanced.num_seqs)):
                draw = np.empty(length, dtype=np.int64)
                for position in range(length):
                    if advanced.mpnn_fix_interface and position in interface_set:
                        draw[position] = sequence_tokens[position]
                        continue
                    p = torch.from_numpy(sampling_probs[position]).to(device=device, dtype=torch.float64)
                    if generator is not None and generator.device != p.device:
                        choice = int(torch.multinomial(p.to(generator.device), 1, generator=generator).item())
                    else:
                        choice = int(torch.multinomial(p, 1, generator=generator).item())
                    draw[position] = choice
                tokens = draw.copy()
                sequence = "".join(TOKENS[int(token)] for token in draw)
                if sequence in seen:
                    continue
                if advanced.force_reject_aa and any(letter in sequence for letter in omit_letters):
                    continue
                seen.add(sequence)
                log_prob = float(np.mean([math.log(max(sampling_probs[i, draw[i]], 1e-12)) for i in range(length)]))
                recovery = float(np.mean(tokens == trajectory.tokens))
                sampled.append((-log_prob, recovery, 0.0, tokens))
            sampled.sort(key=lambda item: (item[0], -item[1]))
        else:
            sampled = [(0.0, 1.0, 0.0, trajectory.tokens.copy())]
        complex_recycles = int(advanced.num_recycles_validation)
        if advanced.optimise_beta and trajectory.termination_label == "":
            assignments = _secondary_structure(trajectory.coordinates, trajectory.sequence)
            sheet_fraction = secondary_structure_fractions(cast(Sequence[str], assignments))["sheet"]
            if sheet_fraction * 100.0 > float(stages.beta_sheet_threshold):
                complex_recycles = int(advanced.optimise_beta_recycles_valid)
        results: list[BindCraftSequenceCandidate] = []
        for mpnn_score, recovery, _, tokens in sampled:
            results.append(
                self._validate_sequence(
                    prepared,
                    trajectory=trajectory,
                    trajectory_index=trajectory_index,
                    tokens=tokens,
                    binder_indices=binder_indices,
                    binder_np=binder_np,
                    advanced=advanced,
                    stages=stages,
                    complex_recycles=complex_recycles,
                    mpnn_score=float(mpnn_score),
                    mpnn_recovery=float(recovery),
                )
            )
        return results

    def _validate_sequence(
        self,
        prepared: PreparedInput[BindCraftInput],
        *,
        trajectory: BindCraftTrajectory,
        trajectory_index: int,
        tokens: NDArray[np.int64],
        binder_indices: Tensor,
        binder_np: NDArray[np.int64],
        advanced: BindCraftAdvancedConfig,
        stages: BindCraftStageConfig,
        complex_recycles: int,
        mpnn_score: float,
        mpnn_recovery: float,
    ) -> BindCraftSequenceCandidate:
        base = prepared.features
        dtype = base.sequence_features.dtype
        device = base.sequence_features.device
        sequence = "".join(TOKENS[int(token)] for token in tokens)
        tokens = np.asarray(tokens, dtype=np.int64)
        binder_coords_input = torch.from_numpy(trajectory.coordinates).to(device=device, dtype=dtype)
        binder_probs = _one_hot_probabilities(tokens, dtype=dtype, device=device)
        complex_input = _bindcraft_input(base, binder_indices, binder_probs, binder_coords_input)
        with torch.no_grad():
            complex_output = self.model(complex_input, num_recycles=complex_recycles)
        complex_backbone = floating_numpy(complex_output.backbone_coordinates[0]).astype(np.float64)
        complex_plddt = floating_numpy(complex_output.plddt[0]).astype(np.float64)
        binder_backbone = complex_backbone[binder_np]
        binder_plddt = complex_plddt[binder_np]
        design_mask = _design_mask_array(prepared)
        target_selection = np.logical_not(design_mask)
        target_backbone = complex_backbone[target_selection]
        target_mask = base.backbone_mask[0].detach().cpu().numpy().astype(bool)[target_selection]
        interface = _interface_geometry(
            binder_backbone,
            None,
            None,
            float(stages.interface_contact_cutoff),
            binder_atom_mask=base.backbone_mask[0, binder_indices].detach().cpu().numpy().astype(bool),
            target_backbone=target_backbone,
            target_atom_mask=target_mask,
        )
        interface_mask = interface["binder_interface"]
        interface_indices = np.flatnonzero(interface_mask)
        interface_residues = ",".join(f"B{int(index) + 1}" for index in interface_indices)
        interface_aa = dict.fromkeys(_FILTER_AA_ORDER, 0)
        for index in interface_indices:
            interface_aa[sequence[int(index)]] += 1
        # Binder-alone monomer prediction.
        binder_only_input = _binder_only_input(
            base,
            binder_indices=binder_indices,
            sequence_probs=binder_probs,
            coordinates=binder_coords_input,
        )
        with torch.no_grad():
            binder_output = self.model(binder_only_input, num_recycles=complex_recycles)
        binder_only_backbone = floating_numpy(binder_output.backbone_coordinates[0]).astype(np.float64)
        binder_only_plddt = floating_numpy(binder_output.plddt[0]).astype(np.float64)
        binder_pae = floating_numpy(binder_output.pae[0]).astype(np.float64)
        binder_rmsd = _kabsch_rmsd(binder_only_backbone[:, 1, :], binder_backbone[:, 1, :])
        # Complex stats.
        pae = floating_numpy(complex_output.pae[0]).astype(np.float64)
        inter_mask = (design_mask[:, None] & ~design_mask[None, :]) | (~design_mask[:, None] & design_mask[None, :])
        plddt_value = float(complex_plddt.mean())
        ptm = float(complex_output.ptm[0].item())
        interface_ptm = float(complex_output.interface_ptm[0].item())
        mean_pae = float(pae.mean()) if pae.size else 0.0
        interface_pae = float(pae[inter_mask].mean()) if inter_mask.any() else 0.0
        interface_plddt = float(complex_plddt[binder_np][interface_mask].mean()) if interface_mask.any() else 0.0
        ss_details = _secondary_structure_details(binder_backbone, sequence, binder_plddt, interface_mask)
        unrelaxed_clashes = _ca_clash_count(
            complex_backbone[:, 1, :],
            base.chain_index[0].detach().cpu().numpy(),
            base.residue_index[0].detach().cpu().numpy(),
            cutoff=2.4,
        )
        relaxed_clashes = unrelaxed_clashes
        interface_scores = _score_interface_geometry(
            sequence,
            binder_backbone,
            interface,
            interface_aa,
        )
        hotspot_rmsd = _unaligned_rmsd(binder_backbone[:, 1, :], trajectory.coordinates[:, 1, :])
        base_target_backbone = (base.backbone_coordinates[0].detach().cpu().numpy()[target_selection]).astype(
            np.float64
        )
        target_ca_valid = target_mask[:, 1]
        target_rmsd = (
            _kabsch_rmsd(
                target_backbone[target_ca_valid, 1, :],
                base_target_backbone[target_ca_valid, 1, :],
            )
            if target_ca_valid.any()
            else None
        )
        metrics = {
            "pLDDT": plddt_value,
            "pTM": ptm,
            "i_pTM": interface_ptm,
            "pAE": mean_pae,
            "i_pAE": interface_pae,
            "i_pLDDT": interface_plddt,
            "ss_pLDDT": ss_details["ss_plddt"],
            "Unrelaxed_Clashes": unrelaxed_clashes,
            "Relaxed_Clashes": relaxed_clashes,
            "Binder_Energy_Score": interface_scores["binder_score"],
            "Surface_Hydrophobicity": interface_scores["surface_hydrophobicity"],
            "ShapeComplementarity": interface_scores["interface_sc"],
            "PackStat": interface_scores["interface_packstat"],
            "dG": interface_scores["interface_dG"],
            "dSASA": interface_scores["interface_dSASA"],
            "dG/dSASA": interface_scores["interface_dG_SASA_ratio"],
            "Interface_SASA_%": interface_scores["interface_fraction"],
            "Interface_Hydrophobicity": interface_scores["interface_hydrophobicity"],
            "n_InterfaceResidues": interface_scores["interface_nres"],
            "n_InterfaceHbonds": interface_scores["interface_interface_hbonds"],
            "InterfaceHbondsPercentage": interface_scores["interface_hbond_percentage"],
            "n_InterfaceUnsatHbonds": interface_scores["interface_delta_unsat_hbonds"],
            "InterfaceUnsatHbondsPercentage": interface_scores["interface_delta_unsat_hbonds_percentage"],
            "Interface_Helix%": ss_details["interface_helix"],
            "Interface_BetaSheet%": ss_details["interface_sheet"],
            "Interface_Loop%": ss_details["interface_loop"],
            "Binder_Helix%": ss_details["binder_helix"],
            "Binder_BetaSheet%": ss_details["binder_sheet"],
            "Binder_Loop%": ss_details["binder_loop"],
            "Hotspot_RMSD": hotspot_rmsd,
            "Target_RMSD": target_rmsd,
            "Binder_pLDDT": float(binder_only_plddt.mean()),
            "Binder_pTM": float(binder_output.ptm[0].item()),
            "Binder_pAE": float(binder_pae.mean()) if binder_pae.size else 0.0,
            "Binder_RMSD": binder_rmsd,
        }
        statistics: dict[str, Any] = {}
        model_prefixes = [f"{int(index) + 1}_" for index in self.model.config.af2.prediction_models] or ["1_"]
        for key, value in metrics.items():
            rounded = None if value is None else round(float(value), 2)
            statistics[key] = rounded
            statistics[f"Average_{key}"] = rounded
            for prefix in model_prefixes:
                statistics[f"{prefix}{key}"] = rounded
        statistics["Average_InterfaceAAs"] = dict(interface_aa)
        for prefix in model_prefixes:
            statistics[f"{prefix}InterfaceAAs"] = dict(interface_aa)
        statistics["InterfaceAAs"] = dict(interface_aa)
        statistics["MPNN_score"] = round(float(mpnn_score), 2)
        statistics["MPNN_seq_recovery"] = round(float(mpnn_recovery), 2)
        notes = validate_design_sequence(sequence, relaxed_clashes, advanced)
        return BindCraftSequenceCandidate(
            trajectory_index=trajectory_index,
            sequence=sequence,
            tokens=np.asarray(tokens, dtype=np.int64),
            statistics=statistics,
            interface_aa=interface_aa,
            interface_residues=interface_residues,
            notes=tuple(notes),
            mpnn_score=float(mpnn_score),
            mpnn_seq_recovery=float(mpnn_recovery),
            backbone_coordinates=complex_backbone,
            plddt=complex_plddt,
        )

    def _realise(
        self,
        prepared: PreparedInput[BindCraftInput],
        *,
        sequence_candidate: BindCraftSequenceCandidate,
        design_mask: NDArray[np.bool_],
        positions: NDArray[np.int64],
        library: ComponentLibrary,
        policy: DesignPolicy,
    ) -> tuple[Structure, DesignRecord]:
        structure = prepared.context.structure
        system = structure.system
        slots = prepared.context.slots
        atom_rows = slots.atom
        reference_names = np.asarray(system.reference_atom_names(), dtype=object)
        binder_tokens = np.flatnonzero(design_mask)
        slot_coords = np.zeros((len(atom_rows), 3), dtype=np.float64)
        valid = np.zeros(len(atom_rows), dtype=bool)
        for token in binder_tokens.tolist():
            rows = np.flatnonzero(slots.token == token)
            for row in rows.tolist():
                atom = int(atom_rows[row])
                if atom < 0:
                    continue
                name = str(reference_names[atom])
                index = _BACKBONE_INDEX.get(name)
                if index is None:
                    continue
                slot_coords[row] = sequence_candidate.backbone_coordinates[token, index]
                valid[row] = True
        updated_structure, _ = decode_coordinates(
            prepared,
            slot_coords,
            valid=valid,
            evidence=CoordinateEvidence.GENERATED,
        )
        updated_prepared = replace(
            prepared,
            context=replace(prepared.context, structure=updated_structure),
        )
        classes = np.asarray(sequence_candidate.tokens, dtype=np.int64)
        if len(positions) != len(classes):
            fail(
                "value_invalid",
                RequestRef("positions", str(len(positions))),
                expected=len(classes),
            )
        return produce_design(
            updated_prepared,
            classes,
            positions=positions,
            table=BINDCRAFT_LAYOUT,
            library=library,
            policy=policy,
        )


# ----------------------------------------------------------------------
# Preparation helpers
# ----------------------------------------------------------------------
def _bindcraft_input(
    base: BindCraftInput,
    binder_indices: Tensor,
    sequence_features: Tensor,
    coordinates: Tensor,
) -> BindCraftInput:
    sequence = base.sequence_features.index_copy(1, binder_indices, sequence_features.unsqueeze(0))
    coords = base.backbone_coordinates.index_copy(1, binder_indices, coordinates.unsqueeze(0))
    return BindCraftInput(  # type: ignore[call-arg]
        residue_index=base.residue_index,
        chain_index=base.chain_index,
        token_index=base.token_index,
        residue_type_features=base.residue_type_features,
        sequence_features=sequence,
        design_features=base.design_features,
        hotspot_features=base.hotspot_features,
        backbone_coordinates=coords,
        backbone_mask=base.backbone_mask,
        residue_mask=base.residue_mask,
        batch_size=[],
    )


def _binder_only_input(
    base: BindCraftInput,
    *,
    binder_indices: Tensor,
    sequence_probs: Tensor,
    coordinates: Tensor,
) -> BindCraftInput:
    length = int(binder_indices.numel())
    device = base.residue_mask.device
    dtype = base.sequence_features.dtype
    return BindCraftInput(  # type: ignore[call-arg]
        residue_index=torch.arange(length, device=device, dtype=torch.long).unsqueeze(0),
        chain_index=torch.zeros(1, length, device=device, dtype=torch.long),
        token_index=torch.arange(length, device=device, dtype=torch.long).unsqueeze(0),
        residue_type_features=base.residue_type_features[:, binder_indices],
        sequence_features=sequence_probs.unsqueeze(0),
        design_features=torch.ones(1, length, 1, device=device, dtype=dtype),
        hotspot_features=torch.zeros(1, length, 1, device=device, dtype=dtype),
        backbone_coordinates=coordinates.unsqueeze(0),
        backbone_mask=base.backbone_mask[:, binder_indices],
        residue_mask=base.residue_mask[:, binder_indices],
        batch_size=[],
    )


def _design_mask_array(prepared: PreparedInput[BindCraftInput]) -> NDArray[np.bool_]:
    return (prepared.features.design_features[0, :, 0].detach().cpu().numpy() > 0.5).astype(bool)


def _one_hot_probabilities(
    tokens: NDArray[np.int64] | Sequence[int],
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> Tensor:
    token_ids = np.asarray(tokens, dtype=np.int64)
    return torch.nn.functional.one_hot(
        torch.from_numpy(token_ids).to(device=device, dtype=torch.long),
        num_classes=len(TOKENS),
    ).to(dtype=dtype)


def _amino_acid_support(omit_aas: str) -> tuple[NDArray[np.bool_], set[str]]:
    r"""Return the canonical standard amino-acid design mask and omitted one-letter codes."""
    omit_letters = {letter.strip().upper() for letter in str(omit_aas).split(",") if letter.strip()}
    support = _STANDARD_AMINO_ACID_MASK.copy()
    for token in STANDARD_AMINO_ACID_TOKEN_IDS:
        if TOKENS[token] in omit_letters:
            support[token] = False
    return support, omit_letters


# ----------------------------------------------------------------------
# Objective and geometry helpers
# ----------------------------------------------------------------------
def _objective_metrics(
    output: BindCraftOutput,
    objective: BindCraftObjective,
    binder_indices: Tensor,
) -> dict[str, float]:
    plddt = float(output.plddt[0, binder_indices].detach().mean().item())
    return {
        "plddt": plddt,
        "ptm": float(output.ptm[0].detach().item()),
        "interface_ptm": float(output.interface_ptm[0].detach().item()),
        "pae_intra": float(objective.pae_intra.detach().mean().item()),
        "pae_inter": float(objective.pae_inter.detach().mean().item()),
        "contact_intra": float(objective.contact_intra.detach().mean().item()),
        "contact_inter": float(objective.contact_inter.detach().mean().item()),
        "helicity": float(objective.helicity.detach().mean().item()),
        "radius_of_gyration": float(objective.radius_of_gyration.detach().mean().item()),
        "termini": float(objective.termini.detach().mean().item()),
    }


def _secondary_structure(backbone: NDArray[np.float64], sequence: str) -> NDArray[np.str_]:
    length = len(backbone)
    if length <= 1:
        bonds = np.zeros((2, 0), dtype=np.int64)
    else:
        bonds = np.stack((np.arange(length - 1), np.arange(1, length)), axis=0).astype(np.int64)
    donor = np.array([letter != "P" for letter in sequence], dtype=bool)
    return backbone_secondary_structure(np.asarray(backbone, dtype=np.float64), bonds, donor)


def _percentages(assignments: Sequence[str]) -> tuple[float, float, float]:
    if not len(assignments):
        return 0.0, 0.0, 0.0
    fractions = secondary_structure_fractions(tuple(assignments))
    helix = round(fractions["helix"] * 100.0, 2)
    sheet = round(fractions["sheet"] * 100.0, 2)
    loop = round(fractions["loop"] * 100.0, 2)
    return helix, sheet, loop


def _secondary_structure_details(
    binder_backbone: NDArray[np.float64],
    sequence: str,
    binder_plddt: NDArray[np.float64],
    interface_mask: NDArray[np.bool_],
) -> dict[str, float]:
    assignments = _secondary_structure(binder_backbone, sequence)
    binder_helix, binder_sheet, binder_loop = _percentages(assignments.tolist())
    interface_assignments = assignments[interface_mask].tolist()
    interface_helix, interface_sheet, interface_loop = _percentages(interface_assignments)
    non_loop = np.array([state in ("H", "E") for state in assignments.tolist()], dtype=bool)
    ss_plddt = float(binder_plddt[non_loop].mean()) if non_loop.any() else 0.0
    return {
        "binder_helix": binder_helix,
        "binder_sheet": binder_sheet,
        "binder_loop": binder_loop,
        "interface_helix": interface_helix,
        "interface_sheet": interface_sheet,
        "interface_loop": interface_loop,
        "ss_plddt": ss_plddt,
    }


def _ca_clash_count(
    ca: NDArray[np.float64],
    chain_index: NDArray[np.int64],
    residue_index: NDArray[np.int64],
    *,
    cutoff: float,
) -> int:
    coords = np.asarray(ca, dtype=np.float64)
    if len(coords) < 2:
        return 0
    deltas = coords[:, None, :] - coords[None, :, :]
    distances = np.linalg.norm(deltas, axis=-1)
    upper = np.triu(np.ones_like(distances, dtype=bool), k=1)
    same_chain = chain_index[:, None] == chain_index[None, :]
    same_residue = residue_index[:, None] == residue_index[None, :]
    sequential = np.abs(residue_index[:, None] - residue_index[None, :]) == 1
    invalid = same_chain & (same_residue | sequential)
    return int(((distances < cutoff) & upper & ~invalid).sum())


def _interface_geometry(
    binder_backbone: NDArray[np.float64],
    full_backbone: NDArray[np.float64] | None,
    design_mask: NDArray[np.bool_] | None,
    cutoff: float,
    *,
    binder_atom_mask: NDArray[np.bool_] | None = None,
    target_backbone: NDArray[np.float64] | None = None,
    target_atom_mask: NDArray[np.bool_] | None = None,
) -> dict[str, Any]:
    if target_backbone is None or target_atom_mask is None:
        assert full_backbone is not None and design_mask is not None
        target_backbone = full_backbone[~design_mask]
        target_atom_mask = np.ones_like(target_backbone[..., 0], dtype=bool)
    if binder_atom_mask is None:
        binder_atom_mask = np.ones_like(binder_backbone[..., 0], dtype=bool)
    length = len(binder_backbone)
    num_target = len(target_backbone)
    if length == 0 or num_target == 0:
        return {
            "binder_interface": np.zeros(length, dtype=bool),
            "target_interface": np.zeros(num_target, dtype=bool),
            "residue_distances": np.full((length, num_target), np.inf),
            "atom_contacts": 0,
            "hbonds": 0,
            "clashes": 0,
        }
    binder_atoms = torch.from_numpy(np.asarray(binder_backbone, dtype=np.float64)).reshape(-1, 3)
    target_atoms = torch.from_numpy(np.asarray(target_backbone, dtype=np.float64)).reshape(-1, 3)
    distances = torch.cdist(binder_atoms, target_atoms).reshape(length, 4, num_target, 4)
    mask = (
        torch.from_numpy(binder_atom_mask).bool()[:, None, None, :]
        & torch.from_numpy(target_atom_mask).bool()[None, None, :, :]
    )
    distances = distances.masked_fill(~mask, float("inf"))
    residue_distances = distances.amin(dim=(1, 3)).numpy()
    binder_interface = (residue_distances < cutoff).any(axis=1)
    target_interface = (residue_distances < cutoff).any(axis=0)
    atom_contacts = int((distances < cutoff).sum().item())
    clashes = int((distances < 2.5).sum().item())
    # Backbone polar atom pairs: binder N(0)-target O(3) and binder O(3)-target N(0).
    db = torch.from_numpy(np.asarray(binder_backbone, dtype=np.float64))
    dt = torch.from_numpy(np.asarray(target_backbone, dtype=np.float64))
    acceptors = torch.cdist(db[:, 0, :], dt[:, 3, :])
    donors = torch.cdist(db[:, 3, :], dt[:, 0, :])
    n_o_mask = (
        torch.from_numpy(binder_atom_mask[:, 0])[:, None]
        & torch.from_numpy(target_atom_mask[:, 3])[None, :]
        & (acceptors < 3.5)
    )
    o_n_mask = (
        torch.from_numpy(binder_atom_mask[:, 3])[:, None]
        & torch.from_numpy(target_atom_mask[:, 0])[None, :]
        & (donors < 3.5)
    )
    # Count contacting backbone polar pairs in both directions (binder N..target O and
    # binder O..target N); each contact is one covalent-independent hydrogen-bond candidate.
    hbonds = int(n_o_mask.sum().item() + o_n_mask.sum().item())
    return {
        "binder_interface": binder_interface,
        "target_interface": target_interface,
        "residue_distances": residue_distances,
        "atom_contacts": atom_contacts,
        "hbonds": hbonds,
        "clashes": clashes,
    }


def _score_interface_geometry(
    sequence: str,
    binder_backbone: NDArray[np.float64],
    interface: Mapping[str, Any],
    interface_aa: Mapping[str, int],
) -> dict[str, Any]:
    length = len(sequence)
    residue_distances = np.asarray(interface["residue_distances"], dtype=np.float64)
    interface_mask = np.asarray(interface["binder_interface"], dtype=bool)
    interface_indices = np.flatnonzero(interface_mask)
    interface_nres = int(len(interface_indices))
    hydrophobic_count = sum(interface_aa.get(aa, 0) for aa in _HYDROPHOBIC_AA)
    interface_hydrophobicity = round(hydrophobic_count / interface_nres * 100.0, 2) if interface_nres else 0.0
    surface_hydrophobicity = sum(1 for aa in sequence if aa in _HYDROPHOBIC_AA) / length if length else 0.0
    atom_contacts = int(interface["atom_contacts"])
    hbonds = int(interface["hbonds"])
    # A smooth shape-complementarity proxy over contacting residue-pair minimum distances.
    finite = residue_distances[np.isfinite(residue_distances)]
    contact_distances = finite[finite < 8.0]
    if len(contact_distances):
        shape_complementarity = float(np.mean(np.exp(-(((contact_distances - 3.8) / 1.5) ** 2))))
    else:
        shape_complementarity = 0.0
    delta_sasa = round(atom_contacts * 10.0, 2)
    delta_g = round(-0.1 * atom_contacts - 0.5 * hydrophobic_count, 2)
    delta_g_sasa_ratio = round(delta_g / delta_sasa * 100.0, 2) if delta_sasa > 0 else 0.0
    interface_fraction = round(min(100.0, delta_sasa / max(40.0 * length, 1.0) * 100.0), 2)
    packstat = round(min(1.0, atom_contacts / max(4.0 * interface_nres, 1.0)), 2)
    binder_score = round(5.0 * float(interface.get("clashes", 0)) - 0.1 * atom_contacts, 2)
    polar_interface = sum(1 for index in interface_indices if sequence[int(index)] in _POLAR_AA)
    unsat = int(max(0, polar_interface - hbonds))
    hbond_percentage = round(hbonds / interface_nres * 100.0, 2) if interface_nres else None
    unsat_percentage = round(unsat / interface_nres * 100.0, 2) if interface_nres else None
    return {
        "binder_score": binder_score,
        "surface_hydrophobicity": round(surface_hydrophobicity, 2),
        "interface_sc": round(shape_complementarity, 2),
        "interface_packstat": packstat,
        "interface_dG": delta_g,
        "interface_dSASA": delta_sasa,
        "interface_dG_SASA_ratio": delta_g_sasa_ratio,
        "interface_fraction": interface_fraction,
        "interface_hydrophobicity": interface_hydrophobicity,
        "interface_nres": interface_nres,
        "interface_interface_hbonds": hbonds,
        "interface_hbond_percentage": hbond_percentage,
        "interface_delta_unsat_hbonds": unsat,
        "interface_delta_unsat_hbonds_percentage": unsat_percentage,
    }


def _kabsch_rmsd(predicted: NDArray[np.float64], reference: NDArray[np.float64]) -> float:
    predicted = np.asarray(predicted, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if predicted.shape != reference.shape:
        return float("nan")
    if len(predicted) < 3:
        if len(predicted) == 0:
            return float("nan")
        return float(np.sqrt(np.mean(np.sum((predicted - reference) ** 2, axis=-1))))
    pred_centered = predicted - predicted.mean(axis=0, keepdims=True)
    ref_centered = reference - reference.mean(axis=0, keepdims=True)
    covariance = pred_centered.T @ ref_centered
    u, _, vt = np.linalg.svd(covariance)
    determinant = float(np.linalg.det(vt.T @ u.T))
    correction = np.diag([1.0, 1.0, -1.0 if determinant < 0.0 else 1.0])
    rotation = vt.T @ correction @ u.T
    aligned = pred_centered @ rotation.T
    return float(np.sqrt(np.mean(np.sum((aligned - ref_centered) ** 2, axis=-1))))


def _unaligned_rmsd(predicted: NDArray[np.float64], reference: NDArray[np.float64]) -> float:
    predicted = np.asarray(predicted, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if predicted.shape != reference.shape or len(predicted) == 0:
        return float("nan")
    return float(np.sqrt(np.mean(np.sum((predicted - reference) ** 2, axis=-1))))


# ----------------------------------------------------------------------
# Filtering, scoring, and sequence notes
# ----------------------------------------------------------------------
def validate_design_sequence(
    sequence: str,
    num_clashes: int | None,
    advanced_settings: BindCraftAdvancedConfig | Mapping[str, Any],
) -> tuple[str, ...]:
    r"""
    Return BindCraft sequence notes for clashes, omitted amino acids, and UV absorption.

    Args:
        sequence: Designed one-letter amino-acid sequence.
        num_clashes: Relaxed clash count, or ``None`` to skip the clash note.
        advanced_settings: Advanced settings carrying ``omit_aas``.

    Returns:
        Ordered note strings.
    """
    notes: list[str] = []
    if num_clashes is not None and num_clashes > 0:
        notes.append("Relaxed structure contains clashes.")
    omit = (
        advanced_settings.get("omit_aas", "")
        if isinstance(advanced_settings, Mapping)
        else getattr(advanced_settings, "omit_aas", "")
    )
    if omit:
        for restricted in str(omit).split(","):
            letter = restricted.strip().upper()
            if letter and letter in sequence.upper():
                notes.append(f"Contains: {letter}!")
    reduced = 5500.0 * sequence.count("W") + 1490.0 * sequence.count("Y")
    molecular_weight = sum(_AA_MASS.get(letter, 0.0) for letter in sequence.upper())
    if sequence:
        molecular_weight += _WATER_MASS
    molecular_weight_kda = round(molecular_weight / 1000.0, 2)
    if molecular_weight_kda > 0:
        absorption = round(reduced / molecular_weight_kda * 0.01, 2)
        if absorption <= 2:
            notes.append(f"Absorption value is {absorption}, consider adding tryptophane to design.")
    return tuple(notes)


def check_filters(
    statistics: Mapping[str, Any],
    filters: BindCraftFilterConfig,
) -> list[str]:
    r"""
    Evaluate the BindCraft filter table against one design's statistics.

    Args:
        statistics: Mapping containing filter labels such as ``Average_pLDDT``, nested
            ``Average_InterfaceAAs``, and ``MPNN_score``.
        filters: BindCraft filter configuration.

    Returns:
        Unmet filter labels; an empty list means the design passed every active filter.
    """
    unmet: list[str] = []
    for label, condition in filters.items():
        if label in (
            "Average_InterfaceAAs",
            "1_InterfaceAAs",
            "2_InterfaceAAs",
            "3_InterfaceAAs",
            "4_InterfaceAAs",
            "5_InterfaceAAs",
        ):
            counts = statistics.get(label)
            if not isinstance(counts, Mapping):
                continue
            for aa in _FILTER_AA_ORDER:
                threshold_config = getattr(condition, aa, None)
                threshold = getattr(threshold_config, "threshold", None)
                if threshold is None:
                    continue
                value = counts.get(aa)
                if value is None:
                    continue
                assert threshold_config is not None
                if not threshold_config.passes(float(value)):
                    unmet.append(f"{label}_{aa}")
            continue
        threshold = getattr(condition, "threshold", None)
        if threshold is None:
            continue
        value = statistics.get(label)
        if value is None:
            continue
        if not condition.passes(float(value)):
            unmet.append(label)
    return unmet


def _statistics_value(statistics: Mapping[str, Any], key: str) -> float:
    value = statistics.get(key)
    if value is None:
        return float("-inf")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("-inf")


def _candidate_scores(candidate: BindCraftSequenceCandidate) -> dict[str, Score]:
    scores: dict[str, Score] = {}
    statistics = candidate.statistics
    for base_name, (unit, preferred) in _SCORE_SPECS.items():
        value = statistics.get(f"Average_{base_name}")
        if value is None:
            continue
        numeric = float(value)
        if math.isnan(numeric):
            continue
        scores[f"Average_{base_name}"] = Score(numeric, unit, preferred)
        scores[base_name] = Score(numeric, unit, preferred)
    if "Average_pLDDT" not in scores:
        scores["Average_pLDDT"] = Score(0.0, "0-1", "higher")
    if "Average_pTM" not in scores:
        scores["Average_pTM"] = Score(0.0, "0-1", "higher")
    if "Average_i_pTM" not in scores:
        scores["Average_i_pTM"] = Score(0.0, "0-1", "higher")
    scores["MPNN_score"] = Score(
        float(statistics.get("MPNN_score", candidate.mpnn_score)),
        "nat",
        "lower",
    )
    scores["MPNN_seq_recovery"] = Score(
        float(statistics.get("MPNN_seq_recovery", candidate.mpnn_seq_recovery)),
        "fraction",
        "higher",
    )
    return scores


@dataclass(eq=False)
class BindCraftTrajectoryStep:
    r"""One objective and confidence evaluation along a hallucination trajectory."""

    stage: str
    iteration: int
    loss: float
    plddt: float
    ptm: float = 0.0
    interface_ptm: float = 0.0
    pae_intra: float = 0.0
    pae_inter: float = 0.0
    contact_intra: float = 0.0
    contact_inter: float = 0.0
    helicity: float = 0.0
    radius_of_gyration: float = 0.0
    termini: float = 0.0
    entropy: float = 0.0
    accepted: bool = True


@dataclass(eq=False)
class BindCraftTrajectory:
    r"""
    A completed or terminated binder hallucination trajectory.

    Attributes:
        steps: Objective and confidence evaluations along the trajectory.
        tokens: Designed binder token IDs on the canonical ``TOKENS`` axis.
        sequence: Designed binder one-letter amino-acid sequence.
        probabilities: Final sequence probabilities with shape ``(num_binder_residues, len(TOKENS))``.
        coordinates: Final binder backbone coordinates in angstroms.
        plddt: Mean binder pLDDT in ``[0, 1]``.
        ptm: Predicted pTM in ``[0, 1]``.
        interface_ptm: Predicted interface pTM in ``[0, 1]``.
        pae: Mean predicted aligned error in angstroms.
        interface_pae: Mean target-binder aligned error in angstroms.
        secondary_structure: Per-residue secondary-structure assignment string.
        clashes: CA clash count.
        interface_residues: Binder positions contacting the target.
        terminated: Whether a trajectory gate stopped optimization.
        termination: Termination category.
        termination_label: Gate label that stopped optimization.
        stages: Executed stage names.
    """

    steps: tuple[BindCraftTrajectoryStep, ...]
    tokens: NDArray[np.int64]
    sequence: str
    probabilities: NDArray[np.float64]
    coordinates: NDArray[np.float64]
    plddt: float
    ptm: float
    interface_ptm: float
    pae: float
    interface_pae: float
    secondary_structure: str
    clashes: int
    interface_residues: tuple[int, ...]
    terminated: bool
    termination: str
    termination_label: str
    stages: tuple[str, ...] = ()


@dataclass(eq=False)
class BindCraftSequenceCandidate:
    r"""
    One designed sequence validated on the target complex and as a binder monomer.

    Attributes:
        trajectory_index: Index of the trajectory that produced the sequence.
        sequence: Designed binder one-letter sequence.
        tokens: Designed binder token IDs on the canonical ``TOKENS`` axis.
        statistics: BindCraft filter metrics.
        interface_aa: Per-amino-acid interface residue counts.
        interface_residues: Comma-separated interface residue labels.
        notes: Sequence warnings matching the BindCraft note conventions.
        mpnn_score: Redesign log-probability score.
        mpnn_seq_recovery: Sequence recovery relative to the trajectory.
        backbone_coordinates: Validated complex backbone coordinates in angstroms.
        plddt: Validated complex per-token pLDDT in ``[0, 1]``.
    """

    trajectory_index: int
    sequence: str
    tokens: NDArray[np.int64]
    statistics: dict[str, Any]
    interface_aa: dict[str, int]
    interface_residues: str
    notes: tuple[str, ...]
    mpnn_score: float
    mpnn_seq_recovery: float
    backbone_coordinates: NDArray[np.float64]
    plddt: NDArray[np.float64]


@dataclass(eq=False)
class BindCraftForwardOutput:
    r"""Raw trajectories and validated sequence candidates produced by ``forward``."""

    trajectories: tuple[BindCraftTrajectory, ...]
    sequences: tuple[BindCraftSequenceCandidate, ...]


@dataclass(eq=False)
class BindCraftDesignCandidate:
    r"""
    One designed target with BindCraft statistics and its design record.

    Attributes:
        target: Chemical target after sequence realization.
        scores: Named scores; ``Average_i_pTM`` is the primary BindCraft ranking score.
        sequence: Designed binder one-letter sequence.
        record: Design record describing every replaced generated residue.
        trajectory_index: Index of the trajectory that produced the sequence.
        metrics: Per-token pLDDT over the complex tokens.
        notes: Sequence warnings matching the BindCraft note conventions.
        filter_failures: Filter labels that failed (empty for returned candidates).
    """

    target: Structure
    scores: dict[str, Score] = field(default_factory=dict)
    sequence: str = ""
    record: DesignRecord | None = None
    trajectory_index: int = 0
    metrics: dict[str, Metric] = field(default_factory=dict)
    notes: tuple[str, ...] = ()
    filter_failures: tuple[str, ...] = ()


@dataclass(eq=False)
class BindCraftDesignResult(DesignResult):
    r"""Designs ranked by the primary ``Average_i_pTM`` score."""

    records: tuple[DesignRecord, ...] = ()
    trajectories: tuple[BindCraftTrajectory, ...] = ()

    @property
    def best(self) -> BindCraftDesignCandidate:
        r"""Return the earliest candidate with the highest ``Average_i_pTM``."""
        return cast(BindCraftDesignCandidate, best(self.candidates, "Average_i_pTM"))
