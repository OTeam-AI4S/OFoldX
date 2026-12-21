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

r"""Composite BindCraft binder-design workflow orchestrating AlphaFold 2 and ProteinMPNN."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from os import PathLike
from typing import Any, ClassVar, Literal, NamedTuple, Self, cast

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from tensordict import TensorClass
from torch import Tensor

from ...chemistry.construction import PolymerSequence, Recipe, build_system
from ...chemistry.definitions import ComponentLibrary, configured_library
from ...data import residue_constants
from ...data.assembly import union
from ...data.molecular import ComponentRef, EntityType, MolecularSystem
from ...data.projection import ProjectionMap, project_atoms
from ...data.structure import CoordinateEvidence, Structure, replace_coordinates
from ...data.tokenization import (
    STANDARD_AMINO_ACID_TOKEN_IDS,
    TOKEN_INDEX,
    TOKENS,
    TokenLayout,
    token_classes,
)
from ...data.validation import pointer_to_index
from ...errors import RequestRef, fail
from ...functions.backend import Backend
from ...functions.geometry import atom37_to_torsion_angles
from ...metrics.confidence import plddt_from_logits, predicted_tm_score, tm_weight_from_pae
from ...metrics.secondary_structure import backbone_secondary_structure, secondary_structure_fractions
from ...pipelines import ComponentSpec, CompositePipeline, DesignPipeline, resolve_generator
from ...pipelines.input import resolve_polymer_input
from ...provenance import known
from ...results import DesignCandidate, DesignResult, Metric, Score, best, floating_numpy
from ...templates import ChainCoordinates, PolymerCoordinates, Template, TemplateAlignment
from ..alphafold2.config import AlphaFold2Config, AlphaFold2MultimerConfig
from ..alphafold2.convert import convert_alphafold2_model
from ..alphafold2.model import (
    AlphaFold2Input,
    AlphaFold2Model,
    AlphaFold2MultimerInput,
    AlphaFold2MultimerModel,
    AlphaFold2Output,
    alphafold2_predicted_interface_tm_score,
    alphafold2_predicted_tm_score,
)
from ..alphafold2.pipeline import AlphaFold2MultimerPipeline, AlphaFold2Pipeline
from ..alphafold2.processor import (
    ALPHAFOLD2_GATING,
    ALPHAFOLD2_LAYOUT,
    AlphaFold2MultimerProcessor,
    AlphaFold2Processor,
)
from ..conditions import (
    AllowedResidueIdentities,
    ExistingSpan,
    GeneratedSegment,
    Hotspot,
    PlacementSpec,
    validate_placement,
)
from ..design import DesignPolicy, DesignRecord, PositionSelection, produce_design
from ..layout import slot_map, token_layout
from ..preparation import (
    PreparationContext,
    PreparationRecord,
    PreparedInput,
    RegenerationScope,
    decode_coordinates,
    gate,
)
from ..proteinmpnn.convert import convert_proteinmpnn_model
from ..proteinmpnn.pipeline import ProteinMpnnPipeline
from ..proteinmpnn.processor import ProteinMpnnProcessor
from .config import (
    BindCraftAdvancedConfig,
    BindCraftAf2Config,
    BindCraftConfig,
    BindCraftFilterConfig,
    BindCraftStageConfig,
)

#: One target chain of a placement: a source instance symbol and its ordered half-open component intervals.
TargetChain = tuple[str, list[tuple[int, int]]]

_ATOMS = residue_constants.NUM_ATOM_TYPES
_BACKBONE_ATOMS = ("N", "CA", "C", "O")
_BACKBONE_ATOM37 = tuple(residue_constants.atom_order[name] for name in _BACKBONE_ATOMS)
_CA_INDEX = residue_constants.atom_order["CA"]
_SD_INDEX = residue_constants.atom_order["SD"]
_GAP_TOKEN = TOKEN_INDEX["-"]
_BINDER_LABEL = "binder"
_BINDER_INSTANCE = "bindcraft_binder"
_GENERATED_COMPONENT = "UNK"
_MODEL_NUMBERS = (1, 2, 3, 4, 5)
_AA_TYPE_BY_TOKEN = torch.from_numpy(residue_constants.AMINO_ACID_TYPE_BY_TOKEN)
_AMINO_ACID_ONE_TO_THREE = dict(residue_constants.AMINO_ACID_ONE_TO_THREE)

_STANDARD_AMINO_ACID_MASK = np.zeros(len(TOKENS), dtype=bool)
_STANDARD_AMINO_ACID_MASK[list(STANDARD_AMINO_ACID_TOKEN_IDS)] = True
_HHBLITS_CLASSES = np.arange(len(TOKENS), dtype=np.int64)
_HHBLITS_CLASSES[[TOKEN_INDEX[letter] for letter in "BZUJO"]] = [TOKEN_INDEX[letter] for letter in "DECXX"]
_HYDROPHOBIC_AA = frozenset("ACFILMPVWY")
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
#: Metrics computable directly from AlphaFold 2 outputs and heavy-atom coordinates (without PyRosetta).
_SCORE_SPECS: dict[str, tuple[str | None, Literal["higher", "lower"]]] = {
    "pLDDT": ("0-1", "higher"),
    "pTM": ("0-1", "higher"),
    "i_pTM": ("0-1", "higher"),
    "pAE": ("0-1", "lower"),
    "i_pAE": ("0-1", "lower"),
    "i_pLDDT": ("0-1", "higher"),
    "ss_pLDDT": ("0-1", "higher"),
    "Unrelaxed_Clashes": ("count", "lower"),
    "Interface_Hydrophobicity": ("%", "higher"),
    "n_InterfaceResidues": ("count", "higher"),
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
    "Binder_pAE": ("0-1", "lower"),
    "Binder_RMSD": ("angstrom", "lower"),
}
#: Upstream filter metrics requiring PyRosetta or FastRelax; always reported as ``None`` in statistics.
_UNAVAILABLE_METRICS: tuple[str, ...] = (
    "Relaxed_Clashes",
    "Binder_Energy_Score",
    "Surface_Hydrophobicity",
    "ShapeComplementarity",
    "PackStat",
    "dG",
    "dSASA",
    "dG/dSASA",
    "Interface_SASA_%",
    "n_InterfaceHbonds",
    "InterfaceHbondsPercentage",
    "n_InterfaceUnsatHbonds",
    "InterfaceUnsatHbondsPercentage",
)


class BindCraftPipeline(CompositePipeline, DesignPipeline):
    r"""
    Composite BindCraft de novo binder design pipeline orchestrating AlphaFold 2 and ProteinMPNN.

    Upstream BindCraft defines no standalone trained network or checkpoint. This workflow composes five
    ``AlphaFold2MultimerPipeline`` models (``multimer_1``..``multimer_5``), two template-enabled pTM
    ``AlphaFold2Pipeline`` models (``monomer_1``..``monomer_2``), and one ``ProteinMpnnPipeline``
    (``mpnn``). Hallucination differentiates directly through the active AlphaFold 2 design models,
    non-interface binder residues are redesigned with ProteinMPNN, and surviving candidates are
    validated on both complex and binder-only monomer predictions across the validation models.

    Notes:
        This workflow does not invoke PyRosetta or FastRelax. PyRosetta-only interface metrics and
        ``Relaxed_Clashes`` are recorded as ``None`` in ``statistics`` and omitted from
        ``candidate.scores``. Missing or undefined metrics (such as ``i_pTM`` without cross-chain pairs,
        ``i_pLDDT`` with zero interface residues, or ``MPNN_score`` when redesign is disabled) remain
        ``None`` rather than being filled with zero. ``pLDDT`` and normalized ``pAE`` (divided by
        ``max_error_bin``) live on ``[0, 1]`` to match ``BindCraftFilterConfig``.
    """

    config: BindCraftConfig

    component_layout = (
        ComponentSpec("multimer_1", "multimer_1"),
        ComponentSpec("multimer_2", "multimer_2"),
        ComponentSpec("multimer_3", "multimer_3"),
        ComponentSpec("multimer_4", "multimer_4"),
        ComponentSpec("multimer_5", "multimer_5"),
        ComponentSpec("monomer_1", "monomer_1"),
        ComponentSpec("monomer_2", "monomer_2"),
        ComponentSpec("mpnn", "mpnn"),
    )

    def __init__(
        self,
        *,
        multimer_1: AlphaFold2MultimerPipeline,
        multimer_2: AlphaFold2MultimerPipeline,
        multimer_3: AlphaFold2MultimerPipeline,
        multimer_4: AlphaFold2MultimerPipeline,
        multimer_5: AlphaFold2MultimerPipeline,
        monomer_1: AlphaFold2Pipeline,
        monomer_2: AlphaFold2Pipeline,
        mpnn: ProteinMpnnPipeline,
        config: BindCraftConfig | None = None,
    ) -> None:
        super().__init__(
            {
                "multimer_1": multimer_1,
                "multimer_2": multimer_2,
                "multimer_3": multimer_3,
                "multimer_4": multimer_4,
                "multimer_5": multimer_5,
                "monomer_1": monomer_1,
                "monomer_2": monomer_2,
                "mpnn": mpnn,
            }
        )
        self.config = BindCraftConfig() if config is None else config
        for role in ("multimer_1", "multimer_2", "multimer_3", "multimer_4", "multimer_5"):
            multimer_pipe = cast(AlphaFold2MultimerPipeline, self.components[role])
            if multimer_pipe.model.template_embedder is None:
                fail("model_capacity", RequestRef(role, "template_embedder"), invariant="required")
            if multimer_pipe.model.predicted_aligned_error_head is None:
                fail("model_capacity", RequestRef(role, "predicted_aligned_error_head"), invariant="required")
        for role in ("monomer_1", "monomer_2"):
            monomer_pipe = cast(AlphaFold2Pipeline, self.components[role])
            if not monomer_pipe.supports_templates:
                fail("model_capacity", RequestRef(role, "supports_templates"), invariant="required")
            if monomer_pipe.model.predicted_aligned_error_head is None:
                fail("model_capacity", RequestRef(role, "predicted_aligned_error_head"), invariant="required")

    @property
    def multimer_1(self) -> AlphaFold2MultimerPipeline:
        return cast(AlphaFold2MultimerPipeline, self.components["multimer_1"])

    @property
    def multimer_2(self) -> AlphaFold2MultimerPipeline:
        return cast(AlphaFold2MultimerPipeline, self.components["multimer_2"])

    @property
    def multimer_3(self) -> AlphaFold2MultimerPipeline:
        return cast(AlphaFold2MultimerPipeline, self.components["multimer_3"])

    @property
    def multimer_4(self) -> AlphaFold2MultimerPipeline:
        return cast(AlphaFold2MultimerPipeline, self.components["multimer_4"])

    @property
    def multimer_5(self) -> AlphaFold2MultimerPipeline:
        return cast(AlphaFold2MultimerPipeline, self.components["multimer_5"])

    @property
    def monomer_1(self) -> AlphaFold2Pipeline:
        return cast(AlphaFold2Pipeline, self.components["monomer_1"])

    @property
    def monomer_2(self) -> AlphaFold2Pipeline:
        return cast(AlphaFold2Pipeline, self.components["monomer_2"])

    @property
    def mpnn(self) -> ProteinMpnnPipeline:
        return cast(ProteinMpnnPipeline, self.components["mpnn"])

    @classmethod
    def from_components(
        cls,
        *,
        alphafold2_dir: str | PathLike[str],
        mpnn_checkpoint: str | PathLike[str],
        config: BindCraftConfig | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        backend: Backend | None = None,
    ) -> Self:
        r"""Assemble a ``BindCraftPipeline`` directly from released AlphaFold 2 and ProteinMPNN weights."""
        multimers: dict[str, AlphaFold2MultimerPipeline] = {}
        for index in range(1, 6):
            multimer_model = cast(
                AlphaFold2MultimerModel,
                convert_alphafold2_model(
                    alphafold2_dir,
                    source="deepmind",
                    model_name=f"model_{index}_multimer_v3",
                ),
            )
            multimers[f"multimer_{index}"] = AlphaFold2MultimerPipeline(
                model=multimer_model,
                processor=AlphaFold2MultimerProcessor.from_model(multimer_model),
            )
        monomers: dict[str, AlphaFold2Pipeline] = {}
        for index in range(1, 3):
            monomer_model = cast(
                AlphaFold2Model,
                convert_alphafold2_model(
                    alphafold2_dir,
                    source="deepmind",
                    model_name=f"model_{index}_ptm",
                ),
            )
            monomers[f"monomer_{index}"] = AlphaFold2Pipeline(
                model=monomer_model,
                processor=AlphaFold2Processor.from_model(monomer_model),
            )
        mpnn_model = convert_proteinmpnn_model(mpnn_checkpoint)
        mpnn_pipe = ProteinMpnnPipeline(
            model=mpnn_model,
            processor=ProteinMpnnProcessor.from_model(mpnn_model),
        )
        workflow = cls(
            multimer_1=multimers["multimer_1"],
            multimer_2=multimers["multimer_2"],
            multimer_3=multimers["multimer_3"],
            multimer_4=multimers["multimer_4"],
            multimer_5=multimers["multimer_5"],
            monomer_1=monomers["monomer_1"],
            monomer_2=monomers["monomer_2"],
            mpnn=mpnn_pipe,
            config=config,
        )
        if device is not None or dtype is not None:
            workflow.to(device=device, dtype=dtype)
        if backend is not None:
            workflow.set_backend(backend)
        return workflow

    def prepare(
        self,
        structure: Structure | PolymerSequence | Sequence[PolymerSequence] | str | PathLike[str] | None = None,
        *,
        placement: PlacementSpec | None = None,
        length: int | None = None,
        conditions: Sequence[Hotspot] = (),
        library: ComponentLibrary | None = None,
    ) -> BindCraftPipelineInput:
        r"""Prepare the target-binder complex for AlphaFold 2 hallucination, ProteinMPNN, and validation."""
        resolved = None if structure is None else resolve_polymer_input(structure, library=library)
        if placement is None:
            binder_length = self.config.target.lengths[0] if length is None else int(length)
            targets: list[TargetChain] = []
            if resolved is not None:
                system = resolved.system
                available = system.symbols()["instance"]
                chains = [name.strip() for name in self.config.target.chains.split(",") if name.strip()]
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
        binder_length, targets = to_binder(placement)
        problem = _build_problem(resolved, targets, binder_length, library)
        system = problem.structure.system
        full_layout = _residue_layout(system)
        binder_token_mask = np.isin(full_layout.token_component, problem.generated)
        hotspot_components = _resolve_hotspots(resolved, problem, conditions)
        hotspot_token_mask = np.isin(full_layout.token_component, hotspot_components)
        target_templates = _target_templates(problem.structure, ~binder_token_mask, full_layout)
        multimer_prepared = self.multimer_1.processor.prepare_input(problem.structure, templates=target_templates)
        monomer_complex_prepared = _prepare_monomer_complex(
            problem.structure,
            full_layout,
            binder_token_mask=binder_token_mask,
            templates=target_templates,
            processor=self.monomer_1.processor,
        )
        binder_instance_idx = int(pointer_to_index(system.instance_component_ptr)[problem.generated[0]])
        binder_instance_id = system.symbols()["instance"][binder_instance_idx]
        return BindCraftPipelineInput(
            problem_structure=problem.structure,
            target_structure=problem.target_only,
            binder_instance_id=binder_instance_id,
            binder_length=binder_length,
            binder_component_indices=problem.generated,
            binder_token_mask=binder_token_mask,
            hotspot_token_mask=hotspot_token_mask,
            multimer_prepared=multimer_prepared,
            monomer_complex_prepared=monomer_complex_prepared,
            library=library,
        )

    def forward(
        self,
        prepared: BindCraftPipelineInput,
        *,
        num_trajectories: int = 1,
        stage_overrides: Mapping[str, Any] | None = None,
        advanced_overrides: Mapping[str, Any] | None = None,
        helicity: float | None = None,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> BindCraftForwardOutput:
        r"""Run AlphaFold 2 hallucination trajectories, ProteinMPNN redesign, and multi-model validation."""
        if num_trajectories < 1:
            fail("value_invalid", RequestRef("num_trajectories", str(num_trajectories)), minimum=1)
        stages = self._resolve_stage_config(stage_overrides)
        advanced = self._resolve_advanced_config(advanced_overrides)
        weights = self._objective_weight_overrides(advanced_overrides)
        device = prepared.multimer_prepared.features.residue_mask.device
        generator = resolve_generator(device=device, seed=seed, generator=generator)
        trajectories: list[BindCraftTrajectory] = []
        sequences: list[BindCraftSequenceCandidate] = []
        for trajectory_index in range(num_trajectories):
            trajectory = self._trajectory(
                prepared,
                stages=stages,
                advanced=advanced,
                weights=weights,
                helicity=helicity,
                generator=generator,
            )
            trajectories.append(trajectory)
            if trajectory.terminated:
                continue
            sequences.extend(
                self._sequence_candidates(
                    prepared,
                    trajectory=trajectory,
                    trajectory_index=trajectory_index,
                    stages=stages,
                    advanced=advanced,
                    generator=generator,
                )
            )
        return BindCraftForwardOutput(trajectories=tuple(trajectories), sequences=tuple(sequences))

    def postprocess(
        self,
        prepared: BindCraftPipelineInput,
        output: BindCraftForwardOutput,
        *,
        apply_filters: bool = True,
        filters: BindCraftFilterConfig | None = None,
    ) -> BindCraftDesignResult:
        r"""Filter, rank by the primary available score, and package validated candidates."""
        active_filters = self.config.filters if filters is None else filters
        kept: list[tuple[BindCraftSequenceCandidate, tuple[str, ...]]] = []
        per_trajectory_accepted: dict[int, int] = {}
        max_per_trajectory = int(self.config.advanced.max_mpnn_sequences)
        for candidate in output.sequences:
            failures = tuple(check_filters(candidate.statistics, active_filters))
            if apply_filters and failures:
                continue
            if apply_filters:
                count = per_trajectory_accepted.get(candidate.trajectory_index, 0)
                if count >= max_per_trajectory:
                    continue
                per_trajectory_accepted[candidate.trajectory_index] = count + 1
            kept.append((candidate, failures))
        kept.sort(key=lambda item: _statistics_value(item[0].statistics, "Average_i_pTM"), reverse=True)
        axis = prepared.problem_structure.system.component_refs(
            prepared.multimer_prepared.context.slots.layout.token_component
        )
        candidates: list[DesignCandidate] = []
        records: list[DesignRecord] = []
        for candidate, failures in kept:
            if candidate.record is not None:
                records.append(candidate.record)
            candidates.append(
                BindCraftDesignCandidate(
                    target=candidate.structure,
                    scores=_candidate_scores(candidate),
                    sequence=candidate.sequence,
                    record=candidate.record,
                    trajectory_index=candidate.trajectory_index,
                    metrics={"plddt": Metric(values=candidate.plddt, axis=axis)},
                    notes=candidate.notes,
                    filter_failures=failures,
                )
            )
        return BindCraftDesignResult(
            candidates=tuple(candidates),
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
        num_trajectories: int = 1,
        stage_overrides: Mapping[str, Any] | None = None,
        advanced_overrides: Mapping[str, Any] | None = None,
        helicity: float | None = None,
        apply_filters: bool = True,
        filters: BindCraftFilterConfig | None = None,
        library: ComponentLibrary | None = None,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> BindCraftDesignResult:
        r"""Run the full BindCraft design workflow (prepare, hallucinate, redesign, validate, filter)."""
        prepared = self.prepare(structure, placement=placement, length=length, conditions=conditions, library=library)
        output = self.forward(
            prepared,
            num_trajectories=num_trajectories,
            stage_overrides=stage_overrides,
            advanced_overrides=advanced_overrides,
            helicity=helicity,
            seed=seed,
            generator=generator,
        )
        return self.postprocess(prepared, output, apply_filters=apply_filters, filters=filters)

    @property
    def _multimers(self) -> tuple[AlphaFold2MultimerPipeline, ...]:
        return (self.multimer_1, self.multimer_2, self.multimer_3, self.multimer_4, self.multimer_5)

    @property
    def _monomers(self) -> tuple[AlphaFold2Pipeline, ...]:
        return (self.monomer_1, self.monomer_2)

    def _route_af2(self, advanced: BindCraftAdvancedConfig) -> BindCraftAf2Config:
        configured = self.config.af2
        if configured.use_multimer_design == advanced.use_multimer_design:
            return configured
        return BindCraftAf2Config.route(advanced.use_multimer_design)

    def _design_pool(
        self,
        prepared: BindCraftPipelineInput,
        advanced: BindCraftAdvancedConfig,
        routing: BindCraftAf2Config,
    ) -> tuple[
        tuple[AlphaFold2MultimerPipeline | AlphaFold2Pipeline, ...],
        list[int],
        PreparedInput[AlphaFold2MultimerInput] | PreparedInput[AlphaFold2Input],
        bool,
    ]:
        use_multimer = bool(advanced.use_multimer_design)
        pool: tuple[AlphaFold2MultimerPipeline | AlphaFold2Pipeline, ...] = (
            self._multimers if use_multimer else self._monomers
        )
        active = [int(i) for i in routing.design_models if 0 <= int(i) < len(pool)]
        if not active:
            fail("value_invalid", RequestRef("design_models", str(routing.design_models)), reason="empty_active_pool")
        base: PreparedInput[AlphaFold2MultimerInput] | PreparedInput[AlphaFold2Input] = (
            prepared.multimer_prepared if use_multimer else prepared.monomer_complex_prepared
        )
        return pool, active, base, use_multimer

    def _pick_model(
        self,
        pool: Sequence[AlphaFold2MultimerPipeline | AlphaFold2Pipeline],
        active: Sequence[int],
        *,
        sample_models: bool,
        generator: torch.Generator | None,
    ) -> AlphaFold2MultimerPipeline | AlphaFold2Pipeline:
        if not sample_models or len(active) == 1:
            return pool[active[0]]
        choice = int(
            torch.randint(
                len(active),
                (),
                generator=generator,
                device=None if generator is None else generator.device,
            ).item()
        )
        return pool[active[choice]]

    def _trajectory(
        self,
        prepared: BindCraftPipelineInput,
        *,
        stages: BindCraftStageConfig,
        advanced: BindCraftAdvancedConfig,
        weights: Mapping[str, float],
        helicity: float | None,
        generator: torch.Generator | None,
    ) -> BindCraftTrajectory:
        routing = self._route_af2(advanced)
        pool, active, base_prepared, use_multimer = self._design_pool(prepared, advanced, routing)
        base_features = _mask_template_features(
            base_prepared.features,
            rm_seq=advanced.rm_template_seq_design,
            rm_sc=advanced.rm_template_sc_design,
        )
        device = base_features.residue_mask.device
        dtype = base_features.token_features.dtype
        binder_np = np.flatnonzero(prepared.binder_token_mask)
        if binder_np.size == 0:
            fail("request_invalid_positions", RequestRef("placement", "binder"))
        binder_indices = torch.from_numpy(binder_np).to(device=device, dtype=torch.long)
        hotspot_mask = torch.from_numpy(prepared.hotspot_token_mask).to(device=device, dtype=torch.bool)
        binder_mask_t = torch.from_numpy(prepared.binder_token_mask).to(device=device, dtype=torch.bool)
        length = int(binder_np.size)

        allowed_aa, _ = _amino_acid_support(advanced.omit_aas)
        if not allowed_aa.any():
            fail("value_invalid", RequestRef("omit_aas", str(advanced.omit_aas)), reason="all_amino_acids_omitted")
        allowed_aa_tensor = torch.from_numpy(allowed_aa).to(device=device, dtype=torch.bool)
        allowed_tokens = [int(t) for t in np.flatnonzero(allowed_aa)]

        logits = (
            (torch.randn((length, len(TOKENS)), device=device, dtype=dtype, generator=generator) * 0.01)
            .masked_fill(~allowed_aa_tensor, 0.0)
            .detach()
            .requires_grad_(True)
        )
        helicity_value = float(advanced.weights_helicity if helicity is None else helicity)
        num_recycles = max(1, int(advanced.num_recycles_design))
        step_size = 0.1 * math.sqrt(float(length))
        chain_index = (
            base_features.chain_index[0] if isinstance(base_features, AlphaFold2MultimerInput) else binder_mask_t.long()
        )
        residue_index = base_features.residue_index[0]
        rng_device = None if generator is None else generator.device

        steps: list[BindCraftTrajectoryStep] = []
        stage_names: list[str] = []
        terminated = False
        termination = ""
        termination_label = ""
        best_loss = math.inf
        best_tokens: NDArray[np.int64] | None = None
        best_probabilities: NDArray[np.float64] | None = None
        best_output: AlphaFold2Output | None = None

        def record_step(
            stage: str,
            iteration: int,
            loss_value: float,
            metrics: dict[str, float | None],
            probs: Tensor,
            tokens: NDArray[np.int64],
            output: AlphaFold2Output,
            *,
            accepted: bool = True,
        ) -> None:
            nonlocal best_loss, best_tokens, best_probabilities, best_output
            clamped = probs.detach().clamp_min(1e-12)
            entropy = float(-(clamped * clamped.log()).sum(dim=-1).mean().item())
            steps.append(_trajectory_step(stage, iteration, loss_value, metrics, entropy, accepted))
            if accepted and loss_value < best_loss:
                best_loss = loss_value
                best_tokens = np.asarray(tokens, dtype=np.int64).copy()
                best_probabilities = probs.detach().to(device="cpu", dtype=torch.float64).numpy().copy()
                best_output = output.detach()

        def eval_forward(
            probs: Tensor,
            *,
            enable_grad: bool,
            recycles: int,
        ) -> tuple[AlphaFold2Output, BindCraftObjective, dict[str, float | None]]:
            pipe = self._pick_model(pool, active, sample_models=advanced.sample_models, generator=generator)
            model_input = _inject_sequence(
                base_features,
                binder_indices=binder_indices,
                binder_probs=probs,
                use_multimer=use_multimer,
            )
            with torch.set_grad_enabled(enable_grad):
                output = cast(AlphaFold2Output, pipe.model(model_input, num_recycles=recycles))
                objective = _bindcraft_objective(
                    output,
                    config=pipe.model.config,
                    binder_mask=binder_mask_t,
                    hotspot_mask=hotspot_mask,
                    residue_mask=base_features.residue_mask[0],
                    chain_index=chain_index,
                    residue_index=residue_index,
                    helicity_weight=helicity_value,
                    weights=weights,
                    advanced=advanced,
                )
            metrics = _objective_metrics(output, objective, binder_indices, pipe.model.config)
            return output, objective, metrics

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
            for iteration in range(1, iterations + 1):
                if logits.grad is not None:
                    logits.grad.zero_()
                p = torch.softmax(logits.masked_fill(~allowed_aa_tensor, -1e9) / max(float(temperature), 1e-6), dim=-1)
                if mode == "hard":
                    hard = torch.zeros_like(p)
                    hard.scatter_(-1, p.argmax(dim=-1, keepdim=True), 1.0)
                    seq_features = hard - p.detach() + p
                else:
                    seq_features = p
                output, objective, metrics = eval_forward(seq_features, enable_grad=True, recycles=num_recycles)
                loss_value = float(objective.loss.detach().item())
                tokens = seq_features.detach().argmax(dim=-1).cpu().numpy()
                record_step(stage, iteration, loss_value, metrics, p, tokens, output)
                if metrics["plddt"] is not None and metrics["plddt"] > stage_best_plddt:
                    stage_best_plddt = metrics["plddt"]
                if iteration < iterations:
                    objective.loss.backward()
                    with torch.no_grad():
                        grad = logits.grad
                        if grad is not None:
                            grad = grad.masked_fill(~allowed_aa_tensor, 0.0)
                            logits.add_(grad / grad.norm().clamp_min(1e-8), alpha=-step_size)
                            logits.masked_fill_(~allowed_aa_tensor, 0.0)
            if gate_threshold is not None and stage_best_plddt <= float(gate_threshold):
                terminated = True
                termination = "LowConfidence"
                termination_label = gate_label
            return not terminated

        def run_discrete_stage(mode: Literal["greedy", "mcmc"], iterations: int) -> None:
            if iterations <= 0:
                return
            stage_names.append(mode)
            current_tokens = (
                best_tokens.copy()
                if best_tokens is not None
                else logits.detach().masked_fill(~allowed_aa_tensor, -1e9).argmax(dim=-1).cpu().numpy()
            )
            current_probs = _one_hot_probabilities(current_tokens, dtype=dtype, device=device)
            _, current_obj, current_metrics = eval_forward(current_probs, enable_grad=False, recycles=num_recycles)
            current_loss = float(current_obj.loss.detach().item())
            tries = max(1, math.ceil(length * (float(advanced.greedy_percentage) / 100.0)))
            half_life = max(1.0, round(float(advanced.greedy_iterations) / 5.0))
            for iteration in range(1, iterations + 1):
                positions = _sample_positions(length, tries, generator)
                accepted = False
                if mode == "greedy":
                    for position in positions:
                        choices = [t for t in allowed_tokens if t != int(current_tokens[position])]
                        if not choices:
                            continue
                        idx = int(torch.randint(len(choices), (), generator=generator, device=rng_device).item())
                        candidate_tokens = current_tokens.copy()
                        candidate_tokens[position] = choices[idx]
                        candidate_probs = _one_hot_probabilities(candidate_tokens, dtype=dtype, device=device)
                        cand_out, cand_obj, cand_metrics = eval_forward(
                            candidate_probs, enable_grad=False, recycles=num_recycles
                        )
                        cand_loss = float(cand_obj.loss.detach().item())
                        if cand_loss < current_loss - 1e-9:
                            accepted = True
                            current_tokens = candidate_tokens
                            current_probs = candidate_probs
                            current_metrics = cand_metrics
                            current_loss = cand_loss
                            record_step(
                                mode, iteration, cand_loss, cand_metrics, candidate_probs, current_tokens, cand_out
                            )
                else:
                    candidate_tokens = current_tokens.copy()
                    for position in positions:
                        choices = [t for t in allowed_tokens if t != int(current_tokens[position])]
                        if not choices:
                            continue
                        idx = int(torch.randint(len(choices), (), generator=generator, device=rng_device).item())
                        candidate_tokens[position] = choices[idx]
                    candidate_probs = _one_hot_probabilities(candidate_tokens, dtype=dtype, device=device)
                    cand_out, cand_obj, cand_metrics = eval_forward(
                        candidate_probs, enable_grad=False, recycles=num_recycles
                    )
                    cand_loss = float(cand_obj.loss.detach().item())
                    temp = 0.01 * (0.5 ** ((iteration - 1) / half_life))
                    delta = cand_loss - current_loss
                    accepted = delta <= 0.0 or (
                        temp > 0.0
                        and float(torch.rand((), generator=generator, device=rng_device).item())
                        < math.exp(-min(delta / temp, 700.0))
                    )
                    if accepted:
                        current_tokens = candidate_tokens
                        current_probs = candidate_probs
                        current_metrics = cand_metrics
                        current_loss = cand_loss
                        record_step(mode, iteration, cand_loss, cand_metrics, candidate_probs, current_tokens, cand_out)
                if not accepted:
                    steps.append(_trajectory_step(mode, iteration, current_loss, current_metrics, 0.0, False))

        init_probs = torch.softmax(logits.detach().masked_fill(~allowed_aa_tensor, -1e9), dim=-1)
        init_tokens = init_probs.argmax(dim=-1).cpu().numpy()
        init_out, init_obj, init_metrics = eval_forward(init_probs, enable_grad=False, recycles=num_recycles)
        record_step("initial", 0, float(init_obj.loss.detach().item()), init_metrics, init_probs, init_tokens, init_out)

        algorithm = advanced.design_algorithm
        if algorithm == "4stage":
            gate_passed = run_soft_stage(
                "logits",
                int(stages.stage1_iterations),
                float(stages.stage1_e_soft),
                gate_threshold=float(stages.stage1_plddt_threshold),
                gate_label="Trajectory_logits_pLDDT",
            )
            if gate_passed:
                beta_sheet = False
                if best_output is not None and length >= 1:
                    probe_bb = _extract_backbone(best_output.final_atom_positions[0, binder_indices])
                    assignments = _secondary_structure(probe_bb, "A" * length)
                    sheet_fraction = secondary_structure_fractions(cast(Sequence[str], assignments))["sheet"]
                    beta_sheet = sheet_fraction * 100.0 > float(stages.beta_sheet_threshold)
                extra_soft = int(advanced.optimise_beta_extra_soft) if advanced.optimise_beta and beta_sheet else 0
                extra_temp = int(advanced.optimise_beta_extra_temp) if advanced.optimise_beta and beta_sheet else 0
                if advanced.optimise_beta and beta_sheet:
                    num_recycles = max(1, int(advanced.optimise_beta_recycles_design))
                remaining_logits = max(0, int(advanced.soft_iterations) - int(stages.stage1_iterations))
                if remaining_logits + extra_soft > 0:
                    gate_passed = run_soft_stage("logits", remaining_logits + extra_soft, float(stages.logits_e_soft))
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
                    run_discrete_stage("greedy", int(advanced.greedy_iterations))
        elif algorithm == "3stage":
            run_soft_stage("logits", int(advanced.soft_iterations), float(stages.logits_e_soft))
            if not terminated:
                run_soft_stage("softmax", int(advanced.temporary_iterations), float(stages.softmax_e_temp))
            if not terminated:
                run_soft_stage("one_hot", int(advanced.hard_iterations), float(stages.hard_temp), mode="hard")
        elif algorithm == "2stage":
            run_soft_stage("logits", int(advanced.soft_iterations), float(stages.logits_e_soft))
            if not terminated:
                run_discrete_stage("greedy", int(advanced.greedy_iterations))
        elif algorithm == "greedy":
            run_discrete_stage("greedy", int(advanced.greedy_iterations))
        elif algorithm == "mcmc":
            run_discrete_stage("mcmc", int(advanced.greedy_iterations))
        else:  # pragma: no cover - validated by BindCraftAdvancedConfig
            fail("value_invalid", RequestRef("design_algorithm", str(algorithm)))

        if best_tokens is None or best_output is None or best_probabilities is None:
            best_tokens = init_tokens
            best_probabilities = init_probs.detach().cpu().double().numpy()
            best_output = init_out.detach()

        final_sequence = "".join(TOKENS[int(t)] for t in best_tokens)
        full_coords = best_output.final_atom_positions[0].detach().cpu().double().numpy()
        full_mask = (best_output.final_atom_mask[0] > 0.5).cpu().numpy()
        full_backbone = full_coords[:, _BACKBONE_ATOM37, :]
        binder_backbone = full_backbone[binder_np]
        target_mask = ~prepared.binder_token_mask
        plddt_01 = floating_numpy(plddt_from_logits(best_output.plddt_logits[0].detach())) / 100.0
        final_binder_plddt = float(plddt_01[binder_np].mean())
        active_config = pool[active[0]].model.config
        pae_norm = _normalized_pae(best_output.pae_logits, active_config)
        inter_mask = (prepared.binder_token_mask[:, None] & target_mask[None, :]) | (
            target_mask[:, None] & prepared.binder_token_mask[None, :]
        )
        chain_np = chain_index.detach().cpu().numpy()
        res_np = residue_index.detach().cpu().numpy()
        clashes = _ca_clash_count(full_backbone[:, 1, :], chain_np, res_np, cutoff=float(stages.clash_cutoff))
        interface_mask = _heavy_atom_interface(
            binder_coords=full_coords[binder_np],
            binder_mask=full_mask[binder_np],
            target_coords=full_coords[target_mask],
            target_mask=full_mask[target_mask],
            cutoff=float(stages.interface_contact_cutoff),
        )
        interface_residues = tuple(int(i) for i in np.flatnonzero(interface_mask))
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

        library = configured_library() if prepared.library is None else prepared.library
        trajectory_structure, _ = _realize_complex_structure(
            base_prepared,
            sample=best_output,
            binder_tokens=best_tokens,
            binder_component_indices=prepared.binder_component_indices,
            library=library,
        )
        assignments = _secondary_structure(binder_backbone, final_sequence)
        ptm = (
            alphafold2_predicted_tm_score(best_output.pae_logits[0], base_features.residue_mask[0], active_config)
            if best_output.pae_logits is not None
            else None
        )
        iptm = (
            alphafold2_predicted_interface_tm_score(
                best_output.pae_logits[0], chain_index, base_features.residue_mask[0], active_config
            )
            if best_output.pae_logits is not None and inter_mask.any()
            else None
        )
        return BindCraftTrajectory(
            steps=tuple(steps),
            tokens=best_tokens.copy(),
            sequence=final_sequence,
            probabilities=best_probabilities,
            coordinates=binder_backbone,
            structure=trajectory_structure,
            plddt=final_binder_plddt,
            ptm=ptm,
            interface_ptm=iptm,
            pae=float(pae_norm.mean()) if pae_norm is not None and pae_norm.size else None,
            interface_pae=float(pae_norm[inter_mask].mean()) if pae_norm is not None and inter_mask.any() else None,
            secondary_structure="".join(assignments.tolist()),
            clashes=int(clashes),
            interface_residues=interface_residues,
            terminated=terminated,
            termination=termination,
            termination_label=termination_label,
            stages=tuple(stage_names),
        )

    def _sequence_candidates(
        self,
        prepared: BindCraftPipelineInput,
        *,
        trajectory: BindCraftTrajectory,
        trajectory_index: int,
        stages: BindCraftStageConfig,
        advanced: BindCraftAdvancedConfig,
        generator: torch.Generator | None,
    ) -> list[BindCraftSequenceCandidate]:
        library = configured_library() if prepared.library is None else prepared.library
        allowed_aa, omit_letters = _amino_acid_support(advanced.omit_aas)
        if not allowed_aa.any():
            fail("value_invalid", RequestRef("omit_aas", str(advanced.omit_aas)), reason="all_amino_acids_omitted")
        allowed_cids = frozenset(_AMINO_ACID_ONE_TO_THREE[TOKENS[int(t)]] for t in np.flatnonzero(allowed_aa))

        sampled: list[tuple[float | None, float | None, NDArray[np.int64]]] = []
        if advanced.enable_mpnn:
            system = trajectory.structure.system
            binder_refs = system.component_refs(prepared.binder_component_indices)
            interface_set = set(trajectory.interface_residues)
            design_refs = tuple(
                ref for pos, ref in enumerate(binder_refs) if not (advanced.mpnn_fix_interface and pos in interface_set)
            )
            if not design_refs:
                sampled = [(None, None, trajectory.tokens.copy())]
            else:
                conditions = (AllowedResidueIdentities(positions=design_refs, component_ids=allowed_cids),)
                mpnn_result = self.mpnn.design(
                    trajectory.structure,
                    design=PositionSelection(components=design_refs),
                    conditions=conditions,
                    num_candidates=int(advanced.num_seqs),
                    temperature=float(advanced.sampling_temp),
                    coordinate_noise=float(advanced.backbone_noise),
                    library=library,
                    generator=generator,
                )
                seen: set[str] = set()
                for cand in mpnn_result.candidates:
                    cand_classes = (
                        token_classes(cand.target.system).token[prepared.binder_component_indices].astype(np.int64)
                    )
                    seq = "".join(TOKENS[int(t)] for t in cand_classes)
                    if seq in seen:
                        continue
                    if advanced.force_reject_aa and any(letter in seq for letter in omit_letters):
                        continue
                    seen.add(seq)
                    mpnn_score = float(cand.scores["designed_sequence_nll"].value)
                    recovery = float(np.mean(cand_classes == trajectory.tokens))
                    sampled.append((mpnn_score, recovery, cand_classes))
                sampled.sort(key=lambda item: (math.inf if item[0] is None else item[0], -(item[1] or 0.0)))
        else:
            sampled = [(None, None, trajectory.tokens.copy())]

        complex_recycles = max(1, int(advanced.num_recycles_validation))
        if advanced.optimise_beta and trajectory.termination_label == "":
            assignments = _secondary_structure(trajectory.coordinates, trajectory.sequence)
            sheet_fraction = secondary_structure_fractions(cast(Sequence[str], assignments))["sheet"]
            if sheet_fraction * 100.0 > float(stages.beta_sheet_threshold):
                complex_recycles = max(1, int(advanced.optimise_beta_recycles_valid))

        return [
            self._validate_sequence(
                prepared,
                trajectory=trajectory,
                trajectory_index=trajectory_index,
                tokens=tokens,
                advanced=advanced,
                stages=stages,
                complex_recycles=complex_recycles,
                mpnn_score=mpnn_score,
                mpnn_recovery=recovery,
                library=library,
            )
            for mpnn_score, recovery, tokens in sampled
        ]

    def _validate_sequence(
        self,
        prepared: BindCraftPipelineInput,
        *,
        trajectory: BindCraftTrajectory,
        trajectory_index: int,
        tokens: NDArray[np.int64],
        advanced: BindCraftAdvancedConfig,
        stages: BindCraftStageConfig,
        complex_recycles: int,
        mpnn_score: float | None,
        mpnn_recovery: float | None,
        library: ComponentLibrary,
    ) -> BindCraftSequenceCandidate:
        routing = self._route_af2(advanced)
        use_multimer_val = bool(routing.multimer_validation)
        pool: tuple[AlphaFold2MultimerPipeline | AlphaFold2Pipeline, ...] = (
            self._multimers if use_multimer_val else self._monomers
        )
        active = [int(i) for i in routing.prediction_models if 0 <= int(i) < len(pool)]
        if not active:
            fail(
                "value_invalid",
                RequestRef("prediction_models", str(routing.prediction_models)),
                reason="empty_active_pool",
            )
        base_prepared: PreparedInput[AlphaFold2MultimerInput] | PreparedInput[AlphaFold2Input] = (
            prepared.multimer_prepared if use_multimer_val else prepared.monomer_complex_prepared
        )
        sequence = "".join(TOKENS[int(t)] for t in tokens)
        binder_np = np.flatnonzero(prepared.binder_token_mask)
        target_mask = ~prepared.binder_token_mask
        device = base_prepared.features.residue_mask.device
        dtype = base_prepared.features.token_features.dtype
        binder_indices = torch.from_numpy(binder_np).to(device=device, dtype=torch.long)
        binder_probs = _one_hot_probabilities(tokens, dtype=dtype, device=device)

        val_features = _mask_template_features(
            base_prepared.features,
            rm_seq=advanced.rm_template_seq_predict,
            rm_sc=advanced.rm_template_sc_predict,
        )
        complex_input = _inject_sequence(
            val_features,
            binder_indices=binder_indices,
            binder_probs=binder_probs,
            use_multimer=use_multimer_val,
        )
        if advanced.predict_initial_guess or advanced.predict_bigbang:
            complex_input = _attach_binder_template(
                complex_input,
                binder_indices=binder_indices,
                trajectory_backbone=trajectory.coordinates,
            )

        binder_residues = tuple(_AMINO_ACID_ONE_TO_THREE[c] for c in sequence)
        binder_system, _, _ = build_system(
            Recipe(
                {prepared.binder_instance_id: PolymerSequence("polypeptide(L)", binder_residues)},
                {prepared.binder_instance_id: prepared.binder_instance_id},
            ),
            library,
        )
        binder_structure = Structure.unobserved(binder_system)

        per_model_stats: dict[int, dict[str, Any]] = {}
        best_model = active[0] + 1
        best_plddt_val = -math.inf
        best_structure: Structure | None = None
        best_record: DesignRecord | None = None
        best_plddt_vec: NDArray[np.float64] = np.zeros(len(prepared.binder_token_mask), dtype=np.float64)
        best_interface_aa: dict[str, int] = dict.fromkeys(_FILTER_AA_ORDER, 0)
        best_interface_residues = ""

        base_target_bb = (
            val_features.template_all_atom_positions[0, 0, target_mask][:, _BACKBONE_ATOM37].detach().cpu().numpy()
        ).astype(np.float64)
        base_target_ca_valid = (
            val_features.template_all_atom_mask[0, 0, target_mask][:, _BACKBONE_ATOM37].detach().cpu().numpy()[:, 1]
            > 0.5
        )
        chain_index = (
            complex_input.chain_index[0]
            if isinstance(complex_input, AlphaFold2MultimerInput)
            else torch.from_numpy(prepared.binder_token_mask.astype(np.int64)).to(device=device)
        )
        inter_mask = (prepared.binder_token_mask[:, None] & target_mask[None, :]) | (
            target_mask[:, None] & prepared.binder_token_mask[None, :]
        )

        for idx in active:
            model_num = idx + 1
            pipe = pool[idx]
            with torch.no_grad():
                complex_out = cast(AlphaFold2Output, pipe.model(complex_input, num_recycles=complex_recycles))
                binder_prep = pipe.processor.prepare_input(binder_structure, templates=())
                binder_out = cast(AlphaFold2Output, pipe.model(binder_prep.features, num_recycles=complex_recycles))

            complex_struct, complex_record = _realize_complex_structure(
                base_prepared,
                sample=complex_out,
                binder_tokens=tokens,
                binder_component_indices=prepared.binder_component_indices,
                library=library,
            )
            full_coords = complex_out.final_atom_positions[0].detach().cpu().double().numpy()
            full_mask = (complex_out.final_atom_mask[0] > 0.5).cpu().numpy()
            complex_bb = full_coords[:, _BACKBONE_ATOM37, :]
            binder_bb = complex_bb[binder_np]
            target_bb = complex_bb[target_mask]
            complex_plddt = floating_numpy(plddt_from_logits(complex_out.plddt_logits[0].detach())) / 100.0
            binder_plddt = complex_plddt[binder_np]

            interface_mask = _heavy_atom_interface(
                binder_coords=full_coords[binder_np],
                binder_mask=full_mask[binder_np],
                target_coords=full_coords[target_mask],
                target_mask=full_mask[target_mask],
                cutoff=float(stages.interface_contact_cutoff),
            )
            interface_indices = np.flatnonzero(interface_mask)
            interface_nres = int(len(interface_indices))
            interface_residues = ",".join(f"B{int(pos) + 1}" for pos in interface_indices)
            interface_aa = dict.fromkeys(_FILTER_AA_ORDER, 0)
            for pos in interface_indices:
                interface_aa[sequence[int(pos)]] += 1
            hydrophobic_count = sum(interface_aa.get(aa, 0) for aa in _HYDROPHOBIC_AA)
            interface_hydrophobicity = hydrophobic_count / interface_nres * 100.0 if interface_nres > 0 else None

            unrelaxed_clashes = _inter_chain_heavy_clashes(
                binder_coords=full_coords[binder_np],
                binder_mask=full_mask[binder_np],
                target_coords=full_coords[target_mask],
                target_mask=full_mask[target_mask],
                cutoff=2.4,
            )
            pae_norm = _normalized_pae(complex_out.pae_logits, pipe.model.config)
            ptm = (
                alphafold2_predicted_tm_score(
                    complex_out.pae_logits[0], complex_input.residue_mask[0], pipe.model.config
                )
                if complex_out.pae_logits is not None
                else None
            )
            iptm = (
                alphafold2_predicted_interface_tm_score(
                    complex_out.pae_logits[0], chain_index, complex_input.residue_mask[0], pipe.model.config
                )
                if complex_out.pae_logits is not None and inter_mask.any()
                else None
            )
            binder_only_bb = _extract_backbone(binder_out.final_atom_positions[0])
            binder_only_plddt = floating_numpy(plddt_from_logits(binder_out.plddt_logits[0].detach())) / 100.0
            binder_only_pae = _normalized_pae(binder_out.pae_logits, pipe.model.config)
            binder_only_ptm = (
                alphafold2_predicted_tm_score(
                    binder_out.pae_logits[0], binder_prep.features.residue_mask[0], pipe.model.config
                )
                if binder_out.pae_logits is not None
                else None
            )
            binder_rmsd = _kabsch_rmsd(binder_only_bb[:, 1, :], binder_bb[:, 1, :])
            hotspot_rmsd = _unaligned_rmsd(binder_bb[:, 1, :], trajectory.coordinates[:, 1, :])
            target_rmsd = (
                _kabsch_rmsd(target_bb[base_target_ca_valid, 1, :], base_target_bb[base_target_ca_valid, 1, :])
                if base_target_ca_valid.any()
                else None
            )
            ss_details = _secondary_structure_details(binder_bb, sequence, binder_plddt, interface_mask)
            mean_plddt = float(complex_plddt.mean())

            model_metrics: dict[str, Any] = {
                "pLDDT": mean_plddt,
                "pTM": ptm,
                "i_pTM": iptm,
                "pAE": float(pae_norm.mean()) if pae_norm is not None and pae_norm.size else None,
                "i_pAE": float(pae_norm[inter_mask].mean()) if pae_norm is not None and inter_mask.any() else None,
                "i_pLDDT": float(binder_plddt[interface_mask].mean()) if interface_mask.any() else None,
                "ss_pLDDT": ss_details["ss_plddt"],
                "Unrelaxed_Clashes": unrelaxed_clashes,
                "Interface_Hydrophobicity": interface_hydrophobicity,
                "n_InterfaceResidues": interface_nres,
                "Interface_Helix%": ss_details["interface_helix"],
                "Interface_BetaSheet%": ss_details["interface_sheet"],
                "Interface_Loop%": ss_details["interface_loop"],
                "Binder_Helix%": ss_details["binder_helix"],
                "Binder_BetaSheet%": ss_details["binder_sheet"],
                "Binder_Loop%": ss_details["binder_loop"],
                "Hotspot_RMSD": hotspot_rmsd,
                "Target_RMSD": target_rmsd,
                "Binder_pLDDT": float(binder_only_plddt.mean()),
                "Binder_pTM": binder_only_ptm,
                "Binder_pAE": (
                    float(binder_only_pae.mean()) if binder_only_pae is not None and binder_only_pae.size else None
                ),
                "Binder_RMSD": binder_rmsd,
                "InterfaceAAs": dict(interface_aa),
            }
            per_model_stats[model_num] = model_metrics
            if mean_plddt > best_plddt_val:
                best_plddt_val = mean_plddt
                best_model = model_num
                best_structure = complex_struct
                best_record = complex_record
                best_plddt_vec = complex_plddt
                best_interface_aa = dict(interface_aa)
                best_interface_residues = interface_residues

        statistics: dict[str, Any] = {}
        for key in _SCORE_SPECS:
            values = [
                float(per_model_stats[m][key])
                for m in _MODEL_NUMBERS
                if m in per_model_stats and per_model_stats[m][key] is not None
            ]
            avg = round(float(np.mean(values)), 2) if values else None
            statistics[key] = avg
            statistics[f"Average_{key}"] = avg
            for m in _MODEL_NUMBERS:
                if m in per_model_stats and per_model_stats[m][key] is not None:
                    statistics[f"{m}_{key}"] = round(float(per_model_stats[m][key]), 2)
                else:
                    statistics[f"{m}_{key}"] = None
        for key in _UNAVAILABLE_METRICS:
            statistics[key] = None
            statistics[f"Average_{key}"] = None
            for m in _MODEL_NUMBERS:
                statistics[f"{m}_{key}"] = None

        aa_models = [per_model_stats[m]["InterfaceAAs"] for m in _MODEL_NUMBERS if m in per_model_stats]
        statistics["Average_InterfaceAAs"] = {
            aa: round(float(np.mean([d[aa] for d in aa_models])), 2) for aa in _FILTER_AA_ORDER
        }
        statistics["InterfaceAAs"] = dict(best_interface_aa)
        for m in _MODEL_NUMBERS:
            statistics[f"{m}_InterfaceAAs"] = dict(per_model_stats[m]["InterfaceAAs"]) if m in per_model_stats else None
        statistics["MPNN_score"] = None if mpnn_score is None else round(float(mpnn_score), 2)
        statistics["MPNN_seq_recovery"] = None if mpnn_recovery is None else round(float(mpnn_recovery), 2)

        assert best_structure is not None
        # Relaxation is not executed here, so pass ``None`` for relaxed clashes.
        notes = validate_design_sequence(sequence, None, advanced)
        return BindCraftSequenceCandidate(
            trajectory_index=trajectory_index,
            sequence=sequence,
            tokens=np.asarray(tokens, dtype=np.int64),
            statistics=statistics,
            interface_aa=best_interface_aa,
            interface_residues=best_interface_residues,
            notes=notes,
            mpnn_score=mpnn_score,
            mpnn_seq_recovery=mpnn_recovery,
            best_model=best_model,
            structure=best_structure,
            plddt=best_plddt_vec,
            record=best_record,
        )

    def _resolve_stage_config(self, overrides: Mapping[str, Any] | None) -> BindCraftStageConfig:
        stage = self.config.stages
        if not overrides:
            return stage
        resolved = stage.copy()
        for name, value in overrides.items():
            if not hasattr(resolved, name):
                fail("value_invalid", RequestRef("stage_overrides", name))
            setattr(resolved, name, value)
        resolved.validate()
        return resolved

    def _resolve_advanced_config(self, overrides: Mapping[str, Any] | None) -> BindCraftAdvancedConfig:
        advanced = self.config.advanced
        if not overrides:
            return advanced
        resolved = advanced.copy()
        for name, value in overrides.items():
            if name in _WEIGHT_OVERRIDES:
                continue
            if not hasattr(resolved, name):
                fail("value_invalid", RequestRef("advanced_overrides", name))
            setattr(resolved, name, value)
        resolved.validate()
        return resolved

    def _objective_weight_overrides(self, overrides: Mapping[str, Any] | None) -> dict[str, float]:
        if not overrides:
            return {}
        return {_WEIGHT_OVERRIDES[name]: float(value) for name, value in overrides.items() if name in _WEIGHT_OVERRIDES}


def from_binder(num_binder_residues: int, target: Sequence[TargetChain] = ()) -> PlacementSpec:
    r"""Build the placement specification of one fixed-length generated protein binder after target spans."""
    if num_binder_residues <= 0:
        fail("value_invalid", RequestRef("num_binder_residues", str(num_binder_residues)))
    placement: PlacementSpec = {}
    for instance_id, crops in target:
        intervals = tuple(crops)
        if not intervals or instance_id in placement:
            fail("value_invalid", RequestRef("target", instance_id))
        group: dict[str, GeneratedSegment | ExistingSpan] = {}
        for start, stop in intervals:
            if not 0 <= start < stop:
                fail("value_invalid", RequestRef(f"target[{instance_id}]", f"({start}, {stop})"), half_open=True)
            placement_id = instance_id if len(intervals) == 1 else f"{instance_id}#{start}_{stop}"
            if placement_id in group:
                fail("value_invalid", RequestRef(f"target[{instance_id}]", f"({start}, {stop})"), repeated=True)
            group[placement_id] = ExistingSpan(instance_id, start, stop)
        placement[instance_id] = group
    label = _BINDER_LABEL
    taken = set(placement) | {placement_id for group in placement.values() for placement_id in group}
    while label in taken:
        label += "_"
    placement[label] = {label: GeneratedSegment("protein", num_binder_residues, num_binder_residues)}
    return placement


def to_binder(placement: PlacementSpec) -> tuple[int, list[TargetChain]]:
    r"""Decode the binder length and target chains declared by a placement specification."""
    validate_placement(placement)
    groups = list(placement.items())
    if not groups:
        fail("value_invalid", RequestRef("placement", "{}"))
    label, values = groups[-1][0], tuple(groups[-1][1].values())
    binder = values[0] if len(values) == 1 else None
    if not isinstance(binder, GeneratedSegment) or binder.polymer_type != "protein":
        fail("value_invalid", RequestRef("placement", label), invariant="one_generated_protein_binder")
    if binder.min_length != binder.max_length or binder.max_length <= 0:
        fail("value_invalid", RequestRef("placement", label), invariant="one_fixed_positive_length")
    targets: list[TargetChain] = []
    for group, placements in groups[:-1]:
        spans = tuple(placements.values())
        instances = {span.instance_id for span in spans if isinstance(span, ExistingSpan)}
        if len(instances) != 1 or len(spans) != len([span for span in spans if isinstance(span, ExistingSpan)]):
            fail("value_invalid", RequestRef("placement", group), invariant="spans_of_one_source_instance")
        crops = [(span.start, span.stop) for span in spans if isinstance(span, ExistingSpan)]
        if any(start >= stop for start, stop in crops):
            fail("value_invalid", RequestRef("placement", group), invariant="half_open_spans")
        targets.append((instances.pop(), crops))
    return binder.max_length, targets


def validate_design_sequence(
    sequence: str,
    num_clashes: int | None,
    advanced_settings: BindCraftAdvancedConfig | Mapping[str, Any],
) -> tuple[str, ...]:
    r"""Return BindCraft sequence notes for relaxed clashes, omitted amino acids, and UV absorption."""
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


def check_filters(statistics: Mapping[str, Any], filters: BindCraftFilterConfig) -> list[str]:
    r"""Evaluate the BindCraft filter table against one design's statistics, skipping ``None`` values."""
    unmet: list[str] = []
    interface_aa_keys = {f"{prefix}InterfaceAAs" for prefix in ("Average_", "1_", "2_", "3_", "4_", "5_")}
    for label, condition in filters.items():
        if label in interface_aa_keys:
            counts = statistics.get(label)
            if not isinstance(counts, Mapping):
                continue
            for aa in _FILTER_AA_ORDER:
                threshold_config = getattr(condition, aa, None)
                if threshold_config is None or getattr(threshold_config, "threshold", None) is None:
                    continue
                value = counts.get(aa)
                if value is not None and not threshold_config.passes(float(value)):
                    unmet.append(f"{label}_{aa}")
            continue
        if getattr(condition, "threshold", None) is None:
            continue
        value = statistics.get(label)
        if value is not None and not condition.passes(float(value)):
            unmet.append(label)
    return unmet


@dataclass(frozen=True)
class _Problem:
    structure: Structure
    target_only: Structure | None
    generated: NDArray[np.int64]
    source_component: NDArray[np.int64]


def _assemble(values: Sequence[Structure]) -> tuple[Structure, tuple[ProjectionMap, ...]]:
    system, maps = union([value.system for value in values])
    joined = Structure.unobserved(system)
    for value, projection in zip(values, maps, strict=True):
        placed = np.flatnonzero(value.coordinate_mask)
        evidence = value.coordinate_evidence[placed]
        for code in np.unique(evidence).tolist():
            rows = placed[evidence == code]
            atoms = projection.atom[rows]
            scope = np.zeros(len(joined.coordinates), dtype=bool)
            scope[atoms] = True
            joined, _ = replace_coordinates(
                joined, atoms, value.coordinates[rows], scope=scope, evidence=CoordinateEvidence(int(code))
            )
    return joined, maps


def _unique_symbol(stem: str, taken: frozenset[str]) -> str:
    symbol = stem
    while symbol in taken:
        symbol += "_"
    return symbol


def _target_atoms(system: MolecularSystem, targets: Sequence[TargetChain]) -> NDArray[np.bool_]:
    keep = np.zeros(len(system.atom_symbol), dtype=bool)
    pointer = system.instance_component_ptr
    for instance_id, crops in targets:
        instance = int(system.instance_index([instance_id])[0])
        if instance < 0:
            fail("request_invalid_positions", RequestRef("placement", instance_id))
        start, stop = int(pointer[instance]), int(pointer[instance + 1])
        for first, last in crops:
            if start + last > stop:
                fail("request_invalid_positions", RequestRef("placement", f"{instance_id}[{first}, {last})"))
            atoms = system.component_atom_ptr[[start + first, start + last]]
            keep[atoms[0] : atoms[1]] = True
    if not keep.any():
        instance_id, ((first, last), *_) = targets[0]
        fail("request_invalid_positions", RequestRef("placement", f"{instance_id}[{first}, {last})"), reason="no_atoms")
    return keep


def _build_problem(
    structure: Structure | None,
    targets: Sequence[TargetChain],
    length: int,
    library: ComponentLibrary | None,
) -> _Problem:
    parts: list[Structure] = []
    cropped: ProjectionMap | None = None
    target_only: Structure | None = None
    taken: frozenset[str] = frozenset()
    if targets:
        if structure is None:
            fail("request_invalid_positions", RequestRef("placement", targets[0][0]), reason="no_structure")
        target_only, cropped = project_atoms(structure, _target_atoms(structure.system, targets))
        parts.append(target_only)
        symbols = structure.system.symbols()
        taken = frozenset(symbols["instance"]) | frozenset(symbols["entity"])
    symbol = _unique_symbol(_BINDER_INSTANCE, taken)
    binder, _, _ = build_system(
        Recipe({symbol: PolymerSequence("polypeptide(L)", (_GENERATED_COMPONENT,) * length)}, {symbol: symbol}),
        library,
    )
    parts.append(Structure.unobserved(binder))
    joined, maps = _assemble(parts)
    source_component = (
        np.zeros(0, dtype=np.int64)
        if structure is None
        else np.full(len(structure.system.component_symbol), -1, dtype=np.int64)
    )
    if cropped is not None:
        row = cropped.component
        held = np.append(np.diff(parts[0].system.component_atom_ptr) > 0, False)
        kept = held[row]
        source_component[kept] = maps[0].component[row[kept]]
    return _Problem(joined, target_only, maps[-1].component, source_component)


def _residue_layout(system: MolecularSystem) -> TokenLayout:
    component = pointer_to_index(system.component_atom_ptr)
    holds = np.zeros(len(system.component_symbol), dtype=bool)
    holds[component[system.reference_atom_names() == "CA"]] = True
    return token_layout(system, ALPHAFOLD2_LAYOUT, atom_mask=holds[component])


def _resolve_hotspots(
    structure: Structure | None, problem: _Problem, conditions: Sequence[Hotspot]
) -> NDArray[np.int64]:
    references = [residue for condition in conditions for residue in condition.residues]
    if not references:
        return np.zeros(0, dtype=np.int64)
    if structure is None or any(not isinstance(residue, ComponentRef) for residue in references):
        fail("request_invalid_positions", RequestRef("conditions", str(references[0])))
    source = structure.system.component_index(cast(Sequence[ComponentRef], references))
    if (source < 0).any():
        fail("request_invalid_positions", RequestRef("conditions", str(references[int(np.argmin(source))])))
    found = problem.source_component[source]
    if (found < 0).any():
        fail(
            "request_invalid_positions",
            RequestRef("conditions", str(references[int(np.argmin(found))])),
            cropped=True,
        )
    return found


def _target_templates(
    problem_structure: Structure,
    target_token_mask: NDArray[np.bool_],
    layout: TokenLayout,
) -> tuple[Template, ...]:
    if not target_token_mask.any() or not problem_structure.coordinate_mask.any():
        return ()
    system = problem_structure.system
    s = system.arrays()
    symbols = system.symbols()
    classes = token_classes(system)
    instance_of_component = pointer_to_index(s["instance_component_ptr"])
    target_instances = list(dict.fromkeys(instance_of_component[layout.token_component[target_token_mask]].tolist()))
    component_ptr, atom_ptr = s["instance_component_ptr"], s["component_atom_ptr"]
    parent_ptr, entity_of = s["component_definition_parent_ptr"], s["instance_entity"]
    chains: dict[str, ChainCoordinates] = {}
    alignments: list[TemplateAlignment] = []
    for instance in target_instances:
        start, stop = int(component_ptr[instance]), int(component_ptr[instance + 1])
        first, last = int(atom_ptr[start]), int(atom_ptr[stop])
        coord_mask = problem_structure.coordinate_mask[first:last]
        if not coord_mask.any():
            continue
        entity_idx = int(entity_of[instance])
        if not (known(s["entity_type_state"][entity_idx]) and s["entity_type"][entity_idx] == EntityType.POLYMER):
            continue
        instance_id, entity_id = symbols["instance"][instance], symbols["entity"][entity_idx]
        polymer_type = int(s["entity_polymer_type"][entity_idx])
        chains[instance_id] = ChainCoordinates(
            polymer_type=symbols["polymer_type"][polymer_type] if polymer_type >= 0 else None,
            component_ids=tuple(symbols["component"][int(s["component_symbol"][c])] for c in range(start, stop)),
            token_class=classes.token[start:stop],
            encoding=classes.encoding[start:stop],
            atom_name=s["atom_symbol"][first:last],
            atom_symbols=symbols["atom"],
            component_index=np.repeat(np.arange(stop - start, dtype=np.int64), np.diff(atom_ptr[start : stop + 1])),
            coordinates=problem_structure.coordinates[first:last],
            coordinate_mask=coord_mask,
            parent_component_ids=tuple(
                tuple(
                    symbols["parent"][int(p)]
                    for p in s["component_definition_parent"][parent_ptr[c] : parent_ptr[c + 1]]
                )
                for c in range(start, stop)
            ),
        )
        alignments.append(
            TemplateAlignment(entity_id, instance_id, instance_id, tuple((i, i) for i in range(stop - start)))
        )
    if not alignments:
        return ()
    return (Template(PolymerCoordinates(chains), tuple(alignments)),)


def _prepare_monomer_complex(
    structure: Structure,
    layout: TokenLayout,
    *,
    binder_token_mask: NDArray[np.bool_],
    templates: Sequence[Template],
    processor: AlphaFold2Processor,
) -> PreparedInput[AlphaFold2Input]:
    system = structure.system
    slots = slot_map(system, layout, ALPHAFOLD2_LAYOUT)
    accepted = gate(structure, slots, ALPHAFOLD2_GATING)
    instance = pointer_to_index(system.instance_component_ptr)[layout.token_component]
    position = layout.token_component - system.instance_component_ptr[instance]
    chains = list(dict.fromkeys(instance[~binder_token_mask].tolist())) + list(
        dict.fromkeys(instance[binder_token_mask].tolist())
    )
    start_map: dict[int, int] = {}
    offset = 0
    for chain in chains:
        start_map[chain] = offset
        offset += int(position[instance == chain].max()) + 50
    residue_index = np.array([start_map[i] for i in instance.tolist()], dtype=np.int64) + position

    standard = np.isin(layout.token_class, residue_constants.AMINO_ACID_TOKEN_IDS)
    classes_np = np.where(standard, layout.token_class.astype(np.int64), TOKEN_INDEX["X"])
    msa_tokens_np = _HHBLITS_CLASSES[layout.token_class[None].astype(np.int64)]
    deletions_np = np.zeros((1, len(classes_np)), dtype=np.uint32)
    count = len(classes_np)
    device, dtype = processor.device, processor.dtype

    if not templates:
        templated = {
            "template_mask": torch.zeros(1, dtype=dtype),
            "template_residue_type_ids": torch.full((1, count), _GAP_TOKEN, dtype=torch.long),
            "template_all_atom_positions": torch.zeros(1, count, _ATOMS, 3, dtype=dtype),
            "template_all_atom_mask": torch.zeros(1, count, _ATOMS, dtype=dtype),
            "template_torsion_angles_sin_cos": torch.zeros(1, count, 7, 2, dtype=dtype),
            "template_alternative_torsion_angles_sin_cos": torch.zeros(1, count, 7, 2, dtype=dtype),
            "template_torsion_angles_mask": torch.zeros(1, count, 7, dtype=dtype),
        }
    else:
        token_of = np.full(len(system.component_symbol), -1, dtype=np.int64)
        token_of[layout.token_component] = np.arange(count)
        pointer = system.instance_component_ptr
        types = np.full((len(templates), count), _GAP_TOKEN, dtype=np.int64)
        positions = np.zeros((len(templates), count, _ATOMS, 3), dtype=np.float64)
        present = np.zeros((len(templates), count, _ATOMS), dtype=bool)
        chain_ids = np.full_like(types, -1)
        src_indices = np.full_like(types, -1)
        for t, template in enumerate(templates):
            chain_lookup = {key: i for i, key in enumerate(template.coordinates.chains)}
            for alignment in template.alignments:
                assert alignment.target_instance_id is not None
                chain = template.coordinates.chains[alignment.template_instance_id]
                inst_idx = int(system.instance_index([alignment.target_instance_id])[0])
                pairs = np.array(alignment.residue_pairs, dtype=np.int64)
                tokens = token_of[pointer[inst_idx] + pairs[:, 0]]
                src, tokens = pairs[tokens >= 0, 1], tokens[tokens >= 0]
                chain_ids[t, tokens] = chain_lookup[alignment.template_instance_id]
                src_indices[t, tokens] = src
                types[t, tokens] = _HHBLITS_CLASSES[chain.token_class[src].astype(np.int64)]
                positions[t, tokens], present[t, tokens] = chain.gather(src, residue_constants.atom_types)
                selenium = np.array([chain.component_ids[p] == "MSE" for p in src.tolist()], dtype=bool)
                if selenium.any():
                    se, seen = chain.gather(src[selenium], ("SE",))
                    positions[t, tokens[selenium], _SD_INDEX] = se[:, 0]
                    present[t, tokens[selenium], _SD_INDEX] = seen[:, 0]
        links = (chain_ids[:, 1:] == chain_ids[:, :-1]) & (np.diff(src_indices, axis=1) == 1)
        types_t = torch.from_numpy(types)
        pos_t = torch.from_numpy(positions)
        pres_t = torch.from_numpy(present)
        table = torch.as_tensor(residue_constants.AMINO_ACID_TYPE_BY_TOKEN)[types_t]
        unknown = ((0.0, 0.0, 0.0, 0.0),)
        torsion, alternative, torsion_mask = atom37_to_torsion_angles(
            pos_t,
            pres_t,
            chi_atom_indices=torch.as_tensor(residue_constants.AMINO_ACID_CHI_ATOM_INDICES)[table],
            chi_angles_mask=torch.tensor((*residue_constants.chi_angles_mask, *unknown), dtype=torch.bool)[table],
            chi_pi_periodic=torch.tensor((*residue_constants.chi_pi_periodic, *unknown), dtype=torch.bool)[table],
        )
        torsion_mask[..., 1:, :2] &= torch.from_numpy(links)[..., None]
        templated = {
            "template_mask": torch.ones(len(templates), dtype=dtype),
            "template_residue_type_ids": types_t,
            "template_all_atom_positions": pos_t.to(dtype=dtype),
            "template_all_atom_mask": pres_t.to(dtype=dtype),
            "template_torsion_angles_sin_cos": torsion.to(dtype=dtype),
            "template_alternative_torsion_angles_sin_cos": alternative.to(dtype=dtype),
            "template_torsion_angles_mask": torsion_mask.to(dtype=dtype),
        }

    classes = torch.from_numpy(classes_np)
    tokens_t = torch.from_numpy(msa_tokens_np)
    token_oh = F.one_hot(classes, len(TOKENS)).to(dtype=dtype)
    features: AlphaFold2Input = cast(Any, AlphaFold2Input)(
        token_features=torch.cat((torch.zeros(count, 1, dtype=dtype), token_oh), dim=-1)
        .to(device=device, dtype=dtype)
        .unsqueeze(0),
        residue_mask=torch.ones(count, device=device, dtype=dtype).unsqueeze(0),
        msa_deletion_counts=torch.from_numpy(deletions_np).to(device=device, dtype=dtype).unsqueeze(0),
        msa_profile=F.one_hot(tokens_t, len(TOKENS)).mean(dim=0, dtype=dtype).to(device=device).unsqueeze(0),
        residue_type_ids=torch.from_numpy(residue_constants.AMINO_ACID_TYPE_BY_TOKEN[classes_np])
        .to(device=device)
        .unsqueeze(0),
        residue_index=torch.from_numpy(residue_index).to(device=device).unsqueeze(0),
        msa_tokens=tokens_t.to(device=device).unsqueeze(0),
        template_mask=templated["template_mask"].to(device=device, dtype=dtype).unsqueeze(0),
        template_residue_type_ids=templated["template_residue_type_ids"].to(device=device).unsqueeze(0),
        template_all_atom_positions=templated["template_all_atom_positions"]
        .to(device=device, dtype=dtype)
        .unsqueeze(0),
        template_all_atom_mask=templated["template_all_atom_mask"].to(device=device, dtype=dtype).unsqueeze(0),
        template_torsion_angles_sin_cos=templated["template_torsion_angles_sin_cos"]
        .to(device=device, dtype=dtype)
        .unsqueeze(0),
        template_alternative_torsion_angles_sin_cos=templated["template_alternative_torsion_angles_sin_cos"]
        .to(device=device, dtype=dtype)
        .unsqueeze(0),
        template_torsion_angles_mask=templated["template_torsion_angles_mask"]
        .to(device=device, dtype=dtype)
        .unsqueeze(0),
        batch_size=[],
    )
    record = PreparationRecord(accepted, np.zeros(len(system.component_symbol), dtype=np.uint8))
    return PreparedInput(
        features,
        PreparationContext(structure, slots, RegenerationScope.all(system), record, spec=processor.preparation_spec),
    )


def _clone_input(features: AlphaFold2MultimerInput | AlphaFold2Input) -> Any:
    return cast(Any, cast(TensorClass, features).clone(recurse=False))


def _mask_template_features(features: AlphaFold2MultimerInput | AlphaFold2Input, *, rm_seq: bool, rm_sc: bool) -> Any:
    if not rm_seq and not rm_sc:
        return features
    updated = _clone_input(features)
    if rm_seq:
        updated.template_residue_type_ids = torch.full_like(updated.template_residue_type_ids, _GAP_TOKEN)
    if rm_sc:
        mask = updated.template_all_atom_mask.clone()
        pos = updated.template_all_atom_positions.clone()
        mask[..., 5:] = 0
        pos[..., 5:, :] = 0
        updated.template_all_atom_mask = mask
        updated.template_all_atom_positions = pos
        if hasattr(updated, "template_torsion_angles_mask"):
            tmask = updated.template_torsion_angles_mask.clone()
            tmask[..., 3:] = 0
            updated.template_torsion_angles_mask = tmask
    return updated


def _inject_sequence(
    base: AlphaFold2MultimerInput | AlphaFold2Input,
    *,
    binder_indices: Tensor,
    binder_probs: Tensor,
    use_multimer: bool,
) -> Any:
    device = base.residue_mask.device
    dtype = base.token_features.dtype
    seq_base = base.token_features if use_multimer else base.token_features[..., 1:]
    seq_probs = seq_base.index_copy(1, binder_indices, binder_probs.to(device=device, dtype=dtype).unsqueeze(0))
    token_features = seq_probs if use_multimer else torch.cat((base.token_features[..., :1], seq_probs), dim=-1)
    num_tokens = int(seq_probs.shape[1])
    zeros1 = torch.zeros((1, 1, num_tokens, 1), device=device, dtype=dtype)
    seq_row = seq_probs.unsqueeze(1)
    msa_features = torch.cat((seq_row, zeros1, zeros1, seq_row, zeros1), dim=-1)
    extra_msa_features = torch.zeros((1, 1, num_tokens, len(TOKENS) + 2), device=device, dtype=dtype)
    extra_msa_features[..., 0] = 1.0
    updated = _clone_input(base)
    updated.token_features = token_features
    updated.residue_type_ids = _AA_TYPE_BY_TOKEN.to(device=device)[seq_probs.detach().argmax(dim=-1)]
    updated.msa_features = msa_features
    updated.msa_mask = base.residue_mask.unsqueeze(1)
    updated.extra_msa_features = extra_msa_features
    updated.extra_msa_mask = torch.zeros((1, 1, num_tokens), device=device, dtype=dtype)
    return updated


def _attach_binder_template(
    features: Any,
    *,
    binder_indices: Tensor,
    trajectory_backbone: NDArray[np.float64],
) -> Any:
    updated = _clone_input(features)
    pos = updated.template_all_atom_positions.clone()
    mask = updated.template_all_atom_mask.clone()
    bb_t = torch.from_numpy(trajectory_backbone).to(device=pos.device, dtype=pos.dtype)
    for local_idx, atom37_idx in enumerate(_BACKBONE_ATOM37):
        pos[0, 0, binder_indices, atom37_idx] = bb_t[:, local_idx]
        mask[0, 0, binder_indices, atom37_idx] = 1.0
    updated.template_all_atom_positions = pos
    updated.template_all_atom_mask = mask
    updated.template_mask = torch.ones_like(updated.template_mask)
    return updated


def _pae_bin_centers(logits: Tensor, max_error_bin: float) -> Tensor:
    breaks = torch.linspace(0.0, float(max_error_bin), logits.shape[-1] - 1, device=logits.device, dtype=logits.dtype)
    step = breaks[1] - breaks[0]
    return torch.cat((breaks + step / 2.0, breaks[-1:] + 1.5 * step))


def _distogram_bin_centers(logits: Tensor) -> Tensor:
    breaks = torch.linspace(2.3125, 21.6875, logits.shape[-1] - 1, device=logits.device, dtype=logits.dtype)
    step = breaks[1] - breaks[0]
    return torch.cat((breaks + step / 2.0, breaks[-1:] + 1.5 * step))


def _contact_loss(
    dgram_logits: Tensor,
    *,
    mask_2d: Tensor,
    cutoff: float,
    num_contacts: int,
    seqsep: int = 0,
    residue_index: Tensor | None = None,
) -> Tensor:
    centers = _distogram_bin_centers(dgram_logits)
    contact_prob = (torch.softmax(dgram_logits, dim=-1) * (centers < cutoff).to(dgram_logits.dtype)).sum(dim=-1)
    dist_loss = -torch.log(contact_prob.clamp_min(1e-8))
    valid = mask_2d.to(torch.bool)
    if seqsep > 0 and residue_index is not None:
        valid = valid & ((residue_index[:, None] - residue_index[None, :]).abs() >= seqsep)
    row_has_valid = valid.any(dim=-1)
    if not row_has_valid.any():
        return dgram_logits.new_zeros(())
    k_eff = min(max(1, int(num_contacts)), int(dgram_logits.shape[0]))
    vals, _ = torch.topk(-dist_loss.masked_fill(~valid, 1e6), k=k_eff, dim=-1)
    valid_counts = valid.sum(dim=-1).clamp_min(1)
    keep = (torch.arange(k_eff, device=vals.device)[None, :] < valid_counts[:, None]) & row_has_valid[:, None]
    return ((-vals) * keep.to(vals.dtype)).sum() / keep.to(vals.dtype).sum().clamp_min(1.0)


def _bindcraft_objective(
    output: AlphaFold2Output,
    *,
    config: AlphaFold2Config | AlphaFold2MultimerConfig,
    binder_mask: Tensor,
    hotspot_mask: Tensor,
    residue_mask: Tensor,
    chain_index: Tensor,
    residue_index: Tensor,
    helicity_weight: float,
    weights: Mapping[str, float],
    advanced: BindCraftAdvancedConfig,
) -> BindCraftObjective:
    plddt_01 = plddt_from_logits(output.plddt_logits[0]) / 100.0
    plddt_loss = 1.0 - plddt_01[binder_mask].mean()
    target_mask = ~binder_mask
    dgram = output.distogram_logits[0]
    binder_indices = torch.nonzero(binder_mask, as_tuple=False).flatten()
    zero = dgram.new_zeros(())

    if output.pae_logits is not None:
        pae_logits = output.pae_logits[0]
        max_error = float(config.heads.predicted_aligned_error.max_error_bin)
        centers = _pae_bin_centers(pae_logits, max_error)
        expected_pae = (torch.softmax(pae_logits, dim=-1) * centers).sum(dim=-1) / max_error
        intra_mask = (
            binder_mask[:, None]
            & binder_mask[None, :]
            & ~torch.eye(binder_mask.shape[0], device=binder_mask.device, dtype=torch.bool)
        )
        pae_intra = expected_pae[intra_mask].mean() if intra_mask.any() else zero
        contact_target = hotspot_mask if hotspot_mask.any() else target_mask
        inter_mask = (binder_mask[:, None] & contact_target[None, :]) | (contact_target[:, None] & binder_mask[None, :])
        pae_inter = expected_pae[inter_mask].mean() if inter_mask.any() else zero
        num_res = max(int(residue_mask.sum().item()), 19)
        tm_w = tm_weight_from_pae(pae_logits, num_res, bin_centers=centers)
        rw = residue_mask.to(device=tm_w.device, dtype=tm_w.dtype)
        pw = rw.unsqueeze(-2) * (chain_index[:, None] != chain_index[None, :]).to(tm_w.dtype)
        elig = (pw.sum(dim=-1) > 0).to(tm_w.dtype) * rw
        interface_ptm = predicted_tm_score(tm_w, pair_weights=pw, reference_weights=elig)
    else:
        pae_intra = pae_inter = interface_ptm = zero

    intra_mask_2d = binder_mask[:, None] & binder_mask[None, :]
    contact_intra = _contact_loss(
        dgram,
        mask_2d=intra_mask_2d,
        cutoff=float(advanced.intra_contact_distance),
        num_contacts=int(advanced.intra_contact_number),
        seqsep=9,
        residue_index=residue_index,
    )
    contact_target = hotspot_mask if hotspot_mask.any() else target_mask
    contact_inter = _contact_loss(
        dgram,
        mask_2d=binder_mask[:, None] & contact_target[None, :],
        cutoff=float(advanced.inter_contact_distance),
        num_contacts=int(advanced.inter_contact_number),
    )

    dgram_centers = _distogram_bin_centers(dgram)
    helix_prob = (torch.softmax(dgram, dim=-1) * (dgram_centers < 6.0).to(dgram.dtype)).sum(dim=-1)
    offset3 = (residue_index[None, :] - residue_index[:, None] == 3) & intra_mask_2d
    helicity = helix_prob[offset3].mean() if offset3.any() else zero

    ca = output.final_atom_positions[0, binder_indices, _CA_INDEX]
    rg_val = torch.sqrt(((ca - ca.mean(dim=0, keepdim=True)) ** 2).sum(dim=-1).mean() + 1e-8)
    rg_loss = F.elu(rg_val - 2.38 * (float(binder_indices.numel()) ** 0.365)) if advanced.use_rg_loss else zero
    termini_loss = (
        F.relu(F.elu(torch.linalg.vector_norm(ca[0] - ca[-1]) - 7.0))
        if advanced.use_termini_distance_loss and ca.shape[0] >= 2
        else zero
    )

    loss = (
        float(weights.get("plddt", advanced.weights_plddt)) * plddt_loss
        + float(weights.get("pae_intra", advanced.weights_pae_intra)) * pae_intra
        + float(weights.get("pae_inter", advanced.weights_pae_inter)) * pae_inter
        + float(weights.get("contact_intra", advanced.weights_con_intra)) * contact_intra
        + float(weights.get("contact_inter", advanced.weights_con_inter)) * contact_inter
        + (float(weights.get("interface_ptm", advanced.weights_iptm)) if advanced.use_i_ptm_loss else 0.0)
        * (1.0 - interface_ptm)
        + float(helicity_weight) * helicity
        + (float(weights.get("radius_of_gyration", advanced.weights_rg)) if advanced.use_rg_loss else 0.0) * rg_loss
        + (float(weights.get("termini", advanced.weights_termini_loss)) if advanced.use_termini_distance_loss else 0.0)
        * termini_loss
    )
    return BindCraftObjective(
        loss=loss,
        plddt_loss=plddt_loss,
        pae_intra=pae_intra,
        pae_inter=pae_inter,
        contact_intra=contact_intra,
        contact_inter=contact_inter,
        helicity=helicity,
        interface_ptm=interface_ptm,
        radius_of_gyration=rg_val,
        rg=rg_loss,
        termini=termini_loss,
    )


def _normalized_pae(
    logits: Tensor | None, config: AlphaFold2Config | AlphaFold2MultimerConfig
) -> NDArray[np.float64] | None:
    if logits is None:
        return None
    det = logits[0].detach()
    max_error = float(config.heads.predicted_aligned_error.max_error_bin)
    centers = _pae_bin_centers(det, max_error)
    return floating_numpy((torch.softmax(det, dim=-1) * centers).sum(dim=-1) / max_error).astype(np.float64)


def _objective_metrics(
    output: AlphaFold2Output,
    objective: BindCraftObjective,
    binder_indices: Tensor,
    config: AlphaFold2Config | AlphaFold2MultimerConfig,
) -> dict[str, float | None]:
    plddt_01 = plddt_from_logits(output.plddt_logits[0].detach()) / 100.0
    ptm: float | None = None
    if output.pae_logits is not None:
        mask = torch.ones(output.plddt_logits.shape[1], device=output.plddt_logits.device, dtype=plddt_01.dtype)
        ptm = alphafold2_predicted_tm_score(output.pae_logits[0], mask, config)
    return {
        "plddt": float(plddt_01[binder_indices].mean().item()),
        "ptm": ptm,
        "interface_ptm": float(objective.interface_ptm.detach().item()) if output.pae_logits is not None else None,
        "pae_intra": float(objective.pae_intra.detach().item()) if output.pae_logits is not None else None,
        "pae_inter": float(objective.pae_inter.detach().item()) if output.pae_logits is not None else None,
        "contact_intra": float(objective.contact_intra.detach().item()),
        "contact_inter": float(objective.contact_inter.detach().item()),
        "helicity": float(objective.helicity.detach().item()),
        "radius_of_gyration": float(objective.radius_of_gyration.detach().item()),
        "termini": float(objective.termini.detach().item()),
    }


def _trajectory_step(
    stage: str,
    iteration: int,
    loss_value: float,
    metrics: Mapping[str, float | None],
    entropy: float,
    accepted: bool,
) -> BindCraftTrajectoryStep:
    return BindCraftTrajectoryStep(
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


def _extract_backbone(final_atom_positions: Tensor) -> NDArray[np.float64]:
    return final_atom_positions[:, _BACKBONE_ATOM37, :].detach().cpu().double().numpy()


def _realize_complex_structure(
    prepared: PreparedInput[Any],
    *,
    sample: AlphaFold2Output,
    binder_tokens: NDArray[np.int64],
    binder_component_indices: NDArray[np.int64],
    library: ComponentLibrary,
) -> tuple[Structure, DesignRecord]:
    coordinates = sample.final_atom_positions[0].detach().cpu().double().numpy().reshape(-1, 3)
    valid = (sample.final_atom_mask[0] > 0).cpu().numpy().reshape(-1)
    updated_structure, _ = decode_coordinates(prepared, coordinates, valid=valid)
    updated_prepared = replace(prepared, context=replace(prepared.context, structure=updated_structure))
    return produce_design(
        updated_prepared,
        np.asarray(binder_tokens, dtype=np.int64),
        positions=np.asarray(binder_component_indices, dtype=np.int64),
        table=ALPHAFOLD2_LAYOUT,
        library=library,
        policy=DesignPolicy(),
    )


def _sample_positions(length: int, count: int, generator: torch.Generator | None) -> list[int]:
    count = max(1, min(int(count), int(length)))
    device = None if generator is None else generator.device
    return [int(p) for p in torch.randperm(length, generator=generator, device=device)[:count].tolist()]


def _one_hot_probabilities(tokens: NDArray[np.int64], *, dtype: torch.dtype, device: torch.device) -> Tensor:
    token_ids = torch.from_numpy(np.asarray(tokens, dtype=np.int64)).to(device=device, dtype=torch.long)
    return F.one_hot(token_ids, len(TOKENS)).to(dtype=dtype)


def _amino_acid_support(omit_aas: str) -> tuple[NDArray[np.bool_], set[str]]:
    omit_letters = {letter.strip().upper() for letter in str(omit_aas).split(",") if letter.strip()}
    support = _STANDARD_AMINO_ACID_MASK.copy()
    for token in STANDARD_AMINO_ACID_TOKEN_IDS:
        if TOKENS[token] in omit_letters:
            support[token] = False
    return support, omit_letters


def _secondary_structure(backbone: NDArray[np.float64], sequence: str) -> NDArray[np.str_]:
    length = len(backbone)
    bonds = (
        np.zeros((2, 0), dtype=np.int64)
        if length <= 1
        else np.stack((np.arange(length - 1), np.arange(1, length)), axis=0).astype(np.int64)
    )
    donor = np.array([letter != "P" for letter in sequence], dtype=bool)
    return backbone_secondary_structure(np.asarray(backbone, dtype=np.float64), bonds, donor)


def _percentages(assignments: Sequence[str]) -> tuple[float | None, float | None, float | None]:
    if not len(assignments):
        return None, None, None
    fractions = secondary_structure_fractions(tuple(assignments))
    return (
        round(fractions["helix"] * 100.0, 2),
        round(fractions["sheet"] * 100.0, 2),
        round(fractions["loop"] * 100.0, 2),
    )


def _secondary_structure_details(
    binder_backbone: NDArray[np.float64],
    sequence: str,
    binder_plddt: NDArray[np.float64],
    interface_mask: NDArray[np.bool_],
) -> dict[str, float | None]:
    assignments = _secondary_structure(binder_backbone, sequence)
    binder_helix, binder_sheet, binder_loop = _percentages(assignments.tolist())
    interface_helix, interface_sheet, interface_loop = _percentages(assignments[interface_mask].tolist())
    non_loop = np.array([state in ("H", "E") for state in assignments.tolist()], dtype=bool)
    return {
        "binder_helix": binder_helix,
        "binder_sheet": binder_sheet,
        "binder_loop": binder_loop,
        "interface_helix": interface_helix,
        "interface_sheet": interface_sheet,
        "interface_loop": interface_loop,
        "ss_plddt": float(binder_plddt[non_loop].mean()) if non_loop.any() else None,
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
    distances = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    upper = np.triu(np.ones_like(distances, dtype=bool), k=1)
    same_chain = chain_index[:, None] == chain_index[None, :]
    same_residue = residue_index[:, None] == residue_index[None, :]
    sequential = np.abs(residue_index[:, None] - residue_index[None, :]) == 1
    return int(((distances < cutoff) & upper & ~(same_chain & (same_residue | sequential))).sum())


def _heavy_atom_interface(
    *,
    binder_coords: NDArray[np.float64],
    binder_mask: NDArray[np.bool_],
    target_coords: NDArray[np.float64],
    target_mask: NDArray[np.bool_],
    cutoff: float,
) -> NDArray[np.bool_]:
    num_binder, num_target = len(binder_coords), len(target_coords)
    if num_binder == 0 or num_target == 0:
        return np.zeros(num_binder, dtype=bool)
    target_flat = target_coords[target_mask]
    if len(target_flat) == 0:
        return np.zeros(num_binder, dtype=bool)
    binder_flat = binder_coords[binder_mask]
    if len(binder_flat) == 0:
        return np.zeros(num_binder, dtype=bool)
    dists = torch.cdist(torch.from_numpy(binder_flat), torch.from_numpy(target_flat))
    close_atoms = (dists < cutoff).any(dim=1).numpy()
    binder_res = np.repeat(np.arange(num_binder, dtype=np.int64), binder_mask.sum(axis=1))
    contact = np.zeros(num_binder, dtype=bool)
    contact[binder_res[close_atoms]] = True
    return contact


def _inter_chain_heavy_clashes(
    *,
    binder_coords: NDArray[np.float64],
    binder_mask: NDArray[np.bool_],
    target_coords: NDArray[np.float64],
    target_mask: NDArray[np.bool_],
    cutoff: float,
) -> int:
    binder_flat = binder_coords[binder_mask]
    target_flat = target_coords[target_mask]
    if len(binder_flat) == 0 or len(target_flat) == 0:
        return 0
    return int((torch.cdist(torch.from_numpy(binder_flat), torch.from_numpy(target_flat)) < cutoff).sum().item())


def _kabsch_rmsd(predicted: NDArray[np.float64], reference: NDArray[np.float64]) -> float | None:
    predicted = np.asarray(predicted, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if predicted.shape != reference.shape or len(predicted) == 0:
        return None
    if len(predicted) < 3:
        return float(np.sqrt(np.mean(np.sum((predicted - reference) ** 2, axis=-1))))
    pred_centered = predicted - predicted.mean(axis=0, keepdims=True)
    ref_centered = reference - reference.mean(axis=0, keepdims=True)
    u, _, vt = np.linalg.svd(pred_centered.T @ ref_centered)
    determinant = float(np.linalg.det(vt.T @ u.T))
    rotation = vt.T @ np.diag([1.0, 1.0, -1.0 if determinant < 0.0 else 1.0]) @ u.T
    return float(np.sqrt(np.mean(np.sum((pred_centered @ rotation.T - ref_centered) ** 2, axis=-1))))


def _unaligned_rmsd(predicted: NDArray[np.float64], reference: NDArray[np.float64]) -> float | None:
    predicted = np.asarray(predicted, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if predicted.shape != reference.shape or len(predicted) == 0:
        return None
    return float(np.sqrt(np.mean(np.sum((predicted - reference) ** 2, axis=-1))))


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
    mpnn_score = statistics.get("MPNN_score")
    if mpnn_score is not None and not math.isnan(float(mpnn_score)):
        scores["MPNN_score"] = Score(float(mpnn_score), "nat/residue", "lower")
    mpnn_recovery = statistics.get("MPNN_seq_recovery")
    if mpnn_recovery is not None and not math.isnan(float(mpnn_recovery)):
        scores["MPNN_seq_recovery"] = Score(float(mpnn_recovery), "fraction", "higher")
    return scores


class BindCraftObjective(NamedTuple):
    r"""Differentiable BindCraft hallucination objective terms computed from AlphaFold 2 outputs."""

    loss: Tensor
    plddt_loss: Tensor
    pae_intra: Tensor
    pae_inter: Tensor
    contact_intra: Tensor
    contact_inter: Tensor
    helicity: Tensor
    interface_ptm: Tensor
    radius_of_gyration: Tensor
    rg: Tensor
    termini: Tensor


@dataclass(eq=False)
class BindCraftPipelineInput:
    r"""Prepared target-binder complex shared across AlphaFold 2 and ProteinMPNN stages."""

    problem_structure: Structure
    target_structure: Structure | None
    binder_instance_id: str
    binder_length: int
    binder_component_indices: NDArray[np.int64]
    binder_token_mask: NDArray[np.bool_]
    hotspot_token_mask: NDArray[np.bool_]
    multimer_prepared: PreparedInput[AlphaFold2MultimerInput]
    monomer_complex_prepared: PreparedInput[AlphaFold2Input]
    library: ComponentLibrary | None = None


@dataclass(eq=False)
class BindCraftTrajectoryStep:
    r"""One objective and confidence evaluation along a hallucination trajectory."""

    stage: str
    iteration: int
    loss: float
    plddt: float | None = None
    ptm: float | None = None
    interface_ptm: float | None = None
    pae_intra: float | None = None
    pae_inter: float | None = None
    contact_intra: float | None = None
    contact_inter: float | None = None
    helicity: float | None = None
    radius_of_gyration: float | None = None
    termini: float | None = None
    entropy: float = 0.0
    accepted: bool = True


@dataclass(eq=False)
class BindCraftTrajectory:
    r"""A completed or terminated AlphaFold 2 binder hallucination trajectory."""

    steps: tuple[BindCraftTrajectoryStep, ...]
    tokens: NDArray[np.int64]
    sequence: str
    probabilities: NDArray[np.float64]
    coordinates: NDArray[np.float64]
    structure: Structure
    plddt: float
    ptm: float | None
    interface_ptm: float | None
    pae: float | None
    interface_pae: float | None
    secondary_structure: str
    clashes: int
    interface_residues: tuple[int, ...]
    terminated: bool
    termination: str
    termination_label: str
    stages: tuple[str, ...] = ()


@dataclass(eq=False)
class BindCraftSequenceCandidate:
    r"""One designed sequence validated across the configured AlphaFold 2 models."""

    trajectory_index: int
    sequence: str
    tokens: NDArray[np.int64]
    statistics: dict[str, Any]
    interface_aa: dict[str, int]
    interface_residues: str
    notes: tuple[str, ...]
    mpnn_score: float | None
    mpnn_seq_recovery: float | None
    best_model: int
    structure: Structure
    plddt: NDArray[np.float64]
    record: DesignRecord | None = None


@dataclass(eq=False)
class BindCraftForwardOutput:
    r"""Raw trajectories and validated sequence candidates produced by ``forward``."""

    trajectories: tuple[BindCraftTrajectory, ...]
    sequences: tuple[BindCraftSequenceCandidate, ...]


@dataclass(eq=False)
class BindCraftDesignCandidate(DesignCandidate):
    r"""One designed complex with BindCraft statistics and its design record."""

    sequence: str = ""
    record: DesignRecord | None = None
    trajectory_index: int = 0
    metrics: dict[str, Metric] = field(default_factory=dict)
    notes: tuple[str, ...] = ()
    filter_failures: tuple[str, ...] = ()


@dataclass(eq=False)
class BindCraftDesignResult(DesignResult):
    r"""Designs ranked by the first available score in ``ranking_score_names``."""

    ranking_score_names: ClassVar[tuple[str, ...]] = ("Average_i_pTM", "Average_pTM", "Average_pLDDT")

    records: tuple[DesignRecord, ...] = ()
    trajectories: tuple[BindCraftTrajectory, ...] = ()

    @property
    def best(self) -> BindCraftDesignCandidate:
        r"""Return the earliest candidate with the highest primary available ranking score."""
        if self.candidates:
            for name in self.ranking_score_names:
                if all(name in candidate.scores for candidate in self.candidates):
                    return cast(BindCraftDesignCandidate, best(self.candidates, name))
        return cast(BindCraftDesignCandidate, best(self.candidates, self.ranking_score_names[0]))
