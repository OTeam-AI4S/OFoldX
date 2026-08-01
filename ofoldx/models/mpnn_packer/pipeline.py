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

r"""Pipelines for MPNN Packer."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

from ...data.molecular import AtomSite, ComponentRef, MolecularSystem
from ...data.structure import CoordinateEvidence, Structure
from ...errors import RequestRef, fail
from ...pipelines import PairedPipeline, resolve_generator
from ...pipelines.base import task_call
from ...results import Metric, PackPrediction, PackResult
from ..design import PositionSelection
from ..preparation import PreparedInput, decode_coordinates
from ..processing import project_model_features
from .model import MpnnPackerInput, MpnnPackerModel, MpnnPackerSamplingOutput
from .processor import MpnnPackerProcessor


class MpnnPackerPipeline(PairedPipeline[MpnnPackerModel, MpnnPackerProcessor]):
    r"""
    Side-chain packing pipeline for MPNN Packer.

    Notes:
        Packing places side chains onto an observed backbone from a read structure or a design's final target.
    """

    task = "pack"

    model_architecture = "mpnn_packer"

    def prepare(
        self,
        structure: Structure,
        *,
        positions: PositionSelection = PositionSelection(),
        use_atom_context: bool = True,
        filter_by_occupancy: bool = True,
    ) -> PreparedInput[MpnnPackerInput]:
        r"""
        Prepare the structure and residue selection for packing.

        Args:
            structure: A read structure or a design's final target.
            positions: Positions to pack. Defaults to every protein residue with observed backbone coordinates
                that the atom14 tables represent.
            use_atom_context: Whether non-protein heavy atoms are visible to the packer.
            filter_by_occupancy: Whether atoms with known occupancy at or below zero are treated as unobserved.

        Returns:
            The model input, canonical target, atom correspondence, and packing scope.

        Notes:
            Template compatibility depends on the heavy-atom sites, elements, adjacency, and known boundary and
            stereochemical facts. Biological labels select model features. Unsupported modifications raise
            unsupported-capability errors. Missing prerequisites raise insufficient-information errors. Packing
            preserves the input chemical graph.
        """
        return self.processor.prepare_input(
            structure, positions=positions, use_atom_context=use_atom_context, filter_by_occupancy=filter_by_occupancy
        )

    def forward(
        self,
        prepared: PreparedInput[MpnnPackerInput],
        *,
        num_samples: int = 1,
        num_denoising_steps: int = 3,
        num_torsion_samples: int = 16,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[MpnnPackerSamplingOutput, ...]:
        r"""
        Sample side-chain coordinates from a prepared structure.

        Args:
            prepared: Prepared structure, including backbone features and packing scope.
            num_samples: Number of packed structures to generate.
            num_denoising_steps: Number of iterative side-chain denoising steps.
            num_torsion_samples: Number of torsion proposals evaluated per denoising step.
            seed: Optional integer seed, mutually exclusive with ``generator``.
            generator: Caller-owned PyTorch random generator on the sampling device.

        Returns:
            Raw side-chain samples in sampling order. An empty packing scope yields no raw samples.
        """
        input = prepared.features
        generator = resolve_generator(device=input.sequence_tokens.device, seed=seed, generator=generator)
        if num_samples <= 0:
            fail("value_invalid", RequestRef("num_samples", str(num_samples)))
        if not bool(input.pack_mask.any()):
            return ()
        return tuple(
            self.model.sample(
                input,
                num_denoising_steps=num_denoising_steps,
                num_torsion_samples=num_torsion_samples,
                generator=generator,
            )
            for _ in range(num_samples)
        )

    def postprocess(
        self,
        prepared: PreparedInput[MpnnPackerInput],
        output: Sequence[MpnnPackerSamplingOutput],
        *,
        num_samples: int,
    ) -> PackResult:
        r"""
        Construct the packed molecular targets.

        Args:
            prepared: Prepared structure, including the target and atom correspondence.
            output: Side-chain sampling tensors from ``forward``.
            num_samples: Number of unchanged targets to return when the packing scope is empty.

        Returns:
            Packed targets in sampling order. An empty packing scope yields unchanged targets.

        Notes:
            The prepared atom/torsion correspondence places each raw draw on the source target in sampling order.
            Backbone coordinates retain their source precision. Regenerated side chains lose old coordinate
            observations, and unpredicted atoms such as hydrogens become unavailable within that scope. Chi log
            densities are result metrics with explicit residue/atom references, independently of observation
            metadata.
        """
        if not bool(prepared.features.pack_mask.any()):
            return PackResult(predictions=tuple(PackPrediction(prepared.context.structure) for _ in range(num_samples)))
        return PackResult(predictions=tuple(_pack_candidate(prepared, sample) for sample in output))

    def pack(
        self,
        structure: Structure,
        *,
        positions: PositionSelection = PositionSelection(),
        use_atom_context: bool = True,
        filter_by_occupancy: bool = True,
        num_samples: int = 1,
        num_denoising_steps: int = 3,
        num_torsion_samples: int = 16,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> PackResult:
        r"""
        Pack protein side chains with MPNN Packer.

        Args:
            structure: A read structure or a design's final target.
            positions: Positions to pack. Defaults to every protein residue with observed backbone coordinates
                that the atom14 tables represent.
            use_atom_context: Whether non-protein heavy atoms are visible to the packer.
            filter_by_occupancy: Whether atoms with known occupancy at or below zero are treated as unobserved.
            num_samples: Number of packed structures to generate.
            num_denoising_steps: Number of iterative side-chain denoising steps.
            num_torsion_samples: Number of torsion proposals evaluated per denoising step.
            seed: Optional integer seed, mutually exclusive with ``generator``.
            generator: Caller-owned PyTorch random generator on the sampling device.

        Returns:
            Packed targets in sampling order.

        Raises:
            UnsupportedError: ``model_capacity`` for a selected residue the atom14 tables cannot represent.
        """
        prepared = self.prepare(
            structure, positions=positions, use_atom_context=use_atom_context, filter_by_occupancy=filter_by_occupancy
        )
        output = self.forward(
            prepared,
            num_samples=num_samples,
            num_denoising_steps=num_denoising_steps,
            num_torsion_samples=num_torsion_samples,
            seed=seed,
            generator=generator,
        )
        return self.postprocess(prepared, output, num_samples=num_samples)

    __call__ = task_call(pack)


def _pack_candidate(prepared: PreparedInput[MpnnPackerInput], packed: MpnnPackerSamplingOutput) -> PackPrediction:
    r"""Decode one sampled atom14 state onto the target structure with chi log-density metrics."""
    input, slots = prepared.features, prepared.context.slots
    system = prepared.context.structure.system
    tokens = slots.token[slots.token >= 0]
    starts = np.searchsorted(tokens, np.arange(len(slots.layout.token_component)))
    pack = input.pack_mask[0].cpu().numpy()
    mapping = input.atom14_atom_index[0].cpu().numpy()
    available = packed.atom14_mask[0].cpu().numpy() & pack[:, None] & (mapping >= 0) & (np.arange(14) >= 4)
    rows = np.flatnonzero(pack)
    where = starts[rows][:, None] + np.arange(14)
    coordinates = np.zeros((len(slots.atom), 3), dtype=np.float64)
    valid = np.zeros(len(slots.atom), dtype=bool)
    coordinates[where] = packed.atom14_coordinates[0].detach().cpu().double().numpy()[rows]
    valid[where] = available[rows]
    structure, _ = decode_coordinates(prepared, coordinates, valid=valid, evidence=CoordinateEvidence.GENERATED)

    chi_mask = input.chi_mask[0] & input.pack_mask[0][:, None]
    densities = (
        project_model_features(packed.chi_log_densities[0], chi_mask, feature="packed chi log densities")
        .detach()
        .double()
        .cpu()
        .numpy()
    )
    chi_mask = chi_mask.cpu().numpy()
    references = system.component_refs(input.component_index[0].cpu().numpy())
    metrics: dict[str, Metric] = {}
    for chi in range(4):
        chosen = np.flatnonzero(chi_mask[:, chi])
        if len(chosen):
            metrics[f"chi{chi + 1}_log_density"] = Metric(
                values=densities[chosen, chi], axis=tuple(references[row] for row in chosen), unit="nat/radian"
            )
    scored = available & (input.atom14_chi_index[0].cpu().numpy() >= 0)
    row, slot = np.nonzero(scored)
    if len(row):
        chis = input.atom14_chi_index[0].cpu().numpy()[row, slot]
        metrics["chi_log_density"] = Metric(
            values=densities[row, chis],
            axis=_atom_sites(system, mapping[row, slot], references, row),
            unit="nat/radian",
        )
    return PackPrediction(structure=structure, metrics=metrics)


def _atom_sites(
    system: MolecularSystem, atoms: np.ndarray, references: tuple[ComponentRef, ...], rows: np.ndarray
) -> tuple[AtomSite, ...]:
    r"""Build atom-site references for each scored side-chain atom."""
    names = system.text("atom", system.atom_symbol[atoms]).tolist()
    return tuple(AtomSite(references[r].instance, references[r].component, n) for r, n in zip(rows.tolist(), names))
