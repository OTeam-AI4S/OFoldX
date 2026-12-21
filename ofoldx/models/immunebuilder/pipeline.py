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

r"""Pipelines for ImmuneBuilder."""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Sequence
from functools import cache
from os import PathLike
from pathlib import Path
from typing import Any, TypeAlias, cast

import numpy as np
import torch
from danling.tensors import NestedTensor
from torch import Tensor

from ...chemistry.construction import PolymerSequence
from ...chemistry.definitions import ComponentLibrary
from ...data import residue_constants
from ...data.molecular import AtomSite, ComponentRef
from ...data.structure import CoordinateEvidence, Structure, replace_coordinates
from ...data.validation import pointer_to_index
from ...errors import RequestRef, fail
from ...functions.geometry import rigid_alignment_transform
from ...pipelines import FoldPipeline, ModelPipeline, resolve_generator
from ...pipelines.input import resolve_polymer_input
from ...results import FoldPrediction, FoldResult, Metric, Score, floating_numpy
from ..preparation import PreparedInput, decode_coordinates
from ..training import collate
from .config import ImmuneBuilderRefinementConfig
from .model import ImmuneBuilderInput, ImmuneBuilderModel, ImmuneBuilderOutput
from .processor import ImmuneBuilderProcessor

_FoldInput: TypeAlias = (
    Structure | PolymerSequence | Sequence[PolymerSequence] | Sequence[Structure] | str | PathLike[str]
)

#: C-alpha index in the shared OFoldX atom14 slot order (``N, CA, C, O, CB, ...``).
_CA_SLOT = residue_constants.AMINO_ACID_ATOM14_NAMES["ALA"].index("CA")


class ImmuneBuilderPipeline(ModelPipeline[ImmuneBuilderModel, ImmuneBuilderProcessor], FoldPipeline):
    r"""
    Structure prediction pipeline for the ImmuneBuilder model family.

    Notes:
        Each ensemble member predicts 14-slot all-atom coordinates from the 74-channel canonical token sequence
        encoding (the 72 canonical token classes and two chain-region channels). Postprocessing aligns all member
        Cα traces (shared atom14 slot ``CA``) to the first member, estimates per-residue ensemble disagreement, and
        decodes every aligned member in increasing mean squared per-residue Cα disagreement order. The
        ``ensemble_error`` score is the square root of that member's mean squared per-residue Cα disagreement from
        the ensemble mean (an RMSD in angstroms), and ``rank`` is its zero-based position in that order. The
        ``error_estimate`` metric is the per-residue 3D root-mean-square Cα disagreement across ensemble members, and
        ``model_error_estimate`` is the member's per-residue Euclidean Cα disagreement from the ensemble mean.

        When the model configuration enables refinement, :meth:`postprocess` refines each decoded ensemble member
        structure before returning it and falls back to the decoded coordinates when the optional dependencies are
        unavailable.

        A single preparation is one target with leading batch size one. :meth:`forward` and :meth:`postprocess`
        accept a sequence of prepared inputs collated with :func:`ofoldx.models.training.collate`, and
        :meth:`fold` accepts a ``Sequence[Structure]`` batch.
    """

    model_architecture = "immunebuilder"

    def prepare(
        self,
        structure: _FoldInput,
        *,
        library: ComponentLibrary | None = None,
        generator: torch.Generator | None = None,
    ) -> PreparedInput[ImmuneBuilderInput]:
        r"""
        Prepare one protein complex for ImmuneBuilder prediction.

        Args:
            structure: Target structure or one or more protein polymer sequences (also inline text or a FASTA path).
            library: Component definitions used to build structures from sequences.
            generator: Retained for the shared pipeline interface; ImmuneBuilder consumes no reference conformers.

        Returns:
            The prepared model input and its target correspondence.
        """
        resolved = resolve_polymer_input(cast(Any, structure), library=library)
        return self.processor.prepare_input(resolved, generator=generator)

    def forward(
        self,
        prepared: PreparedInput[ImmuneBuilderInput] | Sequence[PreparedInput[ImmuneBuilderInput]],
    ) -> ImmuneBuilderOutput:
        r"""
        Run every ensemble member on prepared ImmuneBuilder features.

        Args:
            prepared: Input features and correspondence returned by :meth:`prepare`, or a sequence of prepared
                inputs collated into one dense or nested batch.

        Returns:
            Batch-leading ensemble coordinates with shape ``(B, M, N, 14, 3)`` or a nested coordinates field, plus
            per-member node representations.
        """
        if isinstance(prepared, PreparedInput):
            self.processor._validate_prepared(prepared)
            features = prepared.features
        else:
            prepared_items = tuple(prepared)
            if not prepared_items:
                fail("value_invalid", RequestRef("prepared", "empty"), reason="no prepared inputs")
            for item in prepared_items:
                self.processor._validate_prepared(item)
            if len(prepared_items) == 1:
                features = prepared_items[0].features
            else:
                features = collate([item.features for item in prepared_items])
        return self.model.sample(features)

    def postprocess(
        self,
        prepared: PreparedInput[ImmuneBuilderInput] | Sequence[PreparedInput[ImmuneBuilderInput]],
        output: ImmuneBuilderOutput,
    ) -> FoldResult:
        r"""
        Align, rank, and decode ensemble predictions.

        Args:
            prepared: Prepared input whose slot correspondence maps predicted atoms to the target, or a sequence
                of prepared inputs matching a dense or nested batched output.
            output: Raw ensemble output returned by :meth:`forward`.

        Returns:
            For one prepared target, one folded prediction per ensemble member in increasing mean squared per-residue
            Cα disagreement order. For a prepared sequence, predictions are ordered by target and then by ranked
            member. The ``ensemble_error`` score is the square root of the member's mean squared per-residue Cα
            disagreement from the ensemble mean in angstroms, ``rank`` is its zero-based ranked position,
            ``error_estimate`` is the per-residue 3D root-mean-square Cα disagreement across ensemble members, and
            ``model_error_estimate`` is the member's per-residue Euclidean Cα disagreement from the ensemble mean.
            When configured, optional refinement is applied to each decoded member structure.
        """
        if not isinstance(output, ImmuneBuilderOutput):
            fail("value_invalid", RequestRef("output", type(output).__name__), expected="ImmuneBuilderOutput")
        if isinstance(prepared, PreparedInput):
            prepared_items: tuple[PreparedInput[ImmuneBuilderInput], ...] = (prepared,)
        else:
            prepared_items = tuple(prepared)
            if not prepared_items:
                fail("value_invalid", RequestRef("prepared", "empty"), reason="no prepared inputs")
        for item in prepared_items:
            self.processor._validate_prepared(item)
        coordinates = output.coordinates
        if isinstance(coordinates, NestedTensor):
            batch_size = len(coordinates)
        else:
            if coordinates.ndim != 5 or tuple(coordinates.shape[-2:]) != (14, 3):
                fail(
                    "value_invalid",
                    RequestRef("output.coordinates", str(tuple(coordinates.shape))),
                    expected="(B, M, N, 14, 3)",
                )
            batch_size = int(coordinates.shape[0])
        if batch_size != len(prepared_items):
            fail(
                "value_invalid",
                RequestRef("prepared", str(len(prepared_items))),
                expected_batch=batch_size,
            )
        predictions: list[FoldPrediction] = []
        refinement = self.model.config.refinement
        for index, item in enumerate(prepared_items):
            predictions.extend(_postprocess_one(item, coordinates[index].contiguous(), refinement))
        return FoldResult(predictions=tuple(predictions))

    def fold(
        self,
        structure: _FoldInput,
        *,
        library: ComponentLibrary | None = None,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> FoldResult:
        r"""
        Predict an ImmuneBuilder ensemble structure for one target or a batch of structures.

        Args:
            structure: Target structure or protein polymer sequences (also inline text or a FASTA path), or a
                nonempty sequence of ``Structure`` targets for a batch. A sequence of ``PolymerSequence`` remains
                one multichain target.
            library: Component definitions used to build structures from sequences.
            seed: Optional seed retained for the shared pipeline interface, mutually exclusive with
                ``generator``. Preparation and prediction are deterministic and consume no reference conformers.
            generator: Optional PyTorch generator retained for the shared pipeline interface, mutually
                exclusive with ``seed``.

        Returns:
            Folded predictions in ranked ensemble-member order, or for a structure batch one ranked ensemble block
            per target in preparation order. Optional configured refinement is applied to each decoded member
            during :meth:`postprocess`.

        Notes:
            Preparation, ensemble prediction, and optional refinement are deterministic. ``seed`` and
            ``generator`` are retained for the canonical folding-pipeline and generic Runner interface.
        """
        torch_generator = resolve_generator(device=self.processor.device, seed=seed, generator=generator)
        if _is_structure_batch(structure):
            structures = tuple(cast(Sequence[Structure], structure))
            if not structures:
                fail("value_invalid", RequestRef("structure", "empty"), reason="no targets in batch")
            prepared_items = tuple(
                self.prepare(item, library=library, generator=torch_generator) for item in structures
            )
            output = self.forward(prepared_items)
            return self.postprocess(prepared_items, output)
        prepared = self.prepare(structure, library=library, generator=torch_generator)
        output = self.forward(prepared)
        return self.postprocess(prepared, output)


class ABodyBuilder2Pipeline(ImmuneBuilderPipeline):
    r"""Antibody structure prediction pipeline for ABodyBuilder2."""

    model_architecture = "abodybuilder2"


class NanoBodyBuilder2Pipeline(ImmuneBuilderPipeline):
    r"""Nanobody structure prediction pipeline for NanoBodyBuilder2."""

    model_architecture = "nanobodybuilder2"


class TCRBuilder2Pipeline(ImmuneBuilderPipeline):
    r"""T-cell receptor structure prediction pipeline for TCRBuilder2."""

    model_architecture = "tcrbuilder2"


class TCRBuilder2PlusPipeline(ImmuneBuilderPipeline):
    r"""T-cell structure prediction pipeline for TCRBuilder2+."""

    model_architecture = "tcrbuilder2_plus"


def _is_structure_batch(structure: _FoldInput) -> bool:
    r"""Whether the fold input is a non-path sequence of separate structures."""
    if isinstance(structure, (Structure, PolymerSequence, str, bytes, PathLike)):
        return False
    if not isinstance(structure, Sequence):
        return False
    items = tuple(structure)
    return not items or all(isinstance(item, Structure) for item in items)


def _postprocess_one(
    prepared: PreparedInput[ImmuneBuilderInput],
    coordinates: Tensor,
    refinement: ImmuneBuilderRefinementConfig,
) -> list[FoldPrediction]:
    r"""Align, rank, decode, and optionally refine one ``(M, N, 14, 3)`` ensemble prediction."""
    axes = _token_axis(prepared)
    aligned, error_estimates, ranking = _rank_output(coordinates)
    ensemble_error = error_estimates.mean(0).sqrt()
    predictions: list[FoldPrediction] = []
    for rank_position, member_index in enumerate(ranking):
        structure = _decode_structure(prepared, aligned[member_index])
        if refinement.enabled:
            structure = _relax_structure(structure, refinement)
        model_error = error_estimates[member_index].sqrt()
        value = float(error_estimates[member_index].mean().sqrt())
        predictions.append(
            FoldPrediction(
                structure,
                scores={
                    "ensemble_error": Score(value=value, unit="angstrom", preferred="lower"),
                    "rank": Score(value=float(rank_position), preferred="lower"),
                },
                metrics={
                    "error_estimate": Metric(values=floating_numpy(ensemble_error), axis=axes, unit="angstrom"),
                    "model_error_estimate": Metric(values=floating_numpy(model_error), axis=axes, unit="angstrom"),
                },
            )
        )
    return predictions


def _rank_output(coordinates: Tensor) -> tuple[Tensor, Tensor, list[int]]:
    r"""Align ``(M, N, 14, 3)`` ensemble coordinates and return aligned atoms, errors, and ranking."""
    if coordinates.ndim != 4 or tuple(coordinates.shape[-2:]) != (14, 3):
        fail(
            "value_invalid",
            RequestRef("coordinates", str(tuple(coordinates.shape))),
            expected="(M, N, 14, 3)",
        )
    traces = coordinates[..., _CA_SLOT, :]
    rotations, centroids, _aligned_traces, error_estimates, ranking = _align_ensemble_traces(traces)
    centered = coordinates - centroids.unsqueeze(2)
    aligned = torch.matmul(centered, rotations.unsqueeze(1))
    return aligned, error_estimates, ranking


def _token_axis(
    prepared: PreparedInput[ImmuneBuilderInput],
) -> tuple[ComponentRef | AtomSite, ...]:
    r"""The prepared residue-token axis (a residue token is its component, an atom token its atom)."""
    system = prepared.context.structure.system
    layout = prepared.context.slots.layout
    refs = system.component_refs(layout.token_component)
    names = system.text("atom", system.atom_symbol[layout.token_centre_atom]).tolist()
    return tuple(
        ref if residue else AtomSite(ref.instance, ref.component, name)
        for ref, name, residue in zip(refs, names, layout.token_is_residue.tolist())
    )


def _decode_structure(prepared: PreparedInput[ImmuneBuilderInput], coordinates: Tensor) -> Structure:
    r"""Decode 14-slot ensemble coordinates onto the prepared structure, ignoring NaN slots."""
    array = coordinates.detach().cpu().numpy()
    array = np.asarray(array, dtype=np.float64)
    if array.ndim == 3:
        array = array.reshape(-1, 3)
    if array.ndim != 2 or array.shape[-1] != 3:
        fail("value_invalid", RequestRef("coordinates", str(tuple(array.shape))), expected="(N, 14, 3)")
    expected = len(prepared.context.slots.atom)
    if array.shape[0] != expected:
        fail(
            "value_invalid",
            RequestRef("coordinates", str(tuple(array.shape))),
            expected_slots=expected,
        )
    valid = np.isfinite(array).all(axis=-1)
    safe = np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)
    structure, _ = decode_coordinates(prepared, safe, valid=valid, evidence=CoordinateEvidence.PREDICTED)
    return structure


def _find_alignment_transform(traces: Tensor) -> tuple[Tensor, Tensor]:
    r"""
    Align each ensemble trace to the first member by Kabsch rotation.

    Args:
        traces: Backbone trace coordinates with shape ``(M, N, 3)``.

    Returns:
        Rotation matrices with shape ``(M, 3, 3)`` and centroids with shape ``(M, 1, 3)``. A single-member
        ensemble returns identity rotations and its own centroid instead of an empty SVD.
    """
    if traces.dim() != 3 or traces.shape[-1] != 3:
        fail("value_invalid", RequestRef("traces", str(tuple(traces.shape))), expected_rank=3)
    count = int(traces.shape[0])
    centers = traces.mean(-2, keepdim=True)
    eye = torch.eye(3, device=traces.device, dtype=traces.dtype)
    if count <= 1:
        return eye.unsqueeze(0).expand(count, 3, 3).clone(), centers
    centered = traces - centers
    target = centered[0].unsqueeze(0).expand(count - 1, -1, -1)
    rotation, _, _ = rigid_alignment_transform(
        source=centered[1:],
        target=target,
        weight=torch.ones_like(centered[1:, :, 0]),
    )
    rotations = torch.cat((eye.unsqueeze(0), rotation.transpose(-1, -2)), dim=0)
    return rotations, centers


def _align_ensemble_traces(traces: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, list[int]]:
    r"""
    Align ensemble traces and compute per-residue disagreement and ranking.

    Args:
        traces: Backbone trace coordinates with shape ``(M, N, 3)``.

    Returns:
        ``(rotations, centroids, aligned_traces, error_estimates, ranking)`` where ``error_estimates`` has shape
        ``(M, N)`` and ``ranking`` lists member indices with the lowest mean squared per-residue disagreement first.
    """
    with torch.no_grad():
        rotations, centroids = _find_alignment_transform(traces)
        aligned = (traces - centroids) @ rotations
        error_estimates = (aligned - aligned.mean(0)).square().sum(-1)
        ranking = [int(index) for index in error_estimates.mean(-1).argsort().tolist()]
    return rotations, centroids, aligned, error_estimates, ranking


_CLASH_CUTOFF = 0.63
_ATOM_RADII = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80}
_RADII_SUMS = {
    f"{first}{second}": _ATOM_RADII[first] + _ATOM_RADII[second] for first in _ATOM_RADII for second in _ATOM_RADII
}
_CUTOFFS = {key: _CLASH_CUTOFF * value for key, value in _RADII_SUMS.items()}


def _relax_structure(structure: Structure, refinement: ImmuneBuilderRefinementConfig) -> Structure:
    r"""Refine a decoded structure with the configured OpenMM/PDBFixer stack, returning it unchanged on fallback."""
    try:
        modules = _load_refinement_modules()
    except (ImportError, OSError, RuntimeError, ValueError):
        return structure
    openmm_exception = modules["OpenMMException"]
    try:
        return _refine_structure(structure, refinement)
    except (OSError, RuntimeError, ValueError, openmm_exception):
        return structure


def _refine_structure(
    structure: Structure,
    refinement: ImmuneBuilderRefinementConfig,
) -> Structure:
    r"""Write a decoded prediction through canonical I/O, run optional refinement, and map coordinates back."""
    from ...io.write import assign_author_identifiers, write_structure

    system = structure.system
    available = np.flatnonzero(structure.coordinate_mask)
    component_instance = pointer_to_index(system.instance_component_ptr)
    atom_component = pointer_to_index(system.component_atom_ptr)
    active_instances = sorted(set(component_instance[atom_component[available]].tolist()))
    instance_names = system.text("instance", system.instance_symbol).tolist()
    chains = {instance_names[index]: chr(ord("A") + position) for position, index in enumerate(active_instances)}
    with tempfile.TemporaryDirectory(prefix="ofoldx-immunebuilder-relax-") as directory:
        input_path = Path(directory) / "prediction.pdb"
        output_path = Path(directory) / "refined.pdb"
        write_structure(
            assign_author_identifiers(structure),
            input_path,
            format="pdb",
            identity="assign",
            chains=chains,
        )
        if (
            not _refine(
                input_path,
                output_path,
                check_for_strained_bonds=bool(refinement.check_for_strained_bonds),
                num_tries=int(refinement.num_tries),
                num_iterations=int(refinement.num_iterations),
                num_threads=int(refinement.num_threads),
            )
            and not output_path.exists()
        ):
            return structure
        input_text = input_path.read_text(encoding="ascii")
        output_text = output_path.read_text(encoding="ascii")
    input_lines = [line for line in input_text.splitlines() if line.startswith(("ATOM  ", "HETATM"))]
    if len(input_lines) != len(available):
        raise RuntimeError("OpenMM refinement could not map written PDB atoms")
    identities = {
        _pdb_atom_identity(line): int(atom) for line, atom in zip(input_lines, available.tolist(), strict=True)
    }
    coordinates = structure.coordinates.copy()
    mapped = 0
    for line in output_text.splitlines():
        if not line.startswith(("ATOM  ", "HETATM")):
            continue
        identity = _pdb_atom_identity(line)
        index = identities.get(identity)
        if index is None:
            continue
        coordinates[index] = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
        mapped += 1
    if mapped != len(available):
        raise RuntimeError("OpenMM refinement did not preserve the predicted heavy atoms")
    every = np.ones(len(structure.coordinates), dtype=bool)
    relaxed, _ = replace_coordinates(
        structure,
        available,
        coordinates[available],
        scope=every,
        evidence=CoordinateEvidence.PREDICTED,
    )
    return relaxed


def _pdb_atom_identity(line: str) -> tuple[str, str, str, str]:
    r"""Return the chain, residue id, residue name, and atom name of a PDB atom line."""
    return (
        line[21:22].strip(),
        line[22:27].strip(),
        line[17:20].strip(),
        line[12:16].strip(),
    )


def _refine(
    input_file: str | PathLike[str],
    output_file: str | PathLike[str],
    check_for_strained_bonds: bool = True,
    num_tries: int = 3,
    num_iterations: int = 6,
    num_threads: int = -1,
) -> bool:
    r"""
    Refine a PDB model with OpenMM and PDBFixer checks when dependencies are available.

    When ``pdbfixer``, ``openmm``, or ``scipy`` is unavailable the model is copied unchanged and ``False`` is
    returned. This fallback never imports optional packages eagerly.
    """
    try:
        _load_refinement_modules()
    except (ImportError, OSError):
        _copy_or_noop(input_file, output_file)
        return False
    return any(
        _refine_once(
            input_file,
            output_file,
            check_for_strained_bonds=check_for_strained_bonds,
            num_iterations=num_iterations,
            num_threads=num_threads,
        )
        for _ in range(num_tries)
    )


def _refine_once(
    input_file: str | PathLike[str],
    output_file: str | PathLike[str],
    check_for_strained_bonds: bool = True,
    num_iterations: int = 6,
    num_threads: int = -1,
) -> bool:
    r"""Run one refinement attempt."""
    mod = _load_refinement_modules()
    openmm_exception = mod["OpenMMException"]
    k1s = [2.5, 1, 0.5, 0.25, 0.1, 0.001]
    k2s = [2.5, 5, 7.5, 15, 25, 50]
    success = False
    fixer = mod["pdbfixer"].PDBFixer(str(input_file))
    fixer.findMissingResidues()
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    k1 = k1s[0]
    k2 = -1 if _cis_check(fixer.topology, fixer.positions) else k2s[0]
    topology, positions = fixer.topology, fixer.positions
    for attempt in range(num_iterations):
        try:
            simulation = _minimize_energy(topology, positions, k1=k1, k2=k2, num_threads=num_threads)
            topology, positions = simulation.topology, simulation.context.getState(getPositions=True).getPositions()
            acceptable_bonds = _bond_check(topology, positions)
            trans_peptide_bonds = _cis_check(topology, positions)
        except openmm_exception:
            topology, positions = fixer.topology, fixer.positions
            continue
        if not acceptable_bonds:
            k1 = k1s[min(attempt, len(k1s) - 1)]
        if not trans_peptide_bonds:
            k2 = k2s[min(attempt, len(k2s) - 1)]
        else:
            k2 = -1
        if acceptable_bonds and trans_peptide_bonds:
            try:
                simulation = _chirality_fixer(simulation)
                topology, positions = (
                    simulation.topology,
                    simulation.context.getState(getPositions=True).getPositions(),
                )
            except openmm_exception:
                topology, positions = fixer.topology, fixer.positions
                continue
            if check_for_strained_bonds:
                try:
                    strained_bonds = _strained_sidechain_bonds_check(topology, positions)
                    if len(strained_bonds) > 0:
                        needs_recheck = True
                        topology, positions = _strained_sidechain_bonds_fixer(
                            strained_bonds, topology, positions, num_threads=num_threads
                        )
                    else:
                        needs_recheck = False
                except openmm_exception:
                    topology, positions = fixer.topology, fixer.positions
                    continue
            else:
                needs_recheck = False
            tests = _bond_check(topology, positions) and _cis_check(topology, positions)
            if needs_recheck:
                tests = tests and not _strained_sidechain_bonds_check(topology, positions)
            if tests and _stereo_check(topology, positions) and _clash_check(topology, positions):
                success = True
                break
    with open(output_file, "w") as handle:
        mod["app"].PDBFile.writeFile(topology, positions, handle, keepIds=True)
    return success


def _minimize_energy(topology: Any, positions: Any, k1: float = 2.5, k2: float = 2.5, num_threads: int = -1) -> Any:
    r"""Restrained OpenMM energy minimization used by :func:`_refine_once`."""
    mod = _load_refinement_modules()
    unit = mod["unit"]
    energy = unit.kilocalories_per_mole
    length = unit.angstroms
    spring_unit = energy / (length**2)
    forcefield = mod["forcefield"]
    modeller = mod["app"].Modeller(topology, positions)
    modeller.addHydrogens(forcefield)
    system = forcefield.createSystem(modeller.topology)
    force = mod["CustomExternalForce"]("k * ((x-x0)^2 + (y-y0)^2 + (z-z0)^2)")
    force.addGlobalParameter("k", k1 * spring_unit)
    for parameter in ["x0", "y0", "z0"]:
        force.addPerParticleParameter(parameter)
    for residue in modeller.topology.residues():
        for atom in residue.atoms():
            if atom.name in ["CA", "CB", "N", "C"]:
                force.addParticle(atom.index, modeller.positions[atom.index])
    system.addForce(force)
    if k2 > 0.0:
        cis_force = mod["CustomTorsionForce"]("10*k2*(1+cos(theta))^2")
        cis_force.addGlobalParameter("k2", k2 * energy)
        for chain in modeller.topology.chains():
            residues = list(chain.residues())
            relevant_atoms = [
                {atom.name: atom.index for atom in residue.atoms() if atom.name in ["N", "CA", "C"]}
                for residue in residues
            ]
            for index in range(1, len(residues)):
                if residues[index].name == "PRO":
                    continue
                previous = relevant_atoms[index - 1]
                current = relevant_atoms[index]
                cis_force.addTorsion(previous["CA"], previous["C"], current["N"], current["CA"])
        system.addForce(cis_force)
    integrator = mod["LangevinIntegrator"](0, 0.01, 0.0)
    if num_threads > 0:
        platform = mod["Platform"].getPlatformByName("CPU")
        simulation = mod["app"].Simulation(
            modeller.topology, system, integrator, platform, {"Threads": str(num_threads)}
        )
    else:
        simulation = mod["app"].Simulation(modeller.topology, system, integrator)
    simulation.context.setPositions(modeller.positions)
    simulation.minimizeEnergy()
    return simulation


def _chirality_fixer(simulation: Any) -> Any:
    r"""Flip D-stereoisomer hydrogens in place and minimize."""
    mod = _load_refinement_modules()
    unit = mod["unit"]
    length = unit.angstroms
    topology = simulation.topology
    positions = simulation.context.getState(getPositions=True).getPositions()
    d_stereoisomers: list[tuple[int, Any]] = []
    for residue in topology.residues():
        if residue.name == "GLY":
            continue
        atom_indices = {atom.name: atom.index for atom in residue.atoms() if atom.name in ["N", "CA", "C", "CB"]}
        vectors = [positions[atom_indices[name]] - positions[atom_indices["CA"]] for name in ["N", "C", "CB"]]
        if np.dot(np.cross(vectors[0], vectors[1]), vectors[2]) < 0.0 * length**3:
            indices = {atom.name: atom.index for atom in residue.atoms() if atom.name in ["HA", "CA"]}
            if "HA" not in indices:
                continue
            positions[indices["HA"]] = 2 * positions[indices["CA"]] - positions[indices["HA"]]
            particle_mass = simulation.system.getParticleMass(indices["HA"])
            simulation.system.setParticleMass(indices["HA"], 0.0)
            d_stereoisomers.append((indices["HA"], particle_mass))
    if len(d_stereoisomers) > 0:
        simulation.context.setPositions(positions)
        simulation.minimizeEnergy()
        for atom in d_stereoisomers:
            simulation.system.setParticleMass(*atom)
        simulation.minimizeEnergy()
    return simulation


def _bond_check(topology: Any, positions: Any) -> bool:
    r"""Check peptide C-N bond lengths."""
    length = _load_refinement_modules()["unit"].angstroms
    for chain in topology.chains():
        residues = [
            {atom.name: atom.index for atom in residue.atoms() if atom.name in ["N", "C"]}
            for residue in chain.residues()
        ]
        for index in range(len(residues) - 1):
            if "C" not in residues[index] or "N" not in residues[index + 1]:
                continue
            distance = np.linalg.norm(positions[residues[index]["C"]] - positions[residues[index + 1]["N"]])
            if abs(distance - 1.329 * length) > 0.1 * length:
                return False
    return True


def _cis_bond(p0: Any, p1: Any, p2: Any, p3: Any) -> bool:
    r"""Whether a dihedral is cis under the peptide-bond sign convention."""
    ab = p1 - p0
    cd = p2 - p1
    db = p3 - p2
    u = np.cross(-ab, cd)
    v = np.cross(db, cd)
    return np.dot(u, v).item() > 0


def _cis_check(topology: Any, positions: Any) -> bool:
    r"""Check non-proline peptide bonds for cis geometry."""
    mod = _load_refinement_modules()
    length = mod["unit"].angstroms
    pos = np.array(positions.value_in_unit(length))
    for chain in topology.chains():
        residues = list(chain.residues())
        relevant_atoms = [
            {atom.name: atom.index for atom in residue.atoms() if atom.name in ["N", "CA", "C"]} for residue in residues
        ]
        for index in range(1, len(residues)):
            if residues[index].name == "PRO":
                continue
            previous = relevant_atoms[index - 1]
            current = relevant_atoms[index]
            if not all(name in previous for name in ("CA", "C")) or not all(name in current for name in ("N", "CA")):
                continue
            p0, p1, p2, p3 = (
                pos[previous["CA"]],
                pos[previous["C"]],
                pos[current["N"]],
                pos[current["CA"]],
            )
            if _cis_bond(p0, p1, p2, p3):
                return False
    return True


def _stereo_check(topology: Any, positions: Any) -> bool:
    r"""Check L-amino-acid chirality."""
    mod = _load_refinement_modules()
    length = mod["unit"].angstroms
    pos = np.array(positions.value_in_unit(length))
    for residue in topology.residues():
        if residue.name == "GLY":
            continue
        atom_indices = {atom.name: atom.index for atom in residue.atoms() if atom.name in ["N", "CA", "C", "CB"]}
        if not all(name in atom_indices for name in ("N", "CA", "C", "CB")):
            continue
        vectors = pos[[atom_indices[name] for name in ["N", "C", "CB"]]] - pos[atom_indices["CA"]]
        if np.linalg.det(vectors) < 0:
            return False
    return True


def _clash_check(topology: Any, positions: Any) -> bool:
    r"""Check nonbonded heavy-atom clashes against van-der-Waals cutoffs."""
    mod = _load_refinement_modules()
    length = mod["unit"].angstroms
    heavies = [atom for atom in topology.atoms() if atom.element.symbol != "H"]
    pos = np.array(positions.value_in_unit(length))[[atom.index for atom in heavies]]
    tree = mod["spatial"].KDTree(pos)
    pairs = tree.query_pairs(r=max(_CUTOFFS.values()))
    for pair in pairs:
        atom_i, atom_j = heavies[pair[0]], heavies[pair[1]]
        if atom_i.residue.index == atom_j.residue.index:
            continue
        if (atom_i.name == "C" and atom_j.name == "N") or (atom_i.name == "N" and atom_j.name == "C"):
            continue
        atom_distance = np.linalg.norm(pos[pair[0]] - pos[pair[1]])
        if (atom_i.name == "SG" and atom_j.name == "SG") and atom_distance > 1.88:
            continue
        key = atom_i.element.symbol + atom_j.element.symbol
        if key in _CUTOFFS and atom_distance < _CUTOFFS[key]:
            return False
    return True


def _strained_sidechain_bonds_check(topology: Any, positions: Any) -> list[Any]:
    r"""Return residues whose bonded terms exceed the strain threshold."""
    mod = _load_refinement_modules()
    unit = mod["unit"]
    length = unit.angstroms
    spring_unit = unit.kilocalories_per_mole / (length**2)
    atoms = list(topology.atoms())
    pos = np.array(positions.value_in_unit(length))
    system = mod["forcefield"].createSystem(topology)
    bonds = [force for force in system.getForces() if type(force).__name__ == "HarmonicBondForce"][0]
    n_bonds = bonds.getNumBonds()
    first = np.empty(n_bonds, dtype=int)
    second = np.empty(n_bonds, dtype=int)
    k = np.empty(n_bonds)
    x0 = np.empty(n_bonds)
    for index in range(n_bonds):
        first[index], second[index], raw_x0, raw_k = bonds.getBondParameters(index)
        k[index] = raw_k.value_in_unit(spring_unit)
        x0[index] = raw_x0.value_in_unit(length)
    distance = np.linalg.norm(pos[first] - pos[second], axis=-1)
    check = k * (distance - x0) ** 2 > 100
    return [atoms[index].residue for index in first[check]]


def _strained_sidechain_bonds_fixer(
    strained_residues: Sequence[Any],
    topology: Any,
    positions: Any,
    num_threads: int = -1,
) -> tuple[Any, Any]:
    r"""Delete and rebuild badly strained side chains, then minimize."""
    mod = _load_refinement_modules()
    forcefield = mod["forcefield"]
    backbone_atoms = ["N", "CA", "C"]
    bad_side_chains = sum(
        [[atom for atom in residue.atoms() if atom.name not in backbone_atoms] for residue in strained_residues],
        [],
    )
    modeller = mod["app"].Modeller(topology, positions)
    modeller.delete(bad_side_chains)
    with tempfile.NamedTemporaryFile("w", suffix=".pdb", delete=False) as handle:
        tmp_file = Path(handle.name)
    try:
        with tmp_file.open("w") as handle:
            mod["app"].PDBFile.writeFile(modeller.topology, modeller.positions, handle, keepIds=True)
        fixer = mod["pdbfixer"].PDBFixer(str(tmp_file))
    finally:
        tmp_file.unlink(missing_ok=True)
    fixer.findMissingResidues()
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    modeller = mod["app"].Modeller(fixer.topology, fixer.positions)
    modeller.addHydrogens(forcefield)
    system = forcefield.createSystem(modeller.topology)
    integrator = mod["LangevinIntegrator"](0, 0.01, 0.0)
    if num_threads > 0:
        platform = mod["Platform"].getPlatformByName("CPU")
        simulation = mod["app"].Simulation(
            modeller.topology, system, integrator, platform, {"Threads": str(num_threads)}
        )
    else:
        simulation = mod["app"].Simulation(modeller.topology, system, integrator)
    simulation.context.setPositions(modeller.positions)
    simulation.minimizeEnergy()
    return simulation.topology, simulation.context.getState(getPositions=True).getPositions()


@cache
def _load_refinement_modules() -> dict[str, Any]:
    r"""Import optional refinement dependencies on first use."""
    import pdbfixer  # type: ignore[import-not-found]
    from openmm import (  # type: ignore[import-not-found]
        CustomExternalForce,
        CustomTorsionForce,
        LangevinIntegrator,
        OpenMMException,
        Platform,
        app,
        unit,
    )
    from scipy import spatial  # type: ignore[import-not-found]

    forcefield = app.ForceField("amber14/protein.ff14SB.xml")
    return {
        "pdbfixer": pdbfixer,
        "app": app,
        "unit": unit,
        "LangevinIntegrator": LangevinIntegrator,
        "CustomExternalForce": CustomExternalForce,
        "CustomTorsionForce": CustomTorsionForce,
        "OpenMMException": OpenMMException,
        "Platform": Platform,
        "spatial": spatial,
        "forcefield": forcefield,
    }


def _copy_or_noop(input_file: str | PathLike[str], output_file: str | PathLike[str]) -> None:
    r"""Copy ``input_file`` to ``output_file`` when they resolve to different paths."""
    source, destination = Path(input_file), Path(output_file)
    if source.resolve() != destination.resolve():
        shutil.copyfile(source, destination)
