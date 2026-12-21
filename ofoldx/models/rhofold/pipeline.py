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

r"""Pipelines for RhoFold+."""

from __future__ import annotations

import tempfile
from collections.abc import Mapping, Sequence
from os import PathLike
from pathlib import Path
from typing import Any

import numpy as np
import torch
from danling.tensors import NestedTensor
from numpy.typing import NDArray
from torch import Tensor

from ...chemistry.construction import PolymerSequence
from ...chemistry.definitions import ComponentLibrary
from ...data.molecular import AtomSite, ComponentRef, MonomerType
from ...data.structure import CoordinateEvidence, Structure, replace_coordinates
from ...data.tokenization import class_sequence
from ...errors import RequestRef, fail
from ...msa import MSA, MsaCollection
from ...pipelines import FoldPipeline, ModelPipeline
from ...pipelines.generator import resolve_generators
from ...pipelines.input import resolve_msa_input, resolve_polymer_input
from ...results import FoldPrediction, FoldResult, Metric, PairMetric, Score, floating_numpy
from ..preparation import PreparedInput, decode_coordinates
from .config import RhoFoldProcessorConfig
from .model import RhoFoldInput, RhoFoldModel, RhoFoldOutput, RhoFoldRnaCoordinateConverter
from .processor import RhoFoldProcessor

_FoldInput = Structure | PolymerSequence | Sequence[PolymerSequence] | str | PathLike[str]
_MsaInput = Mapping[str, MSA] | MsaCollection | str | PathLike[str] | None
_PreparedInput = PreparedInput[RhoFoldInput]


class RhoFoldPipeline(ModelPipeline[RhoFoldModel, RhoFoldProcessor], FoldPipeline):
    r"""
    Structure prediction pipeline for RhoFold+.

    Notes:
        Preparation accepts exactly one standard RNA chain from a ``Structure`` or typed RNA
        ``PolymerSequence``. Bare strings and paths resolve as protein through
        ``resolve_polymer_input`` and are refused by the RNA processor. Supplied RNA MSA pools are
        paired with ``pair_msas`` and capped at the configured depth; setting ``single_sequence`` on
        the processor folds the query sequence alone and skips MSA path resolution. The model output
        is deterministic, so no sampling controls are exposed. Supplying ``seed`` or ``generator``
        to ``fold`` controls only the missing-reference embedding stream during preparation and does
        not add coordinate sampling: a supplied generator advances once to seed the preparation
        stream, and that stream advances only for targets that need missing-reference embedding, in
        target order. Optional relaxation is an opt-in OFoldX adaptation requested with
        ``relax=True`` and ``amber_relax=True`` (the default); it returns the unrelaxed prediction
        when OpenMM or its Amber force field is unavailable. The model graph preserves the active
        floating dtype; released-checkpoint parity is verified in float32.

        Preparation, execution, and decoding operate on one target per call. Prepared inputs can be
        batched directly at the model boundary with :func:`ofoldx.models.training.collate` using
        the declared MSA and sequence ragged axes with explicit validity masks.
    """

    model_architecture = "rhofold"

    @property
    def supports_msa(self) -> bool:
        return not self.processor.config.single_sequence

    def prepare(
        self,
        structure: _FoldInput,
        *,
        msa: _MsaInput = None,
        library: ComponentLibrary | None = None,
        generator: np.random.Generator | None = None,
    ) -> PreparedInput[RhoFoldInput]:
        r"""
        Prepare one RNA target for RhoFold+.

        Args:
            structure: Target RNA ``Structure`` or typed RNA ``PolymerSequence`` (or a sequence of
                ``PolymerSequence`` for one multichain target, which the RNA processor refuses).
                Bare strings and paths resolve as protein via ``resolve_polymer_input`` and are
                refused by the RNA processor, so pass a ``Structure`` or typed RNA sequence.
            msa: Optional RNA MSA pools by instance, an exact row plan, or an alignment path
                (``resolve_msa_input``). Ignored, without resolving an alignment path, when
                ``processor.config.single_sequence`` is true.
            library: Component definitions used to build structures from sequences.
            generator: Optional NumPy generator used to draw the seed for embedding missing
                reference conformers. It advances once only when the target needs missing-reference
                embedding; ``None`` uses the processor configuration seed.

        Returns:
            The prepared model input and its target correspondence.
        """
        if msa is not None and not isinstance(msa, (Mapping, MsaCollection, str, PathLike)):
            fail(
                "value_invalid",
                RequestRef("msa", type(msa).__name__),
                expected="mapping, MsaCollection, alignment path, or None",
            )
        resolved = resolve_polymer_input(structure, library=library)
        pools = (
            None
            if self.processor.config.single_sequence
            else resolve_msa_input(msa, resolved.system, monomer_types=(MonomerType.RNA,))
        )
        return self.processor.prepare_input(resolved, msa=pools, generator=generator)

    def forward(
        self,
        prepared: _PreparedInput,
        *,
        num_recycles: int | None = None,
    ) -> RhoFoldOutput:
        r"""
        Return the final-cycle RhoFold+ output for one prepared input.

        Args:
            prepared: Prepared input returned by :meth:`prepare`.
            num_recycles: Optional number of recycling cycles. ``None`` uses the model configuration.

        Returns:
            The final recycling cycle of the network as a typed output.
        """
        if not isinstance(prepared, PreparedInput):
            fail("value_invalid", RequestRef("prepared", type(prepared).__name__), expected="PreparedInput")
        self.processor._validate_prepared(prepared)
        return self.model.sample(prepared.features, num_recycles=num_recycles)

    def postprocess(
        self,
        prepared: _PreparedInput,
        output: RhoFoldOutput,
    ) -> FoldResult:
        r"""
        Decode the predicted RNA structure and per-residue confidence for one target.

        Args:
            prepared: Prepared input whose slot correspondence maps predicted atoms to the target.
            output: Raw final-cycle model output for that prepared input.

        Returns:
            One prediction containing the decoded structure, mean pLDDT score, per-residue pLDDT,
            ``secondary_structure_probability``, and the ``phosphorus_distance_probabilities``,
            ``c4_distance_probabilities``, and ``nitrogen_distance_probabilities`` pair metrics.
        """
        if not isinstance(prepared, PreparedInput):
            fail("value_invalid", RequestRef("prepared", type(prepared).__name__), expected="PreparedInput")
        self.processor._validate_prepared(prepared)
        converter = self.model.coordinate_converter
        num_atom_slots = self.model.config.structure_module.num_atom_slots
        prediction = _postprocess_one(
            prepared,
            output,
            converter,
            num_atom_slots,
            self.processor.config,
        )
        return FoldResult(predictions=(prediction,))

    def fold(
        self,
        structure: _FoldInput,
        *,
        msa: _MsaInput = None,
        library: ComponentLibrary | None = None,
        num_recycles: int | None = None,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> FoldResult:
        r"""
        Predict the structure of one RNA target with RhoFold+.

        Args:
            structure: Target RNA ``Structure`` or typed RNA ``PolymerSequence`` (a sequence of
                ``PolymerSequence`` remains one multichain target and is refused during
                preparation). Bare strings and paths resolve as protein via
                ``resolve_polymer_input`` and are refused by the RNA processor.
            msa: Optional RNA MSA pools by instance, an exact row plan, or an alignment path
                (``resolve_msa_input``). Ignored when ``single_sequence`` is true.
            library: Component definitions used to build structures from sequences.
            num_recycles: Optional number of recycling cycles. ``None`` uses the model configuration.
            seed: Optional seed in ``[0, 2**31 - 1]`` for reference-conformer embedding, mutually
                exclusive with ``generator``. Inference itself is deterministic.
            generator: Optional PyTorch generator for the preparation stream, mutually exclusive
                with ``seed``. It advances once to seed the preparation stream; that stream then
                advances only when the target needs missing-reference embedding.

        Returns:
            The decoded prediction on the target in a new coordinate frame. Unpredicted atoms have
            unavailable coordinates. pLDDT is on the ``0--100`` scale; pairwise maps follow the
            valid RNA residue token axis, and distance-bin probabilities occupy the final axis.
        """
        _, preparation = resolve_generators(
            device=self.processor.device,
            seed=seed,
            generator=generator,
            random_preparation=True,
        )
        prepared = self.prepare(structure, msa=msa, library=library, generator=preparation)
        output = self.forward(prepared, num_recycles=num_recycles)
        return self.postprocess(prepared, output)


def _dense_batch_one(value: Tensor, name: str, *, ndim: int) -> Tensor:
    r"""Select the leading batch item of one dense batch-of-one output field."""
    if isinstance(value, NestedTensor) or not isinstance(value, Tensor) or value.ndim != ndim or value.shape[0] != 1:
        batch_size = (
            len(value)
            if isinstance(value, NestedTensor)
            else (int(value.shape[0]) if isinstance(value, Tensor) and value.ndim > 0 else None)
        )
        fail("value_invalid", RequestRef(name, str(batch_size)), expected_batch=1)
    return value[0]


def _postprocess_one(
    prepared: PreparedInput[RhoFoldInput],
    output: RhoFoldOutput,
    converter: RhoFoldRnaCoordinateConverter,
    num_atom_slots: int,
    processor_config: RhoFoldProcessorConfig,
) -> FoldPrediction:
    r"""Decode one target from a dense batch-of-one prediction."""
    coordinates = _dense_batch_one(output.coordinates, "coordinates", ndim=3)
    structure = _decode_structure(prepared, coordinates, converter, num_atom_slots)
    if processor_config.relax:
        structure = _relax_structure(
            structure,
            steps=processor_config.relax_steps,
            energy_tolerance=processor_config.relax_energy_tolerance,
            amber=processor_config.amber_relax,
        )
    token_axis = _token_axis(prepared)
    num_tokens = len(token_axis)
    residue_plddt = _dense_batch_one(output.residue_plddt, "residue_plddt", ndim=2)
    if tuple(residue_plddt.shape) != (num_tokens,):
        fail("value_invalid", RequestRef("residue_plddt", str(tuple(residue_plddt.shape))), expected=(num_tokens,))
    plddt_local = floating_numpy(residue_plddt.detach()) * 100.0
    mean_plddt = _dense_batch_one(output.mean_plddt, "mean_plddt", ndim=1)
    if mean_plddt.numel() != 1:
        fail("value_invalid", RequestRef("mean_plddt", str(tuple(mean_plddt.shape))), expected=(1,))
    plddt_global = float(mean_plddt.detach().reshape(-1)[0].item()) * 100.0
    ss_logits = _dense_batch_one(output.secondary_structure_logits, "secondary_structure_logits", ndim=4)
    if tuple(ss_logits.shape) != (1, num_tokens, num_tokens):
        fail(
            "value_invalid",
            RequestRef("secondary_structure_logits", str(tuple(ss_logits.shape))),
            expected=(1, num_tokens, num_tokens),
        )
    ss = floating_numpy(torch.sigmoid(ss_logits[0].detach()))
    distance_maps: dict[str, NDArray[np.float32]] = {}
    for name, field_value in (
        ("phosphorus_distance", output.phosphorus_distance_logits),
        ("c4_distance", output.c4_distance_logits),
        ("nitrogen_distance", output.nitrogen_distance_logits),
    ):
        logits = _dense_batch_one(field_value, name, ndim=4)
        if logits.shape[0] < 1 or tuple(logits.shape[1:]) != (num_tokens, num_tokens):
            fail(
                "value_invalid",
                RequestRef(name, str(tuple(logits.shape))),
                expected=(logits.shape[0], num_tokens, num_tokens),
            )
        probabilities = torch.softmax(logits.detach(), dim=0)
        probabilities = probabilities.movedim(0, -1)
        distance_maps[name] = floating_numpy(probabilities)
    plddt = plddt_local.astype(np.float32, copy=False)
    ss = ss.astype(np.float32, copy=False)
    pair_metrics = {
        "secondary_structure_probability": PairMetric(values=ss, row_axis=token_axis, column_axis=token_axis),
        **{
            f"{name}_probabilities": PairMetric(values=values, row_axis=token_axis, column_axis=token_axis)
            for name, values in distance_maps.items()
        },
    }
    return FoldPrediction(
        structure,
        {"mean_plddt": Score(plddt_global, preferred="higher")},
        {"plddt": Metric(values=plddt, axis=token_axis)},
        pair_metrics,
    )


def _token_axis(prepared: PreparedInput[RhoFoldInput]) -> tuple[ComponentRef | AtomSite, ...]:
    r"""Return the axis of residue metrics: one component reference per valid RNA token."""
    system = prepared.context.structure.system
    layout = prepared.context.slots.layout
    return tuple(system.component_refs(layout.token_component))


def _decode_structure(
    prepared: PreparedInput[RhoFoldInput],
    coordinates_flat: Tensor,
    converter: RhoFoldRnaCoordinateConverter,
    num_atom_slots: int,
) -> Structure:
    r"""Map the flattened per-residue atom block onto the prepared atom slots and decode it."""
    layout = prepared.context.slots.layout
    slots = prepared.context.slots
    system = prepared.context.structure.system
    sequence = class_sequence(layout.token_class.astype(np.uint8))
    num_tokens = len(sequence)
    coordinates = coordinates_flat.detach().to(device="cpu", dtype=torch.float64).numpy()
    if tuple(coordinates.shape) != (num_tokens * num_atom_slots, 3):
        fail(
            "value_invalid",
            RequestRef("coordinates", str(tuple(coordinates.shape))),
            expected=(num_tokens * num_atom_slots, 3),
        )
    coordinates = coordinates.reshape(num_tokens, num_atom_slots, 3)
    slot_coordinates = np.zeros((len(slots.atom), 3), dtype=np.float64)
    slot_valid = np.zeros(len(slots.atom), dtype=bool)
    atom_names = system.reference_atom_names()
    slot_atom = slots.atom
    slot_token = slots.token
    for token, base in enumerate(sequence):
        name_to_index = {name: index for index, name in enumerate(converter.atom_names_for(base))}
        for slot in np.flatnonzero(slot_token == token).tolist():
            atom = int(slot_atom[slot])
            if atom < 0:
                continue
            atom_index = name_to_index.get(str(atom_names[atom]))
            if atom_index is None:
                continue
            position = coordinates[token, atom_index]
            if not np.isfinite(position).all():
                continue
            slot_coordinates[slot] = position
            slot_valid[slot] = True
    structure, _ = decode_coordinates(prepared, slot_coordinates, valid=slot_valid)
    return structure


def _relax_structure(
    structure: Structure,
    *,
    steps: int,
    energy_tolerance: float,
    amber: bool,
) -> Structure:
    r"""Optionally relax a decoded structure with OpenMM, returning it unchanged when unavailable."""
    if not amber:
        return structure
    try:
        import openmm
        from openmm import app, unit
    except ImportError:
        return structure
    try:
        return _amber_relax_structure(
            structure,
            steps=steps,
            energy_tolerance=energy_tolerance,
            openmm=openmm,
            app=app,
            unit=unit,
        )
    except (OSError, ValueError, openmm.OpenMMException):
        return structure


def _amber_relax_structure(
    structure: Structure,
    *,
    steps: int,
    energy_tolerance: float,
    openmm: Any,
    app: Any,
    unit: Any,
) -> Structure:
    r"""Minimize a decoded RNA structure with an Amber RNA force field through OpenMM."""
    from ...io.write import assign_author_identifiers, write_structure

    system = structure.system
    instance_names = system.text("instance", system.instance_symbol).tolist()
    chains = {name: chr(ord("A") + index) for index, name in enumerate(instance_names)}
    with tempfile.TemporaryDirectory(prefix="ofoldx-rhofold-relax-") as directory:
        pdb_path = Path(directory) / "prediction.pdb"
        write_structure(
            assign_author_identifiers(structure),
            pdb_path,
            format="pdb",
            identity="assign",
            chains=chains,
        )
        pdb_text = pdb_path.read_text(encoding="ascii")
        pdb = app.PDBFile(str(pdb_path))
    identities: dict[tuple[str, str, str, str], int] = {}
    available = np.flatnonzero(structure.coordinate_mask)
    atom_lines = [line for line in pdb_text.splitlines() if line.startswith(("ATOM  ", "HETATM"))]
    if len(atom_lines) != len(available):
        raise RuntimeError("OpenMM relaxation could not map written PDB atoms")
    for line, atom in zip(atom_lines, available.tolist()):
        residue = line[17:20].strip()
        chain = line[21:22].strip()
        number = line[22:26].strip()
        insertion = line[26:27].strip()
        name = line[12:16].strip()
        identities[(chain, number + insertion, residue, name)] = atom
    forcefield = app.ForceField("amber14-all.xml", "amber14/RNA.OL3.xml")
    modeller = app.Modeller(pdb.topology, pdb.positions)
    modeller.addHydrogens(forcefield)
    system_openmm = forcefield.createSystem(
        modeller.topology,
        nonbondedMethod=app.NoCutoff,
        constraints=app.HBonds,
    )
    integrator = openmm.LangevinMiddleIntegrator(
        300.0 * unit.kelvin,
        1.0 / unit.picosecond,
        0.002 * unit.picoseconds,
    )
    simulation = app.Simulation(modeller.topology, system_openmm, integrator, openmm.Platform.getPlatformByName("CPU"))
    simulation.context.setPositions(modeller.positions)
    simulation.minimizeEnergy(
        tolerance=float(energy_tolerance) * unit.kilojoule_per_mole,
        maxIterations=int(steps),
    )
    state = simulation.context.getState(getPositions=True)
    positions = state.getPositions(asNumpy=True).value_in_unit(unit.angstrom)
    coordinates = structure.coordinates.copy()
    mapped = 0
    for atom in modeller.topology.atoms():
        key = (
            atom.residue.chain.id.strip(),
            str(atom.residue.id).strip() + str(atom.residue.insertionCode).strip(),
            atom.residue.name.strip(),
            atom.name.strip(),
        )
        index = identities.get(key)
        if index is None:
            continue
        coordinates[index] = positions[atom.index]
        mapped += 1
    if mapped != len(available):
        raise RuntimeError("OpenMM relaxation did not preserve the predicted heavy atoms")
    every = np.ones(len(structure.coordinates), dtype=bool)
    relaxed, _ = replace_coordinates(
        structure,
        available,
        coordinates[available],
        scope=every,
        evidence=CoordinateEvidence.PREDICTED,
    )
    return relaxed
