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

r"""Pipelines for BioEmu."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from os import PathLike
from typing import Any, TypeAlias, cast

import numpy as np
import torch
from danling.tensors import NestedTensor
from numpy.typing import NDArray
from torch import Tensor

from ...chemistry.construction import PolymerSequence
from ...chemistry.definitions import ComponentLibrary
from ...data import residue_constants
from ...data.structure import Structure
from ...data.tokenization import TOKENS
from ...errors import RequestRef, fail
from ...functions.batch import nested_like
from ...functions.geometry import frames_to_atom14_positions, torsion_angles_to_frames
from ...pipelines import FoldPipeline, ModelPipeline, resolve_generator
from ...pipelines.input import resolve_polymer_input
from ...results import FoldPrediction, FoldResult, Score
from ..preparation import PreparedInput, decode_coordinates
from ..training import collate
from .model import BioEmuInput, BioEmuModel, BioEmuSamplingOutput, BioEmuTrajectory
from .processor import BioEmuProcessor, EmbeddingEncoder

_FoldInput = Structure | PolymerSequence | Sequence[PolymerSequence] | Sequence[Structure] | str | PathLike[str]
_EmbeddingInput: TypeAlias = Tensor | NDArray[Any] | None

_BACKBONE_ATOM_COLUMNS: dict[str, int] = {
    "N": residue_constants.atom_order["N"],
    "CA": residue_constants.atom_order["CA"],
    "C": residue_constants.atom_order["C"],
    "CB": residue_constants.atom_order["CB"],
    "O": residue_constants.atom_order["O"],
}
_C_O_BOND_LENGTH = 1.23
_MAX_CA_SEQUENCE_DISTANCE = 4.5
_MAX_CN_SEQUENCE_DISTANCE = 2.0
_MIN_NONLOCAL_CLASH_DISTANCE = 1.0


class BioEmuPipeline(ModelPipeline[BioEmuModel, BioEmuProcessor], FoldPipeline):
    r"""
    Equilibrium conformational ensemble sampling pipeline for BioEmu v1.

    Notes:
        Preparation accepts one protein monomer (structure, polymer sequence, inline sequence, or
        path) and requires EvoFormer-compatible single and pair embeddings, either explicitly,
        from the configured cache/callable, or from the deterministic feature encoder. Prepared
        residue-type node labels carry canonical token IDs of ``ofoldx.data.tokenization.TOKENS``;
        the external single and pair embeddings remain architecture-specific non-token channels and
        are not remapped onto the token vocabulary. Forward runs sequence-conditioned
        backbone-frame diffusion and postprocessing reconstructs N, CA, C, CB, and O backbone
        coordinates, centers each structure, and optionally applies the physical-validity
        filter. BioEmu v1 does not predict per-residue confidence; predictions therefore carry a
        physical-validity score and no confidence maps.

        Preparation returns one target. :meth:`forward` and :meth:`postprocess` accept prepared
        inputs or a sequence of prepared inputs collated with the shared training collator, and
        :meth:`fold` accepts a sequence of ``Structure`` targets as a batch. :meth:`forward`
        returns a :class:`BioEmuPipelineOutput` pairing the tensor-only model sampling output with
        per-call metadata; :meth:`postprocess` accepts either that pipeline output or a raw model
        sampling output.
    """

    model_architecture = "bioemu"

    @property
    def supports_sampling_steps(self) -> bool:
        r"""Whether ``fold`` accepts per-call ``num_sampling_steps``."""
        return True

    def prepare(
        self,
        structure: _FoldInput,
        *,
        single_embeds: _EmbeddingInput = None,
        pair_embeds: _EmbeddingInput = None,
        encoder: EmbeddingEncoder | None = None,
        library: ComponentLibrary | None = None,
    ) -> PreparedInput[BioEmuInput]:
        r"""
        Prepare one protein monomer for BioEmu sampling.

        Args:
            structure: Target structure, polymer sequence, sequences, inline sequence, or path
                resolved with ``resolve_polymer_input``.
            single_embeds: Optional explicit single embeddings ``(L, embedding.single_dim)``.
            pair_embeds: Optional explicit pair embeddings ``(L, L, embedding.pair_dim)`` or
                flattened ``(L * L, embedding.pair_dim)`` in row-major order.
            encoder: Optional callable sequence-to-embeddings adapter.
            library: Component definitions used to build structures from sequences.

        Returns:
            The prepared model input and its target correspondence.
        """
        resolved = resolve_polymer_input(cast(Any, structure), library=library)
        return self.processor.prepare_input(
            resolved,
            single_embeds=single_embeds,
            pair_embeds=pair_embeds,
            encoder=encoder,
        )

    def forward(
        self,
        prepared: PreparedInput[BioEmuInput] | Sequence[PreparedInput[BioEmuInput]],
        *,
        num_samples: int = 1,
        num_sampling_steps: int | None = None,
        sampler: str | None = None,
        noise_scale: float | None = None,
        return_trajectory: bool | None = None,
        trajectory_stride: int | None = None,
        filter_samples: bool | None = None,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> BioEmuPipelineOutput:
        r"""
        Sample BioEmu conformational ensembles for one or more prepared inputs.

        Args:
            prepared: Prepared input returned by :meth:`prepare`, or a sequence of prepared inputs
                collated into one dense or nested batch.
            num_samples: Number of conformations to generate per input protein.
            num_sampling_steps: Optional number of reverse-diffusion steps overriding the
                configured sampler schedule.
            sampler: Optional sampler override (``"dpm"`` or ``"heun"``).
            noise_scale: Optional inter-step noise-scale override.
            return_trajectory: Whether to retain reverse-diffusion snapshots.
            trajectory_stride: Stride used when storing trajectory snapshots.
            filter_samples: Optional physical-filter override recorded for postprocessing.
            seed: Optional base seed, mutually exclusive with ``generator``.
            generator: Optional PyTorch generator, mutually exclusive with ``seed``.

        Returns:
            Pipeline output pairing the tensor-only sampled frames and optional trajectory with
            per-call sampler, batching, filtering, and seed metadata.
        """
        prepared_items: tuple[PreparedInput[BioEmuInput], ...]
        if isinstance(prepared, PreparedInput):
            self.processor._validate_prepared(prepared)
            prepared_items = (prepared,)
            features = prepared.features
        else:
            prepared_items = tuple(prepared)
            if not prepared_items:
                fail("value_invalid", RequestRef("prepared", "empty"), reason="no prepared inputs")
            for item in prepared_items:
                if not isinstance(item, PreparedInput):
                    fail("value_invalid", RequestRef("prepared", type(item).__name__), expected="PreparedInput")
                self.processor._validate_prepared(item)
            features = (
                prepared_items[0].features
                if len(prepared_items) == 1
                else cast(BioEmuInput, collate([item.features for item in prepared_items]))
            )
        torch_generator = resolve_generator(device=self.processor.device, seed=seed, generator=generator)
        sampling_config = self.model.config.sampling
        denoiser_config = self.model.config.denoiser
        selected_sampler = denoiser_config.sampler if sampler is None else sampler
        record = sampling_config.return_trajectory if return_trajectory is None else bool(return_trajectory)
        stride = sampling_config.trajectory_stride if trajectory_stride is None else trajectory_stride
        effective_filter = sampling_config.filter_samples if filter_samples is None else bool(filter_samples)
        output = self.model.sample(
            features,
            num_samples=num_samples,
            generator=torch_generator,
            sampler=selected_sampler,
            num_sampling_steps=num_sampling_steps,
            noise_scale=noise_scale,
            return_trajectory=record,
            trajectory_stride=stride,
        )
        chunk_size = sampling_config.batch_size(features.num_residues, num_samples)
        sequences = tuple(_prepared_sequence(item) for item in prepared_items)
        metadata: dict[str, Any] = {
            "sampler": selected_sampler,
            "num_samples": num_samples,
            "batch_size": chunk_size,
            "reference_batch_size": sampling_config.reference_batch_size,
            "reference_length": sampling_config.reference_length,
            "trajectory_stride": stride if record else None,
            "filter_samples": effective_filter,
            "seed": seed,
        }
        if len(sequences) == 1:
            metadata["sequence"] = sequences[0]
            metadata["sequence_length"] = len(sequences[0])
        else:
            metadata["sequence"] = sequences
            metadata["sequences"] = sequences
            metadata["sequence_lengths"] = tuple(len(sequence) for sequence in sequences)
        return BioEmuPipelineOutput(sampling=output, metadata=metadata)

    def postprocess(
        self,
        prepared: PreparedInput[BioEmuInput] | Sequence[PreparedInput[BioEmuInput]],
        output: BioEmuSamplingOutput | BioEmuPipelineOutput,
    ) -> BioEmuFoldResult:
        r"""
        Reconstruct backbone structures and physical-validity values from sampled frames.

        Args:
            prepared: Prepared input whose slot correspondence maps predicted atoms to the target,
                or a sequence of prepared inputs matching a dense or nested batched output.
            output: Raw sampled frame ensemble, either a model sampling output or the pipeline
                output returned by :meth:`forward`.

        Returns:
            Fold result containing one prediction per retained structure, physical-validity
            scores, filtering metadata, and the aligned optional trajectory.
        """
        prepared_items: tuple[PreparedInput[BioEmuInput], ...]
        if isinstance(prepared, PreparedInput):
            prepared_items = (prepared,)
            self.processor._validate_prepared(prepared)
        else:
            prepared_items = tuple(prepared)
            if not prepared_items:
                fail("value_invalid", RequestRef("prepared", "empty"), reason="no prepared inputs")
            for item in prepared_items:
                if not isinstance(item, PreparedInput):
                    fail("value_invalid", RequestRef("prepared", type(item).__name__), expected="PreparedInput")
                self.processor._validate_prepared(item)
        if isinstance(output, BioEmuPipelineOutput):
            sampling_output = output.sampling
            base_metadata = dict(output.metadata)
        elif isinstance(output, BioEmuSamplingOutput):
            sampling_output = output
            base_metadata = self._default_output_metadata(prepared_items, sampling_output)
        else:
            fail("value_invalid", RequestRef("output", type(output).__name__), expected="BioEmuSamplingOutput")
        batch_size = _output_batch_size(sampling_output)
        if batch_size != len(prepared_items):
            fail(
                "value_invalid",
                RequestRef("prepared", str(len(prepared_items))),
                expected_batch=batch_size,
            )
        results = [
            self._postprocess_one(item, sampling_output, index, base_metadata)
            for index, item in enumerate(prepared_items)
        ]
        if len(prepared_items) == 1:
            result = results[0]
            trajectory = _combine_trajectories([result.trajectory], source=sampling_output.trajectory)
            return BioEmuFoldResult(predictions=result.predictions, metadata=result.metadata, trajectory=trajectory)
        predictions = tuple(prediction for result in results for prediction in result.predictions)
        trajectory = _combine_trajectories([result.trajectory for result in results], source=sampling_output.trajectory)
        metadata = dict(base_metadata)
        for key in ("sequence", "sequences", "sequence_length", "sequence_lengths"):
            metadata.pop(key, None)
        sequences = tuple(str(result.metadata.get("sequence", "")) for result in results)
        metadata.update(
            {
                "sequence": sequences,
                "sequences": sequences,
                "sequence_lengths": tuple(len(sequence) for sequence in sequences),
                "num_samples_generated": sum(
                    int(result.metadata.get("num_samples_generated", 0)) for result in results
                ),
                "num_physical_samples": sum(int(result.metadata.get("num_physical_samples", 0)) for result in results),
                "num_samples_returned": len(predictions),
                "physical_valid": tuple(
                    bool(value) for result in results for value in result.metadata.get("physical_valid", ())
                ),
                "physical_filtering_fallback": any(
                    bool(result.metadata.get("physical_filtering_fallback", False)) for result in results
                ),
            }
        )
        return BioEmuFoldResult(predictions=predictions, metadata=metadata, trajectory=trajectory)

    def fold(
        self,
        structure: _FoldInput,
        *,
        num_samples: int = 1,
        num_sampling_steps: int | None = None,
        sampler: str | None = None,
        noise_scale: float | None = None,
        return_trajectory: bool | None = None,
        trajectory_stride: int | None = None,
        filter_samples: bool | None = None,
        single_embeds: _EmbeddingInput = None,
        pair_embeds: _EmbeddingInput = None,
        encoder: EmbeddingEncoder | None = None,
        library: ComponentLibrary | None = None,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> BioEmuFoldResult:
        r"""
        Sample equilibrium conformational ensemble structures with BioEmu.

        Args:
            structure: Target structure, protein polymer sequence, inline sequence, or path
                resolved with ``resolve_polymer_input``, or a nonempty sequence of ``Structure``
                targets for a batched call.
            num_samples: Number of conformations to generate.
            num_sampling_steps: Optional number of reverse-diffusion steps.
            sampler: Optional sampler override (``"dpm"`` or ``"heun"``).
            noise_scale: Optional inter-step noise-scale override.
            return_trajectory: Whether to retain reverse-diffusion snapshots.
            trajectory_stride: Stride used when storing trajectory snapshots.
            filter_samples: Optional physical-filter override.
            single_embeds: Optional explicit single embeddings ``(L, embedding.single_dim)``.
            pair_embeds: Optional explicit pair embeddings.
            encoder: Optional callable sequence-to-embeddings adapter.
            library: Component definitions used to build structures from sequences.
            seed: Optional base seed, mutually exclusive with ``generator``.
            generator: Optional PyTorch generator, mutually exclusive with ``seed``.

        Returns:
            Decoded conformational ensemble with one centered backbone structure per retained
            sample in batch order, physical-validity scores, filtering metadata, and optional
            trajectory.
        """
        if _is_structure_batch(structure):
            structures = tuple(cast(Sequence[Structure], structure))
            if not structures:
                fail("value_invalid", RequestRef("structure", "empty"), reason="no targets in batch")
            if single_embeds is not None or pair_embeds is not None:
                fail(
                    "value_invalid",
                    RequestRef("single_embeds/pair_embeds", "batch"),
                    expected="per-target prepare calls with explicit embeddings",
                )
            prepared_items = tuple(
                self.prepare(
                    item,
                    encoder=encoder,
                    library=library,
                )
                for item in structures
            )
            output = self.forward(
                prepared_items,
                num_samples=num_samples,
                num_sampling_steps=num_sampling_steps,
                sampler=sampler,
                noise_scale=noise_scale,
                return_trajectory=return_trajectory,
                trajectory_stride=trajectory_stride,
                filter_samples=filter_samples,
                seed=seed,
                generator=generator,
            )
            return self.postprocess(prepared_items, output)
        prepared = self.prepare(
            structure,
            single_embeds=single_embeds,
            pair_embeds=pair_embeds,
            encoder=encoder,
            library=library,
        )
        output = self.forward(
            prepared,
            num_samples=num_samples,
            num_sampling_steps=num_sampling_steps,
            sampler=sampler,
            noise_scale=noise_scale,
            return_trajectory=return_trajectory,
            trajectory_stride=trajectory_stride,
            filter_samples=filter_samples,
            seed=seed,
            generator=generator,
        )
        return self.postprocess(prepared, output)

    def _default_output_metadata(
        self,
        prepared_items: Sequence[PreparedInput[BioEmuInput]],
        output: BioEmuSamplingOutput,
    ) -> dict[str, Any]:
        r"""Derive default sampler/batching metadata for a directly postprocessed model output."""
        sampling_config = self.model.config.sampling
        denoiser_config = self.model.config.denoiser
        maximum_length = max(int(item.features.num_residues) for item in prepared_items)
        chunk_size = sampling_config.batch_size(maximum_length, output.num_samples)
        return {
            "sampler": denoiser_config.sampler,
            "num_samples": output.num_samples,
            "batch_size": chunk_size,
            "reference_batch_size": sampling_config.reference_batch_size,
            "reference_length": sampling_config.reference_length,
            "trajectory_stride": (sampling_config.trajectory_stride if output.trajectory is not None else None),
        }

    def _postprocess_one(
        self,
        prepared: PreparedInput[BioEmuInput],
        output: BioEmuSamplingOutput,
        batch_index: int,
        base_metadata: dict[str, Any],
    ) -> BioEmuFoldResult:
        r"""Decode one batch row of sampled frames onto its prepared target."""
        sequence = _prepared_sequence(prepared)
        length = len(sequence)
        if isinstance(output.pos, NestedTensor) or (isinstance(output.pos, Tensor) and output.pos.ndim == 4):
            pos_row = output.pos[batch_index]
        else:
            pos_row = output.pos
        if isinstance(output.node_orientations, NestedTensor) or (
            isinstance(output.node_orientations, Tensor) and output.node_orientations.ndim == 5
        ):
            orientation_row = output.node_orientations[batch_index]
        else:
            orientation_row = output.node_orientations
        pos_nm = pos_row.detach().to(device="cpu")
        node_orientations = orientation_row.detach().to(device="cpu")
        num_samples = output.num_samples
        if num_samples < 1:
            fail("value_invalid", RequestRef("num_samples", str(num_samples)))
        if pos_nm.ndim != 3 or tuple(pos_nm.shape[1:]) != (length, 3):
            fail(
                "value_invalid",
                RequestRef("output.pos", str(tuple(pos_nm.shape))),
                expected=(num_samples, length, 3),
            )
        if node_orientations.ndim != 4 or tuple(node_orientations.shape[1:]) != (length, 3, 3):
            fail(
                "value_invalid",
                RequestRef("output.node_orientations", str(tuple(node_orientations.shape))),
                expected=(num_samples, length, 3, 3),
            )
        row_trajectory = None
        if output.trajectory is not None:
            source = output.trajectory
            if isinstance(source.pos, NestedTensor) or (isinstance(source.pos, Tensor) and source.pos.ndim == 5):
                trajectory_pos = source.pos[batch_index]
            else:
                trajectory_pos = source.pos
            if isinstance(source.node_orientations, NestedTensor) or (
                isinstance(source.node_orientations, Tensor) and source.node_orientations.ndim == 6
            ):
                trajectory_node_orientations = source.node_orientations[batch_index]
            else:
                trajectory_node_orientations = source.node_orientations
            times = (
                source.times[batch_index]
                if isinstance(source.times, Tensor) and source.times.ndim == 2
                else source.times
            )
            row_trajectory = BioEmuTrajectory(
                times=times,
                pos=trajectory_pos,
                node_orientations=trajectory_node_orientations,
                batch_size=[],
            )

        residue_types = _residue_types(prepared)
        known_mask = _known_residue_mask(prepared)
        slot_token, slot_column, slot_selection = _slot_backbone_map(prepared)
        predictions_all: list[FoldPrediction] = []
        physical_all: list[bool] = []

        for sample_index in range(num_samples):
            sample_pos = pos_nm[sample_index].to(dtype=torch.float64) * 10.0
            sample_pos = sample_pos - sample_pos.mean(dim=0, keepdim=True)
            sample_node_orientation = node_orientations[sample_index].to(dtype=sample_pos.dtype)
            atom37, atom37_mask = _backbone_atom37(
                sample_pos,
                sample_node_orientation,
                residue_types,
                device=sample_pos.device,
            )
            atom37 = _adjust_oxygen_pos(atom37, pos_is_known=known_mask)
            physical = _physical_validity(atom37, atom37_mask)
            physical_all.append(physical)
            structure = _decode_sample(
                prepared,
                atom37,
                atom37_mask,
                slot_token=slot_token,
                slot_column=slot_column,
                slot_selection=slot_selection,
            )
            predictions_all.append(
                FoldPrediction(
                    structure=structure,
                    scores={"physical_valid": Score(1.0 if physical else 0.0, preferred="higher")},
                )
            )

        metadata = dict(base_metadata)
        for key in ("sequence", "sequences", "sequence_length", "sequence_lengths"):
            metadata.pop(key, None)
        metadata["sequence_length"] = length
        filter_samples = bool(metadata.get("filter_samples", self.model.config.sampling.filter_samples))
        physical_array = np.asarray(physical_all, dtype=bool)
        kept = list(range(num_samples))
        fell_back = False
        if filter_samples:
            matches = np.flatnonzero(physical_array).tolist()
            if matches:
                kept = matches
            else:
                fell_back = True
                warnings.warn(
                    "BioEmu physical filtering removed every sample; returning all unphysical samples. "
                    "Increase num_samples, use a different sampler or more steps, or disable filtering "
                    "with sampling.filter_samples=False.",
                    stacklevel=2,
                )
        predictions = tuple(predictions_all[index] for index in kept)
        trajectory = _subset_trajectory(row_trajectory, kept, total=num_samples)
        metadata.update(
            {
                "sequence": sequence,
                "num_samples_generated": num_samples,
                "num_physical_samples": int(physical_array.sum()),
                "num_samples_returned": len(predictions),
                "physical_valid": tuple(bool(value) for value in physical_array.tolist()),
                "physical_filtering_fallback": fell_back,
            }
        )
        return BioEmuFoldResult(predictions=predictions, metadata=metadata, trajectory=trajectory)


def _is_structure_batch(structure: _FoldInput) -> bool:
    r"""Whether the fold input is a non-path sequence of separate structures."""
    if isinstance(structure, (Structure, PolymerSequence, str, bytes, PathLike)):
        return False
    if not isinstance(structure, Sequence):
        return False
    items = tuple(structure)
    return not items or all(isinstance(item, Structure) for item in items)


def _prepared_sequence(prepared: PreparedInput[BioEmuInput]) -> str:
    r"""Read the one-letter protein sequence from the prepared token layout."""
    layout = prepared.context.slots.layout
    return "".join(TOKENS[int(code)] for code in layout.token_class.tolist())


def _output_batch_size(output: BioEmuSamplingOutput) -> int:
    r"""Return the leading batch size of a canonical BioEmu sampling output."""
    if isinstance(output.pos, NestedTensor):
        return len(output.pos)
    if output.pos.ndim != 4:
        fail("value_invalid", RequestRef("output.pos", str(tuple(output.pos.shape))), expected_rank=4)
    return int(output.pos.shape[0])


def _combine_trajectory_tensors(tensors: list[Tensor], *, source: Tensor) -> Tensor:
    r"""Combine per-target ``(S, T, L_i, ...)`` snapshots into batch-leading layout."""
    shapes = [tuple(tensor.shape) for tensor in tensors]
    same_shape = all(shape == shapes[0] for shape in shapes[1:])
    nested_source = isinstance(source, NestedTensor)
    if same_shape and not nested_source:
        return torch.stack(tensors, dim=0)
    if same_shape:
        ragged_dims: tuple[int, ...] = (2,)
    else:
        rank = len(shapes[0])
        if any(len(shape) != rank for shape in shapes[1:]):
            fail("value_invalid", RequestRef("trajectory", str(shapes)), expected="uniform trajectory rank")
        ragged_dims = tuple(dim for dim in range(rank) if any(shape[dim] != shapes[0][dim] for shape in shapes[1:]))
        if not ragged_dims:
            ragged_dims = (2,)
    if isinstance(source, NestedTensor):
        return nested_like(source, tensors, ragged_dims=ragged_dims)
    return NestedTensor(tensors, ragged_dims=ragged_dims, batch_first=True)


def _combine_trajectories(
    entries: Sequence[BioEmuTrajectory | None],
    *,
    source: BioEmuTrajectory | None,
) -> BioEmuTrajectory | None:
    r"""Combine per-target filtered trajectories into one batch-leading trajectory."""
    if not entries or any(entry is None for entry in entries):
        return None
    trajectories = [cast(BioEmuTrajectory, entry) for entry in entries]
    if source is None:
        source = trajectories[0]
    times = torch.stack([entry.times for entry in trajectories], dim=0)
    pos = _combine_trajectory_tensors(
        [entry.pos for entry in trajectories],
        source=source.pos,
    )
    node_orientations = _combine_trajectory_tensors(
        [entry.node_orientations for entry in trajectories],
        source=source.node_orientations,
    )
    return BioEmuTrajectory(
        times=times,
        pos=pos,
        node_orientations=node_orientations,
        batch_size=[len(trajectories)],
    )


def _residue_types(prepared: PreparedInput[BioEmuInput]) -> Tensor:
    r"""
    Return geometry-table residue rows along the prepared residue axis.

    The prepared layout carries canonical token classes of ``ofoldx.data.tokenization.TOKENS``.
    Standard amino-acid tokens index the architecture's 20-row standard-residue geometry table.
    Non-standard or unknown classes use the ALA row zero fallback, matching upstream
    ``residue_constants.restype_order.get(x, 0)``. This geometry lookup is a non-token channel
    distinct from the canonical model token axis.
    """
    layout = prepared.context.slots.layout
    token_classes = np.asarray(layout.token_class, dtype=np.int64)
    geometry_rows = residue_constants.AMINO_ACID_TYPE_BY_TOKEN[token_classes]
    geometry_rows = np.where(geometry_rows < residue_constants.NUM_AMINO_ACID_TYPES, geometry_rows, 0)
    return torch.as_tensor(geometry_rows, dtype=torch.long, device="cpu")


def _known_residue_mask(prepared: PreparedInput[BioEmuInput]) -> Tensor | None:
    r"""Return the optional known-residue mask on CPU for oxygen imputation."""
    known = prepared.features.pos_is_known
    if known is None:
        return None
    return known.detach().to(device="cpu", dtype=torch.bool).reshape(-1)


def _slot_backbone_map(
    prepared: PreparedInput[BioEmuInput],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Map prepared atom slots whose reference name is a reconstructed backbone atom."""
    slots = prepared.context.slots
    names = prepared.context.structure.system.reference_atom_names()
    columns = np.full(len(slots.atom), -1, dtype=np.int64)
    for slot, atom in enumerate(slots.atom.tolist()):
        if atom < 0:
            continue
        columns[slot] = _BACKBONE_ATOM_COLUMNS.get(str(names[atom]), -1)
    selection = np.flatnonzero(columns >= 0)
    return slots.token[selection], columns[selection], selection


def _backbone_atom37(
    pos: Tensor,
    node_orientations: Tensor,
    residue_types: Tensor,
    *,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    r"""Reconstruct backbone N, CA, C, CB, O positions in atom37 order from residue frames."""
    length = int(pos.shape[0])
    dtype = pos.dtype
    residue_types = residue_types.to(device=device, dtype=torch.long)
    default_frames = torch.as_tensor(
        residue_constants.AMINO_ACID_RIGID_GROUP_DEFAULT_FRAME,
        device=device,
        dtype=dtype,
    )[residue_types]
    atom14_to_group = torch.as_tensor(
        residue_constants.AMINO_ACID_ATOM14_TO_RIGID_GROUP,
        device=device,
        dtype=torch.long,
    )[residue_types]
    atom14_positions = torch.as_tensor(
        residue_constants.AMINO_ACID_ATOM14_RIGID_GROUP_POSITIONS,
        device=device,
        dtype=dtype,
    )[residue_types]
    atom14_mask = torch.as_tensor(
        residue_constants.AMINO_ACID_ATOM14_MASK,
        device=device,
        dtype=torch.bool,
    )[residue_types]
    zero_torsions = torch.zeros((length, 7), device=device, dtype=dtype)
    identity_torsions = torch.ones((length, 7), device=device, dtype=dtype)
    torsion_sin_cos = torch.stack((zero_torsions, identity_torsions), dim=-1)
    rotation, translation = torsion_angles_to_frames(
        node_orientations,
        pos,
        torsion_sin_cos,
        default_frames=default_frames,
    )
    atom14 = frames_to_atom14_positions(
        rotation,
        translation,
        atom14_to_rigid_group=atom14_to_group,
        atom14_rigid_group_positions=atom14_positions,
        atom14_mask=atom14_mask,
    )
    atom37 = torch.zeros((length, residue_constants.NUM_ATOM_TYPES, 3), device=device, dtype=dtype)
    mask = torch.zeros((length, residue_constants.NUM_ATOM_TYPES), device=device, dtype=torch.bool)
    atom14_names = residue_constants.AMINO_ACID_ATOM14_NAMES["ALA"]
    for atom_name, column in _BACKBONE_ATOM_COLUMNS.items():
        source_column = atom14_names.index(atom_name)
        atom37[:, column] = atom14[:, source_column]
        mask[:, column] = atom14_mask[:, source_column]
    return atom37, mask


def _adjust_oxygen_pos(atom37: Tensor, pos_is_known: Tensor | None = None) -> Tensor:
    r"""Impute carbonyl oxygen positions from adjacent backbone frames in angstroms."""
    adjusted = atom37.clone()
    length = int(adjusted.shape[0])
    if length == 0:
        return adjusted
    if length > 1:
        calpha_to_carbonyl = adjusted[:-1, 2, :] - adjusted[:-1, 1, :]
        calpha_to_carbonyl = calpha_to_carbonyl / (
            torch.linalg.vector_norm(calpha_to_carbonyl, dim=-1, keepdim=True) + 1e-7
        )
        nitrogen_to_carbonyl = adjusted[:-1, 2, :] - adjusted[1:, 0, :]
        nitrogen_to_carbonyl = nitrogen_to_carbonyl / (
            torch.linalg.vector_norm(nitrogen_to_carbonyl, dim=-1, keepdim=True) + 1e-7
        )
        carbonyl_to_oxygen = calpha_to_carbonyl + nitrogen_to_carbonyl
        carbonyl_to_oxygen = carbonyl_to_oxygen / (
            torch.linalg.vector_norm(carbonyl_to_oxygen, dim=-1, keepdim=True) + 1e-7
        )
        adjusted[:-1, 4, :] = adjusted[:-1, 2, :] + carbonyl_to_oxygen * _C_O_BOND_LENGTH

    calpha_to_carbonyl_term = adjusted[:, 2, :] - adjusted[:, 1, :]
    calpha_to_carbonyl_term = calpha_to_carbonyl_term / (
        torch.linalg.vector_norm(calpha_to_carbonyl_term, dim=-1, keepdim=True) + 1e-7
    )
    calpha_to_nitrogen_term = adjusted[:, 0, :] - adjusted[:, 1, :]
    calpha_to_nitrogen_term = calpha_to_nitrogen_term / (
        torch.linalg.vector_norm(calpha_to_nitrogen_term, dim=-1, keepdim=True) + 1e-7
    )
    carbonyl_to_oxygen_term = calpha_to_carbonyl_term + calpha_to_nitrogen_term
    carbonyl_to_oxygen_term = carbonyl_to_oxygen_term / (
        torch.linalg.vector_norm(carbonyl_to_oxygen_term, dim=-1, keepdim=True) + 1e-7
    )
    if pos_is_known is None:
        known = torch.ones((length,), dtype=torch.bool, device=adjusted.device)
    else:
        known = pos_is_known.to(device=adjusted.device, dtype=torch.bool).reshape(-1)
        if known.numel() != length:
            fail(
                "value_invalid",
                RequestRef("pos_is_known", str(tuple(known.shape))),
                expected=(length,),
            )
    next_residue_gone = torch.cat(
        [~known, torch.ones((1,), dtype=torch.bool, device=adjusted.device)],
        dim=0,
    )[1:]
    adjusted[next_residue_gone, 4, :] = (
        adjusted[next_residue_gone, 2, :] + carbonyl_to_oxygen_term[next_residue_gone, :] * _C_O_BOND_LENGTH
    )
    return adjusted


def _physical_validity(atom37: Tensor, atom37_mask: Tensor) -> bool:
    r"""Apply sequential CA--CA, C--N, and nonlocal backbone clash criteria."""
    length = int(atom37.shape[0])
    if length == 0:
        return False
    ca_column = _BACKBONE_ATOM_COLUMNS["CA"]
    c_column = _BACKBONE_ATOM_COLUMNS["C"]
    n_column = _BACKBONE_ATOM_COLUMNS["N"]
    if length > 1:
        ca_present = atom37_mask[:-1, ca_column] & atom37_mask[1:, ca_column]
        ca_distances = torch.linalg.vector_norm(atom37[:-1, ca_column] - atom37[1:, ca_column], dim=-1)
        if bool(((ca_present & (ca_distances >= _MAX_CA_SEQUENCE_DISTANCE)).any()).item()):
            return False
        cn_present = atom37_mask[:-1, c_column] & atom37_mask[1:, n_column]
        cn_distances = torch.linalg.vector_norm(atom37[:-1, c_column] - atom37[1:, n_column], dim=-1)
        if bool(((cn_present & (cn_distances >= _MAX_CN_SEQUENCE_DISTANCE)).any()).item()):
            return False

    backbone_mask = atom37_mask[:, :5].reshape(-1)
    if not bool(backbone_mask.any()):
        return True
    backbone_positions = atom37[:, :5, :].reshape(-1, 3)[backbone_mask]
    residue_index = torch.arange(length, device=atom37.device).repeat_interleave(5)[backbone_mask]
    atom_count = int(backbone_positions.shape[0])
    chunk = 512
    for start in range(0, atom_count, chunk):
        stop = min(start + chunk, atom_count)
        distances = torch.cdist(backbone_positions[start:stop], backbone_positions)
        separation = (residue_index[start:stop, None] - residue_index[None, :]).abs()
        clash = (separation > 2) & (distances < _MIN_NONLOCAL_CLASH_DISTANCE)
        if bool(clash.any().item()):
            return False
    return True


def _decode_sample(
    prepared: PreparedInput[BioEmuInput],
    atom37: Tensor,
    atom37_mask: Tensor,
    *,
    slot_token: np.ndarray,
    slot_column: np.ndarray,
    slot_selection: np.ndarray,
) -> Structure:
    r"""Place reconstructed backbone coordinates onto the prepared target's canonical slots."""
    slots = prepared.context.slots
    coordinates = np.zeros((len(slots.atom), 3), dtype=np.float64)
    valid = np.zeros(len(slots.atom), dtype=bool)
    if len(slot_selection):
        token = slot_token.astype(np.int64, copy=False)
        column = slot_column.astype(np.int64, copy=False)
        length = int(prepared.features.num_residues)
        in_range = (token >= 0) & (token < length) & (column >= 0) & (column < atom37.shape[1])
        if bool(in_range.any()):
            atom37_cpu = atom37.detach().to(device="cpu", dtype=torch.float64).numpy()
            mask_cpu = atom37_mask.detach().to(device="cpu", dtype=torch.bool).numpy()
            selected_positions = np.flatnonzero(in_range)
            atom_coords = atom37_cpu[token[in_range], column[in_range]]
            present = mask_cpu[token[in_range], column[in_range]] & np.isfinite(atom_coords).all(axis=-1)
            if bool(present.any()):
                accepted = slot_selection[selected_positions[present]]
                coordinates[accepted] = atom_coords[present]
                valid[accepted] = True
    return decode_coordinates(prepared, coordinates, valid=valid)[0]


def _subset_trajectory(
    trajectory: BioEmuTrajectory | None,
    kept: Sequence[int],
    *,
    total: int,
) -> BioEmuTrajectory | None:
    r"""Select retained sample rows from an optional reverse-diffusion trajectory."""
    if trajectory is None:
        return None
    if list(kept) == list(range(total)):
        return trajectory
    index = torch.as_tensor(list(kept), dtype=torch.long, device=trajectory.pos.device)
    return BioEmuTrajectory(
        times=trajectory.times,
        pos=trajectory.pos.index_select(0, index),
        node_orientations=trajectory.node_orientations.index_select(0, index),
        batch_size=[],
    )


@dataclass(eq=False)
class BioEmuPipelineOutput:
    r"""
    Raw pipeline sampling output paired with per-call provenance metadata.

    Attributes:
        sampling: Canonical tensor-only model sampling output.
        metadata: Sampler, batching, trajectory, filtering, and seed settings for postprocessing.
    """

    sampling: BioEmuSamplingOutput
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def pos(self) -> Tensor | NestedTensor:
        r"""Sampled frame translations from the underlying model output."""
        return self.sampling.pos

    @property
    def node_orientations(self) -> Tensor | NestedTensor:
        r"""Sampled frame rotations from the underlying model output."""
        return self.sampling.node_orientations

    @property
    def trajectory(self) -> BioEmuTrajectory | None:
        r"""Optional reverse-diffusion trajectory from the underlying model output."""
        return self.sampling.trajectory

    @property
    def num_samples(self) -> int:
        r"""Number of sampled structures per input protein."""
        return self.sampling.num_samples


@dataclass(eq=False)
class BioEmuFoldResult(FoldResult):
    r"""
    Conformational ensemble predictions generated by BioEmu.

    Attributes:
        predictions: Decoded backbone structures in generation order (after optional physical
            filtering), concatenated across input proteins for a batch.
        metadata: Model sampler/batching settings plus sequence fields and postprocessing counts
            (`num_samples_generated`, `num_physical_samples`, `num_samples_returned`,
            `physical_valid`, `physical_filtering_fallback`). Per-target sequence fields are scalar
            for one prepared input and tuples for a batch. ``seed`` and ``filter_samples`` are
            present when the output passed through :meth:`BioEmuPipeline.forward`; direct
            :meth:`BioEmuPipeline.postprocess` omits those pipeline-added fields.
        trajectory: Optional reverse-diffusion snapshots aligned with ``predictions``. Snapshots
            retain a leading batch axis as dense ``Tensor`` or batch-leading ``NestedTensor``
            (ragged residue axis ``(2,)`` when sample counts match), with batch-leading times of
            shape ``(B, T)``.
    """

    metadata: dict[str, Any] = field(default_factory=dict)
    trajectory: BioEmuTrajectory | None = None
