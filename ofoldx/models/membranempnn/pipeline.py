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

r"""Pipelines for MembraneMPNN."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import cast

import torch
from torch import Tensor

from ...chemistry.definitions import ComponentLibrary, configured_library
from ...data.molecular import ComponentRef
from ...data.structure import Structure
from ...data.tokenization import STANDARD_AMINO_ACID_TOKENS, TOKEN_INDEX, TOKENS
from ...errors import RequestRef, fail
from ...metrics.sequence import known_recovery_mask, sequence_nll, token_recovery
from ...pipelines import (
    ComponentSpec,
    CompositePipeline,
    DesignPipeline,
    ModelPipeline,
    ScorePipeline,
    resolve_generator,
)
from ...results import (
    AutoregressiveProbabilityResult,
    DesignAndPackResult,
    DesignCandidate,
    DesignResult,
    PackResult,
    Score,
    ScoreResult,
    floating_numpy,
)
from ...results.probabilities import bind_autoregressive_probabilities
from ..conditions import AllowedResidueIdentities, TiedResidueIdentities
from ..design import DesignRecord, PositionSelection, produce_design
from ..mpnn_packer import MpnnPackerPipeline
from ..preparation import PreparedInput
from ..processing import model_log_probabilities
from .model import MembraneMpnnInput, MembraneMpnnModel, MembraneMpnnOutput, MembraneMpnnSamplingOutput
from .processor import MembraneMpnnProcessor


class _MembraneMpnnProbabilityOperations(ModelPipeline[MembraneMpnnModel, MembraneMpnnProcessor]):
    r"""Shared fixed-backbone probability preparation and evaluation."""

    model_architecture = "membranempnn"

    def prepare_probabilities(
        self,
        structure: Structure,
        *,
        membrane_labels: int | Mapping[ComponentRef, int] = 0,
        sequence: str | Mapping[str, str] | None = None,
        design: PositionSelection = PositionSelection(),
        conditions: Sequence[TiedResidueIdentities] = (),
        filter_by_occupancy: bool = True,
    ) -> PreparedInput[MembraneMpnnInput]:
        r"""
        Prepare the structure and sequence identities for probability evaluation.

        Args:
            structure: Target structure with observed backbone coordinates.
            membrane_labels: A scalar membrane label or a label mapping by residue.
            sequence: Optional one-letter sequence for one instance, or sequences by instance. Defaults to the
                target's classes.
            design: Positions included in the designed-sequence scope.
            conditions: Tied-identity conditions applied to the decoding order.
            filter_by_occupancy: Whether atoms with known occupancy at or below zero are treated as unobserved.

        Returns:
            The model input, canonical target, correspondence, design scope, and preparation records.
        """
        return self.processor.prepare_input(
            structure,
            membrane_labels=membrane_labels,
            sequence=sequence,
            design=design,
            conditions=conditions,
            filter_by_occupancy=filter_by_occupancy,
        )

    def autoregressive_probabilities(
        self,
        structure: Structure,
        *,
        membrane_labels: int | Mapping[ComponentRef, int] = 0,
        sequence: str | Mapping[str, str] | None = None,
        design: PositionSelection = PositionSelection(),
        conditions: Sequence[TiedResidueIdentities] = (),
        filter_by_occupancy: bool = True,
        num_decoding_orders: int = 1,
        coordinate_noise: float = 0.0,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> AutoregressiveProbabilityResult:
        r"""
        Evaluate sequence-conditioned probabilities over autoregressive decoding orders.

        Args:
            structure: Target structure with observed backbone coordinates.
            membrane_labels: A scalar membrane label or a label mapping by residue.
            sequence: Optional one-letter sequence for one instance, or sequences by instance. Defaults to the
                target's classes.
            design: Positions included in the designed-sequence scope.
            conditions: Tied-identity conditions applied to the decoding order.
            filter_by_occupancy: Whether atoms with known occupancy at or below zero are treated as unobserved.
            num_decoding_orders: Number of autoregressive decoding orders to evaluate.
            coordinate_noise: Standard deviation of coordinate noise applied before encoding.
            seed: Optional integer seed, mutually exclusive with ``generator``.
            generator: Caller-owned PyTorch random generator on the evaluation device.

        Returns:
            Probability evaluation with per-residue logits and decoding ranks in canonical residue order.
        """
        return self._probabilities(
            "autoregressive_probabilities",
            structure,
            membrane_labels=membrane_labels,
            sequence=sequence,
            design=design,
            conditions=conditions,
            filter_by_occupancy=filter_by_occupancy,
            num_decoding_orders=num_decoding_orders,
            coordinate_noise=coordinate_noise,
            seed=seed,
            generator=generator,
        )

    def sequence_free_autoregressive_probabilities(
        self,
        structure: Structure,
        *,
        membrane_labels: int | Mapping[ComponentRef, int] = 0,
        sequence: str | Mapping[str, str] | None = None,
        design: PositionSelection = PositionSelection(),
        conditions: Sequence[TiedResidueIdentities] = (),
        filter_by_occupancy: bool = True,
        num_decoding_orders: int = 1,
        coordinate_noise: float = 0.0,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> AutoregressiveProbabilityResult:
        r"""
        Evaluate sequence-free probabilities over autoregressive decoding orders.

        Args:
            structure: Target structure with observed backbone coordinates.
            membrane_labels: A scalar membrane label or a label mapping by residue.
            sequence: Optional one-letter sequence for one instance, or sequences by instance. Defaults to the
                target's classes.
            design: Positions included in the designed-sequence scope.
            conditions: Tied-identity conditions applied to the decoding order.
            filter_by_occupancy: Whether atoms with known occupancy at or below zero are treated as unobserved.
            num_decoding_orders: Number of autoregressive decoding orders to evaluate.
            coordinate_noise: Standard deviation of coordinate noise applied before encoding.
            seed: Optional integer seed, mutually exclusive with ``generator``.
            generator: Caller-owned PyTorch random generator on the evaluation device.

        Returns:
            Probability evaluation with per-residue logits and decoding ranks in canonical residue order.
        """
        return self._probabilities(
            "sequence_free_autoregressive_probabilities",
            structure,
            membrane_labels=membrane_labels,
            sequence=sequence,
            design=design,
            conditions=conditions,
            filter_by_occupancy=filter_by_occupancy,
            num_decoding_orders=num_decoding_orders,
            coordinate_noise=coordinate_noise,
            seed=seed,
            generator=generator,
        )

    def conditional_probabilities(
        self,
        structure: Structure,
        *,
        membrane_labels: int | Mapping[ComponentRef, int] = 0,
        sequence: str | Mapping[str, str] | None = None,
        design: PositionSelection = PositionSelection(),
        filter_by_occupancy: bool = True,
        num_decoding_orders: int = 1,
        coordinate_noise: float = 0.0,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> AutoregressiveProbabilityResult:
        r"""
        Evaluate target-last conditional probabilities for every residue.

        Args:
            structure: Target structure with observed backbone coordinates.
            membrane_labels: A scalar membrane label or a label mapping by residue.
            sequence: Optional one-letter sequence for one instance, or sequences by instance. Defaults to the
                target's classes.
            design: Positions included in the designed-sequence scope.
            filter_by_occupancy: Whether atoms with known occupancy at or below zero are treated as unobserved.
            num_decoding_orders: Number of base decoding orders to evaluate.
            coordinate_noise: Standard deviation of coordinate noise applied before encoding.
            seed: Optional integer seed, mutually exclusive with ``generator``.
            generator: Caller-owned PyTorch random generator on the evaluation device.

        Returns:
            Probability evaluation with per-residue logits and decoding ranks in canonical residue order.
        """
        return self._probabilities(
            "conditional_probabilities",
            structure,
            membrane_labels=membrane_labels,
            sequence=sequence,
            design=design,
            conditions=(),
            filter_by_occupancy=filter_by_occupancy,
            num_decoding_orders=num_decoding_orders,
            coordinate_noise=coordinate_noise,
            seed=seed,
            generator=generator,
        )

    def unconditional_probabilities(
        self,
        structure: Structure,
        *,
        membrane_labels: int | Mapping[ComponentRef, int] = 0,
        sequence: str | Mapping[str, str] | None = None,
        design: PositionSelection = PositionSelection(),
        filter_by_occupancy: bool = True,
        num_decoding_orders: int = 1,
        coordinate_noise: float = 0.0,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> AutoregressiveProbabilityResult:
        r"""
        Evaluate unconditional probabilities for every residue.

        Args:
            structure: Target structure with observed backbone coordinates.
            membrane_labels: A scalar membrane label or a label mapping by residue.
            sequence: Optional one-letter sequence for one instance, or sequences by instance. Defaults to the
                target's classes.
            design: Positions included in the designed-sequence scope.
            filter_by_occupancy: Whether atoms with known occupancy at or below zero are treated as unobserved.
            num_decoding_orders: Number of base decoding orders to evaluate.
            coordinate_noise: Standard deviation of coordinate noise applied before encoding.
            seed: Optional integer seed, mutually exclusive with ``generator``.
            generator: Caller-owned PyTorch random generator on the evaluation device.

        Returns:
            Probability evaluation with per-residue logits and decoding ranks in canonical residue order.

        Notes:
            Each target residue is decoded first.
        """
        return self._probabilities(
            "unconditional_probabilities",
            structure,
            membrane_labels=membrane_labels,
            sequence=sequence,
            design=design,
            conditions=(),
            filter_by_occupancy=filter_by_occupancy,
            num_decoding_orders=num_decoding_orders,
            coordinate_noise=coordinate_noise,
            seed=seed,
            generator=generator,
        )

    def decode_probabilities(
        self, prepared: PreparedInput[MembraneMpnnInput], output: MembraneMpnnOutput
    ) -> AutoregressiveProbabilityResult:
        r"""
        Bind raw probability logits and ranks to their canonical residue axis.

        Args:
            prepared: Prepared structure, including the target and residue correspondence.
            output: Raw probability logits and decoding ranks from the model.

        Returns:
            Probability evaluation with per-residue logits and decoding ranks in canonical residue order.
        """
        input = prepared.features
        return bind_autoregressive_probabilities(
            prepared.context.structure,
            input.component_index,
            input.sequence_tokens,
            input.residue_mask,
            input.design_mask,
            output.logits,
            output.decoding_ranks,
        )

    def _probabilities(
        self,
        operation: str,
        structure: Structure,
        *,
        membrane_labels: int | Mapping[ComponentRef, int],
        sequence: str | Mapping[str, str] | None,
        design: PositionSelection,
        conditions: Sequence[TiedResidueIdentities],
        filter_by_occupancy: bool,
        num_decoding_orders: int,
        coordinate_noise: float,
        seed: int | None,
        generator: torch.Generator | None,
    ) -> AutoregressiveProbabilityResult:
        r"""Prepare, evaluate, and bind one autoregressive probability operation."""
        prepared = self.prepare_probabilities(
            structure,
            membrane_labels=membrane_labels,
            sequence=sequence,
            design=design,
            conditions=conditions,
            filter_by_occupancy=filter_by_occupancy,
        )
        generator = resolve_generator(
            device=prepared.features.backbone_coordinates.device, seed=seed, generator=generator
        )
        output = getattr(self.model, operation)(
            prepared.features,
            num_decoding_orders=num_decoding_orders,
            coordinate_noise=coordinate_noise,
            generator=generator,
        )
        return self.decode_probabilities(prepared, output)


class MembraneMpnnPipeline(_MembraneMpnnProbabilityOperations, DesignPipeline):
    r"""
    Sequence design pipeline for MembraneMPNN.

    Notes:
        The model conditions on observed protein backbone coordinates and scalar or per-residue membrane
        labels.
    """

    def prepare(
        self,
        structure: Structure,
        *,
        membrane_labels: int | Mapping[ComponentRef, int] = 0,
        design: PositionSelection = PositionSelection(),
        conditions: Sequence[AllowedResidueIdentities | TiedResidueIdentities] = (),
        tied_weights: Mapping[ComponentRef, float] | None = None,
        residue_logit_bias: Mapping[ComponentRef, Tensor] | None = None,
        filter_by_occupancy: bool = True,
    ) -> PreparedInput[MembraneMpnnInput]:
        r"""
        Prepare the structure and sequence constraints for design.

        Args:
            structure: Target structure with observed backbone coordinates.
            membrane_labels: A scalar membrane label or a label mapping by residue.
            design: Positions to design. Defaults to every valid protein residue.
            conditions: Allowed-identity and tied-identity conditions.
            tied_weights: Optional sampling coefficients for members of tied groups. Each unspecified member
                receives a coefficient of one.
            residue_logit_bias: Per-residue additive bias with ``len(TOKENS)`` entries in canonical token order.
            filter_by_occupancy: Whether atoms with known occupancy at or below zero are treated as unobserved.

        Returns:
            The model input, canonical target, correspondence, design scope, and preparation records.
        """
        return self.processor.prepare_input(
            structure,
            membrane_labels=membrane_labels,
            design=design,
            conditions=conditions,
            tied_weights=tied_weights,
            residue_logit_bias=residue_logit_bias,
            filter_by_occupancy=filter_by_occupancy,
        )

    def forward(
        self,
        prepared: PreparedInput[MembraneMpnnInput],
        *,
        num_candidates: int = 1,
        temperature: float = 0.1,
        coordinate_noise: float = 0.0,
        global_logit_bias: Tensor | None = None,
        global_omit_tokens: Sequence[str] = ("X",),
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> MembraneMpnnSamplingOutput:
        r"""
        Sample sequence candidates from a prepared structure.

        Args:
            prepared: Prepared structure, including backbone features and residue constraints.
            num_candidates: Number of complete sequence candidates to sample.
            temperature: Positive autoregressive sampling temperature.
            coordinate_noise: Standard deviation of coordinate noise applied before encoding.
            global_logit_bias: Additive bias with ``len(TOKENS)`` entries in canonical token order.
            global_omit_tokens: One-letter classes excluded from sampling.
            seed: Optional integer seed, mutually exclusive with ``generator``.
            generator: Caller-owned PyTorch random generator on the sampling device.

        Returns:
            Raw candidate sampling tensors.
        """
        input = prepared.features
        generator = resolve_generator(device=input.backbone_coordinates.device, seed=seed, generator=generator)
        omit_mask = omit_token_mask(global_omit_tokens, device=input.residue_mask.device)
        if omit_mask is None:
            omit_mask = torch.zeros(len(TOKENS), dtype=torch.bool, device=input.residue_mask.device)
        return self.model.design(
            input,
            num_candidates=num_candidates,
            temperature=temperature,
            coordinate_noise=coordinate_noise,
            global_logit_bias=global_logit_bias,
            global_omit_token_mask=omit_mask,
            generator=generator,
        )

    def postprocess(
        self,
        prepared: PreparedInput[MembraneMpnnInput],
        output: MembraneMpnnSamplingOutput,
        *,
        library: ComponentLibrary | None = None,
    ) -> MembraneMpnnDesignResult:
        r"""
        Construct and score the designed molecular targets.

        Args:
            prepared: Prepared structure, including the target and residue correspondence.
            output: Sequence sampling tensors from ``forward``.
            library: Chemical definitions used to construct replacement residues. Defaults to the configured
                CCD.

        Returns:
            Candidates in sampling order and their design records. Each candidate carries designed sequence
                confidence and sequence recovery.

        Notes:
            A candidate that selects the original biological class keeps the source occurrence. Selecting a different
            class creates its standard component and keeps the backbone guide coordinates. The new side-chain
            coordinates are unobserved.
        """
        input = prepared.features
        designed = input.residue_mask & input.design_mask
        confidence = torch.exp(-sequence_nll(output.log_probabilities, output.sequence_tokens, designed))
        native = known_recovery_mask(input.sequence_tokens, designed)
        recovery = token_recovery(output.sequence_tokens, input.sequence_tokens, native)
        refs = prepared.context.structure.system.component_refs(input.component_index[0].cpu().numpy())
        native_scope = frozenset(ref for ref, keep in zip(refs, native[0].cpu().tolist()) if keep)
        scores = torch.stack((confidence, recovery), dim=-1).detach().cpu().double().numpy()
        scope, _ = residue_scopes(prepared)
        rows = designed[0].cpu().numpy()
        positions = input.component_index[0].cpu().numpy()[rows]
        classes = output.sequence_tokens.detach().cpu().numpy()[:, rows]
        library = configured_library() if library is None else library
        candidates, records = [], []
        for index in range(classes.shape[0]):
            target, record = produce_design(
                prepared, classes[index], positions=positions, table=self.processor.layout, library=library
            )
            candidates.append(
                DesignCandidate(
                    target=target,
                    scores={
                        "designed_sequence_confidence": Score(float(scores[index, 0]), None, "higher", scope),
                        "sequence_recovery": Score(float(scores[index, 1]), None, "higher", native_scope),
                    },
                )
            )
            records.append(record)
        return MembraneMpnnDesignResult(candidates=tuple(candidates), records=tuple(records))

    def design(
        self,
        structure: Structure,
        *,
        membrane_labels: int | Mapping[ComponentRef, int] = 0,
        design: PositionSelection = PositionSelection(),
        conditions: Sequence[AllowedResidueIdentities | TiedResidueIdentities] = (),
        tied_weights: Mapping[ComponentRef, float] | None = None,
        residue_logit_bias: Mapping[ComponentRef, Tensor] | None = None,
        filter_by_occupancy: bool = True,
        num_candidates: int = 1,
        temperature: float = 0.1,
        coordinate_noise: float = 0.0,
        global_logit_bias: Tensor | None = None,
        global_omit_tokens: Sequence[str] = ("X",),
        library: ComponentLibrary | None = None,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> MembraneMpnnDesignResult:
        r"""
        Design sequences with MembraneMPNN.

        Args:
            structure: Target structure with observed backbone coordinates.
            membrane_labels: A scalar membrane label or a label mapping by residue.
            design: Positions to design. Defaults to every valid protein residue.
            conditions: Allowed-identity and tied-identity conditions.
            tied_weights: Optional sampling coefficients for members of tied groups. Each unspecified member
                receives a coefficient of one.
            residue_logit_bias: Per-residue additive bias with ``len(TOKENS)`` entries in canonical token order.
            filter_by_occupancy: Whether atoms with known occupancy at or below zero are treated as unobserved.
            num_candidates: Number of complete sequence candidates to sample.
            temperature: Positive autoregressive sampling temperature.
            coordinate_noise: Standard deviation of coordinate noise applied before encoding.
            global_logit_bias: Additive bias with ``len(TOKENS)`` entries in canonical token order.
            global_omit_tokens: One-letter classes excluded from sampling.
            library: Chemical definitions used to construct replacement residues. Defaults to the configured
                CCD.
            seed: Optional integer seed, mutually exclusive with ``generator``.
            generator: Caller-owned PyTorch random generator on the sampling device.

        Returns:
            Candidates in sampling order and their design records. Each candidate carries designed sequence
                confidence and sequence recovery.
        """
        prepared = self.prepare(
            structure,
            membrane_labels=membrane_labels,
            design=design,
            conditions=conditions,
            tied_weights=tied_weights,
            residue_logit_bias=residue_logit_bias,
            filter_by_occupancy=filter_by_occupancy,
        )
        output = self.forward(
            prepared,
            num_candidates=num_candidates,
            temperature=temperature,
            coordinate_noise=coordinate_noise,
            global_logit_bias=global_logit_bias,
            global_omit_tokens=global_omit_tokens,
            seed=seed,
            generator=generator,
        )
        return self.postprocess(prepared, output, library=library)


class MembraneMpnnScorePipeline(_MembraneMpnnProbabilityOperations, ScorePipeline):
    r"""Score fixed-backbone sequences with MembraneMPNN."""

    def prepare(
        self,
        structure: Structure,
        *,
        membrane_labels: int | Mapping[ComponentRef, int] = 0,
        sequence: str | Mapping[str, str] | None = None,
        design: PositionSelection = PositionSelection(),
        conditions: Sequence[TiedResidueIdentities] = (),
        filter_by_occupancy: bool = True,
    ) -> PreparedInput[MembraneMpnnInput]:
        r"""
        Prepare the structure and sequence identities for scoring.

        Args:
            structure: Target structure with observed backbone coordinates.
            membrane_labels: A scalar membrane label or a label mapping by residue.
            sequence: Optional one-letter sequence for one instance, or sequences by instance. Defaults to the
                target's classes.
            design: Positions included in the designed-sequence score.
            conditions: Tied-identity conditions applied to the decoding order.
            filter_by_occupancy: Whether atoms with known occupancy at or below zero are treated as unobserved.

        Returns:
            The model input and canonical correspondence for the evaluated sequence.
        """
        return self.prepare_probabilities(
            structure,
            membrane_labels=membrane_labels,
            sequence=sequence,
            design=design,
            conditions=conditions,
            filter_by_occupancy=filter_by_occupancy,
        )

    def forward(
        self,
        prepared: PreparedInput[MembraneMpnnInput],
        *,
        use_sequence: bool = True,
        num_decoding_orders: int = 1,
        coordinate_noise: float = 0.0,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> MembraneMpnnOutput:
        r"""
        Evaluate the prepared sequence over autoregressive decoding orders.

        Args:
            prepared: Prepared structure, including backbone and sequence features.
            use_sequence: Whether evaluated residues use sequence context.
            num_decoding_orders: Number of autoregressive decoding orders to evaluate.
            coordinate_noise: Standard deviation of coordinate noise applied before encoding.
            seed: Optional integer seed, mutually exclusive with ``generator``.
            generator: Caller-owned PyTorch random generator on the evaluation device.

        Returns:
            Raw logits and decoding ranks for each evaluated order.

        Raises:
            InvalidRequestError: No valid position is included in the designed-sequence score.
        """
        input = prepared.features
        if not bool((input.residue_mask & input.design_mask).any()):
            fail("value_invalid", RequestRef("design", "no valid scoring position"))
        generator = resolve_generator(device=input.backbone_coordinates.device, seed=seed, generator=generator)
        return self.model.score(
            input,
            use_sequence=use_sequence,
            num_decoding_orders=num_decoding_orders,
            coordinate_noise=coordinate_noise,
            generator=generator,
        )

    def postprocess(self, prepared: PreparedInput[MembraneMpnnInput], output: MembraneMpnnOutput) -> ScoreResult:
        r"""
        Report designed and global sequence NLL.

        Args:
            prepared: Sequence preparation with canonical residue correspondence and scoring scope.
            output: Logits and decoding ranks from ``forward``.

        Returns:
            The scored target and named NLL values in nats per residue, with molecular scopes and per-order
                evaluations retained.
        """
        return score_result(prepared, output)

    def score(
        self,
        structure: Structure,
        *,
        membrane_labels: int | Mapping[ComponentRef, int] = 0,
        sequence: str | Mapping[str, str] | None = None,
        design: PositionSelection = PositionSelection(),
        conditions: Sequence[TiedResidueIdentities] = (),
        use_sequence: bool = True,
        filter_by_occupancy: bool = True,
        num_decoding_orders: int = 1,
        coordinate_noise: float = 0.0,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> ScoreResult:
        r"""
        Score sequences with MembraneMPNN.

        Args:
            structure: Target structure with observed backbone coordinates.
            membrane_labels: A scalar membrane label or a label mapping by residue.
            sequence: Optional one-letter sequence for one instance, or sequences by instance. Defaults to the
                target's classes.
            design: Positions included in the designed-sequence score.
            conditions: Tied-identity conditions applied to the decoding order.
            use_sequence: Whether evaluated residues use sequence context.
            filter_by_occupancy: Whether atoms with known occupancy at or below zero are treated as unobserved.
            num_decoding_orders: Number of autoregressive decoding orders to evaluate.
            coordinate_noise: Standard deviation of coordinate noise applied before encoding.
            seed: Optional integer seed, mutually exclusive with ``generator``.
            generator: Caller-owned PyTorch random generator on the evaluation device.

        Returns:
            The scored target and named NLL values in nats per residue, with molecular scopes and per-order
                evaluations retained.

        Notes:
            Set ``use_sequence=False`` to evaluate sequence-free predictions.
        """
        prepared = self.prepare(
            structure,
            membrane_labels=membrane_labels,
            sequence=sequence,
            design=design,
            conditions=conditions,
            filter_by_occupancy=filter_by_occupancy,
        )
        output = self.forward(
            prepared,
            use_sequence=use_sequence,
            num_decoding_orders=num_decoding_orders,
            coordinate_noise=coordinate_noise,
            seed=seed,
            generator=generator,
        )
        return self.postprocess(prepared, output)


class MembraneMpnnDesignAndPackPipeline(CompositePipeline, DesignPipeline):
    r"""
    Design and pack pipeline for MembraneMPNN.

    Args:
        designer: MembraneMPNN sequence-design pipeline.
        packer: Side-chain packing pipeline.

    Notes:
        Repositories store the designer under ``design/`` and the packer under ``packer/``. Preparation retains the
        source structure, the exact design scope, and one ``filter_by_occupancy`` policy. Setting that policy to
        ``False`` keeps observed zero-occupancy atoms in both design and packing. One caller generator advances
        through sequence design and every candidate's packing.
    """

    component_layout = (
        ComponentSpec("designer", "design"),
        ComponentSpec("packer", "packer"),
    )

    def __init__(self, *, designer: MembraneMpnnPipeline, packer: MpnnPackerPipeline) -> None:
        super().__init__({"designer": designer, "packer": packer})

    @property
    def designer(self) -> MembraneMpnnPipeline:
        r"""Return the sequence-design component pipeline."""
        return cast(MembraneMpnnPipeline, self.components["designer"])

    @property
    def packer(self) -> MpnnPackerPipeline:
        r"""Return the side-chain packing component pipeline."""
        return cast(MpnnPackerPipeline, self.components["packer"])

    def prepare(
        self,
        structure: Structure,
        *,
        membrane_labels: int | Mapping[ComponentRef, int] = 0,
        design: PositionSelection = PositionSelection(),
        conditions: Sequence[AllowedResidueIdentities | TiedResidueIdentities] = (),
        tied_weights: Mapping[ComponentRef, float] | None = None,
        residue_logit_bias: Mapping[ComponentRef, Tensor] | None = None,
        filter_by_occupancy: bool = True,
    ) -> MembraneMpnnDesignAndPackPipelineInput:
        r"""
        Prepare the source structure and the exact sequence-design scope.

        Args:
            structure: Target structure with observed backbone coordinates.
            membrane_labels: A scalar membrane label or a label mapping by residue.
            design: Positions to design. Defaults to every valid protein residue.
            conditions: Allowed-identity and tied-identity conditions.
            tied_weights: Optional sampling coefficients for members of tied groups. Each unspecified member
                receives a coefficient of one.
            residue_logit_bias: Per-residue additive bias with ``len(TOKENS)`` entries in canonical token order.
            filter_by_occupancy: Whether atoms with known occupancy at or below zero are treated as unobserved.

        Returns:
            The prepared design input and the observation policy shared with packing.
        """
        prepared = self.designer.prepare(
            structure,
            membrane_labels=membrane_labels,
            design=design,
            conditions=conditions,
            tied_weights=tied_weights,
            residue_logit_bias=residue_logit_bias,
            filter_by_occupancy=filter_by_occupancy,
        )
        return MembraneMpnnDesignAndPackPipelineInput(design=prepared, filter_by_occupancy=filter_by_occupancy)

    def forward(
        self,
        prepared: MembraneMpnnDesignAndPackPipelineInput,
        *,
        num_candidates: int = 1,
        temperature: float = 0.1,
        coordinate_noise: float = 0.0,
        global_logit_bias: Tensor | None = None,
        global_omit_tokens: Sequence[str] = ("X",),
        use_packing_atom_context: bool = True,
        repack_everything: bool = False,
        num_packs_per_candidate: int = 4,
        num_denoising_steps: int = 3,
        num_torsion_samples: int = 16,
        library: ComponentLibrary | None = None,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[MembraneMpnnDesignResult, tuple[PackResult, ...]]:
        r"""
        Design identities, then pack each candidate's replaced positions (or every packable residue).

        Returns:
            The sequence design result and one ``PackResult`` per candidate, in candidate order.
        """
        design_prepared = prepared.design
        generator = resolve_generator(
            device=design_prepared.features.residue_mask.device, seed=seed, generator=generator
        )
        output = self.designer.forward(
            design_prepared,
            num_candidates=num_candidates,
            temperature=temperature,
            coordinate_noise=coordinate_noise,
            global_logit_bias=global_logit_bias,
            global_omit_tokens=global_omit_tokens,
            generator=generator,
        )
        designs = self.designer.postprocess(design_prepared, output, library=library)
        packs = tuple(
            self.packer.pack(
                candidate.target,
                positions=PositionSelection() if repack_everything else PositionSelection(indices=record.replaced()),
                use_atom_context=use_packing_atom_context,
                filter_by_occupancy=prepared.filter_by_occupancy,
                num_samples=num_packs_per_candidate,
                num_denoising_steps=num_denoising_steps,
                num_torsion_samples=num_torsion_samples,
                generator=generator,
            )
            for candidate, record in zip(designs.candidates, designs.records, strict=True)
        )
        return designs, packs

    def postprocess(
        self,
        prepared: MembraneMpnnDesignAndPackPipelineInput,
        output: tuple[MembraneMpnnDesignResult, tuple[PackResult, ...]],
    ) -> DesignAndPackResult:
        r"""
        Assemble candidate-aligned sequence designs and side-chain predictions.

        Returns:
            A ``DesignAndPackResult`` with the sequence designs in ``designs`` and one packing result per
                candidate in ``packs``, in candidate order.
        """
        designs, packs = output
        return DesignAndPackResult(designs=designs, packs=packs)

    def design(
        self,
        structure: Structure,
        *,
        membrane_labels: int | Mapping[ComponentRef, int] = 0,
        design: PositionSelection = PositionSelection(),
        conditions: Sequence[AllowedResidueIdentities | TiedResidueIdentities] = (),
        tied_weights: Mapping[ComponentRef, float] | None = None,
        residue_logit_bias: Mapping[ComponentRef, Tensor] | None = None,
        filter_by_occupancy: bool = True,
        num_candidates: int = 1,
        temperature: float = 0.1,
        coordinate_noise: float = 0.0,
        global_logit_bias: Tensor | None = None,
        global_omit_tokens: Sequence[str] = ("X",),
        use_packing_atom_context: bool = True,
        repack_everything: bool = False,
        num_packs_per_candidate: int = 4,
        num_denoising_steps: int = 3,
        num_torsion_samples: int = 16,
        library: ComponentLibrary | None = None,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> DesignAndPackResult:
        r"""
        Design sequences with MembraneMPNN and pack each candidate.

        Packing defaults to positions replaced by each candidate. A position that retains its original
        component, such as MSE sampled as methionine, stays outside this scope. Set ``repack_everything``
        to pack every eligible residue. ``seed`` and ``generator`` are mutually exclusive.

        Returns:
            A ``DesignAndPackResult`` with the sequence designs in ``designs`` and one packing result per
                candidate in ``packs``, in candidate order.
        """
        prepared = self.prepare(
            structure,
            membrane_labels=membrane_labels,
            design=design,
            conditions=conditions,
            tied_weights=tied_weights,
            residue_logit_bias=residue_logit_bias,
            filter_by_occupancy=filter_by_occupancy,
        )
        output = self.forward(
            prepared,
            num_candidates=num_candidates,
            temperature=temperature,
            coordinate_noise=coordinate_noise,
            global_logit_bias=global_logit_bias,
            global_omit_tokens=global_omit_tokens,
            use_packing_atom_context=use_packing_atom_context,
            repack_everything=repack_everything,
            num_packs_per_candidate=num_packs_per_candidate,
            num_denoising_steps=num_denoising_steps,
            num_torsion_samples=num_torsion_samples,
            library=library,
            seed=seed,
            generator=generator,
        )
        return self.postprocess(prepared, output)


def residue_scopes(
    prepared: PreparedInput[MembraneMpnnInput],
) -> tuple[frozenset[ComponentRef], frozenset[ComponentRef]]:
    r"""Return the designed and global residue scopes of a prepared input."""
    input = prepared.features
    system = prepared.context.structure.system
    refs = system.component_refs(input.component_index[0].cpu().numpy())
    valid = input.residue_mask[0].cpu().tolist()
    designed = (input.residue_mask[0] & input.design_mask[0]).cpu().tolist()
    return (
        frozenset(ref for ref, keep in zip(refs, designed) if keep),
        frozenset(ref for ref, keep in zip(refs, valid) if keep),
    )


def score_result(prepared: PreparedInput[MembraneMpnnInput], output: MembraneMpnnOutput) -> ScoreResult:
    r"""Compute designed and global sequence NLL over the evaluated decoding orders."""
    input = prepared.features
    designed = input.residue_mask & input.design_mask
    if not bool(designed.any()):
        fail("value_invalid", RequestRef("design", "no valid scoring position"))
    tokens = input.sequence_tokens.repeat_interleave(output.logits.shape[0], dim=0)
    log_probabilities = model_log_probabilities(output.logits, input.residue_mask)
    designed_values = floating_numpy(sequence_nll(log_probabilities, tokens, designed))
    global_values = floating_numpy(sequence_nll(log_probabilities, tokens, input.residue_mask))
    designed_scope, global_scope = residue_scopes(prepared)
    return ScoreResult(
        target=prepared.context.structure,
        scores={
            "designed_sequence_nll": Score(
                float(designed_values.mean()), "nat/residue", "lower", designed_scope, designed_values
            ),
            "global_sequence_nll": Score(
                float(global_values.mean()), "nat/residue", "lower", global_scope, global_values
            ),
        },
    )


def omit_token_mask(tokens: Sequence[str], *, device: torch.device) -> Tensor | None:
    r"""Mask canonical amino-acid tokens to omit from sampling. An empty selection allows ``X``."""
    if not tokens:
        return None
    allowed = {*STANDARD_AMINO_ACID_TOKENS, "X"}
    mask = torch.zeros(len(TOKENS), dtype=torch.bool, device=device)
    for token in tokens:
        if token not in allowed:
            fail("value_invalid", RequestRef("global_omit_tokens", token))
        mask[TOKEN_INDEX[token]] = True
    return mask


@dataclass(eq=False)
class MembraneMpnnDesignAndPackPipelineInput:
    r"""
    Prepared design input and the observation policy shared with packing.

    Attributes:
        design: Prepared input for the sequence-design stage.
        filter_by_occupancy: Whether atoms with known occupancy at or below zero are treated as unobserved.
    """

    design: PreparedInput[MembraneMpnnInput]
    filter_by_occupancy: bool


@dataclass(eq=False)
class MembraneMpnnDesignResult(DesignResult):
    r"""
    Designed candidates and their design records.

    Attributes:
        records: Design records in candidate sampling order.
    """

    records: tuple[DesignRecord, ...] = ()
