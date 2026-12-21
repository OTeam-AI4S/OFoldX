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

r"""Pipelines for RoseTTAFold3."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
from danling.tensors import NestedTensor
from numpy.typing import NDArray

from ...data.molecular import AtomSite, ComponentRef
from ...data.structure import Structure
from ...data.validation import pointer_to_index
from ...errors import RequestRef, fail
from ...functions import weighted_mean
from ...metrics import (
    categorical_expectation,
    categorical_mean,
    mean_partner_tm_scores,
    resolved_probability_from_logits,
)
from ...msa import MSA, MsaCollection
from ...pipelines import FoldPipeline, ModelPipeline, resolve_generator
from ...pipelines.generator import resolve_generators
from ...results import FoldPrediction, FoldResult, Metric, PairMetric, Score, floating_numpy
from ..preparation import PreparedInput, decode_coordinates
from .model import (
    RosettaFold3Input,
    RosettaFold3Model,
    RosettaFold3SamplingOutput,
    rosettafold3_confidence_summary,
    rosettafold3_fraction_disordered,
    rosettafold3_has_clash,
    rosettafold3_pae_bin_centers,
    rosettafold3_predicted_tm_score,
    rosettafold3_ranking_score,
    rosettafold3_tm_adjusted_pae,
)
from .processor import RosettaFold3Processor


class RosettaFold3Pipeline(ModelPipeline[RosettaFold3Model, RosettaFold3Processor], FoldPipeline):
    r"""Structure prediction pipeline for RoseTTAFold3 / RF3."""

    model_architecture = "rosettafold3"

    @property
    def supports_msa(self) -> bool:
        return True

    @property
    def supports_templates(self) -> bool:
        return False

    @property
    def supports_sampling_steps(self) -> bool:
        return True

    def prepare(
        self,
        structure: Structure,
        *,
        msa: Mapping[str, MSA] | MsaCollection | None = None,
        atom_level_embedding: torch.Tensor | NDArray[np.floating] | None = None,
        atom_level_embedding_mask: torch.Tensor | NDArray[np.bool_] | None = None,
        generator: np.random.Generator | None = None,
    ) -> PreparedInput[RosettaFold3Input]:
        r"""
        Prepare one structure for RoseTTAFold3.

        Args:
            structure: Target structure.
            msa: Optional MSA pools by instance or an exact plan.
            atom_level_embedding: Optional caller-provided conformer embeddings with shape
                ``(C, A, atom_level_embedding_size)`` where ``C`` is the configured conformer count.
            atom_level_embedding_mask: Optional boolean per-atom mask aligned with
                ``atom_level_embedding``; masked-out atoms are encoded as missing.
            generator: Optional NumPy generator for reference augmentation and conditioning noise.

        Returns:
            The prepared model input and its target correspondence.

        Notes:
            The target must state its entity and polymer types. Protein and RNA chains longer than four residues use
            MSA rows. For each covered token, profiles and insertion means use valid merged rows present in its
            column; padded rows absent from the column are excluded. Shorter protein and RNA chains and DNA chains
            retain their query, and additional uncovered positions use gaps.

            Reference frames require N, CA and C for protein residues and O4', C1' and C2' for nucleic acids.
            Token-bond features encode covalent bonds between tokens and cyclic peptide head-to-tail links.
        """
        return self.processor.prepare_input(
            structure,
            msa=msa,
            atom_level_embedding=atom_level_embedding,
            atom_level_embedding_mask=atom_level_embedding_mask,
            generator=generator,
        )

    def forward(
        self,
        prepared: PreparedInput[RosettaFold3Input] | Sequence[PreparedInput[RosettaFold3Input]],
        *,
        num_samples: int | None = 5,
        num_recycles: int | None = None,
        num_sampling_steps: int | None = None,
        churn_rate: float | None = None,
        noise_scale: float | None = None,
        step_scale: float | None = None,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> RosettaFold3SamplingOutput:
        r"""Return raw model outputs for one prepared input or a ragged prepared batch."""
        torch_generator = resolve_generator(device=self.processor.device, seed=seed, generator=generator)
        if isinstance(prepared, Sequence) and not isinstance(prepared, (str, bytes)):
            prepared_items = tuple(prepared)
            if not prepared_items:
                fail("value_invalid", RequestRef("prepared", "empty sequence"))
            if len(prepared_items) == 1:
                features = prepared_items[0].features
            else:
                from ..training import collate

                features = collate([item.features for item in prepared_items])
        else:
            features = prepared.features
        return self.model.sample(
            features,
            num_samples=num_samples,
            num_recycles=num_recycles,
            num_sampling_steps=num_sampling_steps,
            churn_rate=churn_rate,
            noise_scale=noise_scale,
            step_scale=step_scale,
            generator=torch_generator,
        )

    def postprocess(
        self,
        prepared: PreparedInput[RosettaFold3Input] | Sequence[PreparedInput[RosettaFold3Input]],
        output: RosettaFold3SamplingOutput,
    ) -> FoldResult:
        r"""
        Decode structures and confidence from raw model outputs.

        Notes:
            Prepared atom correspondences place coordinates on the target in a new frame. Confidence values use the
            prepared atom, token and chain axes. Confidence frames cover polymer tokens and ligand tokens with two
            noncollinear nearest reference atoms. Ranking uses the pTM/ipTM average and clash penalty. Disorder uses
            DSSP accessibility and Sander-Rost maxima and is reported alongside the ranking score.

            A sequence of prepared inputs decodes the corresponding ragged batch in order. A single prepared input
            requires output batch size one.
        """
        if isinstance(prepared, Sequence) and not isinstance(prepared, (str, bytes)):
            prepared_items = tuple(prepared)
            if not prepared_items:
                fail("value_invalid", RequestRef("prepared", "empty sequence"))
            batch_predictions: list[FoldPrediction] = []
            for index, item in enumerate(prepared_items):
                sliced = _slice_sampling_output(output, index)
                batch_predictions.extend(self.postprocess(item, sliced).predictions)
            return FoldResult(predictions=tuple(batch_predictions))
        output = _require_single_output(prepared, output)
        model_input = prepared.features
        atom_valid = model_input.atom_mask[0].detach().cpu().numpy().astype(bool)
        token_valid = model_input.token_mask[0].detach().cpu().numpy().astype(bool)
        samples = output.coordinates[0].detach().cpu().double().numpy()
        decoded = [decode_coordinates(prepared, sample, valid=atom_valid)[0] for sample in samples]
        atom_axis, token_axis, chain_axis = _axes(prepared, atom_valid, token_valid)
        atom_plddt = output.plddt[0].detach().cpu()[:, atom_valid]
        pae_logits = output.pae_logits[0].detach().cpu()[:, token_valid][:, :, token_valid]
        pde_logits = output.pde_logits[0].detach().cpu()[:, token_valid][:, :, token_valid]
        resolved_logits = output.resolved_logits[0].detach().cpu()[:, atom_valid]
        distogram_logits = output.distogram_logits[0].detach().cpu()[token_valid][:, token_valid]
        frame_mask_summary = model_input.frame_mask.to(torch.bool)
        token_mask_summary = model_input.token_mask.to(torch.bool)
        sample_axes = output.pae_logits.dim() - 3
        chain_index_summary = model_input.chain_index
        for _ in range(sample_axes - chain_index_summary.dim() + 1):
            chain_index_summary = chain_index_summary.unsqueeze(1)
            frame_mask_summary = frame_mask_summary.unsqueeze(1)
            token_mask_summary = token_mask_summary.unsqueeze(1)
        ptm, iptm, ptm_iptm_average = (
            value[0].detach().cpu()
            for value in rosettafold3_confidence_summary(
                output.pae_logits,
                frame_mask=frame_mask_summary,
                token_mask=token_mask_summary,
                chain_index=chain_index_summary,
                backend=self.model.backend,
            )
        )

        pae = categorical_expectation(
            pae_logits.softmax(dim=-1), rosettafold3_pae_bin_centers(pae_logits.shape[-1]).to(pae_logits)
        )
        pde = categorical_mean(pde_logits, end=32.0)
        resolved_probability = resolved_probability_from_logits(resolved_logits)
        contact_probability = floating_numpy(
            _contact_probability(
                distogram_logits,
                bin_tops=self.model.config.distogram.bin_tops,
            )
        )

        # Chain-level confidence summaries operate on decoded per-sample arrays.
        full_pae = floating_numpy(pae)
        full_pde = floating_numpy(pde)
        chain_indices = model_input.chain_index[0].detach().cpu().numpy().astype(np.int64)[token_valid]
        frame_mask = model_input.frame_mask[0].detach().cpu().bool().numpy()[token_valid]
        token_mask = np.ones(len(chain_indices), dtype=bool)
        multichain = len(chain_axis) > 1

        pae_single_mask = frame_mask[:, None] & token_mask[None, :]
        scored_pae_logits = torch.where(torch.from_numpy(pae_single_mask)[None, ..., None], pae_logits, 0)
        tm_interface = floating_numpy(
            rosettafold3_tm_adjusted_pae(
                scored_pae_logits,
                token_mask=torch.from_numpy(token_mask).unsqueeze(0).expand(pae_logits.shape[0], -1),
                chain_index=torch.from_numpy(chain_indices).unsqueeze(0).expand(pae_logits.shape[0], -1),
                interface=True,
            )
        )

        chain_pair_pde_mean, chain_pair_pde_min = _chain_pair_pde(full_pde, chain_indices)
        _, chain_pair_pae_min, _ = _chain_pair_pae(
            full_pae, chain_indices, mask=pae_single_mask, backend=self.model.backend
        )
        pde_ichain, pde_xchain, pde_full_chain = _pde_single(
            chain_indices, full_pde, contact_probability, backend=self.model.backend
        )
        chain_metrics = _pae_metrics(
            chain_indices, full_pae, pae_single_mask, contact_probability, tm_interface, backend=self.model.backend
        )
        ranking_confidence_pae = _rank_metric(
            full_pae,
            contact_probability * frame_mask[:, None].astype(float),
            rank_metric_epsilon=self.model.config.rank_metric_epsilon,
        )

        predictions: list[FoldPrediction] = []
        for sample_index, structure in enumerate(decoded):
            disorder = rosettafold3_fraction_disordered(structure)
            clash = rosettafold3_has_clash(structure)
            sample_ranking_score = rosettafold3_ranking_score(
                float(ptm[sample_index]),
                float(iptm[sample_index]),
                disorder,
                clash,
            )
            ranking_confidence = float(ptm_iptm_average[sample_index]) if multichain else float(ptm[sample_index])
            predictions.append(
                FoldPrediction(
                    structure=structure,
                    scores={
                        "mean_plddt": Score(float(atom_plddt[sample_index].mean()), preferred="higher"),
                        "ptm": Score(float(ptm[sample_index]), preferred="higher"),
                        # A single-chain target has no interface, so the interface pTM is
                        # a mean over no chain pair and is simply not reported.
                        **({"iptm": Score(float(iptm[sample_index]), preferred="higher")} if multichain else {}),
                        "ptm_iptm_average": Score(float(ptm_iptm_average[sample_index]), preferred="higher"),
                        "ranking_score": Score(sample_ranking_score, preferred="higher"),
                        "ranking_confidence": Score(ranking_confidence, preferred="higher"),
                        "ranking_confidence_pae": Score(
                            float(ranking_confidence_pae[sample_index]),
                            preferred="higher",
                        ),
                        "fraction_disordered": Score(disorder, preferred=None),
                        "has_clash": Score(float(clash), preferred="lower"),
                    },
                    metrics={
                        "plddt": Metric(values=floating_numpy(atom_plddt[sample_index]), axis=atom_axis),
                        "resolved_probability": Metric(
                            values=floating_numpy(resolved_probability[sample_index]),
                            axis=atom_axis,
                        ),
                        "predicted_distance_error": Metric(
                            values=pde_full_chain[sample_index],
                            axis=token_axis,
                            unit="angstrom",
                        ),
                        "chain_ptm": Metric(values=chain_metrics["chain_ptm"][sample_index], axis=chain_axis),
                        "chain_mean_partner_iptm": Metric(
                            values=chain_metrics["chain_mean_partner_iptm"][sample_index], axis=chain_axis
                        ),
                        "pae_ichain": Metric(
                            values=chain_metrics["pae_ichain"][sample_index],
                            axis=chain_axis,
                            unit="angstrom",
                        ),
                        "pae_xchain": Metric(
                            values=chain_metrics["pae_xchain"][sample_index],
                            axis=chain_axis,
                            unit="angstrom",
                        ),
                        "intrachain_single_pde": Metric(
                            values=pde_ichain[sample_index],
                            axis=chain_axis,
                            unit="angstrom",
                        ),
                        "cross_chain_single_pde": Metric(
                            values=pde_xchain[sample_index],
                            axis=chain_axis,
                            unit="angstrom",
                        ),
                    },
                    pair_metrics={
                        "pae": PairMetric(
                            values=floating_numpy(pae[sample_index]),
                            row_axis=token_axis,
                            column_axis=token_axis,
                            unit="angstrom",
                        ),
                        "pde": PairMetric(
                            values=floating_numpy(pde[sample_index]),
                            row_axis=token_axis,
                            column_axis=token_axis,
                            unit="angstrom",
                        ),
                        "contact_probs": PairMetric(
                            values=contact_probability,
                            row_axis=token_axis,
                            column_axis=token_axis,
                        ),
                        "chain_pair_complex_iptm": PairMetric(
                            values=chain_metrics["chain_pair_complex_iptm"][sample_index],
                            row_axis=chain_axis,
                            column_axis=chain_axis,
                        ),
                        "chain_pair_pae_min": PairMetric(
                            values=chain_pair_pae_min[sample_index],
                            row_axis=chain_axis,
                            column_axis=chain_axis,
                            unit="angstrom",
                        ),
                        "chain_pair_pde_mean": PairMetric(
                            values=chain_pair_pde_mean[sample_index],
                            row_axis=chain_axis,
                            column_axis=chain_axis,
                            unit="angstrom",
                        ),
                        "chain_pair_pde_min": PairMetric(
                            values=chain_pair_pde_min[sample_index],
                            row_axis=chain_axis,
                            column_axis=chain_axis,
                            unit="angstrom",
                        ),
                    },
                )
            )
        return FoldResult(predictions=tuple(predictions))

    def fold(
        self,
        structure: Structure | Sequence[Structure],
        *,
        msa: Mapping[str, MSA] | MsaCollection | None = None,
        atom_level_embedding: torch.Tensor | NDArray[np.floating] | None = None,
        atom_level_embedding_mask: torch.Tensor | NDArray[np.bool_] | None = None,
        num_samples: int | None = 5,
        num_recycles: int | None = None,
        num_sampling_steps: int | None = None,
        churn_rate: float | None = None,
        noise_scale: float | None = None,
        step_scale: float | None = None,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> FoldResult:
        r"""
        Predict structures for the target with RoseTTAFold3.

        Args:
            structure: Target structure.
            msa: Optional MSA pools by instance or an exact plan.
            atom_level_embedding: Optional caller-provided conformer embeddings with shape
                ``(C, A, atom_level_embedding_size)`` where ``C`` is the configured conformer count.
            atom_level_embedding_mask: Optional boolean per-atom mask aligned with
                ``atom_level_embedding``; masked-out atoms are encoded as missing.
            num_samples: Number of coordinate samples. ``None`` uses five.
            num_recycles: Number of trunk passes, including the initial pass. ``None`` uses the configured value.
            num_sampling_steps: Number of diffusion steps. ``None`` uses the configured value.
            churn_rate: Per-call extra-noise fraction. ``None`` uses the configured value.
            noise_scale: Per-call churn Gaussian noise scale. ``None`` uses the configured value.
            step_scale: Per-call solver-step multiplier. ``None`` uses the configured value.
            seed: Optional seed for preparation reference augmentation, conditioning noise, and model sampling.
                Mutually exclusive with ``generator``.
            generator: Optional generator for preparation reference augmentation and conditioning noise,
                per-recycle MSA permutations, initial coordinates, and rigid augmentations. Mutually exclusive with
                ``seed``.

        Returns:
            Predictions in sampling order, decoded onto the target in a new coordinate frame. Unpredicted atoms have
                unavailable coordinates. Coordinates, PAE, and PDE are in angstroms. pLDDT is on the ``0--100`` scale.
                A sequence of structures is processed as a ragged NestedTensor batch, returning predictions ordered by
                structure then sampling order.
        """
        sampling, preparation = resolve_generators(
            device=self.processor.device,
            seed=seed,
            generator=generator,
            random_preparation=bool(
                self.processor.config.augment_reference_positions
                or not self.processor.config.conditioning.inference
                or self.processor.config.conditioning.p_unconditional < 1.0
                or self.processor.config.conditioning.allowed_chain_types_for_conditioning
            ),
        )
        if isinstance(structure, Sequence) and not isinstance(structure, (str, bytes)):
            structures = tuple(structure)
            if not structures:
                fail("value_invalid", RequestRef("structure", "empty sequence"))
            if len(structures) == 1:
                prepared: PreparedInput[RosettaFold3Input] | Sequence[PreparedInput[RosettaFold3Input]] = self.prepare(
                    structures[0],
                    msa=msa,
                    atom_level_embedding=atom_level_embedding,
                    atom_level_embedding_mask=atom_level_embedding_mask,
                    generator=preparation,
                )
            else:
                prepared_items = tuple(
                    self.prepare(
                        item,
                        msa=msa,
                        atom_level_embedding=atom_level_embedding,
                        atom_level_embedding_mask=atom_level_embedding_mask,
                        generator=preparation,
                    )
                    for item in structures
                )
                prepared = prepared_items
        else:
            prepared = self.prepare(
                structure,
                msa=msa,
                atom_level_embedding=atom_level_embedding,
                atom_level_embedding_mask=atom_level_embedding_mask,
                generator=preparation,
            )
        output = self.forward(
            prepared,
            num_samples=num_samples,
            num_recycles=num_recycles,
            num_sampling_steps=num_sampling_steps,
            churn_rate=churn_rate,
            noise_scale=noise_scale,
            step_scale=step_scale,
            generator=sampling,
        )
        return self.postprocess(prepared, output)


_SAMPLING_OUTPUT_FIELDS = (
    "single",
    "pair",
    "coordinates",
    "distogram_logits",
    "plddt_logits",
    "pae_logits",
    "pde_logits",
    "resolved_logits",
)


def _output_batch_size(output: RosettaFold3SamplingOutput) -> int:
    r"""Return the leading batch cardinality of a dense or nested sampling output."""
    for key in _SAMPLING_OUTPUT_FIELDS:
        value = getattr(output, key)
        if isinstance(value, NestedTensor):
            batch_dim = 0 if value.batch_first else 1
            return int(value.shape[batch_dim])
        if value.ndim == 0:
            fail("value_invalid", RequestRef(key, str(tuple(value.shape))), expected="a batched output tensor")
        return int(value.shape[0])
    raise AssertionError("sampling output has no fields")


def _slice_sampling_output(output: RosettaFold3SamplingOutput, index: int) -> RosettaFold3SamplingOutput:
    r"""Return one output element as a dense leading-batch-1 sampling output."""
    batch_size = _output_batch_size(output)
    if index < 0 or index >= batch_size:
        fail("value_invalid", RequestRef("index", str(index)), expected=f"0 <= index < {batch_size}")
    fields: dict[str, Any] = {}
    for key in _SAMPLING_OUTPUT_FIELDS:
        value = getattr(output, key)
        if value is None:
            continue
        if isinstance(value, NestedTensor):
            batch_dim = 0 if value.batch_first else 1
            element = value[index] if value.batch_first else value.select(batch_dim, index)
            fields[key] = element.unsqueeze(0)
        else:
            if value.ndim == 0 or int(value.shape[0]) != batch_size:
                fail(
                    "value_invalid",
                    RequestRef(key, str(tuple(value.shape))),
                    expected=f"batch size {batch_size}",
                )
            fields[key] = value[index : index + 1]
    return RosettaFold3SamplingOutput(**fields, batch_size=[1])  # type: ignore[call-arg]


def _require_single_output(
    prepared: PreparedInput[RosettaFold3Input], output: RosettaFold3SamplingOutput
) -> RosettaFold3SamplingOutput:
    r"""Return a dense leading-batch-1 output for one prepared structure."""
    nested = any(isinstance(getattr(output, key), NestedTensor) for key in _SAMPLING_OUTPUT_FIELDS)
    batch_size = _output_batch_size(output)
    if nested or batch_size != 1:
        if batch_size != 1:
            fail(
                "value_invalid",
                RequestRef("prepared", "one PreparedInput"),
                expected="a sequence of PreparedInput matching the output batch size",
            )
        return _slice_sampling_output(output, 0)
    if int(output.coordinates.shape[0]) != 1:
        fail(
            "value_invalid",
            RequestRef("output.coordinates", str(tuple(output.coordinates.shape))),
            expected="batch size 1",
        )
    return output


def _axes(
    prepared: PreparedInput[RosettaFold3Input], atom_valid: NDArray[np.bool_], token_valid: NDArray[np.bool_]
) -> tuple[tuple[AtomSite, ...], tuple[ComponentRef | AtomSite, ...], tuple[str, ...]]:
    r"""
    The axes of the confidence values: the valid slot atoms, the valid tokens (a residue token is its component, an
    atom token its atom) and the chains (the instances of the valid tokens, in system order).
    """
    system = prepared.context.structure.system
    slots, layout = prepared.context.slots, prepared.context.slots.layout
    atom_component = pointer_to_index(system.component_atom_ptr)
    names = system.text("atom", system.atom_symbol)
    atoms = slots.atom[atom_valid]
    atom_axis = tuple(
        AtomSite(ref.instance, ref.component, name)
        for ref, name in zip(system.component_refs(atom_component[atoms]), names[atoms].tolist())
    )
    token_components = layout.token_component[token_valid]
    token_axis = tuple(
        ref if residue else AtomSite(ref.instance, ref.component, name)
        for ref, name, residue in zip(
            system.component_refs(token_components),
            names[layout.token_centre_atom[token_valid]].tolist(),
            layout.token_is_residue[token_valid].tolist(),
        )
    )
    instances = np.unique(pointer_to_index(system.instance_component_ptr)[token_components])
    return atom_axis, token_axis, tuple(system.text("instance", system.instance_symbol[instances]).tolist())


def _contact_probability(
    distogram_logits: torch.Tensor,
    *,
    bin_tops: Sequence[float],
) -> torch.Tensor:
    r"""Return the RF3 mass of distance bins with top at most 8.001 angstroms."""
    tops = torch.as_tensor(bin_tops, device=distogram_logits.device, dtype=distogram_logits.dtype)
    if tops.numel() != distogram_logits.shape[-1]:
        raise ValueError(f"expected {distogram_logits.shape[-1]} distogram bin tops, got {tops.numel()}")
    return categorical_expectation(distogram_logits.softmax(dim=-1), tops <= 8.001)


def _weighted_mean(
    values: np.ndarray,
    weights: np.ndarray,
    dim: int | tuple[int, ...],
    *,
    backend: str = "auto",
) -> np.ndarray:
    r"""Compute a contact/frame-weighted mean; empty slices return NaN."""
    values, weights = np.broadcast_arrays(values, weights)
    dims = dim if isinstance(dim, tuple) else (dim,)
    dims = tuple(index % values.ndim for index in dims)
    retained = tuple(index for index in range(values.ndim) if index not in dims)
    order = retained + dims
    shape = tuple(values.shape[index] for index in retained) + (int(np.prod([values.shape[index] for index in dims])),)
    observations = torch.from_numpy(values.transpose(order).reshape(shape))
    coefficients = torch.from_numpy(weights.transpose(order).reshape(shape))
    return weighted_mean(observations, coefficients, backend=backend).numpy()


def _weighted_nanmean(values: np.ndarray, weights: np.ndarray, dim: int, *, backend: str = "auto") -> np.ndarray:
    r"""Compute a NaN-aware weighted mean; empty slices return NaN."""
    return _weighted_mean(values, np.where(np.isnan(values), 0.0, weights), dim=dim, backend=backend)


def _chain_pair_pde(full_pde: np.ndarray, chain_indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r"""Compute per-chain-pair mean and minimum predicted distance error."""
    unique = np.unique(chain_indices)
    num_chains = len(unique)
    num_samples = full_pde.shape[0]
    mean = np.zeros((num_samples, num_chains, num_chains))
    minimum = np.zeros((num_samples, num_chains, num_chains))
    for first, chain_first in enumerate(unique):
        subset = full_pde[:, chain_indices == chain_first, :]
        for second, chain_second in enumerate(unique):
            block = subset[:, :, chain_indices == chain_second]
            mean[:, first, second] = np.mean(block, axis=(1, 2))
            minimum[:, first, second] = np.min(block, axis=(1, 2))
    return mean, minimum


def _pde_single(
    chain_indices: np.ndarray,
    full_pde: np.ndarray,
    contact_probability: np.ndarray,
    *,
    backend: str = "auto",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Compute contact-weighted intra-chain, cross-chain, and per-token PDE."""
    unique = np.unique(chain_indices)
    num_chains = len(unique)
    num_samples = full_pde.shape[0]
    chain_indices_row = chain_indices[None]
    contact = contact_probability[None]
    ichain = np.zeros((num_samples, num_chains))
    xchain = np.zeros((num_samples, num_chains))
    for index, chain_index in enumerate(unique):
        mine = chain_indices_row == chain_index
        intra_chain_mask = mine[:, :, None] * mine[:, None, :] * contact
        cross = mine[:, :, None] * (~mine[:, None, :]) * contact
        ichain[:, index] = _weighted_mean(full_pde, intra_chain_mask, dim=(-2, -1), backend=backend)
        xchain[:, index] = _weighted_mean(full_pde, cross, dim=(-2, -1), backend=backend)
    full_chain = _weighted_mean(full_pde, contact, dim=(-1,), backend=backend)
    return ichain, xchain, full_chain


def _chain_pair_pae(
    full_pae: np.ndarray,
    chain_indices: np.ndarray,
    *,
    mask: np.ndarray,
    contact_probability: np.ndarray | None = None,
    backend: str = "auto",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Compute per-chain-pair mean and minimum predicted aligned error."""
    if contact_probability is None:
        contact_probability = np.ones(full_pae.shape[1:], dtype=float)
    unique = np.unique(chain_indices)
    num_chains = len(unique)
    num_samples = full_pae.shape[0]
    mean = np.zeros((num_samples, num_chains, num_chains))
    minimum = np.zeros((num_samples, num_chains, num_chains))
    for first, chain_first in enumerate(unique):
        subset = full_pae[:, chain_indices == chain_first, :]
        subset_mask = mask[chain_indices == chain_first, :]
        subset_contact = contact_probability[chain_indices == chain_first, :]
        for second, chain_second in enumerate(unique):
            block = subset[:, :, chain_indices == chain_second]
            block_mask = subset_mask[:, chain_indices == chain_second]
            block_contact = subset_contact[:, chain_indices == chain_second]
            (kept,) = np.where(block_mask.flatten() > 0)
            flat_block = block.reshape(num_samples, -1)
            flat_contact = block_contact.flatten()
            if not kept.size:
                mean[:, first, second] = np.nan
                minimum[:, first, second] = np.nan
            else:
                minimum[:, first, second] = np.min(flat_block[:, kept], axis=1)
                mean[:, first, second] = _weighted_mean(
                    flat_block[:, kept], flat_contact[kept], dim=-1, backend=backend
                )
    return mean, minimum, unique


def _chain_pairwise_iptm(
    tm_adjusted_pae: np.ndarray,
    pair_mask: np.ndarray,
    chain_index: np.ndarray,
    *,
    backend: str = "auto",
) -> np.ndarray:
    r"""Compute the per-chain-pair ipTM matrix for one sample."""
    unique = list(np.unique(chain_index))
    num_chains = len(unique)
    pairwise = np.zeros((num_chains, num_chains))
    for first, chain_first in enumerate(unique):
        first_mask = chain_index == chain_first
        for offset, chain_second in enumerate(unique[first:]):
            second_mask = chain_index == chain_second
            selected = first_mask | second_mask
            (indices,) = np.where(selected)
            is_interface = chain_first != chain_second
            grid = np.ix_(indices, indices)
            scope_mask = pair_mask[grid]
            if is_interface:
                scope_chains = chain_index[selected]
                scope_mask = scope_mask * (scope_chains[:, None] != scope_chains[None, :])
            value = (
                float(
                    rosettafold3_predicted_tm_score(
                        torch.from_numpy(tm_adjusted_pae[grid]),
                        pair_mask=torch.from_numpy(scope_mask),
                        chain_index=torch.from_numpy(chain_index[selected]),
                        interface=False,
                        backend=backend,
                    ).item()
                )
                if scope_mask.any()
                else float("nan")
            )
            pairwise[first, first + offset] = value
            pairwise[first + offset, first] = value
    return pairwise


def _reduce_chain_pair(
    chain_pair: np.ndarray, *, agg_over_col: bool, backend: str = "auto"
) -> tuple[np.ndarray, np.ndarray]:
    r"""Reduce chain pairs to intra-chain and cross-chain means."""
    num_samples, num_chains, _ = chain_pair.shape
    ichain = chain_pair.diagonal(axis1=-2, axis2=-1)
    agg_dim = -1 if agg_over_col else -2
    weight = np.ones((num_samples, num_chains, num_chains), dtype=float)
    weight -= np.eye(num_chains, dtype=float)
    xchain = _weighted_nanmean(chain_pair, weights=weight, dim=agg_dim, backend=backend)
    return ichain, xchain


def _pae_metrics(
    chain_indices: np.ndarray,
    full_pae: np.ndarray,
    mask: np.ndarray,
    contact_probability: np.ndarray,
    tm_adjusted_pae_interface: np.ndarray,
    *,
    backend: str = "auto",
) -> dict[str, np.ndarray]:
    r"""Compute per-chain ipTM/PAE aggregates and the chain-pair ipTM matrix."""
    chain_pair_contact_weighted, _, _ = _chain_pair_pae(
        full_pae, chain_indices, mask=mask, contact_probability=contact_probability, backend=backend
    )
    chain_pair_complex_iptm = np.stack(
        [
            _chain_pairwise_iptm(tm_adjusted_pae=sample_tm, chain_index=chain_indices, pair_mask=mask, backend=backend)
            for sample_tm in tm_adjusted_pae_interface
        ],
        axis=0,
    )

    def reduce(chain_pair: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ichain, xchain_row = _reduce_chain_pair(chain_pair, agg_over_col=False, backend=backend)
        _, xchain_col = _reduce_chain_pair(chain_pair, agg_over_col=True, backend=backend)
        partner_means = np.stack([xchain_row, xchain_col], axis=0)
        xchain = _weighted_nanmean(partner_means, np.ones_like(partner_means), dim=0, backend=backend)
        return ichain, xchain

    pae_ichain, pae_xchain = reduce(chain_pair_contact_weighted)
    chain_ptm = chain_pair_complex_iptm.diagonal(axis1=-2, axis2=-1).copy()
    chain_mean_partner_iptm = mean_partner_tm_scores(torch.from_numpy(chain_pair_complex_iptm), backend=backend).numpy()
    # The union interface matrix excludes intra-chain pTM, reported separately.
    diagonal = np.arange(chain_pair_complex_iptm.shape[-1])
    chain_pair_complex_iptm[:, diagonal, diagonal] = 0.0
    return {
        "chain_pair_complex_iptm": chain_pair_complex_iptm,
        "chain_ptm": chain_ptm,
        "chain_mean_partner_iptm": chain_mean_partner_iptm,
        "pae_ichain": pae_ichain,
        "pae_xchain": pae_xchain,
    }


def _rank_metric(
    full_pae: np.ndarray,
    contact_probability: np.ndarray,
    *,
    rank_metric_epsilon: float,
) -> np.ndarray:
    r"""Compute a contact-weighted PAE ranking metric; higher is better."""
    observed_pae = np.where(contact_probability[None, :, :] != 0, full_pae, 0)
    return -np.sum(observed_pae * contact_probability[None, :, :], axis=(-2, -1)) / (
        np.sum(contact_probability) + rank_metric_epsilon
    )
