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

r"""Pipelines for RoseTTAFold All-Atom."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from os import PathLike
from typing import cast

import numpy as np
import torch
from danling.tensors import NestedTensor
from numpy.typing import NDArray
from torch import Tensor

from ...chemistry.construction import PolymerSequence
from ...chemistry.definitions import ComponentLibrary
from ...chemistry.profile import NTOTAL
from ...data.molecular import AtomSite, ComponentRef, MonomerType
from ...data.structure import CoordinateEvidence, Structure
from ...errors import RequestRef, fail
from ...msa import MSA, MsaCollection
from ...pipelines import FoldPipeline, ModelPipeline
from ...pipelines.generator import resolve_generators
from ...pipelines.input import resolve_msa_input, resolve_polymer_input
from ...results import FoldPrediction, FoldResult, Metric, PairMetric, Score, floating_numpy
from ...templates import Template
from ..preparation import PreparedInput, decode_coordinates
from ..training import collate
from .model import RosettaFoldAAInput, RosettaFoldAAModel, RosettaFoldAAOutput
from .processor import RosettaFoldAAProcessor

_FoldInput = Structure | PolymerSequence | Sequence[PolymerSequence] | Sequence[Structure] | str | PathLike[str]
_MsaInput = Mapping[str, MSA] | MsaCollection | str | PathLike[str] | None
_MsaBatchInput = _MsaInput | Sequence[_MsaInput]
_Prepared = PreparedInput[RosettaFoldAAInput]


class RosettaFoldAAPipeline(ModelPipeline[RosettaFoldAAModel, RosettaFoldAAProcessor], FoldPipeline):
    r"""
    All-atom structure prediction pipeline for RoseTTAFold All-Atom.

    Notes:
        Preparation accepts structures containing protein, RNA, DNA, and small-molecule
        components. Supplied MSA pools are paired with ``pair_msas`` and capped at the
        configured depth; with no MSA the query sequence alone is used. The model output
        is deterministic; ``fold`` seed and generator arguments control stochastic
        preparation. Supplied canonical ``Template`` evidence is aligned per chain and
        featurized with the upstream template pipeline; without templates canonical
        blank slots are emitted.
        preparation only (template and blank-template noise, reference augmentation,
        and MSA row resampling). A nonempty sequence of ``Structure`` targets is
        prepared and folded as one batch, returning predictions in target order:
        equal-length targets collate densely while variable-length targets run as one
        native ragged ``NestedTensor`` batch.
    """

    model_architecture = "rosettafoldaa"

    @property
    def supports_msa(self) -> bool:
        r"""Whether the pipeline accepts sequence alignments."""
        return True

    @property
    def supports_templates(self) -> bool:
        r"""Whether the pipeline accepts external structural templates."""
        return True

    def prepare(
        self,
        structure: _FoldInput,
        *,
        msa: _MsaBatchInput = None,
        templates: Sequence[Template] = (),
        library: ComponentLibrary | None = None,
        generator: np.random.Generator | torch.Generator | None = None,
    ) -> _Prepared | tuple[_Prepared, ...]:
        r"""
        Prepare one biomolecular complex target or a batch of targets for RoseTTAFold All-Atom.

        Args:
            structure: Target structure, polymer sequence, sequences, inline
                sequence, or path (``resolve_polymer_input``). A nonempty sequence of
                ``Structure`` objects is prepared as a batch; equal-length targets collate
                densely, while variable-length targets form a ragged ``NestedTensor`` batch.
            msa: Optional MSA pools by instance, an exact row plan, or an
                alignment path (``resolve_msa_input``). For a batch, either ``None`` or
                one MSA input per target in matching order.
            templates: Optional aligned canonical ``Template`` evidence for one target.
                Batched prepare rejects shared template evidence.
            library: Component definitions used to build structures from sequences.
            generator: Optional NumPy or PyTorch generator for template noise, template
                augmentation, MSA row resampling, and reference-conformer embedding.

        Returns:
            The prepared model input and its target correspondence, or one prepared
            item per target for a batch.
        """
        if _is_structure_batch(structure):
            structures = tuple(cast(Sequence[Structure], structure))
            if msa is not None:
                if isinstance(msa, Mapping | MsaCollection | str | PathLike) or not isinstance(msa, Sequence):
                    fail(
                        "value_invalid",
                        RequestRef("msa", type(msa).__name__),
                        expected="one MSA input per batched target or None",
                    )
                if len(msa) != len(structures):
                    fail("value_invalid", RequestRef("msa", str(len(msa))), expected_batch=len(structures))
                msa_items: Sequence[_MsaInput] = msa
            else:
                msa_items = (None,) * len(structures)
            if templates:
                fail(
                    "value_invalid",
                    RequestRef("templates", "shared evidence"),
                    reason="batch prepare does not accept shared template evidence",
                )
            return tuple(
                self._prepare_one(
                    item,
                    msa=msa_item,
                    templates=(),
                    library=library,
                    generator=generator,
                )
                for item, msa_item in zip(structures, msa_items, strict=True)
            )
        return self._prepare_one(
            structure,
            msa=cast(_MsaInput, msa),
            templates=tuple(templates),
            library=library,
            generator=generator,
        )

    def forward(
        self,
        prepared: _Prepared | Sequence[_Prepared],
        *,
        num_recycles: int | None = None,
    ) -> RosettaFoldAAOutput:
        r"""
        Return the predicted output for the prepared input.

        Args:
            prepared: Prepared input returned by :meth:`prepare`, or a sequence of
                single-target prepared inputs to run as one dense or ragged batch.
            num_recycles: Optional number of recycling passes, including the final
                pass. ``None`` uses the model configuration.

        Returns:
            The predicted all-atom coordinates, auxiliary logits, and confidence
            readouts as a typed output.
        """
        if isinstance(prepared, PreparedInput):
            features = prepared.features
        else:
            items = tuple(prepared)
            if not items:
                fail("value_invalid", RequestRef("prepared", "empty"), reason="expected at least one prepared input")
            if any(not isinstance(item, PreparedInput) for item in items):
                fail("value_invalid", RequestRef("prepared", "non-prepared item"))
            features = collate([item.features for item in items])
        return self.model.sample(features, num_recycles=num_recycles)

    def postprocess(
        self,
        prepared: _Prepared | Sequence[_Prepared],
        output: RosettaFoldAAOutput,
    ) -> FoldResult:
        r"""
        Decode the predicted complex structure and confidence readouts.

        Args:
            prepared: Prepared input whose slot correspondence maps predicted atoms
                to the target, or the sequence of prepared inputs for a dense or nested
                batch output in the same batch order.
            output: Raw model output.

        Returns:
            Predictions in batch order, each containing the decoded structure, mean
            pLDDT and error scores, per-token pLDDT, pairwise PAE and PDE,
            distance-bin probabilities, and binder probability.
        """
        if isinstance(prepared, PreparedInput):
            selected = _select_output(output, 0, expected_batch=1)
            return FoldResult(predictions=(self._postprocess_one(prepared, selected),))
        items = tuple(prepared)
        if not items:
            fail("value_invalid", RequestRef("prepared", "empty"), reason="expected at least one prepared input")
        if any(not isinstance(item, PreparedInput) for item in items):
            fail("value_invalid", RequestRef("prepared", "non-prepared item"))
        predictions = tuple(
            self._postprocess_one(item, _select_output(output, index, expected_batch=len(items)))
            for index, item in enumerate(items)
        )
        return FoldResult(predictions=predictions)

    def fold(
        self,
        structure: _FoldInput,
        *,
        msa: _MsaBatchInput = None,
        templates: Sequence[Template] = (),
        library: ComponentLibrary | None = None,
        num_recycles: int | None = None,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> FoldResult:
        r"""
        Predict one biomolecular complex or a batch of complexes with RoseTTAFold All-Atom.

        Args:
            structure: Target structure, polymer sequence, sequences, inline
                sequence, or path (``resolve_polymer_input``). A nonempty sequence of
                ``Structure`` objects folds as one dense or ragged batch and preserves
                input order in the result.
            msa: Optional MSA pools by instance, an exact row plan, or an alignment
                path (``resolve_msa_input``), or one MSA input per batched target.
            templates: Optional aligned canonical ``Template`` evidence for one target.
                Batched fold rejects shared template evidence.
            library: Component definitions used to build structures from sequences.
            num_recycles: Optional number of recycling passes, including the final
                pass. ``None`` uses the model configuration.
            seed: Optional seed for stochastic preparation, mutually exclusive with
                ``generator``. Model prediction itself is deterministic.
            generator: Optional generator for stochastic preparation, mutually
                exclusive with ``seed``.

        Returns:
            The decoded prediction or predictions on the target(s) in a new coordinate
            frame, in input order for a batch. Unpredicted atoms have unavailable
            coordinates. pLDDT is on the ``0--100`` scale; pairwise maps follow the
            valid residue and small-molecule atom token axis, and distance-bin
            probabilities occupy the final axis.
        """
        _, numpy_generator = resolve_generators(
            device=self.processor.device,
            seed=seed,
            generator=generator,
            random_preparation=self.processor.config.augment_reference_positions,
        )
        prepared = self.prepare(
            structure,
            msa=msa,
            templates=templates,
            library=library,
            generator=numpy_generator,
        )
        output = self.forward(prepared, num_recycles=num_recycles)
        return self.postprocess(prepared, output)

    def _prepare_one(
        self,
        structure: _FoldInput,
        *,
        msa: _MsaInput,
        templates: Sequence[Template],
        library: ComponentLibrary | None,
        generator: np.random.Generator | torch.Generator | None,
    ) -> _Prepared:
        r"""Prepare one target structure for RoseTTAFold All-Atom."""
        resolved = resolve_polymer_input(
            cast(Structure | PolymerSequence | Sequence[PolymerSequence] | str | PathLike[str], structure),
            library=library,
        )
        pools = resolve_msa_input(
            msa,
            resolved.system,
            monomer_types=(MonomerType.PROTEIN, MonomerType.RNA, MonomerType.DNA),
        )
        return self.processor.prepare_input(
            resolved,
            msa=pools,
            templates=templates,
            generator=generator,
        )

    def _postprocess_one(self, prepared: _Prepared, output: RosettaFoldAAOutput) -> FoldPrediction:
        r"""Decode one single-item prediction and confidence readout."""
        structure = _decode_structure(prepared, output)
        token_axis = _token_axis(prepared)
        num_tokens = len(token_axis)
        plddt_local = floating_numpy(output.plddt[0].detach()) * 100.0
        if plddt_local.shape != (num_tokens,):
            fail("value_invalid", RequestRef("plddt", str(plddt_local.shape)), expected=(num_tokens,))
        plddt = plddt_local.astype(np.float32, copy=False)
        pae = floating_numpy(output.pae[0].detach())
        if pae.shape != (num_tokens, num_tokens):
            fail("value_invalid", RequestRef("pae", str(pae.shape)), expected=(num_tokens, num_tokens))
        pae = pae.astype(np.float32, copy=False)
        pde = floating_numpy(output.pde[0].detach())
        if pde.shape != (num_tokens, num_tokens):
            fail("value_invalid", RequestRef("pde", str(pde.shape)), expected=(num_tokens, num_tokens))
        pde = pde.astype(np.float32, copy=False)
        distogram = floating_numpy(output.distogram_probabilities[0].detach().movedim(0, -1))
        if distogram.shape[:2] != (num_tokens, num_tokens):
            fail(
                "value_invalid",
                RequestRef("distogram_probabilities", str(distogram.shape)),
                expected=(num_tokens, num_tokens, distogram.shape[-1]),
            )
        distogram = distogram.astype(np.float32, copy=False)
        binder_probability = float(output.binder_probability.reshape(-1)[0].detach().item())
        layout = prepared.context.slots.layout
        residue = layout.token_is_residue
        polymer_mask = residue[:, None] & residue[None, :]
        interaction_mask = residue[:, None] ^ residue[None, :]
        mean_pae = float(pae.mean()) if pae.size else float("nan")
        pae_protein = float(pae[polymer_mask].mean()) if polymer_mask.any() else float("nan")
        pae_interchain = float(pae[interaction_mask].mean()) if interaction_mask.any() else float("nan")
        return FoldPrediction(
            structure,
            {
                "mean_plddt": Score(float(plddt.mean()), preferred="higher"),
                "mean_pae": Score(mean_pae, unit="angstrom", preferred="lower"),
                "pae_prot": Score(pae_protein, unit="angstrom", preferred="lower"),
                "pae_inter": Score(pae_interchain, unit="angstrom", preferred="lower"),
                "binder_probability": Score(binder_probability, preferred="higher"),
            },
            {"plddt": Metric(values=plddt, axis=token_axis)},
            {
                "pae": PairMetric(
                    values=pae,
                    row_axis=token_axis,
                    column_axis=token_axis,
                    unit="angstrom",
                ),
                "pde": PairMetric(
                    values=pde,
                    row_axis=token_axis,
                    column_axis=token_axis,
                    unit="angstrom",
                ),
                "distogram": PairMetric(
                    values=distogram,
                    row_axis=token_axis,
                    column_axis=token_axis,
                ),
            },
        )


def _token_axis(
    prepared: PreparedInput[RosettaFoldAAInput],
) -> tuple[ComponentRef | AtomSite, ...]:
    r"""Return the prepared token axis (a residue token is its component, an atom token its atom)."""
    system = prepared.context.structure.system
    layout = prepared.context.slots.layout
    refs = system.component_refs(layout.token_component)
    names = system.text("atom", system.atom_symbol[layout.token_centre_atom]).tolist()
    return tuple(
        ref if residue else AtomSite(ref.instance, ref.component, name)
        for ref, name, residue in zip(refs, names, layout.token_is_residue.tolist())
    )


def _decode_structure(
    prepared: PreparedInput[RosettaFoldAAInput],
    output: RosettaFoldAAOutput,
) -> Structure:
    r"""Map the predicted all-atom token blocks onto prepared atom slots and decode."""
    slots = prepared.context.slots
    num_tokens = len(slots.layout.token_component)
    coordinates: NDArray[np.float64] = (
        output.coordinates[0].detach().to(device="cpu", dtype=torch.float64).numpy().reshape(-1, 3)
    )
    expected = num_tokens * NTOTAL
    if coordinates.shape[0] != expected:
        fail(
            "value_invalid",
            RequestRef("coordinates", str(coordinates.shape)),
            expected=expected,
        )
    valid = (slots.atom >= 0) & np.isfinite(coordinates).all(axis=1)
    structure, _report = decode_coordinates(
        prepared,
        coordinates,
        valid=valid,
        evidence=CoordinateEvidence.PREDICTED,
    )
    return structure


def _is_structure_batch(value: _FoldInput) -> bool:
    r"""Whether an input is a nonempty batch of canonical structures rather than polymer chains."""
    return (
        isinstance(value, Sequence)
        and not isinstance(value, str | bytes | PathLike)
        and bool(value)
        and all(isinstance(item, Structure) for item in value)
    )


def _select_output(
    output: RosettaFoldAAOutput,
    index: int,
    *,
    expected_batch: int,
) -> RosettaFoldAAOutput:
    r"""Select one example from a dense or nested batch output as a dense-stacked or nested slice."""
    values: dict[str, object] = {}
    batch_size: int | None = None
    for name in output.keys():
        value = getattr(output, name, None)
        if value is None:
            continue
        if isinstance(value, NestedTensor):
            if value.batch_first:
                size = len(value)
                if index < 0 or index >= size:
                    fail("value_invalid", RequestRef(name, str(index)), expected=f"0 <= index < {size}")
                selected: object = value[index : index + 1]
            else:
                size = int(value.shape[1])
                if index < 0 or index >= size:
                    fail("value_invalid", RequestRef(name, str(index)), expected=f"0 <= index < {size}")
                selected = value.select(1, index).unsqueeze(0)
        elif isinstance(value, Tensor):
            if value.ndim == 0:
                fail("value_invalid", RequestRef(name, str(tuple(value.shape))), expected="a batched output tensor")
            size = int(value.shape[0])
            if index < 0 or index >= size:
                fail("value_invalid", RequestRef(name, str(index)), expected=f"0 <= index < {size}")
            selected = value[index : index + 1]
        else:
            values[name] = value
            continue
        if batch_size is None:
            batch_size = size
        elif size != batch_size:
            fail("value_invalid", RequestRef(name, str(size)), expected_batch=batch_size)
        values[name] = selected
    if batch_size is None:
        fail("value_invalid", RequestRef("output", "empty"), expected="at least one output field")
    if batch_size != expected_batch:
        fail("value_invalid", RequestRef("output", str(batch_size)), expected_batch=expected_batch)
    return RosettaFoldAAOutput(**values, batch_size=[1])  # type: ignore[arg-type,call-arg]
