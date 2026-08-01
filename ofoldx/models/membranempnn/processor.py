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

r"""Input preparation for MembraneMPNN."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from numbers import Real
from typing import Self, cast

import numpy as np
import torch
from torch import Tensor

from ...data.crop import Cropper
from ...data.molecular import ComponentRef
from ...data.structure import Structure
from ...errors import RequestRef, fail
from ...model import Model
from ..conditions import AllowedResidueIdentities, TiedResidueIdentities
from ..design import PositionSelection
from ..layout import LayoutTable
from ..preparation import PreparedInput
from ..proteinmpnn.model import ProteinMpnnSequenceModel
from ..proteinmpnn.processor import PROTEINMPNN_LAYOUT, ProteinMpnnProcessor
from .config import MembraneMpnnConfig, MembraneMpnnProcessorConfig
from .model import MembraneMpnnInput


class MembraneMpnnProcessor(ProteinMpnnProcessor):
    r"""
    Prepare structures for MembraneMPNN.

    Args:
        config: Input-processing configuration. Defaults to a new configuration of ``config_class``.
        device: Device of the prepared tensors.
        dtype: Floating-point dtype of the prepared tensors.

    Notes:
        The global checkpoint uses one scalar label with zero for soluble and one for transmembrane. The
        per-residue checkpoint accepts a scalar broadcast to every residue or a mapping with zero for every
        unnamed residue. The per-residue classes are exposed or other (zero), interface (one), and buried
        (two). The processor and its paired model must use the same label mode. Each tied residue defaults to
        coefficient one.
    """

    config_class = MembraneMpnnProcessorConfig  # type: ignore[assignment]
    config: MembraneMpnnProcessorConfig  # type: ignore[assignment]

    def __init__(
        self,
        config: MembraneMpnnProcessorConfig | None = None,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__(config, device=device, dtype=dtype)  # type: ignore[arg-type]

    @classmethod
    def from_model(
        cls,
        model: ProteinMpnnSequenceModel,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> Self:
        r"""
        Construct a processor with input features matching the model.

        Args:
            model: Model whose configuration determines the input feature layout.
            device: Device of the prepared tensors.
            dtype: Floating-point dtype of the prepared tensors.

        Returns:
            A processor with the matching input feature layout.
        """
        model_config = cast(MembraneMpnnConfig, model.config)
        config = cls.config_class(label_mode=model_config.label_mode)
        return cls(config, device=device, dtype=dtype)

    def validate_model_input_layout(self, model: Model) -> None:
        r"""Require the processor and model to agree on the input feature layout."""
        mode = self.config.label_mode
        model_mode = cast(MembraneMpnnConfig, model.config).label_mode
        if mode not in ("global", "per_residue") or model_mode != mode:
            fail("value_invalid", RequestRef("label_mode", str(mode)), model=model_mode)

    def prepare_input(  # type: ignore[override]
        self,
        structure: Structure,
        *,
        membrane_labels: int | Mapping[ComponentRef, int] = 0,
        design: PositionSelection = PositionSelection(),
        sequence: str | Mapping[str, str] | None = None,
        conditions: Sequence[AllowedResidueIdentities | TiedResidueIdentities] = (),
        tied_weights: Mapping[ComponentRef, float] | None = None,
        residue_logit_bias: Mapping[ComponentRef, Tensor] | None = None,
        filter_by_occupancy: bool = True,
        cropper: Cropper | None = None,
        generator: np.random.Generator | None = None,
    ) -> PreparedInput[MembraneMpnnInput]:
        r"""
        Prepare a structure for MembraneMPNN.

        Args:
            structure: Target structure. Residues need observed N, CA, C, and O coordinates.
            membrane_labels: A scalar membrane label or a label mapping by residue.
            design: Positions to design or score. Defaults to every valid protein residue.
            sequence: One-letter replacement sequences keyed by protein instance. A bare string requires exactly one
                represented protein instance. ``None`` uses the target's classes. Only model-supported classes are
                accepted.
            conditions: Allowed-identity and tied-identity conditions.
            tied_weights: Optional sampling coefficients for members of tied groups. Each unspecified member
                receives a coefficient of one.
            residue_logit_bias: Per-residue additive bias with ``len(TOKENS)`` entries in canonical token order.
            filter_by_occupancy: Whether atoms with known occupancy at or below zero are treated as unobserved.
            cropper: Optional training crop over the residue tokens. Requires ``generator``.
            generator: NumPy random generator used for cropping.

        Returns:
            The prepared model input and its canonical correspondence.

        Notes:
            Rows group designed protein instances before fixed ones and sort each group by instance symbol.
            Within an instance, rows follow component order. ``residue_index`` is ``100 * chain_index + row``.
            Selenomethionine is encoded as methionine.
        """
        mode = self.config.label_mode
        if mode not in ("global", "per_residue"):
            fail("value_invalid", RequestRef("label_mode", str(mode)), reason="mode_required")
        if mode == "global" and isinstance(membrane_labels, Mapping):
            fail("value_invalid", RequestRef("membrane_labels", "global mode requires one label"))

        def label(value: object) -> int:
            maximum = 1 if mode == "global" else 2
            if not isinstance(value, Real):
                fail("value_invalid", RequestRef("membrane_labels", str(value)), label_mode=mode)
            number = float(cast(float, value))
            if not np.isfinite(number) or not 0 <= number <= maximum or not number.is_integer():
                fail("value_invalid", RequestRef("membrane_labels", str(value)), label_mode=mode)
            return int(number)

        validated = (
            {reference: label(value) for reference, value in membrane_labels.items()}
            if isinstance(membrane_labels, Mapping)
            else label(membrane_labels)
        )
        prepared = super().prepare_input(
            structure,
            design=design,
            sequence=sequence,
            conditions=conditions,
            tied_weights=tied_weights,
            residue_logit_bias=residue_logit_bias,
            filter_by_occupancy=filter_by_occupancy,
            cropper=cropper,
            generator=generator,
        )
        system = structure.system
        input = prepared.features
        rows = input.component_index[0].cpu().numpy()
        if isinstance(validated, Mapping):
            named = system.component_index(list(validated))
            if (named < 0).any():
                reference = list(validated)[int(np.flatnonzero(named < 0)[0])]
                fail("request_invalid_positions", RequestRef("membrane_labels", str(reference)))
            labels = np.zeros(len(system.component_symbol), dtype=np.int64)
            labels[named] = list(validated.values())
            input.membrane_labels = torch.as_tensor(labels[rows], device=self.device).unsqueeze(0)
        else:
            input.membrane_labels = torch.full_like(input.sequence_tokens, validated)
        if tied_weights:
            row_of = {component: row for row, component in enumerate(rows.tolist())}
            weights = torch.ones_like(cast(Tensor, input.tied_weights))
            for component, weight in zip(system.component_index(list(tied_weights)).tolist(), tied_weights.values()):
                weights[0, row_of[component]] = weight
            input.tied_weights = weights
        return prepared

    @property
    def layout(self) -> LayoutTable:
        r"""The layout of this processor's backbone representation."""
        return PROTEINMPNN_LAYOUT
