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

r"""Predicted confidence expectations, pLDDT, pTM, ipTM, and iPSAE."""

from __future__ import annotations

from .categorical import (
    categorical_entropy_from_logits,
    categorical_expectation,
    categorical_mean,
    categorical_probability_below,
    confidence_bin_centers,
    confidence_contact_probability,
    interface_confidence_weights,
    minimum_confidence_error,
    plddt_from_logits,
    resolved_probability_from_logits,
)
from .chain import confidence_chain_gpde, confidence_chain_plddt, confidence_has_clash, confidence_tm_scores
from .tm import (
    chain_pair_ipsae,
    chain_pair_mean_tm_scores,
    chain_pair_tm_scores,
    directional_ipsae,
    mean_partner_tm_scores,
    predicted_tm_score,
    protenix_ranking_score,
    tm_bin_weights,
    tm_length_scale,
    tm_weight_from_pae,
)

__all__ = [
    "categorical_entropy_from_logits",
    "categorical_expectation",
    "categorical_mean",
    "categorical_probability_below",
    "chain_pair_ipsae",
    "chain_pair_mean_tm_scores",
    "chain_pair_tm_scores",
    "confidence_bin_centers",
    "confidence_chain_gpde",
    "confidence_chain_plddt",
    "confidence_contact_probability",
    "confidence_has_clash",
    "confidence_tm_scores",
    "directional_ipsae",
    "interface_confidence_weights",
    "mean_partner_tm_scores",
    "minimum_confidence_error",
    "plddt_from_logits",
    "predicted_tm_score",
    "protenix_ranking_score",
    "resolved_probability_from_logits",
    "tm_bin_weights",
    "tm_length_scale",
    "tm_weight_from_pae",
]
