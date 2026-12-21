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

r"""RoseTTAFold3 model package."""

from __future__ import annotations

from ...pipelines import PIPELINES
from ..registry import MODELS
from .config import (
    ROSETTAFOLD3_ATOM_1D_FEATURES,
    ROSETTAFOLD3_DEFAULT_DISTOGRAM_BINS,
    RosettaFold3AtomAttentionDecoderConfig,
    RosettaFold3AtomAttentionEncoderDiffusionConfig,
    RosettaFold3AtomAttentionEncoderPairformerConfig,
    RosettaFold3AtomDiffusionTransformerConfig,
    RosettaFold3AtomFeaturesConfig,
    RosettaFold3AtomTransformerConfig,
    RosettaFold3AttentionPairBiasConfig,
    RosettaFold3ConditioningConfig,
    RosettaFold3ConfidenceConfig,
    RosettaFold3Config,
    RosettaFold3DiffusionConditioningConfig,
    RosettaFold3DiffusionModuleConfig,
    RosettaFold3DiffusionTransformerBlockConfig,
    RosettaFold3DistanceBinsConfig,
    RosettaFold3DistogramConfig,
    RosettaFold3DistogramHeadConfig,
    RosettaFold3InputEmbeddingsConfig,
    RosettaFold3InputFeatureEmbedderConfig,
    RosettaFold3MsaEmbedderConfig,
    RosettaFold3MsaModuleConfig,
    RosettaFold3MsaPairWeightedAveragingConfig,
    RosettaFold3OuterProductConfig,
    RosettaFold3PairformerBlockConfig,
    RosettaFold3ProcessorConfig,
    RosettaFold3RelativePositionEncodingConfig,
    RosettaFold3SamplerConfig,
    RosettaFold3TemplateEmbedderConfig,
    RosettaFold3TokenDiffusionTransformerConfig,
    RosettaFold3TransitionConfig,
    RosettaFold3TriangleAttentionConfig,
    RosettaFold3TriangleMultiplicationConfig,
    RosettaFold3TrunkConfig,
)
from .model import (
    RosettaFold3Input,
    RosettaFold3Model,
    RosettaFold3Output,
    RosettaFold3SamplingOutput,
    RosettaFold3StructureTarget,
    RosettaFold3TemplateFeatures,
    rosettafold3_confidence_summary,
    rosettafold3_fraction_disordered,
    rosettafold3_has_clash,
    rosettafold3_pae_bin_centers,
    rosettafold3_predicted_tm_score,
    rosettafold3_ranking_score,
    rosettafold3_tm_adjusted_pae,
)
from .objective import RosettaFold3Loss, rosettafold3_loss
from .pipeline import RosettaFold3Pipeline
from .processor import RosettaFold3Processor
from .training import TRAINING

__all__ = [
    "ROSETTAFOLD3_ATOM_1D_FEATURES",
    "ROSETTAFOLD3_DEFAULT_DISTOGRAM_BINS",
    "RosettaFold3AtomAttentionDecoderConfig",
    "RosettaFold3AtomAttentionEncoderDiffusionConfig",
    "RosettaFold3AtomAttentionEncoderPairformerConfig",
    "RosettaFold3AtomDiffusionTransformerConfig",
    "RosettaFold3AtomFeaturesConfig",
    "RosettaFold3AtomTransformerConfig",
    "RosettaFold3AttentionPairBiasConfig",
    "RosettaFold3ConditioningConfig",
    "RosettaFold3ConfidenceConfig",
    "RosettaFold3Config",
    "RosettaFold3DiffusionConditioningConfig",
    "RosettaFold3DiffusionModuleConfig",
    "RosettaFold3DiffusionTransformerBlockConfig",
    "RosettaFold3DistanceBinsConfig",
    "RosettaFold3DistogramConfig",
    "RosettaFold3DistogramHeadConfig",
    "RosettaFold3Input",
    "RosettaFold3InputEmbeddingsConfig",
    "RosettaFold3InputFeatureEmbedderConfig",
    "RosettaFold3Loss",
    "RosettaFold3MsaEmbedderConfig",
    "RosettaFold3MsaModuleConfig",
    "RosettaFold3MsaPairWeightedAveragingConfig",
    "RosettaFold3Model",
    "RosettaFold3OuterProductConfig",
    "RosettaFold3Output",
    "RosettaFold3PairformerBlockConfig",
    "RosettaFold3Pipeline",
    "RosettaFold3Processor",
    "RosettaFold3ProcessorConfig",
    "RosettaFold3RelativePositionEncodingConfig",
    "RosettaFold3SamplerConfig",
    "RosettaFold3SamplingOutput",
    "RosettaFold3StructureTarget",
    "RosettaFold3TemplateEmbedderConfig",
    "RosettaFold3TemplateFeatures",
    "RosettaFold3TokenDiffusionTransformerConfig",
    "RosettaFold3TransitionConfig",
    "RosettaFold3TriangleAttentionConfig",
    "RosettaFold3TriangleMultiplicationConfig",
    "RosettaFold3TrunkConfig",
    "rosettafold3_confidence_summary",
    "rosettafold3_fraction_disordered",
    "rosettafold3_has_clash",
    "rosettafold3_loss",
    "rosettafold3_pae_bin_centers",
    "rosettafold3_predicted_tm_score",
    "rosettafold3_ranking_score",
    "rosettafold3_tm_adjusted_pae",
]

MODELS.register(
    "rosettafold3",
    model=RosettaFold3Model,
    processor=RosettaFold3Processor,
    training=TRAINING,
)
PIPELINES.register("rosettafold3", pipeline=RosettaFold3Pipeline, default=True)
