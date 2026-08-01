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

r"""AlphaFold 2 model package."""

from __future__ import annotations

from ...pipelines import PIPELINES
from ..registry import MODELS
from .config import (
    AlphaFold2Config,
    AlphaFold2DistogramHeadConfig,
    AlphaFold2EvoformerBlockConfig,
    AlphaFold2EvoformerConfig,
    AlphaFold2ExperimentallyResolvedHeadConfig,
    AlphaFold2HeadsConfig,
    AlphaFold2InitialGuessConfig,
    AlphaFold2InputEmbeddingsConfig,
    AlphaFold2MsaConfig,
    AlphaFold2MsaRowAttentionWithPairBiasConfig,
    AlphaFold2MultimerConfig,
    AlphaFold2MultimerHeadsConfig,
    AlphaFold2MultimerInputEmbeddingsConfig,
    AlphaFold2MultimerMsaConfig,
    AlphaFold2MultimerPredictedAlignedErrorHeadConfig,
    AlphaFold2MultimerProcessorConfig,
    AlphaFold2MultimerStructureModuleConfig,
    AlphaFold2MultimerTemplateConfig,
    AlphaFold2OuterProductMeanConfig,
    AlphaFold2PredictedAlignedErrorHeadConfig,
    AlphaFold2PredictedLddtHeadConfig,
    AlphaFold2PreviousPositionsConfig,
    AlphaFold2ProcessorConfig,
    AlphaFold2RecyclingConfig,
    AlphaFold2SidechainConfig,
    AlphaFold2StructureModuleConfig,
    AlphaFold2TemplateConfig,
    AlphaFold2TemplatePairStackConfig,
    AlphaFold2TemplatePointwiseAttentionConfig,
    AlphaFold2TransitionConfig,
    AlphaFold2TriangleAttentionConfig,
    AlphaFold2TriangleMultiplicationConfig,
)
from .convert import convert_alphafold2_initial_guess_model, convert_alphafold2_model
from .model import (
    AlphaFold2InitialGuessInput,
    AlphaFold2InitialGuessModel,
    AlphaFold2Input,
    AlphaFold2Model,
    AlphaFold2MultimerInput,
    AlphaFold2MultimerModel,
    AlphaFold2Output,
    AlphaFold2RecyclingInput,
    AlphaFold2StructureModuleOutput,
    alphafold2_predicted_interface_tm_score,
    alphafold2_predicted_tm_score,
)
from .objective import AlphaFold2MaskedMsaLoss
from .pipeline import (
    AlphaFold2AmberRelaxation,
    AlphaFold2Casp14Pipeline,
    AlphaFold2Casp14Prediction,
    AlphaFold2Casp14Result,
    AlphaFold2InitialGuessPipeline,
    AlphaFold2MultimerPipeline,
    AlphaFold2Pipeline,
    AlphaFold2RelaxationResult,
    alphafold2_structural_violations,
)
from .processor import AlphaFold2InitialGuessProcessor, AlphaFold2MultimerProcessor, AlphaFold2Processor
from .training import TRAINING

__all__ = [
    "AlphaFold2RecyclingInput",
    "AlphaFold2AmberRelaxation",
    "AlphaFold2Casp14Pipeline",
    "AlphaFold2Casp14Prediction",
    "AlphaFold2Casp14Result",
    "AlphaFold2Config",
    "AlphaFold2DistogramHeadConfig",
    "AlphaFold2EvoformerBlockConfig",
    "AlphaFold2EvoformerConfig",
    "AlphaFold2ExperimentallyResolvedHeadConfig",
    "AlphaFold2HeadsConfig",
    "AlphaFold2InitialGuessConfig",
    "AlphaFold2InitialGuessInput",
    "AlphaFold2InitialGuessModel",
    "AlphaFold2InitialGuessPipeline",
    "AlphaFold2InitialGuessProcessor",
    "AlphaFold2Input",
    "AlphaFold2InputEmbeddingsConfig",
    "AlphaFold2MaskedMsaLoss",
    "AlphaFold2Model",
    "AlphaFold2MsaConfig",
    "AlphaFold2MsaRowAttentionWithPairBiasConfig",
    "AlphaFold2MultimerConfig",
    "AlphaFold2MultimerHeadsConfig",
    "AlphaFold2MultimerInput",
    "AlphaFold2MultimerInputEmbeddingsConfig",
    "AlphaFold2MultimerModel",
    "AlphaFold2MultimerMsaConfig",
    "AlphaFold2MultimerPipeline",
    "AlphaFold2MultimerPredictedAlignedErrorHeadConfig",
    "AlphaFold2MultimerProcessor",
    "AlphaFold2MultimerProcessorConfig",
    "AlphaFold2MultimerStructureModuleConfig",
    "AlphaFold2MultimerTemplateConfig",
    "AlphaFold2OuterProductMeanConfig",
    "AlphaFold2Output",
    "AlphaFold2Pipeline",
    "AlphaFold2PredictedAlignedErrorHeadConfig",
    "AlphaFold2PredictedLddtHeadConfig",
    "AlphaFold2PreviousPositionsConfig",
    "AlphaFold2Processor",
    "AlphaFold2ProcessorConfig",
    "AlphaFold2RecyclingConfig",
    "AlphaFold2RelaxationResult",
    "AlphaFold2SidechainConfig",
    "AlphaFold2StructureModuleConfig",
    "AlphaFold2StructureModuleOutput",
    "AlphaFold2TemplateConfig",
    "AlphaFold2TemplatePairStackConfig",
    "AlphaFold2TemplatePointwiseAttentionConfig",
    "AlphaFold2TransitionConfig",
    "AlphaFold2TriangleAttentionConfig",
    "AlphaFold2TriangleMultiplicationConfig",
    "alphafold2_predicted_interface_tm_score",
    "alphafold2_predicted_tm_score",
    "alphafold2_structural_violations",
]

MODELS.register(
    "alphafold2",
    model=AlphaFold2Model,
    processor=AlphaFold2Processor,
    training=TRAINING,
)
MODELS.register(
    "alphafold2_initial_guess",
    model=AlphaFold2InitialGuessModel,
    processor=AlphaFold2InitialGuessProcessor,
    training=TRAINING,
)
MODELS.register(
    "alphafold2_multimer",
    model=AlphaFold2MultimerModel,
    processor=AlphaFold2MultimerProcessor,
    training=TRAINING,
)
PIPELINES.register(
    "alphafold2",
    pipeline=AlphaFold2Pipeline,
    model_architecture=AlphaFold2Pipeline.model_architecture,
)
PIPELINES.register(
    "alphafold2_casp14",
    pipeline=AlphaFold2Casp14Pipeline,
)
PIPELINES.register(
    "alphafold2_initial_guess",
    pipeline=AlphaFold2InitialGuessPipeline,
    model_architecture=AlphaFold2InitialGuessPipeline.model_architecture,
)
PIPELINES.register(
    "alphafold2_multimer",
    pipeline=AlphaFold2MultimerPipeline,
    model_architecture=AlphaFold2MultimerPipeline.model_architecture,
)
