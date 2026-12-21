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

r"""RFdiffusion3 model package."""

from __future__ import annotations

from ...pipelines import PIPELINES
from ..registry import MODELS
from .config import (
    RfDiffusion3AtomEncoderConfig,
    RfDiffusion3AtomTransformerBlockConfig,
    RfDiffusion3AtomTransformerConfig,
    RfDiffusion3AttentionPairBiasConfig,
    RfDiffusion3Config,
    RfDiffusion3CrossAttentionBlockConfig,
    RfDiffusion3DecoderConfig,
    RfDiffusion3DiffusionModuleConfig,
    RfDiffusion3DiffusionTokenEncoderConfig,
    RfDiffusion3DiffusionTransformerConfig,
    RfDiffusion3DowncastConfig,
    RfDiffusion3PairformerBlockConfig,
    RfDiffusion3ProcessorConfig,
    RfDiffusion3RelativePositionEncodingConfig,
    RfDiffusion3SamplerConfig,
    RfDiffusion3TokenInitializerConfig,
    RfDiffusion3UpcastConfig,
)
from .model import (
    RfDiffusion3Input,
    RfDiffusion3Model,
    RfDiffusion3Output,
    RfDiffusion3SamplingOutput,
    RfDiffusion3StructureTarget,
)
from .objective import RfDiffusion3Loss, rfdiffusion3_loss
from .pipeline import (
    RfDiffusion3DesignCandidate,
    RfDiffusion3DesignResult,
    RfDiffusion3Pipeline,
    RfDiffusion3PipelineInput,
)
from .processor import (
    RFDIFFUSION3_GATING,
    RFDIFFUSION3_LAYOUT,
    RFDIFFUSION3_RESIDUE_SLOTS,
    RfDiffusion3Coordination,
    RfDiffusion3FlatBottomRadialPotential,
    RfDiffusion3Placements,
    RfDiffusion3PointGroupSymmetry,
    RfDiffusion3Processor,
    RfDiffusion3SecondaryStructure,
    RfDiffusion3SubstrateInteraction,
    from_contig_string,
    to_contig_string,
)
from .training import TRAINING

__all__ = [
    "RFDIFFUSION3_GATING",
    "RFDIFFUSION3_LAYOUT",
    "RFDIFFUSION3_RESIDUE_SLOTS",
    "RfDiffusion3AtomEncoderConfig",
    "RfDiffusion3AtomTransformerBlockConfig",
    "RfDiffusion3AtomTransformerConfig",
    "RfDiffusion3AttentionPairBiasConfig",
    "RfDiffusion3Config",
    "RfDiffusion3Coordination",
    "RfDiffusion3CrossAttentionBlockConfig",
    "RfDiffusion3DecoderConfig",
    "RfDiffusion3DesignCandidate",
    "RfDiffusion3DesignResult",
    "RfDiffusion3DiffusionModuleConfig",
    "RfDiffusion3DiffusionTokenEncoderConfig",
    "RfDiffusion3DiffusionTransformerConfig",
    "RfDiffusion3DowncastConfig",
    "RfDiffusion3FlatBottomRadialPotential",
    "RfDiffusion3Input",
    "RfDiffusion3Loss",
    "RfDiffusion3Model",
    "RfDiffusion3Output",
    "RfDiffusion3PairformerBlockConfig",
    "RfDiffusion3Pipeline",
    "RfDiffusion3PipelineInput",
    "RfDiffusion3Placements",
    "RfDiffusion3PointGroupSymmetry",
    "RfDiffusion3Processor",
    "RfDiffusion3ProcessorConfig",
    "RfDiffusion3RelativePositionEncodingConfig",
    "RfDiffusion3SamplerConfig",
    "RfDiffusion3SamplingOutput",
    "RfDiffusion3SecondaryStructure",
    "RfDiffusion3StructureTarget",
    "RfDiffusion3SubstrateInteraction",
    "RfDiffusion3TokenInitializerConfig",
    "RfDiffusion3UpcastConfig",
    "TRAINING",
    "from_contig_string",
    "rfdiffusion3_loss",
    "to_contig_string",
]

MODELS.register(
    "rfdiffusion3",
    model=RfDiffusion3Model,
    processor=RfDiffusion3Processor,
    training=TRAINING,
)
PIPELINES.register("rfdiffusion3", pipeline=RfDiffusion3Pipeline, default=True)
