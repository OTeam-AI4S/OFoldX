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

r"""Configuration for BioEmu."""

from __future__ import annotations

from chanfig import Config

from ...errors import RequestRef, fail


class BioEmuScoreModelConfig(Config):
    r"""
    Configure the BioEmu conditional score network.

    Attributes:
        hidden_size: Hidden width of the single representation and structure-module tokens; even integer >= 4.
        pair_size: Width of the pair representation after projection.
        num_blocks: Number of invariant point-attention encoder blocks.
        num_attention_heads: Number of attention heads.
        intermediate_size: Feed-forward hidden width of every encoder layer.
        num_relative_position_buckets: Relative-sequence-position bias buckets; even integer >= 4.
        max_relative_position_distance: Longest relative sequence distance resolved by the bias buckets.
        dropout: Dropout probability inside attention and feed-forward blocks.
        extra_residue_embeds: Whether encoder layers add learned residue-type and ordered residue-pair embeddings.
    """

    hidden_size: int = 512
    pair_size: int = 256
    num_blocks: int = 8
    num_attention_heads: int = 32
    intermediate_size: int = 1024
    num_relative_position_buckets: int = 64
    max_relative_position_distance: int = 128
    dropout: float = 0.1
    extra_residue_embeds: bool = False

    def validate(self) -> None:
        super().validate()
        for name in (
            "pair_size",
            "num_blocks",
            "num_attention_heads",
            "intermediate_size",
            "max_relative_position_distance",
        ):
            if getattr(self, name) < 1:
                fail("value_invalid", RequestRef(f"score_model.{name}", str(getattr(self, name))), expected=">= 1")
        if self.hidden_size < 4 or self.hidden_size % 2:
            fail(
                "value_invalid",
                RequestRef("score_model.hidden_size", str(self.hidden_size)),
                expected="even integer >= 4",
            )
        if self.num_relative_position_buckets < 4 or self.num_relative_position_buckets % 2:
            fail(
                "value_invalid",
                RequestRef("score_model.num_relative_position_buckets", str(self.num_relative_position_buckets)),
                expected="even integer >= 4",
            )
        if self.hidden_size % self.num_attention_heads:
            fail(
                "value_invalid",
                RequestRef("score_model.num_attention_heads", str(self.num_attention_heads)),
                hidden_size=self.hidden_size,
            )
        if not 0.0 <= self.dropout <= 1.0:
            fail(
                "value_invalid",
                RequestRef("score_model.dropout", str(self.dropout)),
                expected="[0, 1]",
            )


class BioEmuSo3SdeConfig(Config):
    r"""
    Configure the variance-exploding SO(3) corruption process.

    Attributes:
        min_time: Lower integration-time bound.
        num_noise_levels: Number of tabulated marginal noise standard deviations.
        num_angle_bins: Number of tabulated rotation-angle grid points.
        angle_grid_exponent: Power used to concentrate angle samples near zero.
        max_fourier_degree: Truncation degree of the IGSO(3) Fourier expansion.
        min_noise_std: Geometric-schedule noise standard deviation at time zero.
        max_noise_std: Geometric-schedule noise standard deviation at time one.
        tolerance: Numerical stability offset used by IGSO(3) expansion limits, density
            derivatives, interpolation, and score normalization.
        cache_dir: Lookup-table cache directory (default ``~/sampling_so3_cache``), or
            ``None`` to compute tables in memory.
        overwrite_cache: Whether existing cache files are replaced.
    """

    min_time: float = 0.001
    num_noise_levels: int = 1000
    num_angle_bins: int = 2000
    angle_grid_exponent: int = 3
    max_fourier_degree: int = 2000
    min_noise_std: float = 0.02
    max_noise_std: float = 2.33
    tolerance: float = 1e-7
    cache_dir: str | None = "~/sampling_so3_cache"
    overwrite_cache: bool = False

    def validate(self) -> None:
        super().validate()
        if not 0.0 < self.min_time < 1.0:
            fail(
                "value_invalid",
                RequestRef("sdes.node_orientations.min_time", str(self.min_time)),
                expected="(0, 1)",
            )
        for name in ("num_noise_levels", "num_angle_bins", "angle_grid_exponent", "max_fourier_degree"):
            if getattr(self, name) < 1:
                fail(
                    "value_invalid",
                    RequestRef(f"sdes.node_orientations.{name}", str(getattr(self, name))),
                    expected=">= 1",
                )
        if self.min_noise_std <= 0.0 or self.max_noise_std <= self.min_noise_std:
            fail(
                "value_invalid",
                RequestRef("sdes.node_orientations.min_noise_std", str(self.min_noise_std)),
                max_noise_std=self.max_noise_std,
            )
        if self.tolerance <= 0.0:
            fail(
                "value_invalid",
                RequestRef("sdes.node_orientations.tolerance", str(self.tolerance)),
                expected="> 0",
            )


class BioEmuPositionSdeConfig(Config):
    r"""
    Configure the cosine variance-preserving SDE on Cartesian positions.

    Attributes:
        cosine_offset: Small offset of the cosine noise schedule.
    """

    cosine_offset: float = 0.008

    def validate(self) -> None:
        super().validate()
        if self.cosine_offset < 0.0:
            fail(
                "value_invalid",
                RequestRef("sdes.pos.cosine_offset", str(self.cosine_offset)),
                expected=">= 0",
            )


class BioEmuSdeConfig(Config):
    r"""
    Configure the joint SO(3) rotation and Euclidean-position corruption process.

    Attributes:
        node_orientations: SO(3) rotation corruption-process configuration.
        pos: Cosine variance-preserving position corruption-process configuration.
    """

    node_orientations: BioEmuSo3SdeConfig = BioEmuSo3SdeConfig()
    pos: BioEmuPositionSdeConfig = BioEmuPositionSdeConfig()

    def validate(self) -> None:
        super().validate()
        self.node_orientations.validate()
        self.pos.validate()


class BioEmuDpmConfig(Config):
    r"""
    Configure the unsteered second-order DPM-Solver sampler.

    Attributes:
        min_time: Lower integration-time bound.
        max_time: Upper integration-time bound.
        num_steps: Number of reverse steps.
        noise_scale: Inter-step noise weight.
    """

    min_time: float = 0.001
    max_time: float = 0.99
    num_steps: int = 50
    noise_scale: float = 0.0

    def validate(self) -> None:
        super().validate()
        if not 0.0 <= self.min_time < self.max_time < 1.0:
            fail(
                "value_invalid",
                RequestRef("denoiser.dpm", f"min_time={self.min_time}, max_time={self.max_time}"),
                expected="0 <= min_time < max_time < 1",
            )
        if self.num_steps < 2:
            fail(
                "value_invalid",
                RequestRef("denoiser.dpm.num_steps", str(self.num_steps)),
                expected=">= 2",
            )
        if self.noise_scale < 0.0:
            fail("value_invalid", RequestRef("denoiser.dpm.noise_scale", str(self.noise_scale)), expected=">= 0")


class BioEmuHeunConfig(Config):
    r"""
    Configure the stochastic Heun denoiser.

    Attributes:
        min_time: Lower integration-time bound.
        max_time: Upper integration-time bound.
        num_steps: Number of reverse steps.
        noise_scale: Inter-step noise weight.
    """

    min_time: float = 0.001
    max_time: float = 0.99
    num_steps: int = 100
    noise_scale: float = 0.5

    def validate(self) -> None:
        super().validate()
        if not 0.0 <= self.min_time < self.max_time <= 1.0:
            fail(
                "value_invalid",
                RequestRef("denoiser.heun", f"min_time={self.min_time}, max_time={self.max_time}"),
                expected="0 <= min_time < max_time <= 1",
            )
        if self.num_steps < 2:
            fail(
                "value_invalid",
                RequestRef("denoiser.heun.num_steps", str(self.num_steps)),
                expected=">= 2",
            )
        if self.noise_scale < 0.0:
            fail("value_invalid", RequestRef("denoiser.heun.noise_scale", str(self.noise_scale)), expected=">= 0")


class BioEmuDenoiserConfig(Config):
    r"""
    Select a sampler and its numerical parameters.

    Attributes:
        sampler: ``"dpm"`` or ``"heun"``.
        dpm: DPM-Solver parameters.
        heun: Heun-denoiser parameters.
    """

    sampler: str = "dpm"
    dpm: BioEmuDpmConfig = BioEmuDpmConfig()
    heun: BioEmuHeunConfig = BioEmuHeunConfig()

    def validate(self) -> None:
        super().validate()
        if self.sampler not in ("dpm", "heun"):
            fail(
                "value_invalid",
                RequestRef("denoiser.sampler", str(self.sampler)),
                expected=("dpm", "heun"),
            )
        self.dpm.validate()
        self.heun.validate()


class BioEmuEmbeddingConfig(Config):
    r"""
    Configure the external sequence-to-feature encoder used in front of the score network.

    The score network consumes two Evoformer-compatible tensors: single-residue features
    with shape ``(L, single_dim)`` and pair features with shape ``(L, L, pair_dim)``
    (``single_dim=384`` and ``pair_dim=128`` by default). These architecture-specific
    non-token channels are validated, cast to the model device/dtype, and masked/projected for
    unavailable residues without remapping onto the canonical token vocabulary. OFoldX keeps
    embedding generation outside the score model so
    that a caller can use precomputed AlphaFold/ColabFold embeddings, an explicit callable
    adapter around an ESM or AlphaFold encoder, or a deterministic offline encoder.

    Attributes:
        encoder_kind: ``"precomputed"``, ``"deterministic"``, or ``"callable"``.
        single_dim: Width of single-residue embeddings (384 for BioEmu).
        pair_dim: Width of pair embeddings (128 for BioEmu).
        cache_dir: Optional directory containing ``<sha256(sequence)>_single.npy`` and pair caches.
        deterministic_seed: Seed of the deterministic offline encoder.
    """

    encoder_kind: str = "precomputed"
    single_dim: int = 384
    pair_dim: int = 128
    cache_dir: str | None = "~/.bioemu_embeds_cache"
    deterministic_seed: int = 0

    def validate(self) -> None:
        super().validate()
        if self.encoder_kind not in ("precomputed", "deterministic", "callable"):
            fail(
                "value_invalid",
                RequestRef("embedding.encoder_kind", str(self.encoder_kind)),
                expected=("precomputed", "deterministic", "callable"),
            )
        for name in ("single_dim", "pair_dim"):
            if getattr(self, name) < 1:
                fail(
                    "value_invalid",
                    RequestRef(f"embedding.{name}", str(getattr(self, name))),
                    expected=">= 1",
                )


class BioEmuSamplingConfig(Config):
    r"""
    Configure ensemble batching and optional trajectory recording.

    Attributes:
        reference_batch_size: Batch size used for a sequence of ``reference_length`` residues.
        reference_length: Reference sequence length for the quadratic batch-size scaling.
        filter_samples: Whether postprocessing drops samples failing physical validity checks
            (default ``True``, matching upstream).
        return_trajectory: Whether sampling retains reverse-diffusion snapshots by default.
        trajectory_stride: Stride used when retaining trajectory snapshots.
    """

    reference_batch_size: int = 10
    reference_length: int = 100
    filter_samples: bool = True
    return_trajectory: bool = False
    trajectory_stride: int = 1

    def batch_size(self, maximum_length: int, num_samples: int) -> int:
        r"""
        Return the quadratic sample chunk size for a batch and requested sample count.

        Args:
            maximum_length: Maximum residue length of the dense or ragged input batch.
            num_samples: Number of requested samples per input protein.

        Returns:
            Configured chunk size capped by ``num_samples``.
        """
        resolved_length = max(1, int(maximum_length))
        scaled = int(self.reference_batch_size * (self.reference_length / resolved_length) ** 2)
        return min(num_samples, max(1, scaled))

    def validate(self) -> None:
        super().validate()
        if self.reference_batch_size < 1:
            fail(
                "value_invalid",
                RequestRef("sampling.reference_batch_size", str(self.reference_batch_size)),
                expected=">= 1",
            )
        if self.reference_length < 1:
            fail(
                "value_invalid",
                RequestRef("sampling.reference_length", str(self.reference_length)),
                expected=">= 1",
            )
        if self.trajectory_stride < 1:
            fail(
                "value_invalid",
                RequestRef("sampling.trajectory_stride", str(self.trajectory_stride)),
                expected=">= 1",
            )


class BioEmuConfig(Config):
    r"""
    Complete configuration of [`BioEmuModel`][ofoldx.models.bioemu.BioEmuModel].

    Attributes:
        score_model: Conditional score-network geometry from
            [`BioEmuScoreModelConfig`][ofoldx.models.bioemu.BioEmuScoreModelConfig].
        sdes: SO(3) and cosine-position corruption processes from
            [`BioEmuSdeConfig`][ofoldx.models.bioemu.BioEmuSdeConfig],
            [`BioEmuSo3SdeConfig`][ofoldx.models.bioemu.BioEmuSo3SdeConfig], and
            [`BioEmuPositionSdeConfig`][ofoldx.models.bioemu.BioEmuPositionSdeConfig].
        denoiser: Default reverse sampler and step schedule from
            [`BioEmuDenoiserConfig`][ofoldx.models.bioemu.BioEmuDenoiserConfig],
            [`BioEmuDpmConfig`][ofoldx.models.bioemu.BioEmuDpmConfig], and
            [`BioEmuHeunConfig`][ofoldx.models.bioemu.BioEmuHeunConfig].
        embedding: Sequence-embedding encoder configuration from
            [`BioEmuEmbeddingConfig`][ofoldx.models.bioemu.BioEmuEmbeddingConfig].
        sampling: Ensemble batching and trajectory options from
            [`BioEmuSamplingConfig`][ofoldx.models.bioemu.BioEmuSamplingConfig].

    Examples:
        >>> config = BioEmuConfig({"score_model": {"num_blocks": 1, "hidden_size": 8, "num_attention_heads": 2}})
        >>> config.score_model.num_blocks
        1
    """

    score_model: BioEmuScoreModelConfig = BioEmuScoreModelConfig()
    sdes: BioEmuSdeConfig = BioEmuSdeConfig()
    denoiser: BioEmuDenoiserConfig = BioEmuDenoiserConfig()
    embedding: BioEmuEmbeddingConfig = BioEmuEmbeddingConfig()
    sampling: BioEmuSamplingConfig = BioEmuSamplingConfig()

    def validate(self) -> None:
        super().validate()
        self.score_model.validate()
        self.sdes.validate()
        self.denoiser.validate()
        self.embedding.validate()
        self.sampling.validate()


class BioEmuProcessorConfig(Config):
    r"""
    Configure BioEmu sequence validation, canonical residue-type token labels, and embedding preparation.

    Attributes:
        embedding: Embedding source and width configuration.
        max_sequence_length: Optional maximum accepted protein residue count.
        allow_nonstandard_residues: Whether non-standard protein residue tokens accepted by the
            canonical token vocabulary are permitted. Non-standard residues, including ``X``, use
            the upstream ALA geometry fallback during backbone reconstruction and are recorded as
            read-as-unknown in the ``encoding_loss`` provenance record.
    """

    embedding: BioEmuEmbeddingConfig = BioEmuEmbeddingConfig()
    max_sequence_length: int | None = None
    allow_nonstandard_residues: bool = True

    def validate(self) -> None:
        super().validate()
        self.embedding.validate()
        if self.max_sequence_length is not None and self.max_sequence_length < 1:
            fail(
                "value_invalid",
                RequestRef("max_sequence_length", str(self.max_sequence_length)),
                expected=">= 1",
            )
