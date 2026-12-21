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

r"""Configuration for BioEmu2."""

from __future__ import annotations

from types import MappingProxyType

from chanfig import Config

from ...data.tokenization import TOKENS
from ...errors import RequestRef, fail

#: Upstream BioEmu2 experimental-method conditioning categories and their IDs.
BIOEMU2_METHOD_TYPES: MappingProxyType[str, int] = MappingProxyType(
    {
        "x-ray diffraction": 0,
        "electron microscopy": 1,
        "solution nmr": 2,
        "solid-state nmr": 3,
        "neutron diffraction": 3,
        "electron crystallography": 3,
        "fiber diffraction": 3,
        "powder diffraction": 3,
        "infrared spectroscopy": 3,
        "fluorescence transfer": 3,
        "epr": 3,
        "theoretical model": 3,
        "solution scattering": 3,
        "other": 3,
        "md": 4,
        "afdb": 5,
        "afdb-openfold": 6,
        "non-md": 7,
        "future2": 8,
        "future3": 9,
        "future4": 10,
        "future5": 11,
        "future6": 12,
        "future7": 13,
        "future8": 14,
        "future9": 15,
        "future10": 16,
    }
)


class BioEmu2SequenceEmbedderConfig(Config):
    r"""
    Configure the BioEmu2 PairMixer sequence embedder.

    Attributes:
        single_size: Single-token representation width.
        pair_size: Pair-token representation width.
        msa_size: MSA representation width.
        num_msa_blocks: Number of PairMixer MSA blocks.
        msa_dropout: Axis-wise MSA dropout probability.
        z_dropout: Axis-wise pair dropout probability in the MSA stack.
        num_blocks: Number of PairMixer pair blocks.
        dropout: Axis-wise pair dropout probability in the PairMixer stack.
        use_contact_conditioning: Add the learned contact-conditioning pair bias.
        use_method_conditioning: Add method conditioning to the single representation.
        embed_method_into_pairs: Also add method conditioning to the pair representation.
        use_paired_feature: Append the MSA-paired flag to the MSA input features.
        use_unconditional_branch: Create the lightweight unconditional sequence branch used by
            classifier-free guidance.
    """

    single_size: int = 384
    pair_size: int = 256
    msa_size: int = 128
    num_msa_blocks: int = 4
    msa_dropout: float = 0.15
    z_dropout: float = 0.0
    num_blocks: int = 48
    dropout: float = 0.0
    use_contact_conditioning: bool = True
    use_method_conditioning: bool = True
    embed_method_into_pairs: bool = True
    use_paired_feature: bool = True
    use_unconditional_branch: bool = True


class BioEmu2EdmConfig(Config):
    r"""
    Configure the BioEmu2 EDM noise schedule.

    Attributes:
        sigma_min: Lowest positive noise level before multiplying by ``sigma_data``.
        sigma_max: Highest noise level before multiplying by ``sigma_data``.
        sigma_data: Standard deviation of the data distribution, in angstroms.
    """

    sigma_min: float = 0.0004
    sigma_max: float = 160.0
    sigma_data: float = 16.0


class BioEmu2SamplerConfig(Config):
    r"""
    Configure the BioEmu2 Heun EDM reverse-diffusion sampler.

    Attributes:
        num_sampling_steps: Number of reverse-diffusion steps.
        rho: Exponent controlling the spacing of the EDM noise schedule.
        noise_scale: Scale of the stochastic churn noise added at each step.
        gamma_0: Karras churn factor used above ``gamma_min``.
        gamma_min: Noise level above which churn is applied.
        align_reverse_diffusion: Rigidly align noisy coordinates to the denoised prediction
            before each Heun update.
        step_scale_equilibrium: Step-size multiplier used for equilibrium sampling.
        step_scale_structure: Step-size multiplier used for structure prediction.
    """

    num_sampling_steps: int = 200
    rho: float = 7.0
    noise_scale: float = 1.0
    gamma_0: float = 0.8
    gamma_min: float = 1.0
    align_reverse_diffusion: bool = True
    step_scale_equilibrium: float = 1.0
    step_scale_structure: float = 1.5


class BioEmu2SamplingConfig(Config):
    r"""
    Configure BioEmu2 sampling defaults.

    Attributes:
        mode: Default sampling mode: ``"equilibrium"`` or ``"structure"``.
    """

    mode: str = "equilibrium"


class BioEmu2Config(Config):
    r"""
    Configure the [`BioEmu2Model`][ofoldx.models.bioemu2.BioEmu2Model] graph.

    Canonical token axes always use the 72 classes of
    [`TOKENS`][ofoldx.data.tokenization.TOKENS]. ``num_token_types`` and
    ``num_msa_tokens`` are derived as ``len(TOKENS)`` and ``input_size`` is derived as
    ``single_size + len(TOKENS) + len(TOKENS) + 1 + num_pocket_classes``.

    Attributes:
        sequence_embedder: PairMixer sequence embedder configuration.
        atom_size: Atom single representation width.
        atom_pair_size: Atom pair representation width.
        single_size: Token single representation width.
        pair_size: Token pair representation width.
        num_pocket_classes: Number of pocket one-hot categories.
        diffusion_single_size: Internal single representation width of the diffusion layers; ``None`` uses
            ``single_size``.
        diffusion_pair_size: Internal pair representation width of the diffusion layers; ``None`` uses
            ``pair_size``.
        num_query_atoms: Atoms per local query window.
        num_key_atoms: Atoms per local key window.
        num_atom_attention_heads: Number of heads in atom-level attention.
        num_atom_encoder_blocks: Number of atom-attention encoder blocks in the input embedder.
        num_atom_encoder_attention_heads: Number of heads in the input embedder atom encoder.
        max_atoms: Optional maximum atom count.
        fourier_embedding_size: Width of the Fourier time embedding.
        num_diffusion_blocks: Number of dual-stream diffusion blocks.
        num_token_attention_heads: Number of heads in token-level attention.
        num_conditioning_transitions: Number of transitions in each diffusion conditioner.
        use_lns: Whether diffusion blocks apply LayerNorm Scaling.
        num_distogram_bins: Number of distogram output bins.
        edm_schedule: EDM noise schedule configuration.
        use_dynamics_conditioning: Enable companion-frame dynamics conditioning for propagation.
        downscale_condition_contrib: Gate the conditioning-frame contribution by a learned
            monotonically decreasing function of the lag time.
        num_dt_timescales: Number of log-spaced timescales in lag-time embeddings.
        max_relative_residue: Largest unclipped residue or token offset.
        max_relative_chain: Largest unclipped symmetry-copy offset.
        num_recycles: Number of sequence-trunk recycling passes used at inference.
        sampler: Reverse-diffusion sampler configuration.
        sampling: Sampling default configuration.
    """

    sequence_embedder: BioEmu2SequenceEmbedderConfig = BioEmu2SequenceEmbedderConfig()
    atom_size: int = 128
    atom_pair_size: int = 16
    single_size: int = 384
    pair_size: int = 256
    num_pocket_classes: int = 4
    diffusion_single_size: int | None = 768
    diffusion_pair_size: int | None = None
    num_query_atoms: int = 32
    num_key_atoms: int = 128
    num_atom_attention_heads: int = 4
    num_atom_encoder_blocks: int = 3
    num_atom_encoder_attention_heads: int = 4
    max_atoms: int | None = None
    fourier_embedding_size: int = 256
    num_diffusion_blocks: int = 16
    num_token_attention_heads: int = 16
    num_conditioning_transitions: int = 2
    use_lns: bool = False
    num_distogram_bins: int = 64
    edm_schedule: BioEmu2EdmConfig = BioEmu2EdmConfig()
    use_dynamics_conditioning: bool = True
    downscale_condition_contrib: bool = True
    num_dt_timescales: int = 32
    max_relative_residue: int = 32
    max_relative_chain: int = 2
    num_recycles: int = 3
    sampler: BioEmu2SamplerConfig = BioEmu2SamplerConfig()
    sampling: BioEmu2SamplingConfig = BioEmu2SamplingConfig()

    def validate(self) -> None:
        super().validate()
        for name in (
            "atom_size",
            "atom_pair_size",
            "single_size",
            "pair_size",
            "num_pocket_classes",
            "num_query_atoms",
            "num_key_atoms",
            "num_atom_attention_heads",
            "num_atom_encoder_attention_heads",
            "fourier_embedding_size",
            "num_diffusion_blocks",
            "num_token_attention_heads",
            "num_distogram_bins",
            "num_dt_timescales",
            "max_relative_residue",
            "max_relative_chain",
            "num_recycles",
        ):
            value = getattr(self, name)
            if value < 1:
                fail("value_invalid", RequestRef(name, str(value)), minimum=1)
        for name in ("num_atom_encoder_blocks", "num_conditioning_transitions"):
            value = getattr(self, name)
            if value < 0:
                fail("value_invalid", RequestRef(name, str(value)), minimum=0)
        if self.max_atoms is not None and self.max_atoms < 1:
            fail("value_invalid", RequestRef("max_atoms", str(self.max_atoms)), minimum=1)
        diffusion_single = self.single_size if self.diffusion_single_size is None else self.diffusion_single_size
        diffusion_pair = self.pair_size if self.diffusion_pair_size is None else self.diffusion_pair_size
        if diffusion_single < 1 or diffusion_single % self.num_token_attention_heads:
            fail(
                "value_invalid",
                RequestRef("diffusion_single_size", str(diffusion_single)),
                num_token_attention_heads=self.num_token_attention_heads,
            )
        if diffusion_pair < 1 or diffusion_pair % self.num_token_attention_heads:
            fail(
                "value_invalid",
                RequestRef("diffusion_pair_size", str(diffusion_pair)),
                num_token_attention_heads=self.num_token_attention_heads,
            )
        if self.atom_size % self.num_atom_attention_heads:
            fail(
                "value_invalid",
                RequestRef("atom_size", str(self.atom_size)),
                num_atom_attention_heads=self.num_atom_attention_heads,
            )
        if self.atom_size % self.num_atom_encoder_attention_heads:
            fail(
                "value_invalid",
                RequestRef("atom_size", str(self.atom_size)),
                num_atom_encoder_attention_heads=self.num_atom_encoder_attention_heads,
            )
        sequence = self.sequence_embedder
        for name in (
            "single_size",
            "pair_size",
            "msa_size",
            "num_msa_blocks",
            "num_blocks",
        ):
            value = getattr(sequence, name)
            if value < 1:
                fail("value_invalid", RequestRef(f"sequence_embedder.{name}", str(value)), minimum=1)
        if not 0.0 <= sequence.msa_dropout < 1.0:
            fail("value_invalid", RequestRef("sequence_embedder.msa_dropout", str(sequence.msa_dropout)))
        if not 0.0 <= sequence.z_dropout < 1.0:
            fail("value_invalid", RequestRef("sequence_embedder.z_dropout", str(sequence.z_dropout)))
        if not 0.0 <= sequence.dropout < 1.0:
            fail("value_invalid", RequestRef("sequence_embedder.dropout", str(sequence.dropout)))
        edm = self.edm_schedule
        if not (0.0 < edm.sigma_min < edm.sigma_max) or not edm.sigma_data > 0:
            fail("value_invalid", RequestRef("edm_schedule", str(edm)))
        sampler = self.sampler
        if sampler.num_sampling_steps < 2:
            fail("value_invalid", RequestRef("sampler.num_sampling_steps", str(sampler.num_sampling_steps)), minimum=2)
        if not sampler.rho > 0:
            fail("value_invalid", RequestRef("sampler.rho", str(sampler.rho)))
        if self.sampling.mode not in {"equilibrium", "structure"}:
            fail(
                "value_invalid",
                RequestRef("sampling.mode", repr(self.sampling.mode)),
                expected=("equilibrium", "structure"),
            )

    @property
    def num_token_types(self) -> int:
        r"""Number of canonical token classes along the token-type one-hot axis."""
        return len(TOKENS)

    @property
    def num_msa_tokens(self) -> int:
        r"""Number of canonical token classes along the MSA one-hot axis."""
        return len(TOKENS)

    @property
    def num_method_types(self) -> int:
        r"""Number of experimental-method conditioning categories."""
        return len(set(BIOEMU2_METHOD_TYPES.values()))

    @property
    def input_size(self) -> int:
        r"""Width of the input embedder output on the canonical token axis."""
        return self.single_size + len(TOKENS) + len(TOKENS) + 1 + self.num_pocket_classes

    @property
    def token_feature_size(self) -> int:
        r"""Width of the token-dependent feature suffix normalized by the single conditioner."""
        return 2 * len(TOKENS) + 1 + self.num_pocket_classes

    @property
    def relative_position_size(self) -> int:
        r"""Width of the residue, token, entity, and chain relative-position features."""
        residue_size = 2 * (self.max_relative_residue + 1)
        chain_size = 2 * (self.max_relative_chain + 1)
        return 2 * residue_size + 1 + chain_size


class BioEmu2ProcessorConfig(Config):
    r"""
    Configure BioEmu2 input preparation.

    Attributes:
        max_msa_depth: Maximum number of MSA rows, including the query.
        num_query_atoms: Atom query-window size used to pad the atom axis.
        num_pocket_classes: Number of pocket one-hot categories in token features.
        seed: Seed used to embed missing reference conformers.
        mode: Default sampling mode used for method conditioning.
    """

    max_msa_depth: int = 4092
    num_query_atoms: int = 32
    num_pocket_classes: int = 4
    seed: int = 1016
    mode: str = "equilibrium"
