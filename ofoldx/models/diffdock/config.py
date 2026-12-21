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

r"""
Configuration for DiffDock-L.

Residue identity features use the canonical ``ofoldx.data.tokenization.TOKENS`` vocabulary.
Atom, ligand, and receptor geometry feature layouts expose their categorical category widths;
the released categorical vocabularies remain fixed internal architecture tables.
"""

from __future__ import annotations

from chanfig import Config

from ...data.tokenization import TOKENS
from ...errors import RequestRef, fail
from ..config import EsmEncoderConfig

_CANONICAL_LIGAND_CATEGORICAL_SIZES = (119, 4, 12, 12, 8, 10, 6, 6, 2, 8, 2, 2, 2, 2, 2, 2)
_CANONICAL_RECEPTOR_RESIDUE_CATEGORICAL_SIZES = (len(TOKENS),)
_CANONICAL_RECEPTOR_ATOM_CATEGORICAL_SIZES = (len(TOKENS), 119, 23, 38)
_NOISE_EMBEDDING_TYPES = ("sinusoidal", "fourier")
_TIME_SCHEDULES = ("expbeta", "linear")


def _validate_positive_int(name: str, value: int, minimum: int = 1) -> None:
    if int(value) < minimum:
        fail("value_invalid", RequestRef(name, str(value)), minimum=minimum)


def _validate_positive_float(name: str, value: float, *, allow_zero: bool = False) -> None:
    if allow_zero:
        if float(value) < 0.0:
            fail("value_invalid", RequestRef(name, str(value)), minimum=0.0)
    elif float(value) <= 0.0:
        fail("value_invalid", RequestRef(name, str(value)), minimum=0.0)


def _validate_dropout(name: str, value: float) -> None:
    if not 0.0 <= float(value) <= 1.0:
        fail("value_invalid", RequestRef(name, str(value)), minimum=0.0, maximum=1.0)


def _validate_sigma_pair(
    prefix: str,
    minimum: float,
    maximum: float,
) -> None:
    _validate_positive_float(f"{prefix}_min", minimum)
    _validate_positive_float(f"{prefix}_max", maximum)
    if float(minimum) > float(maximum):
        fail(
            "value_invalid",
            RequestRef(f"{prefix}_min", str(minimum)),
            maximum=maximum,
        )


def _validate_residue_features(residue_feature_size: int, use_amino_acid_identities: bool) -> None:
    if int(residue_feature_size) < 0:
        fail(
            "value_invalid",
            RequestRef("residue_feature_size", str(residue_feature_size)),
            minimum=0,
        )
    if not bool(use_amino_acid_identities) and int(residue_feature_size) > 0:
        fail(
            "value_invalid",
            RequestRef("use_amino_acid_identities", "False"),
            reason="residue embeddings require amino-acid identity features",
        )


def _validate_geometry(
    *,
    ligand_max_radius: float,
    receptor_max_radius: float,
    max_cross_distance: float,
    max_center_distance: float | None = None,
    receptor_crop_distance: float | None = None,
) -> None:
    _validate_positive_float("ligand_max_radius", ligand_max_radius)
    _validate_positive_float("receptor_max_radius", receptor_max_radius)
    _validate_positive_float("max_cross_distance", max_cross_distance)
    if max_center_distance is not None:
        _validate_positive_float("max_center_distance", max_center_distance)
    if receptor_crop_distance is not None:
        _validate_positive_float("receptor_crop_distance", receptor_crop_distance)


class DiffDockAtomFeaturesConfig(Config):
    r"""
    Configure the DiffDock-L categorical atom feature widths.

    The released categorical vocabularies are fixed internal architecture tables. This configuration
    exposes their category widths so model projections and checkpoints describe the feature layout
    directly without leaking upstream vocabulary lists into public configuration.

    Attributes:
        ligand_categorical_sizes: Embedding sizes for the 16-column ligand atom feature table.
        ligand_scalar_size: Scalar ligand atom feature width.
        receptor_residue_categorical_sizes: Embedding sizes for the receptor residue token feature.
        receptor_residue_scalar_size: Scalar receptor residue feature width.
        receptor_atom_categorical_sizes: Embedding sizes for the four-column all-atom receptor table.
        receptor_atom_scalar_size: Scalar all-atom receptor feature width.

    Examples:
        >>> DiffDockAtomFeaturesConfig().ligand_feature_size
        16
    """

    ligand_categorical_sizes: tuple[int, ...] = _CANONICAL_LIGAND_CATEGORICAL_SIZES
    ligand_scalar_size: int = 0
    receptor_residue_categorical_sizes: tuple[int, ...] = _CANONICAL_RECEPTOR_RESIDUE_CATEGORICAL_SIZES
    receptor_residue_scalar_size: int = 0
    receptor_atom_categorical_sizes: tuple[int, ...] = _CANONICAL_RECEPTOR_ATOM_CATEGORICAL_SIZES
    receptor_atom_scalar_size: int = 0

    @property
    def ligand_feature_dims(self) -> tuple[list[int], int]:
        r"""Categorical embedding sizes and scalar width for ligand atom features."""
        return [int(size) for size in self.ligand_categorical_sizes], int(self.ligand_scalar_size)

    @property
    def receptor_residue_feature_dims(self) -> tuple[list[int], int]:
        r"""Categorical embedding sizes and scalar width for receptor residue features."""
        return [int(size) for size in self.receptor_residue_categorical_sizes], int(self.receptor_residue_scalar_size)

    @property
    def receptor_atom_feature_dims(self) -> tuple[list[int], int]:
        r"""Categorical embedding sizes and scalar width for all-atom receptor features."""
        return [int(size) for size in self.receptor_atom_categorical_sizes], int(self.receptor_atom_scalar_size)

    @property
    def ligand_feature_size(self) -> int:
        r"""Number of columns in the ligand atom feature table."""
        return len(self.ligand_categorical_sizes) + int(self.ligand_scalar_size)

    @property
    def receptor_residue_feature_size(self) -> int:
        r"""Number of columns in the receptor residue feature table."""
        return len(self.receptor_residue_categorical_sizes) + int(self.receptor_residue_scalar_size)

    @property
    def receptor_atom_feature_size(self) -> int:
        r"""Number of columns in the all-atom receptor feature table."""
        return len(self.receptor_atom_categorical_sizes) + int(self.receptor_atom_scalar_size)

    def validate(self) -> None:
        super().validate()
        for name, minimum in (
            ("ligand_categorical_sizes", _CANONICAL_LIGAND_CATEGORICAL_SIZES),
            ("receptor_residue_categorical_sizes", _CANONICAL_RECEPTOR_RESIDUE_CATEGORICAL_SIZES),
            ("receptor_atom_categorical_sizes", _CANONICAL_RECEPTOR_ATOM_CATEGORICAL_SIZES),
        ):
            actual = tuple(int(value) for value in getattr(self, name))
            if len(actual) != len(minimum) or any(value < int(required) for value, required in zip(actual, minimum)):
                fail(
                    "model_capacity",
                    RequestRef(name, str(actual)),
                    minimum=tuple(int(value) for value in minimum),
                )
        for name in ("ligand_scalar_size", "receptor_residue_scalar_size", "receptor_atom_scalar_size"):
            if int(getattr(self, name)) != 0:
                fail("model_capacity", RequestRef(name, str(getattr(self, name))), supported=(0,))


class DiffDockScoreConfig(Config):
    r"""
    Configure the DiffDock-L coarse-grained score module.

    Attributes:
        atom_features: Ligand and receptor atom feature width configuration.
        in_lig_edge_features: Width of ligand bond edge features fed to the edge encoder.
        residue_feature_size: Width of caller-supplied residue features; zero disables residue embeddings.
        hidden_size: Scalar node-feature width.
        vector_channels: Vector node-feature multiplicity.
        num_layers: Number of equivariant convolution layers.
        num_embedding_layers: Number of receptor and ligand pre-embedding layers.
        max_spherical_harmonics_degree: Maximum spherical-harmonic degree.
        noise_embedding_size: Width of the diffusion-time embedding.
        distance_embedding_size: Gaussian radial-basis width for ligand and receptor distances.
        cross_distance_embedding_size: Gaussian radial-basis width for receptor-ligand distances.
        max_cross_distance: Maximum receptor-ligand edge distance in angstroms.
        ligand_max_radius: Maximum ligand edge radius in angstroms.
        receptor_max_radius: Maximum receptor edge radius in angstroms.
        max_center_distance: Maximum distance to the ligand center in angstroms.
        translation_sigma_min: Minimum translation noise level.
        translation_sigma_max: Maximum translation noise level.
        rotation_sigma_min: Minimum rotation noise level.
        rotation_sigma_max: Maximum rotation noise level.
        torsion_sigma_min: Minimum torsion noise level.
        torsion_sigma_max: Maximum torsion noise level.
        use_second_order_representations: Whether second-order equivariant representations are used.
        reduce_pseudoscalar_channels: Whether pseudoscalar channels are reduced.
        separate_edge_convolutions: Whether edge types use separate convolution weights.
        dynamic_cross_distance: Whether the receptor-ligand cutoff grows with translation noise.
        predict_torsions: Whether torsion scores are predicted.
        odd_parity_only: Whether only odd-parity output channels are used.
        smooth_edge_weights: Whether cosine-smoothed radial edge weights are applied.
        scale_by_noise_level: Whether scores are scaled by the noise level.
        separate_noise_schedules: Whether translation, rotation, and torsion use separate time channels.
        asynchronous_noise_schedule: Whether a single asynchronous time channel is used.
        tensor_product_weight_layers: Number of tensor-product weight MLP layers.
        dropout: Dropout probability.
        batch_norm: Whether equivariant batch normalization is used.
        center_uses_destination_features: Whether center edges read ligand-node features from the destination side.
        receptor_crop_distance: Receptor crop radius in angstroms; ``None`` disables cropping.
        use_amino_acid_identities: Whether receptor identity features are used.
        noise_embedding_type: Diffusion-time embedding kind.
        noise_embedding_scale: Diffusion-time embedding frequency scale.
        predict_sidechain: Whether side-chain predictions are produced.
        depthwise_convolutions: Whether depthwise tensor-product convolutions are used.

    Examples:
        >>> DiffDockScoreConfig(hidden_size=16).hidden_size
        16
    """

    atom_features: DiffDockAtomFeaturesConfig = DiffDockAtomFeaturesConfig()
    in_lig_edge_features: int = 4
    residue_feature_size: int = 1280
    hidden_size: int = 48
    vector_channels: int = 10
    num_layers: int = 11
    num_embedding_layers: int = 3
    max_spherical_harmonics_degree: int = 2
    noise_embedding_size: int = 64
    distance_embedding_size: int = 64
    cross_distance_embedding_size: int = 64
    max_cross_distance: float = 80.0
    ligand_max_radius: float = 5.0
    receptor_max_radius: float = 30.0
    max_center_distance: float = 30.0
    translation_sigma_min: float = 0.1
    translation_sigma_max: float = 19.0
    rotation_sigma_min: float = 0.03
    rotation_sigma_max: float = 1.55
    torsion_sigma_min: float = 0.0314
    torsion_sigma_max: float = 3.14
    use_second_order_representations: bool = False
    reduce_pseudoscalar_channels: bool = True
    separate_edge_convolutions: bool = True
    dynamic_cross_distance: bool = True
    predict_torsions: bool = True
    odd_parity_only: bool = False
    smooth_edge_weights: bool = False
    scale_by_noise_level: bool = True
    separate_noise_schedules: bool = False
    asynchronous_noise_schedule: bool = False
    tensor_product_weight_layers: int = 2
    dropout: float = 0.1
    batch_norm: bool = True
    center_uses_destination_features: bool = True
    receptor_crop_distance: float | None = 20.0
    use_amino_acid_identities: bool = True
    noise_embedding_type: str = "sinusoidal"
    noise_embedding_scale: float = 1000.0
    predict_sidechain: bool = False
    depthwise_convolutions: bool = False

    def validate(self) -> None:
        super().validate()
        _validate_residue_features(self.residue_feature_size, self.use_amino_acid_identities)
        self.atom_features.validate()
        for name in (
            "hidden_size",
            "vector_channels",
            "num_layers",
            "noise_embedding_size",
            "distance_embedding_size",
            "cross_distance_embedding_size",
            "tensor_product_weight_layers",
            "in_lig_edge_features",
        ):
            _validate_positive_int(name, getattr(self, name))
        if int(self.max_spherical_harmonics_degree) < 0:
            fail(
                "value_invalid",
                RequestRef("max_spherical_harmonics_degree", str(self.max_spherical_harmonics_degree)),
                minimum=0,
            )
        if int(self.num_embedding_layers) < 0:
            fail(
                "value_invalid",
                RequestRef("num_embedding_layers", str(self.num_embedding_layers)),
                minimum=0,
            )
        _validate_geometry(
            ligand_max_radius=self.ligand_max_radius,
            receptor_max_radius=self.receptor_max_radius,
            max_cross_distance=self.max_cross_distance,
            max_center_distance=self.max_center_distance,
            receptor_crop_distance=self.receptor_crop_distance,
        )
        _validate_sigma_pair("translation_sigma", self.translation_sigma_min, self.translation_sigma_max)
        _validate_sigma_pair("rotation_sigma", self.rotation_sigma_min, self.rotation_sigma_max)
        _validate_sigma_pair("torsion_sigma", self.torsion_sigma_min, self.torsion_sigma_max)
        _validate_dropout("dropout", self.dropout)
        _validate_positive_float("noise_embedding_scale", self.noise_embedding_scale)
        if self.noise_embedding_type not in _NOISE_EMBEDDING_TYPES:
            fail(
                "value_invalid",
                RequestRef("noise_embedding_type", str(self.noise_embedding_type)),
                allowed=_NOISE_EMBEDDING_TYPES,
            )


class DiffDockConfidenceConfig(Config):
    r"""
    Configure the DiffDock-L all-atom confidence module.

    Attributes:
        atom_features: Ligand and receptor atom feature width configuration.
        in_lig_edge_features: Width of ligand bond edge features fed to the edge encoder.
        residue_feature_size: Width of caller-supplied residue features; zero disables residue embeddings.
        hidden_size: Scalar node-feature width.
        vector_channels: Vector node-feature multiplicity.
        num_layers: Number of equivariant convolution layers.
        max_spherical_harmonics_degree: Maximum spherical-harmonic degree.
        noise_embedding_size: Width of the diffusion-time embedding.
        distance_embedding_size: Gaussian radial-basis width for ligand and receptor distances.
        cross_distance_embedding_size: Gaussian radial-basis width for receptor-ligand distances.
        max_cross_distance: Maximum receptor-ligand edge distance in angstroms.
        ligand_max_radius: Maximum ligand edge radius in angstroms.
        receptor_max_radius: Maximum receptor edge radius in angstroms.
        translation_sigma_min: Minimum translation noise level.
        translation_sigma_max: Maximum translation noise level.
        rotation_sigma_min: Minimum rotation noise level.
        rotation_sigma_max: Maximum rotation noise level.
        torsion_sigma_min: Minimum torsion noise level.
        torsion_sigma_max: Maximum torsion noise level.
        use_second_order_representations: Whether second-order equivariant representations are used.
        reduce_pseudoscalar_channels: Whether pseudoscalar channels are reduced.
        dynamic_cross_distance: Whether the receptor-ligand cutoff grows with translation noise.
        smooth_edge_weights: Whether cosine-smoothed radial edge weights are applied.
        separate_noise_schedules: Whether translation, rotation, and torsion use separate time channels.
        asynchronous_noise_schedule: Whether a single asynchronous time channel is used.
        dropout: Dropout probability.
        batch_norm: Whether equivariant batch normalization is used.
        confidence_head_dropout: Confidence-head dropout probability.
        confidence_head_batch_norm: Whether confidence-head batch normalization is used.
        affinity_prediction: Whether an affinity output column is added.
        parallel_affinity_samples: Number of parallel affinity samples.
        affinity_aggregators: Space-separated affinity aggregation names.
        num_confidence_outputs: Number of confidence output columns.
        receptor_crop_distance: Receptor crop radius in angstroms; ``None`` disables confidence cropping.
        use_amino_acid_identities: Whether receptor identity features are used.
        noise_embedding_type: Diffusion-time embedding kind.
        noise_embedding_scale: Diffusion-time embedding frequency scale.

    Examples:
        >>> DiffDockConfidenceConfig(num_confidence_outputs=3).num_confidence_outputs
        3
    """

    atom_features: DiffDockAtomFeaturesConfig = DiffDockAtomFeaturesConfig()
    in_lig_edge_features: int = 4
    residue_feature_size: int = 1280
    hidden_size: int = 24
    vector_channels: int = 6
    num_layers: int = 5
    max_spherical_harmonics_degree: int = 2
    noise_embedding_size: int = 32
    distance_embedding_size: int = 32
    cross_distance_embedding_size: int = 32
    max_cross_distance: float = 80.0
    ligand_max_radius: float = 5.0
    receptor_max_radius: float = 30.0
    translation_sigma_min: float = 0.1
    translation_sigma_max: float = 34.0
    rotation_sigma_min: float = 0.03
    rotation_sigma_max: float = 1.55
    torsion_sigma_min: float = 0.0314
    torsion_sigma_max: float = 3.14
    use_second_order_representations: bool = False
    reduce_pseudoscalar_channels: bool = False
    dynamic_cross_distance: bool = True
    smooth_edge_weights: bool = False
    separate_noise_schedules: bool = False
    asynchronous_noise_schedule: bool = False
    dropout: float = 0.0
    batch_norm: bool = True
    confidence_head_dropout: float = 0.0
    confidence_head_batch_norm: bool = True
    affinity_prediction: bool = False
    parallel_affinity_samples: int = 1
    affinity_aggregators: str = "mean max min std"
    num_confidence_outputs: int = 2
    receptor_crop_distance: float | None = None
    use_amino_acid_identities: bool = True
    noise_embedding_type: str = "sinusoidal"
    noise_embedding_scale: float = 10000.0

    def validate(self) -> None:
        super().validate()
        _validate_residue_features(self.residue_feature_size, self.use_amino_acid_identities)
        self.atom_features.validate()
        for name in (
            "hidden_size",
            "vector_channels",
            "num_layers",
            "noise_embedding_size",
            "distance_embedding_size",
            "cross_distance_embedding_size",
            "parallel_affinity_samples",
            "num_confidence_outputs",
            "in_lig_edge_features",
        ):
            _validate_positive_int(name, getattr(self, name))
        if int(self.max_spherical_harmonics_degree) < 0:
            fail(
                "value_invalid",
                RequestRef("max_spherical_harmonics_degree", str(self.max_spherical_harmonics_degree)),
                minimum=0,
            )
        _validate_geometry(
            ligand_max_radius=self.ligand_max_radius,
            receptor_max_radius=self.receptor_max_radius,
            max_cross_distance=self.max_cross_distance,
            receptor_crop_distance=self.receptor_crop_distance,
        )
        _validate_sigma_pair("translation_sigma", self.translation_sigma_min, self.translation_sigma_max)
        _validate_sigma_pair("rotation_sigma", self.rotation_sigma_min, self.rotation_sigma_max)
        _validate_sigma_pair("torsion_sigma", self.torsion_sigma_min, self.torsion_sigma_max)
        _validate_dropout("dropout", self.dropout)
        _validate_dropout("confidence_head_dropout", self.confidence_head_dropout)
        _validate_positive_float("noise_embedding_scale", self.noise_embedding_scale)
        if self.noise_embedding_type not in _NOISE_EMBEDDING_TYPES:
            fail(
                "value_invalid",
                RequestRef("noise_embedding_type", str(self.noise_embedding_type)),
                allowed=_NOISE_EMBEDDING_TYPES,
            )
        for aggregator in str(self.affinity_aggregators).split():
            if aggregator not in ("mean", "max", "min", "std"):
                fail(
                    "value_invalid",
                    RequestRef("affinity_aggregators", str(self.affinity_aggregators)),
                    allowed=("mean", "max", "min", "std"),
                )
        if int(self.parallel_affinity_samples) > 1 and not bool(self.affinity_prediction):
            fail(
                "value_invalid",
                RequestRef("parallel_affinity_samples", str(self.parallel_affinity_samples)),
                reason="parallel affinity samples require affinity_prediction",
            )
        if int(self.parallel_affinity_samples) > 1 and not str(self.affinity_aggregators).split():
            fail(
                "value_invalid",
                RequestRef("affinity_aggregators", str(self.affinity_aggregators)),
                reason="parallel affinity samples require at least one aggregator",
            )


class DiffDockInferenceConfig(Config):
    r"""
    Configure DiffDock-L reverse-diffusion sampling defaults.

    Attributes:
        num_samples: Default number of sampled ligand poses per complex.
        num_sampling_steps: Number of inference time-schedule entries.
        num_actual_steps: Number of reverse-diffusion transitions actually executed.
        final_step_noise: Whether the final transition injects noise.
        time_schedule: Inference time-schedule name.
        schedule_alpha: Beta-distribution alpha for the ``expbeta`` schedule.
        schedule_beta: Beta-distribution beta for the ``expbeta`` schedule.
        initial_noise_std_proportion: Initial ligand translation noise scale.
        translation_temperature: Translation temperature scale.
        rotation_temperature: Rotation temperature scale.
        torsion_temperature: Torsion temperature scale.
        translation_damping: Translation damping scale.
        rotation_damping: Rotation damping scale.
        torsion_damping: Torsion damping scale.
        translation_data_scale: Translation data-scale interpolation weight.
        rotation_data_scale: Rotation data-scale interpolation weight.
        torsion_data_scale: Torsion data-scale interpolation weight.
        deterministic: Whether reverse diffusion is deterministic.
        ode: Whether to integrate the probability-flow ODE.
        batch_size: Number of poses evaluated per denoiser mini-batch.

    Examples:
        >>> DiffDockInferenceConfig(num_sampling_steps=5, num_actual_steps=4).num_actual_steps
        4
    """

    num_samples: int = 10
    num_sampling_steps: int = 20
    num_actual_steps: int = 19
    final_step_noise: bool = False
    time_schedule: str = "expbeta"
    schedule_alpha: float = 1.0
    schedule_beta: float = 1.0
    initial_noise_std_proportion: float = 1.4601642460337794
    translation_temperature: float = 1.170050527854316
    rotation_temperature: float = 2.06391612594481
    torsion_temperature: float = 7.044261621607846
    translation_damping: float = 0.727287304570729
    rotation_damping: float = 0.9022615585677628
    torsion_damping: float = 0.5946212391366862
    translation_data_scale: float = 0.9299802531572672
    rotation_data_scale: float = 0.7464326999906034
    torsion_data_scale: float = 0.6943254174849822
    deterministic: bool = False
    ode: bool = False
    batch_size: int = 10

    def validate(self) -> None:
        super().validate()
        for name in ("num_samples", "num_sampling_steps", "batch_size"):
            _validate_positive_int(name, getattr(self, name))
        if self.num_actual_steps is not None and (
            int(self.num_actual_steps) < 1 or int(self.num_actual_steps) > int(self.num_sampling_steps)
        ):
            fail(
                "value_invalid",
                RequestRef("num_actual_steps", str(self.num_actual_steps)),
                minimum=1,
                maximum=int(self.num_sampling_steps),
            )
        if self.time_schedule not in _TIME_SCHEDULES:
            fail(
                "value_invalid",
                RequestRef("time_schedule", str(self.time_schedule)),
                allowed=_TIME_SCHEDULES,
            )
        _validate_positive_float("schedule_alpha", self.schedule_alpha)
        _validate_positive_float("schedule_beta", self.schedule_beta)
        _validate_positive_float("initial_noise_std_proportion", self.initial_noise_std_proportion, allow_zero=True)
        for name in (
            "translation_temperature",
            "rotation_temperature",
            "torsion_temperature",
            "translation_damping",
            "rotation_damping",
            "torsion_damping",
        ):
            _validate_positive_float(name, getattr(self, name), allow_zero=True)
        for name in ("translation_data_scale", "rotation_data_scale", "torsion_data_scale"):
            value = float(getattr(self, name))
            if not 0.0 <= value <= 1.0:
                fail("value_invalid", RequestRef(name, str(value)), minimum=0.0, maximum=1.0)


class DiffDockProcessorConfig(Config):
    r"""
    Configure DiffDock-L input preparation.

    Attributes:
        atom_features: Ligand and receptor atom feature width configuration.
        receptor_radius: Receptor residue neighbour cutoff in angstroms.
        receptor_max_neighbors: Maximum receptor residue neighbours.
        ligand_max_radius: Maximum ligand edge radius in angstroms.
        remove_hydrogens: Whether hydrogens are stripped from ligands.
        receptor_atom_radius: All-atom receptor neighbour cutoff in angstroms.
        receptor_atom_max_neighbors: Maximum all-atom receptor neighbours.
        use_knn_graph: Whether neighbour graphs use only k-nearest neighbours.
        residue_feature_size: Residue embedding width for the score graph.
        confidence_residue_feature_size: Residue embedding width for the confidence graph.
        seed: Seed used for deterministic reference coordinate preparation.

    Examples:
        >>> DiffDockProcessorConfig(seed=7).seed
        7
    """

    atom_features: DiffDockAtomFeaturesConfig = DiffDockAtomFeaturesConfig()
    receptor_radius: float = 15.0
    receptor_max_neighbors: int = 24
    ligand_max_radius: float = 5.0
    remove_hydrogens: bool = True
    receptor_atom_radius: float = 5.0
    receptor_atom_max_neighbors: int = 8
    use_knn_graph: bool = False
    residue_feature_size: int = 1280
    confidence_residue_feature_size: int = 1280
    seed: int = 1016

    def validate(self) -> None:
        super().validate()
        self.atom_features.validate()
        _validate_positive_float("receptor_radius", self.receptor_radius)
        _validate_positive_float("ligand_max_radius", self.ligand_max_radius)
        _validate_positive_float("receptor_atom_radius", self.receptor_atom_radius)
        _validate_positive_int("receptor_max_neighbors", self.receptor_max_neighbors)
        _validate_positive_int("receptor_atom_max_neighbors", self.receptor_atom_max_neighbors)
        if int(self.residue_feature_size) < 0:
            fail(
                "value_invalid",
                RequestRef("residue_feature_size", str(self.residue_feature_size)),
                minimum=0,
            )
        if int(self.confidence_residue_feature_size) < 0:
            fail(
                "value_invalid",
                RequestRef("confidence_residue_feature_size", str(self.confidence_residue_feature_size)),
                minimum=0,
            )
        if int(self.seed) < 0:
            fail("value_invalid", RequestRef("seed", str(self.seed)), minimum=0)


class DiffDockEsmConfig(EsmEncoderConfig):
    r"""Configure the frozen ESM-2 t33/650M receptor encoder."""

    hidden_size: int = 1280
    num_layers: int = 33
    num_attention_heads: int = 20
    intermediate_size: int = 5120


class DiffDockConfig(Config):
    r"""
    Configure a complete DiffDock-L docking model.

    Attributes:
        score: Coarse-grained score-module configuration.
        confidence: All-atom confidence-module configuration.
        inference: Reverse-diffusion sampling configuration.
        processor: Input-preparation configuration.
        esm: Optional frozen ESM-2 receptor encoder.

    Examples:
        >>> DiffDockConfig().processor.use_knn_graph
        False
    """

    score: DiffDockScoreConfig = DiffDockScoreConfig()
    confidence: DiffDockConfidenceConfig = DiffDockConfidenceConfig()
    inference: DiffDockInferenceConfig = DiffDockInferenceConfig()
    processor: DiffDockProcessorConfig = DiffDockProcessorConfig()
    esm: DiffDockEsmConfig | None = None

    def validate(self) -> None:
        for name, config_cls in (
            ("score", DiffDockScoreConfig),
            ("confidence", DiffDockConfidenceConfig),
            ("inference", DiffDockInferenceConfig),
            ("processor", DiffDockProcessorConfig),
        ):
            value = getattr(self, name)
            if not isinstance(value, config_cls):
                raw = value.to_dict() if hasattr(value, "to_dict") else dict(value)
                value = config_cls(**raw)
                setattr(self, name, value)
            value.validate()
        super().validate()
