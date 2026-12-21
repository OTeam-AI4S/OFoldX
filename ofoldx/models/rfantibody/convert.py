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

r"""Checkpoint conversion for RFantibody."""

from __future__ import annotations

import pickle
import re
from collections.abc import Mapping, Sequence
from os import PathLike
from pathlib import Path
from typing import cast

import numpy as np
import torch
from accelerate import init_empty_weights
from torch import Tensor

from ...data.tokenization import TOKENS
from ...errors import SourceRef, fail
from ..convert import (
    ConvertConfig,
    canonical_word_embeddings,
    save_repository,
)
from ..proteinmpnn import translate_proteinmpnn_state
from .config import RfAntibodyConfig
from .model import IGSO3_SCHEDULE_FIELDS, RfAntibodyModel
from .pipeline import RfAntibodyPipeline
from .processor import RfAntibodyProcessor

_TRANSLATION_SCHEDULE = "linear"


_ROTATION_DIFFUSER = "igso3"


#: Released RF2 and RFdiffusion protein token order (twenty amino acids plus unknown).
_SOURCE_PROTEIN_TOKENS = (*"ARNDCQEGHILKMFPSTWYV", "X")


#: Released RF2 and RFdiffusion residue token order including the masked class.
_SOURCE_TOKENS = (*_SOURCE_PROTEIN_TOKENS, "<mask>")


_DENOISER_RENAMES = {
    "n_extra_block": "num_extra_blocks",
    "n_main_block": "num_main_blocks",
    "n_ref_block": "num_refinement_blocks",
    "d_msa": "msa_size",
    "d_msa_full": "full_msa_size",
    "d_pair": "pair_size",
    "d_templ": "template_size",
    "n_head_msa": "num_msa_attention_heads",
    "n_head_pair": "num_pair_attention_heads",
    "n_head_templ": "num_template_attention_heads",
    "d_hidden": "hidden_size",
    "d_hidden_templ": "template_hidden_size",
    "p_drop": "dropout",
    "freeze_track_motif": "freeze_track_motif",
    "SE3_param_full": "trunk_se3",
    "SE3_param_topk": "refinement_se3",
}


_SE3_RENAMES = {
    "num_layers": "num_blocks",
    "num_channels": "hidden_size",
    "n_heads": "num_attention_heads",
    "div": "channel_reduction_factor",
    "l0_in_features": "input_scalar_size",
    "l0_out_features": "output_scalar_size",
    "l1_in_features": "input_vector_size",
    "l1_out_features": "output_vector_size",
    "num_edge_features": "edge_size",
}


_DIFFUSER_RENAMES = {
    "T": "num_timesteps",
    "aa_decode_steps": "amino_acid_decode_steps",
    "b_0": "beta_initial",
    "b_T": "beta_final",
    "crd_scale": "coordinate_scale",
    "so3_schedule_type": "rotation_schedule_type",
    "min_b": "min_rotation_beta",
    "max_b": "max_rotation_beta",
    "min_sigma": "min_rotation_sigma",
    "max_sigma": "max_rotation_sigma",
}


_PREPROCESS_RENAMES = {
    "sidechain_input": "sidechain_input",
    "motif_sidechain_input": "motif_sidechain_input",
    "sequence_decode": "sequence_decode",
    "d_t1d": "template_single_feature_size",
    "d_t2d": "template_pair_feature_size",
    "str_self_cond": "structure_self_conditioning",
    "selfcondition_msaprev": "selfcondition_msaprev",
    "seq_self_cond": "seq_self_cond",
    "predict_previous": "predict_previous",
    "prob_self_cond": "self_conditioning_probability",
    "new_self_cond": "new_self_cond",
    "provide_ss": "provide_ss",
    "provide_disulphides": "provide_disulphides",
    "selfcondition_pairprev": "selfcondition_pairprev",
    "selfcondition_stateprev": "selfcondition_stateprev",
    "hotspot_dim": "hotspot_dim",
    "use_selfcond_emb": "use_selfcond_emb",
    "softmax_T": "softmax_t",
}


_ANTIBODY_RENAMES = {
    "T_scheme": "t_scheme",
    "no_bugfix_t1d_mask": "no_bugfix_template_single_mask",
    "mask_target_sidechains": "mask_target_sidechains",
    "mask_ab_sidechains": "mask_ab_sidechains",
    "provide_framework": "provide_framework",
    "target_pdb": "target_pdb",
    "framework_pdb": "framework_pdb",
    "design_loops": "default_design_loops",
    "hotspot_termination_threshold": "hotspot_termination_threshold",
    "hotspot_termination_failures_permitted": "hotspot_failures_permitted",
    "correct_selfcond": "correct_selfcond",
    "terminate_bad_targeting": "terminate_bad_targeting",
}


_DENOISER_ROOT_RENAMES = {
    "latent_emb": "msa_embeddings",
    "full_emb": "extra_msa_embeddings",
    "templ_emb": "template_embedder",
    "recycle": "recycling_embeddings",
    "simulator": "trunk",
    "c6d_pred": "pairwise_geometry_head",
    "aa_pred": "masked_token_head",
    "lddt_pred": "predicted_lddt_head",
    "exp_pred": "experimentally_resolved_head",
}


_DENOISER_STRUCTURE_RENAMES = (
    ("msa_embeddings.pos.emb.", "msa_embeddings.relative_position_embedding.embedding."),
    ("msa_embeddings.emb_state.", "msa_embeddings.state_embedding."),
    ("msa_embeddings.emb_right.", "msa_embeddings.pair_right_embedding."),
    ("msa_embeddings.emb_left.", "msa_embeddings.pair_left_embedding."),
    ("msa_embeddings.emb_q.", "msa_embeddings.query_embedding."),
    ("msa_embeddings.emb.", "msa_embeddings.msa_projection."),
    ("extra_msa_embeddings.emb_q.", "extra_msa_embeddings.query_embedding."),
    ("extra_msa_embeddings.emb.", "extra_msa_embeddings.msa_projection."),
    ("template_embedder.templ_stack.block.", "template_embedder.template_pair_stack.blocks."),
    ("template_embedder.templ_stack.", "template_embedder.template_pair_stack."),
    ("template_embedder.emb_t1d.", "template_embedder.single_feed_forward.input_projection."),
    ("template_embedder.proj_t1d.", "template_embedder.single_feed_forward.output_projection."),
    ("template_embedder.attn_tor.", "template_embedder.state_attention."),
    ("template_embedder.attn.", "template_embedder.pair_attention."),
    ("template_embedder.emb.", "template_embedder.pair_projection."),
    ("recycling_embeddings.proj_dist.", "recycling_embeddings.pair_projection."),
    ("trunk.proj_state2.", "trunk.state_output_projection."),
    ("trunk.proj_state.", "trunk.state_input_projection."),
    ("trunk.extra_block.", "trunk.extra_blocks."),
    ("trunk.main_block.", "trunk.main_blocks."),
    ("trunk.str_refiner.", "trunk.refinement_update."),
    ("pairwise_geometry_head.proj_asymm.", "pairwise_geometry_head.asymmetric_projection."),
    ("pairwise_geometry_head.proj_symm.", "pairwise_geometry_head.symmetric_projection."),
    ("masked_token_head.proj.", "masked_token_head.projection."),
    ("predicted_lddt_head.proj.", "predicted_lddt_head.projection."),
    ("experimentally_resolved_head.proj.", "experimentally_resolved_head.projection."),
    (".msa2msa.", ".msa_block."),
    (".msa2pair.", ".outer_product_mean."),
    (".pair2pair.", ".pair_block."),
    (".str2str.", ".structure_update."),
    (".sc_predictor.", ".torsion_head."),
    (".se3.se3.", ".se3_transformer."),
)


_DENOISER_LEAF_RENAMES = (
    (".template_pair_stack.norm.", ".template_pair_norm."),
    (".norm_msa.", ".msa_norm."),
    (".norm_pair.", ".pair_norm."),
    (".norm_state.", ".state_norm."),
    (".norm_bias.", ".bias_norm."),
    (".proj_pair.", ".pair_projection."),
    (".proj_state.", ".state_projection."),
    (".emb_rbf.", ".radial_feed_forward.input_projection."),
    (".proj_rbf.", ".radial_feed_forward.output_projection."),
    (".row_attn.", ".row_attention."),
    (".col_attn.", ".column_attention."),
    (".msa_block.column_attention.msa_norm.", ".msa_block.column_attention.query_norm."),
    (".seq_weight.", ".sequence_weighting."),
    (".ff.", ".transition."),
    (".transition.norm.", ".transition.input_norm."),
    (".transition.linear1.", ".transition.feed_forward.input_projection."),
    (".transition.linear2.", ".transition.feed_forward.output_projection."),
    (".outer_product_mean.norm.", ".outer_product_mean.msa_norm."),
    (".outer_product_mean.proj_left.", ".outer_product_mean.left_projection."),
    (".outer_product_mean.proj_right.", ".outer_product_mean.right_projection."),
    (".outer_product_mean.proj_out.", ".outer_product_mean.output_projection."),
    (".structure_update.embed_x.", ".structure_update.node_projection."),
    (".structure_update.norm_node.", ".structure_update.node_norm."),
    (".structure_update.embed_e1.", ".structure_update.pair_projection."),
    (".structure_update.norm_edge1.", ".structure_update.pair_edge_norm."),
    (".structure_update.embed_e2.", ".structure_update.geometry_projection."),
    (".structure_update.norm_edge2.", ".structure_update.geometry_norm."),
    (".refinement_update.embed_x.", ".refinement_update.node_projection."),
    (".refinement_update.norm_node.", ".refinement_update.node_norm."),
    (".refinement_update.embed_e1.", ".refinement_update.pair_projection."),
    (".refinement_update.norm_edge1.", ".refinement_update.pair_edge_norm."),
    (".refinement_update.embed_e2.", ".refinement_update.geometry_projection."),
    (".refinement_update.norm_edge2.", ".refinement_update.geometry_norm."),
    (".torsion_head.norm_s0.", ".torsion_head.msa_norm."),
    (".torsion_head.linear_s0.", ".torsion_head.msa_projection."),
    (".torsion_head.norm_si.", ".torsion_head.state_norm."),
    (".torsion_head.linear_si.", ".torsion_head.state_projection."),
    (".torsion_head.linear_1.", ".torsion_head.blocks.0.feed_forward.input_projection."),
    (".torsion_head.linear_2.", ".torsion_head.blocks.0.feed_forward.output_projection."),
    (".torsion_head.linear_3.", ".torsion_head.blocks.1.feed_forward.input_projection."),
    (".torsion_head.linear_4.", ".torsion_head.blocks.1.feed_forward.output_projection."),
    (".torsion_head.linear_out.", ".torsion_head.output_projection."),
    (".to_key_value.", ".key_value_projection."),
    (".to_query.", ".query_projection."),
    (".to_key.", ".key_projection."),
    (".to_q.", ".query_projection."),
    (".to_k.", ".key_projection."),
    (".to_v.", ".value_projection."),
    (".to_b.", ".bias_projection."),
    (".to_g.", ".gate_projection."),
    (".to_out.", ".output_projection."),
    (".project.", ".output_projection."),
    (".state_attention.query_projection.", ".state_attention.projection.query_projection."),
    (".state_attention.key_projection.", ".state_attention.projection.key_projection."),
    (".state_attention.value_projection.", ".state_attention.projection.value_projection."),
    (".state_attention.output_projection.", ".state_attention.projection.output_projection."),
    (".pair_attention.query_projection.", ".pair_attention.projection.query_projection."),
    (".pair_attention.key_projection.", ".pair_attention.projection.key_projection."),
    (".pair_attention.value_projection.", ".pair_attention.projection.value_projection."),
    (".pair_attention.output_projection.", ".pair_attention.projection.output_projection."),
    (".conv_in.", ".input_convolutions."),
    (".conv_out.", ".output_convolutions."),
    (".radial_func.", ".radial_profile."),
    (".net.0.", ".input_projection."),
    (".net.1.", ".input_norm."),
    (".net.3.", ".intermediate_projections.0."),
    (".net.4.", ".intermediate_norms.0."),
    (".net.6.", ".output_projection."),
    (".to_kernel_self.", ".self_interaction_weights."),
)


#: Checkpoint tensors whose rows are the released residue vocabulary.
_VOCABULARY_ROW_KEYS = (
    "denoiser.msa_embeddings.query_embedding.weight",
    "denoiser.msa_embeddings.pair_left_embedding.weight",
    "denoiser.msa_embeddings.pair_right_embedding.weight",
    "denoiser.msa_embeddings.state_embedding.weight",
    "denoiser.extra_msa_embeddings.query_embedding.weight",
)


#: RF2 checkpoint tensors whose rows are the released 22-class residue vocabulary.
_RF2_VOCABULARY_ROW_KEYS = (
    "rf2.msa_embeddings.query_embedding.weight",
    "rf2.msa_embeddings.pair_left_embedding.weight",
    "rf2.msa_embeddings.pair_right_embedding.weight",
    "rf2.msa_embeddings.state_embedding.weight",
    "rf2.extra_msa_embeddings.query_embedding.weight",
)


#: RF2 checkpoint masked-token output head rows are the released 21-class protein vocabulary.
_RF2_OUTPUT_HEAD_KEYS = ("rf2.masked_token_head.projection.weight", "rf2.masked_token_head.projection.bias")


_RF2_ROOT_RENAMES = {
    "latent_emb": "msa_embeddings",
    "full_emb": "extra_msa_embeddings",
    "templ_emb": "template_embedder",
    "recycle": "recycling_embeddings",
    "simulator": "trunk",
    "c6d_pred": "pairwise_geometry_head",
    "aa_pred": "masked_token_head",
    "lddt_pred": "predicted_lddt_head",
    "exp_pred": "experimentally_resolved_head",
    "pae_pred": "predicted_aligned_error_head",
    "bind_pred": "binder_head",
}


_RF2_STRUCTURE_RENAMES = (
    ("msa_embeddings.pos.emb.", "msa_embeddings.relative_position_embedding.embedding."),
    ("msa_embeddings.emb_state.", "msa_embeddings.state_embedding."),
    ("msa_embeddings.emb_right.", "msa_embeddings.pair_right_embedding."),
    ("msa_embeddings.emb_left.", "msa_embeddings.pair_left_embedding."),
    ("msa_embeddings.emb_q.", "msa_embeddings.query_embedding."),
    ("msa_embeddings.emb.", "msa_embeddings.msa_projection."),
    ("extra_msa_embeddings.emb_q.", "extra_msa_embeddings.query_embedding."),
    ("extra_msa_embeddings.emb.", "extra_msa_embeddings.msa_projection."),
    ("template_embedder.templ_stack.block.", "template_embedder.template_pair_stack.blocks."),
    ("template_embedder.templ_stack.proj_t1d.", "template_embedder.template_pair_stack.state_projection."),
    ("template_embedder.templ_stack.norm.", "template_embedder.template_pair_stack.template_pair_norm."),
    ("template_embedder.proj_t1d.", "template_embedder.torsion_projection."),
    ("template_embedder.attn_tor.", "template_embedder.state_attention."),
    ("template_embedder.attn.", "template_embedder.pair_attention."),
    ("template_embedder.emb.", "template_embedder.pair_projection."),
    ("recycling_embeddings.proj_dist.", "recycling_embeddings.pair_projection."),
    ("trunk.proj_state2.", "trunk.state_output_projection."),
    ("trunk.proj_state.", "trunk.state_input_projection."),
    ("trunk.extra_block.", "trunk.extra_blocks."),
    ("trunk.main_block.", "trunk.main_blocks."),
    ("trunk.str_refiner.", "trunk.refinement_update."),
    ("pairwise_geometry_head.proj_asymm.", "pairwise_geometry_head.asymmetric_projection."),
    ("pairwise_geometry_head.proj_symm.", "pairwise_geometry_head.symmetric_projection."),
    ("masked_token_head.proj.", "masked_token_head.projection."),
    ("predicted_aligned_error_head.proj.", "predicted_aligned_error_head.projection."),
    (".msa2msa.", ".msa_block."),
    (".msa2pair.", ".outer_product_mean."),
    (".pair2pair.", ".pair_block."),
    (".str2str.", ".structure_update."),
    (".sc_predictor.", ".torsion_head."),
    (".se3.se3.", ".se3_transformer."),
    (".tri_mul_out.", ".triangle_multiplication_outgoing."),
    (".tri_mul_in.", ".triangle_multiplication_incoming."),
    (".pos.emb.", ".sequence_separation.embedding."),
)


_RF2_LEAF_RENAMES = (
    (".norm_msa.", ".msa_norm."),
    (".norm_pair.", ".pair_norm."),
    (".norm_state.", ".state_norm."),
    (".norm_bias.", ".bias_norm."),
    (".outer_product_mean.norm.", ".outer_product_mean.msa_norm."),
    (".proj_state.", ".state_projection."),
    (".emb_rbf.", ".rbf_projection."),
    (".row_attn.", ".row_attention."),
    (".col_attn.", ".column_attention."),
    (".seq_weight.", ".sequence_weighting."),
    (".to_q.", ".query_projection."),
    (".to_k.", ".key_projection."),
    (".to_v.", ".value_projection."),
    (".to_b.", ".bias_projection."),
    (".to_g.", ".gate_projection."),
    (".to_out.", ".output_projection."),
    (".to_query.", ".query_projection."),
    (".to_key.", ".key_projection."),
    (".to_gate.", ".gate_projection."),
    (".proj_left.", ".left_projection."),
    (".proj_right.", ".right_projection."),
    (".proj_out.", ".output_projection."),
    (".left_proj.", ".left_projection."),
    (".right_proj.", ".right_projection."),
    (".left_gate.", ".left_gate_projection."),
    (".right_gate.", ".right_gate_projection."),
    (".gate.", ".gate_projection."),
    (".triangle_multiplication_outgoing.norm.", ".triangle_multiplication_outgoing.input_norm."),
    (".triangle_multiplication_incoming.norm.", ".triangle_multiplication_incoming.input_norm."),
    (".norm_out.", ".output_norm."),
    (".out_proj.", ".output_projection."),
    (".ff.norm.", ".transition.input_norm."),
    (".ff.linear1.", ".transition.input_projection."),
    (".ff.linear2.", ".transition.output_projection."),
    (".embed_node1.", ".msa_node_projection."),
    (".embed_node2.", ".state_node_projection."),
    (".ff_node.", ".node_transition."),
    (".node_transition.norm.", ".node_transition.input_norm."),
    (".node_transition.linear1.", ".node_transition.input_projection."),
    (".node_transition.linear2.", ".node_transition.output_projection."),
    (".norm_node.", ".node_norm."),
    (".embed_edge1.", ".pair_edge_projection."),
    (".embed_edge2.", ".geometry_edge_projection."),
    (".ff_edge.", ".edge_transition."),
    (".edge_transition.norm.", ".edge_transition.input_norm."),
    (".edge_transition.linear1.", ".edge_transition.input_projection."),
    (".edge_transition.linear2.", ".edge_transition.output_projection."),
    (".norm_edge.", ".edge_norm."),
    (".torsion_head.norm_s0.", ".torsion_head.msa_norm."),
    (".torsion_head.norm_si.", ".torsion_head.state_norm."),
    (".torsion_head.linear_s0.", ".torsion_head.msa_projection."),
    (".torsion_head.linear_si.", ".torsion_head.state_projection."),
    (".torsion_head.linear_1.", ".torsion_head.first_projection."),
    (".torsion_head.linear_2.", ".torsion_head.first_output_projection."),
    (".torsion_head.linear_3.", ".torsion_head.second_projection."),
    (".torsion_head.linear_4.", ".torsion_head.second_output_projection."),
    (".torsion_head.linear_out.", ".torsion_head.output_projection."),
    (".predicted_lddt_head.norm.", ".predicted_lddt_head.input_norm."),
    (".predicted_lddt_head.linear_1.", ".predicted_lddt_head.input_projection."),
    (".predicted_lddt_head.linear_2.", ".predicted_lddt_head.hidden_projection."),
    (".predicted_lddt_head.proj.", ".predicted_lddt_head.projection."),
    (".experimentally_resolved_head.proj.", ".experimentally_resolved_head.projection."),
    (".binder_head.rbf2attn.", ".binder_head.radial_attention_projection."),
    (".binder_head.downsample.", ".binder_head.pair_projection."),
    (".to_key_value.", ".key_value_projection."),
    (".project.", ".output_projection."),
    (".conv_in.", ".input_convolutions."),
    (".conv_out.", ".output_convolutions."),
    (".radial_func.", ".radial_profile."),
    (".net.0.", ".input_projection."),
    (".net.1.", ".input_norm."),
    (".net.3.", ".intermediate_projections.0."),
    (".net.4.", ".intermediate_norms.0."),
    (".net.6.", ".output_projection."),
    (".to_kernel_self.", ".self_interaction_weights."),
)


class RfAntibodyConvertConfig(ConvertConfig):
    r"""
    Configuration for converting RFantibody checkpoints into OFoldX repositories.

    Attributes:
        schedule_source: Optional path to the IGSO(3) lookup table in ``.npz`` or ``.pkl`` format.
        rf2_checkpoint_path: Optional path to the released RF2 antibody-predictor checkpoint.
        mpnn_checkpoint_path: Optional path to the released ProteinMPNN checkpoint.
    """

    schedule_source: str | None = None
    rf2_checkpoint_path: str = ""
    mpnn_checkpoint_path: str = ""


def convert_rfantibody_checkpoint(
    checkpoint_path: str | PathLike[str],
    output_dir: str | PathLike[str],
    *,
    config: RfAntibodyConfig | None = None,
    rf2_checkpoint_path: str | PathLike[str] | None = None,
    mpnn_checkpoint_path: str | PathLike[str] | None = None,
    schedule_source: str | PathLike[str] | None = None,
    repo_id: str | None = None,
    push_to_hub: bool | None = None,
    token: str | None = None,
    private: bool = False,
) -> None:
    r"""
    Convert an RFantibody checkpoint set and write an OFoldX repository.

    Args:
        checkpoint_path: Path to the released antibody RFdiffusion checkpoint.
        output_dir: Path to the local output repository.
        config: Optional architecture override; defaults to the configuration stored in ``checkpoint_path``.
        rf2_checkpoint_path: Optional path to the released RF2 antibody-predictor checkpoint.
        mpnn_checkpoint_path: Optional path to the released ProteinMPNN checkpoint.
        schedule_source: Optional path to the IGSO(3) schedule in ``.npz`` or original ``.pkl`` format.
        repo_id: Optional Hub repository to upload after writing locally.
        push_to_hub: Whether to upload the saved repository to ``repo_id``.
        token: Optional Hugging Face token.
        private: Whether a newly created Hub repository is private.
    """
    model = convert_rfantibody_model(
        checkpoint_path,
        config=config,
        rf2_checkpoint_path=rf2_checkpoint_path,
        mpnn_checkpoint_path=mpnn_checkpoint_path,
        schedule_source=schedule_source,
    )
    save_repository(
        RfAntibodyPipeline(model=model, processor=RfAntibodyProcessor.from_model(model)),
        output_dir,
        repo_id=repo_id,
        push_to_hub=push_to_hub,
        token=token,
        private=private,
    )


def convert_rfantibody_model(
    checkpoint_path: str | PathLike[str],
    *,
    config: RfAntibodyConfig | None = None,
    rf2_checkpoint_path: str | PathLike[str] | None = None,
    mpnn_checkpoint_path: str | PathLike[str] | None = None,
    schedule_source: str | PathLike[str] | None = None,
    final_state: bool = False,
) -> RfAntibodyModel:
    r"""
    Convert an RFantibody checkpoint set and return the loaded composite model.

    Args:
        checkpoint_path: Path to the released antibody RFdiffusion checkpoint.
        config: Optional architecture override; defaults to the configuration stored in ``checkpoint_path``.
        rf2_checkpoint_path: Optional path to the released RF2 antibody-predictor checkpoint.
        mpnn_checkpoint_path: Optional path to the released ProteinMPNN checkpoint.
        schedule_source: Optional path to the IGSO(3) schedule in ``.npz`` or original ``.pkl`` format.
        final_state: Whether to load ``final_state_dict`` rather than ``model_state_dict`` from the
            RFdiffusion checkpoint.

    Returns:
        The converted model, strict-loaded when every component checkpoint is supplied.

    Notes:
        When ``schedule_source`` is supplied, the schedule is retained in persistent model buffers and saved with
        the model weights. Missing component checkpoints leave that component freshly initialized; supplying all
        three checkpoints validates every expected tensor strictly.
    """
    loaded = load_rfantibody_checkpoint(checkpoint_path)
    resolved_config = rfantibody_config_from_checkpoint(loaded) if config is None else _clone_config(config)
    diffusion_state = _rfantibody_diffusion_state(loaded, final_state=final_state)
    rf2_state = (
        None if rf2_checkpoint_path is None else _rfantibody_state_dict(load_rfantibody_checkpoint(rf2_checkpoint_path))
    )
    mpnn_checkpoint: Mapping[str, object] | None = (
        None if mpnn_checkpoint_path is None else load_rfantibody_checkpoint(mpnn_checkpoint_path)
    )
    mpnn_state = None if mpnn_checkpoint is None else _rfantibody_state_dict(mpnn_checkpoint)
    if rf2_state:
        _reconcile_rf2_config(resolved_config, rf2_state)
    if mpnn_checkpoint is not None and mpnn_state:
        _reconcile_mpnn_config(resolved_config, mpnn_checkpoint, mpnn_state)
    complete = rf2_state is not None and mpnn_state is not None
    if complete:
        with init_empty_weights(include_buffers=False):
            model = RfAntibodyModel(resolved_config)
    else:
        model = RfAntibodyModel(resolved_config)
    state = translate_rfantibody_state(
        model,
        cast(Mapping[str, Tensor], diffusion_state),
        rf2_reference_state=rf2_state,
        mpnn_reference_state=mpnn_state,
    )
    if schedule_source is not None:
        for name, array in rfantibody_schedule(schedule_source).items():
            state[f"igso3_{name}"] = torch.as_tensor(array)
        state["igso3_schedule_present"] = torch.tensor(True, dtype=torch.bool)
    result = model.load_state_dict(state, strict=complete, assign=True)
    if result.unexpected_keys:
        fail(
            "checkpoint_invalid",
            SourceRef("checkpoint", 0, item=result.unexpected_keys[0]),
            reason="unexpected RFantibody state keys",
        )
    if complete and (result.missing_keys or result.unexpected_keys):
        fail("checkpoint_invalid", SourceRef("checkpoint", 0), reason="incomplete RFantibody state")
    model.eval()
    return model


def _rfantibody_diffusion_state(
    checkpoint: Mapping[str, object],
    *,
    final_state: bool = False,
) -> Mapping[str, Tensor]:
    r"""
    Select the RFdiffusion weight mapping from a released checkpoint.

    Args:
        checkpoint: Loaded RFdiffusion checkpoint dictionary.
        final_state: Whether to select ``final_state_dict`` rather than ``model_state_dict``.

    Returns:
        The selected parameter mapping.
    """
    key = "final_state_dict" if final_state else "model_state_dict"
    if key not in checkpoint:
        alternative = "model_state_dict" if final_state else "final_state_dict"
        if alternative not in checkpoint:
            fail("checkpoint_invalid", SourceRef("checkpoint", 0, item=key))
        key = alternative
    return cast(Mapping[str, Tensor], checkpoint[key])


def _rfantibody_state_dict(checkpoint: Mapping[str, object]) -> Mapping[str, Tensor]:
    r"""Extract the parameter mapping from a checkpoint wrapper or accept a bare state mapping."""
    value = checkpoint.get("model_state_dict", checkpoint)
    if not isinstance(value, Mapping):
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item="model_state_dict"))
    state = cast(Mapping[str, Tensor], value)
    if state and not all(isinstance(tensor, Tensor) for tensor in state.values()):
        fail("checkpoint_invalid", SourceRef("checkpoint", 0, item="model_state_dict"))
    return state


def translate_rfantibody_state(
    model: RfAntibodyModel,
    reference_state: Mapping[str, Tensor],
    *,
    rf2_reference_state: Mapping[str, Tensor] | None = None,
    mpnn_reference_state: Mapping[str, Tensor] | None = None,
) -> dict[str, Tensor]:
    r"""
    Return a strict-loadable native composite state dict.

    RFdiffusion and RF2 residue axes are regenerated onto the 72 canonical classes, RF2 tensors are prefixed
    under ``rf2.``, and ProteinMPNN tensors are translated and canonicalized before being prefixed under ``mpnn.``.

    Args:
        model: Target composite model whose configuration sizes the residue planes.
        reference_state: RFdiffusion parameter mapping (checkpoint ``model_state_dict``) or an already
            translated composite mapping.
        rf2_reference_state: Optional RF2 parameter mapping from the released ``RF2_ab.pt`` checkpoint.
        mpnn_reference_state: Optional ProteinMPNN parameter mapping from the released checkpoint.
    """
    config = model.config
    translated: dict[str, Tensor] = {}
    diffusion_keys: list[str] = []
    for key, value in reference_state.items():
        if key.startswith(("rf2.", "mpnn.", "igso3_")):
            translated[key] = value
            continue
        if key.startswith("denoiser.") or key == "igso3_schedule_present":
            translated[key] = value
            diffusion_keys.append(key)
            continue
        target = convert__rfantibody_state_dict_key(key)
        translated[target] = value
        diffusion_keys.append(target)
    converted = translated
    already_canonical = any(
        key in reference_state and tuple(reference_state[key].shape[:1]) == (len(TOKENS),)
        for key in _VOCABULARY_ROW_KEYS
    )
    if not already_canonical:
        source_template_size = (
            config.preprocess.template_single_feature_size - len(TOKENS) + len(_SOURCE_PROTEIN_TOKENS)
        )
        _convert_vocabulary_axes(
            converted,
            source_template_single_feature_size=source_template_size,
            template_pair_feature_size=config.preprocess.template_pair_feature_size,
        )
    if rf2_reference_state is not None:
        converted.update(_translate_rfantibody_rf2_state(model, rf2_reference_state))
    if mpnn_reference_state is not None:
        converted.update(_translate_rfantibody_mpnn_state(model, mpnn_reference_state))
    for name, shape in IGSO3_SCHEDULE_FIELDS:
        key = f"igso3_{name}"
        if key not in converted:
            buffer = getattr(model, key)
            converted[key] = torch.zeros(shape, dtype=buffer.dtype) if buffer.is_meta else buffer.detach().clone()
    if "igso3_schedule_present" not in converted:
        present = model.igso3_schedule_present
        converted["igso3_schedule_present"] = (
            torch.tensor(False, dtype=torch.bool) if present.is_meta else present.detach().clone()
        )
    return converted


def _convert_rfantibody_rf2_state_dict_key(key: str) -> str:
    r"""
    Translate one upstream RF2 parameter name to the composite model's canonical ``rf2.`` namespace.

    The upstream module tree, projection abbreviations, and interleaved SE(3) layout are translated
    into the canonical RF2 module names before the ``rf2.`` namespace is applied.

    Args:
        key: Parameter or buffer key from the released RF2 checkpoint.

    Returns:
        Corresponding native composite state-dictionary key.
    """
    key = key.removeprefix("module.")
    if key.startswith("rf2."):
        key = key[3:]
    root, separator, remainder = key.partition(".")
    key = _RF2_ROOT_RENAMES.get(root, root) + separator + remainder
    for source, target in _RF2_STRUCTURE_RENAMES:
        key = key.replace(source, target)
    key = f"rf2.{_convert_rfantibody_se3_key(key)}"
    for source, target in _RF2_LEAF_RENAMES:
        key = key.replace(source, target)
    return key


def _translate_rfantibody_rf2_state(
    model: RfAntibodyModel,
    reference_state: Mapping[str, Tensor],
) -> dict[str, Tensor]:
    r"""
    Translate a released RF2 state dict into the composite canonical ``rf2.*`` namespace.

    Upstream module names are translated to canonical model names, and token embeddings, MSA
    feature blocks, template 1D feature columns, and the masked-token output head are regenerated
    from the released protein vocabulary onto the 72 canonical ``TOKENS`` classes.

    Args:
        model: Target composite model whose RF2 configuration sizes the residue planes.
        reference_state: RF2 parameter mapping from ``RF2_ab.pt``.

    Returns:
        State dict keyed by canonical ``rf2.*`` module names with canonical token axes.
    """
    rf2 = model.config.rf2
    translated = {_convert_rfantibody_rf2_state_dict_key(key): value for key, value in reference_state.items()}
    source_template_single_feature_size = rf2.template_single_feature_size - len(TOKENS) + len(_SOURCE_PROTEIN_TOKENS)
    _convert_rf2_vocabulary_axes(
        translated,
        source_template_single_feature_size=source_template_single_feature_size,
        template_pair_feature_size=rf2.template_pair_feature_size,
    )
    return translated


def _translate_rfantibody_mpnn_state(
    model: RfAntibodyModel,
    reference_state: Mapping[str, Tensor],
) -> dict[str, Tensor]:
    r"""
    Translate a released ProteinMPNN state dict into the composite ``mpnn.*`` namespace.

    Token embeddings and output bias are canonicalized onto the 72 OFoldX classes by the ProteinMPNN
    translator before the ``mpnn.`` prefix is applied.

    Args:
        model: Target composite model whose ``mpnn`` submodule sets the destination layout.
        reference_state: ProteinMPNN parameter mapping from the released checkpoint.

    Returns:
        State dict keyed by ``mpnn.*`` module names.
    """
    translated = translate_proteinmpnn_state(model.mpnn, reference_state)
    return {f"mpnn.{key}": value for key, value in translated.items()}


def _rfantibody_rf2_pair_attention_binder(reference_state: Mapping[str, Tensor]) -> bool | None:
    r"""Detect which binder head the released RF2 checkpoint stores."""
    if any(key.removeprefix("module.").removeprefix("rf2.") == "bind_pred.rbf2attn.weight" for key in reference_state):
        return True
    if any(key.removeprefix("module.").removeprefix("rf2.") == "bind_pred.classify.weight" for key in reference_state):
        return False
    return None


def _clone_config(config: RfAntibodyConfig) -> RfAntibodyConfig:
    r"""Copy a configuration so checkpoint reconciliation does not mutate the caller's object."""
    return RfAntibodyConfig(config.to_dict())


def _reconcile_rf2_config(config: RfAntibodyConfig, reference_state: Mapping[str, Tensor]) -> None:
    r"""Align the RF2 binder-head switch with the keys present in a supplied checkpoint."""
    detected = _rfantibody_rf2_pair_attention_binder(reference_state)
    if detected is not None:
        config.rf2.pair_attention_binder = detected


def _reconcile_mpnn_config(
    config: RfAntibodyConfig,
    checkpoint: Mapping[str, object],
    reference_state: Mapping[str, Tensor],
) -> None:
    r"""Align ProteinMPNN architecture fields with a supplied checkpoint."""
    if "W_s.weight" in reference_state:
        config.mpnn.hidden_size = int(reference_state["W_s.weight"].shape[1])
        config.mpnn.num_encoder_blocks = len(
            {int(key.split(".", 2)[1]) for key in reference_state if key.startswith("encoder_layers.")}
        )
        config.mpnn.num_decoder_blocks = len(
            {int(key.split(".", 2)[1]) for key in reference_state if key.startswith("decoder_layers.")}
        )
    if "num_edges" in checkpoint:
        config.mpnn.num_neighbors = int(cast(int, checkpoint["num_edges"]))
    edge_weight = reference_state.get("features.edge_embedding.weight")
    if edge_weight is not None:
        config.mpnn.ca_only = int(edge_weight.shape[1]) == 167
    if "noise_level" in checkpoint:
        config.mpnn.noise_level = float(cast(float, checkpoint["noise_level"]))


_ALLOWED_PICKLE_GLOBALS = frozenset(
    {
        ("_codecs", "encode"),
        ("builtins", "slice"),
        ("collections", "OrderedDict"),
        ("numpy", "dtype"),
        ("numpy", "ndarray"),
        ("numpy._core.multiarray", "_reconstruct"),
        ("numpy._core.multiarray", "scalar"),
        ("numpy._core.numeric", "_frombuffer"),
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy.core.multiarray", "scalar"),
        ("numpy.core.numeric", "_frombuffer"),
    }
)


class _NumpyScheduleUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> object:
        if (module, name) not in _ALLOWED_PICKLE_GLOBALS:
            raise pickle.UnpicklingError(f"disallowed global in RFdiffusion schedule pickle: {module}.{name}")
        return super().find_class(module, name)


def rfantibody_schedule(source: str | PathLike[str]) -> dict[str, np.ndarray]:
    r"""
    Load the released IGSO(3) lookup table from an original or safe converted source.

    Args:
        source: Path to a ``.pkl`` or ``.npz`` IGSO(3) lookup archive.

    Returns:
        Mapping of lookup array names to NumPy arrays.
    """
    path = Path(source).expanduser()
    if path.suffix == ".pkl":
        with path.open("rb") as handle:
            values = _NumpyScheduleUnpickler(handle).load()
        if not isinstance(values, Mapping):
            raise TypeError("RFdiffusion schedule pickle must decode to a mapping")
        return {str(name): np.asarray(array) for name, array in values.items()}
    with np.load(path, allow_pickle=False) as values:
        return {name: values[name] for name in values.files}


def load_rfantibody_checkpoint(
    checkpoint_path: str | PathLike[str],
    *,
    map_location: str | torch.device = "cpu",
) -> dict[str, object]:
    r"""
    Load one official checkpoint with PyTorch's restricted loader.

    Args:
        checkpoint_path: Path to the source ``.pt`` checkpoint file.
        map_location: Device or location spec passed to ``torch.load``.

    Returns:
        Top-level checkpoint dictionary.
    """
    value = torch.load(
        Path(checkpoint_path).expanduser(),
        map_location=map_location,
        weights_only=True,
        mmap=True,
    )
    return dict(value)


def rfantibody_config_from_checkpoint(checkpoint: Mapping[str, object]) -> RfAntibodyConfig:
    r"""
    Recover persistent denoiser, diffusion, and preprocess architecture from a checkpoint.

    Args:
        checkpoint: Loaded RFdiffusion checkpoint dictionary containing ``config_dict``.

    Returns:
        An [`RfAntibodyConfig`][] populated from the checkpoint metadata.
    """
    source = cast(Mapping[str, object], checkpoint["config_dict"])
    diffuser = cast(Mapping[str, object], source["diffuser"])
    if diffuser["schedule_type"] != _TRANSLATION_SCHEDULE:
        fail("model_capacity", SourceRef("checkpoint", 0, item="schedule_type"), schedule=diffuser["schedule_type"])
    if diffuser["so3_type"] != _ROTATION_DIFFUSER:
        fail("model_capacity", SourceRef("checkpoint", 0, item="so3_type"), diffuser=diffuser["so3_type"])
    values = {}
    for source_name, target_name, renames in (
        ("model", "denoiser", _DENOISER_RENAMES),
        ("diffuser", "diffuser", _DIFFUSER_RENAMES),
        ("preprocess", "preprocess", _PREPROCESS_RENAMES),
        ("antibody", "antibody", _ANTIBODY_RENAMES),
    ):
        group = cast(Mapping[str, object], source[source_name])
        normalized = {target: group[key] for key, target in renames.items() if key in group}
        if target_name == "antibody" and "default_design_loops" in normalized:
            normalized["default_design_loops"] = tuple(
                str(item) for item in cast(Sequence[object], normalized["default_design_loops"])
            )
        if target_name == "denoiser":
            for key in ("trunk_se3", "refinement_se3"):
                nested = cast(Mapping[object, object], normalized[key])
                normalized[key] = {
                    _SE3_RENAMES.get(str(item_key), str(item_key)): item for item_key, item in nested.items()
                }
        if target_name == "preprocess" and "template_single_feature_size" in normalized:
            size = cast(int, normalized["template_single_feature_size"])
            normalized["template_single_feature_size"] = size - len(_SOURCE_PROTEIN_TOKENS) + len(TOKENS)
        values[target_name] = normalized
    antibody_values = cast(dict[str, object], values["antibody"])
    if antibody_values.get("t_scheme") == "selfcond_emb":
        cast(dict[str, object], values["preprocess"])["use_selfcond_emb"] = True
        if antibody_values.get("correct_selfcond") is None:
            antibody_values["correct_selfcond"] = True
    return RfAntibodyConfig(values)


def convert__rfantibody_state_dict_key(key: str) -> str:
    r"""
    Translate one official tensor name to the public Model module tree.

    Args:
        key: Parameter or buffer key from an upstream RFdiffusion checkpoint.

    Returns:
        Corresponding native OFoldX state-dictionary key.
    """
    key = key.removeprefix("module.")
    source_root, separator, remainder = key.partition(".")
    target_root = _DENOISER_ROOT_RENAMES.get(source_root, source_root)
    key = target_root + separator + remainder
    for source, target in _DENOISER_STRUCTURE_RENAMES:
        key = key.replace(source, target)
    key = _convert_rfantibody_se3_key(key)
    for source, target in _DENOISER_LEAF_RENAMES:
        key = key.replace(source, target)
    # Ordinary columns use gated MHA; extra-MSA columns use global-query attention.
    key = re.sub(
        r"^(trunk\.main_blocks\.\d+\.msa_block\.column_attention\.)"
        r"(query_projection|key_projection|value_projection|gate_projection|output_projection)\.",
        r"\1attention.projection.\2.",
        key,
    )
    key = re.sub(
        r"^(trunk\.extra_blocks\.\d+\.msa_block\.column_attention\.)"
        r"(query_projection|key_projection|value_projection|gate_projection|output_projection)\.",
        r"\1attention.\2.",
        key,
    )
    return f"denoiser.{key}"


def _convert_feature_blocks(
    tensor: Tensor, *, vocabulary: Sequence[str], blocks: int, block_size: int, offset: int, dim: int = -1
) -> Tensor:
    r"""Map repeated residue-vocabulary feature slices along ``dim`` onto the 72 canonical classes."""
    plane = len(vocabulary)
    converted = [tensor.narrow(dim, 0, offset)]
    for block in range(blocks):
        start = offset + block * block_size
        (residues,) = canonical_word_embeddings(tensor.narrow(dim, start, plane), vocabulary=vocabulary, dim=dim)
        converted += [residues, tensor.narrow(dim, start + plane, block_size - plane)]
    end = offset + blocks * block_size
    converted.append(tensor.narrow(dim, end, tensor.shape[dim] - end))
    return torch.cat(converted, dim=dim)


def _convert_vocabulary_axes(
    state_dict: dict[str, Tensor], *, source_template_single_feature_size: int, template_pair_feature_size: int
) -> None:
    r"""Map all upstream residue-vocabulary weight and bias axes in ``state_dict`` onto canonical tokens."""
    for key in _VOCABULARY_ROW_KEYS:
        if key in state_dict:
            (state_dict[key],) = canonical_word_embeddings(state_dict[key], vocabulary=_SOURCE_TOKENS, dim=0)
    planes = len(_SOURCE_TOKENS)
    for key, blocks in (
        ("denoiser.msa_embeddings.msa_projection.weight", 2),
        ("denoiser.extra_msa_embeddings.msa_projection.weight", 1),
    ):
        if key in state_dict:
            state_dict[key] = _convert_feature_blocks(
                state_dict[key], vocabulary=_SOURCE_TOKENS, blocks=blocks, block_size=planes, offset=0
            )
    for key, blocks, offset in (
        ("denoiser.template_embedder.pair_projection.weight", 2, template_pair_feature_size),
        ("denoiser.template_embedder.single_feed_forward.input_projection.weight", 1, 0),
    ):
        if key in state_dict:
            state_dict[key] = _convert_feature_blocks(
                state_dict[key],
                vocabulary=_SOURCE_PROTEIN_TOKENS,
                blocks=blocks,
                block_size=source_template_single_feature_size,
                offset=offset,
            )
    for key in ("denoiser.masked_token_head.projection.weight", "denoiser.masked_token_head.projection.bias"):
        if key in state_dict:
            (state_dict[key],) = canonical_word_embeddings(state_dict[key], vocabulary=_SOURCE_PROTEIN_TOKENS, dim=0)


def _convert_rf2_vocabulary_axes(
    state_dict: dict[str, Tensor],
    *,
    source_template_single_feature_size: int,
    template_pair_feature_size: int,
) -> None:
    r"""Map all upstream RF2 residue-vocabulary rows and feature columns onto canonical tokens."""
    for key in _RF2_VOCABULARY_ROW_KEYS:
        if key in state_dict:
            (state_dict[key],) = canonical_word_embeddings(state_dict[key], vocabulary=_SOURCE_TOKENS, dim=0)
    planes = len(_SOURCE_TOKENS)
    for key, blocks in (
        ("rf2.msa_embeddings.msa_projection.weight", 2),
        ("rf2.extra_msa_embeddings.msa_projection.weight", 1),
    ):
        if key in state_dict:
            state_dict[key] = _convert_feature_blocks(
                state_dict[key], vocabulary=_SOURCE_TOKENS, blocks=blocks, block_size=planes, offset=0
            )
    for key, blocks, offset in (
        ("rf2.template_embedder.pair_projection.weight", 2, template_pair_feature_size),
        ("rf2.template_embedder.template_pair_stack.state_projection.weight", 1, 0),
        ("rf2.template_embedder.torsion_projection.weight", 1, 0),
    ):
        if key in state_dict:
            state_dict[key] = _convert_feature_blocks(
                state_dict[key],
                vocabulary=_SOURCE_PROTEIN_TOKENS,
                blocks=blocks,
                block_size=source_template_single_feature_size,
                offset=offset,
            )
    for key in _RF2_OUTPUT_HEAD_KEYS:
        if key in state_dict:
            (state_dict[key],) = canonical_word_embeddings(state_dict[key], vocabulary=_SOURCE_PROTEIN_TOKENS, dim=0)


def _convert_rfantibody_se3_key(key: str) -> str:
    r"""Translate the upstream interleaved SE(3) module list into named blocks and output."""
    marker = ".se3_transformer.graph_modules."
    prefix, separator, suffix = key.partition(marker)
    if not separator:
        return key
    module_index_text, _, remainder = suffix.partition(".")
    module_index = int(module_index_text)
    if remainder.startswith(("to_key_value.", "to_query.", "project.")):
        target = f".se3_transformer.blocks.{module_index // 2}."
    elif remainder.startswith("group_norm."):
        target = f".se3_transformer.blocks.{module_index // 2}.output_norm."
    else:
        target = ".se3_transformer.output_projection."
    return prefix + target + remainder


def main(argv: Sequence[str] | None = None) -> None:
    r"""Run RFdiffusion checkpoint conversion from the command line."""
    config = RfAntibodyConvertConfig()
    config.parse(args=argv)
    if not config.checkpoint_path or not config.output_dir:
        raise ValueError("Both checkpoint_path and output_dir are required")
    convert_rfantibody_checkpoint(
        config.checkpoint_path,
        config.output_dir,
        rf2_checkpoint_path=config.rf2_checkpoint_path or None,
        mpnn_checkpoint_path=config.mpnn_checkpoint_path or None,
        schedule_source=config.schedule_source,
        repo_id=config.repo_id,
        push_to_hub=config.push_to_hub,
        token=config.token,
        private=config.private,
    )


if __name__ == "__main__":
    main()
