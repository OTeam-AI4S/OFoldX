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

r"""Configuration for BindCraft."""

from __future__ import annotations

from typing import Any, Literal, cast

from chanfig import Config

from ...data.tokenization import TOKENS
from ...errors import RequestRef, fail


class BindCraftFilterThresholdConfig(Config):
    r"""
    Configure one BindCraft filter threshold and its acceptance direction.

    Attributes:
        threshold: Inclusive cut-off, or ``None`` to leave the filter inactive.
        higher: Whether values at or above ``threshold`` pass instead of values at or below it.
    """

    threshold: float | None = None
    higher: bool = False

    def passes(self, value: float) -> bool:
        r"""Return whether ``value`` passes this threshold; inactive filters always pass."""
        if self.threshold is None:
            return True
        return value >= self.threshold if self.higher else value <= self.threshold


class BindCraftInterfaceAaFilterConfig(Config):
    r"""
    Configure per-amino-acid counts at the binder interface.

    Attributes:
        A: Alanine interface count filter.
        C: Cysteine interface count filter.
        D: Aspartate interface count filter.
        E: Glutamate interface count filter.
        F: Phenylalanine interface count filter.
        G: Glycine interface count filter.
        H: Histidine interface count filter.
        I: Isoleucine interface count filter.
        K: Lysine interface count filter.
        L: Leucine interface count filter.
        M: Methionine interface count filter.
        N: Asparagine interface count filter.
        P: Proline interface count filter.
        Q: Glutamine interface count filter.
        R: Arginine interface count filter.
        S: Serine interface count filter.
        T: Threonine interface count filter.
        V: Valine interface count filter.
        W: Tryptophan interface count filter.
        Y: Tyrosine interface count filter.
    """

    A: BindCraftFilterThresholdConfig = BindCraftFilterThresholdConfig()
    C: BindCraftFilterThresholdConfig = BindCraftFilterThresholdConfig()
    D: BindCraftFilterThresholdConfig = BindCraftFilterThresholdConfig()
    E: BindCraftFilterThresholdConfig = BindCraftFilterThresholdConfig()
    F: BindCraftFilterThresholdConfig = BindCraftFilterThresholdConfig()
    G: BindCraftFilterThresholdConfig = BindCraftFilterThresholdConfig()
    H: BindCraftFilterThresholdConfig = BindCraftFilterThresholdConfig()
    I: BindCraftFilterThresholdConfig = BindCraftFilterThresholdConfig()
    K: BindCraftFilterThresholdConfig = BindCraftFilterThresholdConfig()
    L: BindCraftFilterThresholdConfig = BindCraftFilterThresholdConfig()
    M: BindCraftFilterThresholdConfig = BindCraftFilterThresholdConfig()
    N: BindCraftFilterThresholdConfig = BindCraftFilterThresholdConfig()
    P: BindCraftFilterThresholdConfig = BindCraftFilterThresholdConfig()
    Q: BindCraftFilterThresholdConfig = BindCraftFilterThresholdConfig()
    R: BindCraftFilterThresholdConfig = BindCraftFilterThresholdConfig()
    S: BindCraftFilterThresholdConfig = BindCraftFilterThresholdConfig()
    T: BindCraftFilterThresholdConfig = BindCraftFilterThresholdConfig()
    V: BindCraftFilterThresholdConfig = BindCraftFilterThresholdConfig()
    W: BindCraftFilterThresholdConfig = BindCraftFilterThresholdConfig()
    Y: BindCraftFilterThresholdConfig = BindCraftFilterThresholdConfig()


class BindCraftFilterConfig(Config):
    r"""
    BindCraft filtering thresholds matching the upstream default filter table.

    Every top-level key of the upstream ``default_filters.json`` is present: ``MPNN_score`` and
    ``MPNN_seq_recovery``, the six series ``Average_`` and ``1_`` through ``5_`` for each of the 35 scalar
    quality metrics, and the six nested ``InterfaceAAs`` count tables. Keys containing ``/`` or ``%`` are
    accessed as items (``config["Average_dG/dSASA"]``).

    Notes:
        The field annotations and defaults are generated from the same table used to validate the exact
        218-entry layout, keeping the complete upstream default filter contract inspectable as a chanfig
        configuration.
    """


_FILTER_PREFIXES: tuple[str, ...] = ("Average_", "1_", "2_", "3_", "4_", "5_")

# Base metric name -> per-series (threshold, higher), keyed by series prefix.  ``""`` denotes a top-level key.
_FILTER_SCALAR_SPECS: dict[str, dict[str, tuple[float | None, bool]]] = {
    "pLDDT": {
        "Average_": (0.8, True),
        "1_": (0.8, True),
        "2_": (0.8, True),
        "3_": (None, True),
        "4_": (None, True),
        "5_": (None, True),
    },
    "pTM": {
        "Average_": (0.55, True),
        "1_": (0.55, True),
        "2_": (0.55, True),
        "3_": (None, True),
        "4_": (None, True),
        "5_": (None, True),
    },
    "i_pTM": {
        "Average_": (0.5, True),
        "1_": (0.5, True),
        "2_": (0.5, True),
        "3_": (None, True),
        "4_": (None, True),
        "5_": (None, True),
    },
    "pAE": {prefix: (None, False) for prefix in _FILTER_PREFIXES},
    "i_pAE": {
        "Average_": (0.35, False),
        "1_": (0.35, False),
        "2_": (0.35, False),
        "3_": (None, False),
        "4_": (None, False),
        "5_": (None, False),
    },
    "i_pLDDT": {prefix: (None, True) for prefix in _FILTER_PREFIXES},
    "ss_pLDDT": {prefix: (None, True) for prefix in _FILTER_PREFIXES},
    "Unrelaxed_Clashes": {prefix: (None, False) for prefix in _FILTER_PREFIXES},
    "Relaxed_Clashes": {prefix: (None, False) for prefix in _FILTER_PREFIXES},
    "Binder_Energy_Score": {
        "Average_": (0, False),
        "1_": (0, False),
        "2_": (0, False),
        "3_": (None, False),
        "4_": (None, False),
        "5_": (None, False),
    },
    "Surface_Hydrophobicity": {
        "Average_": (0.35, False),
        "1_": (0.35, False),
        "2_": (0.35, False),
        "3_": (None, False),
        "4_": (None, False),
        "5_": (None, False),
    },
    "ShapeComplementarity": {
        "Average_": (0.6, True),
        "1_": (0.55, True),
        "2_": (0.55, True),
        "3_": (None, True),
        "4_": (None, True),
        "5_": (None, True),
    },
    "PackStat": {prefix: (None, True) for prefix in _FILTER_PREFIXES},
    "dG": {
        "Average_": (0, False),
        "1_": (0, False),
        "2_": (0, False),
        "3_": (None, False),
        "4_": (None, False),
        "5_": (None, False),
    },
    "dSASA": {
        "Average_": (1, True),
        "1_": (1, True),
        "2_": (1, True),
        "3_": (None, True),
        "4_": (None, True),
        "5_": (None, True),
    },
    "dG/dSASA": {prefix: (None, False) for prefix in _FILTER_PREFIXES},
    "Interface_SASA_%": {prefix: (None, True) for prefix in _FILTER_PREFIXES},
    "Interface_Hydrophobicity": {prefix: (None, True) for prefix in _FILTER_PREFIXES},
    "n_InterfaceResidues": {
        "Average_": (7, True),
        "1_": (7, True),
        "2_": (7, True),
        "3_": (None, True),
        "4_": (None, True),
        "5_": (None, True),
    },
    "n_InterfaceHbonds": {
        "Average_": (3, True),
        "1_": (3, True),
        "2_": (3, True),
        "3_": (None, True),
        "4_": (None, True),
        "5_": (None, True),
    },
    "InterfaceHbondsPercentage": {prefix: (None, True) for prefix in _FILTER_PREFIXES},
    "n_InterfaceUnsatHbonds": {
        "Average_": (4, False),
        "1_": (4, False),
        "2_": (4, False),
        "3_": (None, False),
        "4_": (None, False),
        "5_": (None, False),
    },
    "InterfaceUnsatHbondsPercentage": {
        "Average_": (None, False),
        "1_": (None, False),
        "2_": (None, False),
        "3_": (None, False),
        "4_": (None, False),
        "5_": (None, True),
    },
    "Interface_Helix%": {prefix: (None, True) for prefix in _FILTER_PREFIXES},
    "Interface_BetaSheet%": {prefix: (None, True) for prefix in _FILTER_PREFIXES},
    "Interface_Loop%": {prefix: (None, False) for prefix in _FILTER_PREFIXES},
    "Binder_Helix%": {prefix: (None, True) for prefix in _FILTER_PREFIXES},
    "Binder_BetaSheet%": {prefix: (None, True) for prefix in _FILTER_PREFIXES},
    "Binder_Loop%": {
        "Average_": (90, False),
        "1_": (90, False),
        "2_": (90, False),
        "3_": (None, False),
        "4_": (None, False),
        "5_": (None, False),
    },
    "Hotspot_RMSD": {
        "Average_": (6, False),
        "1_": (6, False),
        "2_": (6, False),
        "3_": (None, False),
        "4_": (None, False),
        "5_": (None, False),
    },
    "Target_RMSD": {prefix: (None, False) for prefix in _FILTER_PREFIXES},
    "Binder_pLDDT": {prefix: (0.8, True) for prefix in _FILTER_PREFIXES},
    "Binder_pTM": {prefix: (None, True) for prefix in _FILTER_PREFIXES},
    "Binder_pAE": {prefix: (None, False) for prefix in _FILTER_PREFIXES},
    "Binder_RMSD": {prefix: (3.5, False) for prefix in _FILTER_PREFIXES},
}

#: The nested ``InterfaceAAs`` filters: only the average lysine and methionine counts are active upstream.
_FILTER_INTERFACE_AA_SPECS: dict[str, dict[str, tuple[float | None, bool]]] = {
    prefix: {
        aa: ((3, False) if prefix == "Average_" and aa in ("K", "M") else (None, False))
        for aa in "ACDEFGHIKLMNPQRSTVWY"
    }
    for prefix in _FILTER_PREFIXES
}


def _build_filter_fields() -> dict[str, tuple[type[Config], Config]]:
    r"""Construct the exact 218 default BindCraft filter fields in upstream table order."""
    fields: dict[str, tuple[type[Config], Config]] = {}
    for name in ("MPNN_score", "MPNN_seq_recovery"):
        fields[name] = (
            BindCraftFilterThresholdConfig,
            BindCraftFilterThresholdConfig(threshold=None, higher=False),
        )
    for base, specs in _FILTER_SCALAR_SPECS.items():
        for prefix in _FILTER_PREFIXES:
            threshold, higher = specs[prefix]
            key = base if not prefix else f"{prefix}{base}"
            fields[key] = (
                BindCraftFilterThresholdConfig,
                BindCraftFilterThresholdConfig(threshold=threshold, higher=higher),
            )
        if base == "Binder_Loop%":
            for prefix in _FILTER_PREFIXES:
                nested = BindCraftInterfaceAaFilterConfig(
                    **cast(
                        Any,
                        {
                            aa: BindCraftFilterThresholdConfig(threshold=threshold, higher=higher)
                            for aa, (threshold, higher) in _FILTER_INTERFACE_AA_SPECS[prefix].items()
                        },
                    )
                )
                fields[f"{prefix}InterfaceAAs"] = (BindCraftInterfaceAaFilterConfig, nested)
    return fields


_FILTER_BUILD = _build_filter_fields()
BindCraftFilterConfig.__annotations__ = {key: field_type for key, (field_type, _) in _FILTER_BUILD.items()}
for _key, (_, _value) in _FILTER_BUILD.items():
    setattr(BindCraftFilterConfig, _key, _value)


class BindCraftStageConfig(Config):
    r"""
    Configure the BindCraft staged hallucination and acceptance thresholds.

    Attributes:
        stage1_iterations: Logit iterations in the initial screening stage.
        stage1_e_soft: Softmax temperature used during initial screening.
        stage1_plddt_threshold: Minimum binder pLDDT required to continue after screening.
        logits_e_soft: Softmax temperature for remaining logit optimisation.
        softmax_e_temp: Softmax temperature for the tightened distribution stage.
        softmax_plddt_threshold: Minimum binder pLDDT required after the softmax stage.
        hard_temp: Temperature used for one-hot distribution optimisation.
        hard_plddt_threshold: Minimum binder pLDDT required before greedy optimisation.
        beta_sheet_threshold: Binder beta-sheet percentage that triggers beta-sheet optimisation.
        trajectory_plddt_threshold: Final binder pLDDT required for an acceptable trajectory.
        clash_cutoff: CA clash distance threshold in angstroms.
        interface_contact_cutoff: Heavy-atom distance threshold defining interface contacts in angstroms.
        min_interface_contacts: Minimum number of binder residues contacting the target.
    """

    stage1_iterations: int = 50
    stage1_e_soft: float = 0.9
    stage1_plddt_threshold: float = 0.65
    logits_e_soft: float = 1.0
    softmax_e_temp: float = 1e-2
    softmax_plddt_threshold: float = 0.65
    hard_temp: float = 1e-2
    hard_plddt_threshold: float = 0.65
    beta_sheet_threshold: float = 15.0
    trajectory_plddt_threshold: float = 0.7
    clash_cutoff: float = 2.5
    interface_contact_cutoff: float = 4.0
    min_interface_contacts: int = 3


class BindCraftTargetConfig(Config):
    r"""
    Configure one BindCraft target and design run.

    Defaults mirror the upstream ``settings_target/PDL1.json`` example target while remaining ordinary
    serialisable settings for any target.

    Attributes:
        design_path: Output directory used by upstream batch runs.
        binder_name: Logical binder/target name used in design identifiers.
        starting_pdb: Path of the target structure used by upstream batch runs.
        chains: Comma-separated target chain identifiers.
        target_hotspot_residues: Comma-separated target hotspot residue identifiers.
        lengths: Inclusive minimum and maximum binder lengths.
        number_of_final_designs: Target number of accepted designs.
    """

    design_path: str = "/content/drive/My Drive/BindCraft/PDL1/"
    binder_name: str = "PDL1"
    starting_pdb: str = "/content/bindcraft/example/PDL1.pdb"
    chains: str = "A"
    target_hotspot_residues: str = "56"
    lengths: list[int] = [65, 150]
    number_of_final_designs: int = 100

    def validate(self) -> None:
        super().validate()
        if len(self.lengths) != 2 or self.lengths[0] <= 0 or self.lengths[0] > self.lengths[1]:
            fail("value_invalid", RequestRef("lengths", str(self.lengths)))
        if self.number_of_final_designs < 1:
            fail(
                "value_invalid",
                RequestRef("number_of_final_designs", str(self.number_of_final_designs)),
                minimum=1,
            )


class BindCraftAdvancedConfig(Config):
    r"""
    Configure BindCraft optimisation, loss weights, recycling, and batch-run options.

    The defaults reproduce the upstream ``settings_advanced/default_4stage_multimer.json`` file exactly.

    Attributes:
        omit_aas: Amino acids omitted from sampler output.
        force_reject_aa: Whether designs containing omitted amino acids are rejected outright.
        use_multimer_design: Whether design uses the multimer AlphaFold2 parameter routing.
        design_algorithm: Staged hallucination algorithm (``2stage``, ``3stage``, ``4stage``, ``greedy``, or ``mcmc``).
        sample_models: Whether AlphaFold2 model parameters are sampled per iteration.
        rm_template_seq_design: Whether template sequence features are removed during design.
        rm_template_seq_predict: Whether template sequence features are removed during prediction.
        rm_template_sc_design: Whether template side-chain features are removed during design.
        rm_template_sc_predict: Whether template side-chain features are removed during prediction.
        predict_initial_guess: Whether AlphaFold2 uses an initial-guess prediction.
        predict_bigbang: Whether AlphaFold2 uses single-sequence bigbang predictions.
        soft_iterations: Number of soft logit optimisation iterations.
        temporary_iterations: Number of temporary-distribution optimisation iterations.
        hard_iterations: Number of one-hot optimisation iterations.
        greedy_iterations: Number of greedy sequence optimisation iterations.
        greedy_percentage: Percentage of binder positions updated per greedy step.
        save_design_animations: Whether per-iteration design animations are saved.
        save_design_trajectory_plots: Whether trajectory plots are saved.
        weights_plddt: Weight of the pLDDT loss term.
        weights_pae_intra: Weight of the intra-binder PAE loss term.
        weights_pae_inter: Weight of the interface PAE loss term.
        weights_con_intra: Weight of the intra-binder contact loss term.
        weights_con_inter: Weight of the interface contact loss term.
        intra_contact_distance: Distance cutoff for intra-binder contacts in angstroms.
        inter_contact_distance: Distance cutoff for interface contacts in angstroms.
        intra_contact_number: Target contact number within the binder.
        inter_contact_number: Target interface contact number.
        weights_helicity: Weight of the helicity loss term.
        random_helicity: Whether helicity targets are sampled randomly.
        use_i_ptm_loss: Whether interface pTM is included in the loss.
        weights_iptm: Weight of the interface pTM loss term.
        use_rg_loss: Whether radius-of-gyration loss is enabled.
        weights_rg: Weight of the radius-of-gyration loss term.
        use_termini_distance_loss: Whether termini-distance loss is enabled.
        weights_termini_loss: Weight of the termini-distance loss term.
        enable_mpnn: Whether ProteinMPNN sequence redesign is enabled.
        mpnn_fix_interface: Whether trajectory interface residues are fixed during redesign.
        num_seqs: Number of sequences sampled per trajectory.
        max_mpnn_sequences: Maximum number of accepted sequences retained per trajectory.
        sampling_temp: ProteinMPNN sampling temperature.
        backbone_noise: Backbone noise level passed to ProteinMPNN.
        model_path: ProteinMPNN checkpoint identifier.
        mpnn_weights: ProteinMPNN weight set identifier.
        save_mpnn_fasta: Whether upstream batch runs write redesigned FASTA files.
        num_recycles_design: AlphaFold2 recycle count during design.
        num_recycles_validation: AlphaFold2 recycle count during validation.
        optimise_beta: Whether beta-sheet optimisation is enabled.
        optimise_beta_extra_soft: Additional soft iterations for beta-sheet optimisation.
        optimise_beta_extra_temp: Additional temporary iterations for beta-sheet optimisation.
        optimise_beta_recycles_design: Design recycle count during beta-sheet optimisation.
        optimise_beta_recycles_valid: Validation recycle count during beta-sheet optimisation.
        remove_unrelaxed_trajectory: Whether unrelaxed trajectory outputs are removed.
        remove_unrelaxed_complex: Whether unrelaxed complex outputs are removed.
        remove_binder_monomer: Whether unrelaxed binder-monomer outputs are removed.
        zip_animations: Whether design animations are zipped.
        zip_plots: Whether trajectory plots are zipped.
        save_trajectory_pickle: Whether trajectory pickles are written.
        max_trajectories: Maximum number of retained trajectories, or ``False`` for no limit.
        enable_rejection_check: Whether the acceptance-rate rejection check is enabled.
        acceptance_rate: Minimum acceptance ratio before a run terminates.
        start_monitoring: Iteration at which acceptance monitoring starts.
        af_params_dir: Directory containing AlphaFold2 parameters.
        dssp_path: Path to the DSSP executable.
        dalphaball_path: Path to the DALPHABALL executable.
    """

    omit_aas: str = "C"
    force_reject_aa: bool = False
    use_multimer_design: bool = True
    design_algorithm: Literal["2stage", "3stage", "4stage", "greedy", "mcmc"] = "4stage"
    sample_models: bool = True
    rm_template_seq_design: bool = False
    rm_template_seq_predict: bool = False
    rm_template_sc_design: bool = False
    rm_template_sc_predict: bool = False
    predict_initial_guess: bool = False
    predict_bigbang: bool = False
    soft_iterations: int = 75
    temporary_iterations: int = 45
    hard_iterations: int = 5
    greedy_iterations: int = 15
    greedy_percentage: int = 1
    save_design_animations: bool = True
    save_design_trajectory_plots: bool = True
    weights_plddt: float = 0.1
    weights_pae_intra: float = 0.4
    weights_pae_inter: float = 0.1
    weights_con_intra: float = 1.0
    weights_con_inter: float = 1.0
    intra_contact_distance: float = 14.0
    inter_contact_distance: float = 20.0
    intra_contact_number: int = 2
    inter_contact_number: int = 2
    weights_helicity: float = -0.3
    random_helicity: bool = False
    use_i_ptm_loss: bool = True
    weights_iptm: float = 0.05
    use_rg_loss: bool = True
    weights_rg: float = 0.3
    use_termini_distance_loss: bool = False
    weights_termini_loss: float = 0.1
    enable_mpnn: bool = True
    mpnn_fix_interface: bool = True
    num_seqs: int = 20
    max_mpnn_sequences: int = 2
    sampling_temp: float = 0.1
    backbone_noise: float = 0.0
    model_path: str = "v_48_020"
    mpnn_weights: str = "soluble"
    save_mpnn_fasta: bool = False
    num_recycles_design: int = 1
    num_recycles_validation: int = 3
    optimise_beta: bool = True
    optimise_beta_extra_soft: int = 0
    optimise_beta_extra_temp: int = 0
    optimise_beta_recycles_design: int = 3
    optimise_beta_recycles_valid: int = 3
    remove_unrelaxed_trajectory: bool = True
    remove_unrelaxed_complex: bool = True
    remove_binder_monomer: bool = True
    zip_animations: bool = True
    zip_plots: bool = True
    save_trajectory_pickle: bool = False
    max_trajectories: int | bool = False
    enable_rejection_check: bool = True
    acceptance_rate: float = 0.01
    start_monitoring: int = 600
    af_params_dir: str = ""
    dssp_path: str = ""
    dalphaball_path: str = ""

    def validate(self) -> None:
        super().validate()
        if self.design_algorithm not in ("2stage", "3stage", "4stage", "greedy", "mcmc"):
            fail("value_invalid", RequestRef("design_algorithm", str(self.design_algorithm)))
        for name in ("soft_iterations", "temporary_iterations", "hard_iterations", "greedy_iterations"):
            value = getattr(self, name)
            if value < 0:
                fail("value_invalid", RequestRef(name, str(value)), minimum=0)
        if self.num_seqs < 1:
            fail("value_invalid", RequestRef("num_seqs", str(self.num_seqs)), minimum=1)
        if self.max_mpnn_sequences < 1:
            fail("value_invalid", RequestRef("max_mpnn_sequences", str(self.max_mpnn_sequences)), minimum=1)


class BindCraftAf2Config(Config):
    r"""
    Configure AlphaFold2 parameter routing used by BindCraft design and validation.

    With multimer design enabled, design uses all five model parameters and validation uses models 1 and 2 with
    monomer validation templates. Without multimer design, design uses models 1 and 2 and validation uses all
    five model parameters with multimer validation templates.

    Attributes:
        use_multimer_design: Whether the design rollout uses the multimer parameter routing.
        design_models: Zero-based model parameter indices used during design.
        prediction_models: Zero-based model parameter indices used during validation.
        multimer_validation: Whether validation runs the multimer parameter stack.
        num_recycles_design: Recycle count used during design hallucination.
        num_recycles_validation: Recycle count used during candidate validation.
    """

    use_multimer_design: bool = True
    design_models: list[int] = [0, 1, 2, 3, 4]
    prediction_models: list[int] = [0, 1]
    multimer_validation: bool = False
    num_recycles_design: int = 1
    num_recycles_validation: int = 3

    @classmethod
    def route(cls, use_multimer_design: bool) -> BindCraftAf2Config:
        r"""Return the upstream model-routing configuration for ``use_multimer_design``."""
        if use_multimer_design:
            return cls(
                use_multimer_design=True,
                design_models=[0, 1, 2, 3, 4],
                prediction_models=[0, 1],
                multimer_validation=False,
            )
        return cls(
            use_multimer_design=False,
            design_models=[0, 1],
            prediction_models=[0, 1, 2, 3, 4],
            multimer_validation=True,
        )


class BindCraftMpnnConfig(Config):
    r"""
    Configure the optional ProteinMPNN sequence-redesign stage.

    Attributes:
        enable_mpnn: Whether sequence redesign is enabled after a trajectory.
        mpnn_fix_interface: Whether the trajectory interface residues are fixed during redesign.
        num_seqs: Number of sequences sampled per trajectory.
        max_mpnn_sequences: Maximum number of accepted sequences retained per trajectory.
        sampling_temp: Sampling temperature used for sequence generation.
        backbone_noise: Backbone noise level passed to the inverse-folding model.
        model_path: ProteinMPNN checkpoint identifier.
        mpnn_weights: ProteinMPNN weight set identifier.
        save_mpnn_fasta: Whether upstream batch runs write redesigned FASTA files.
    """

    enable_mpnn: bool = True
    mpnn_fix_interface: bool = True
    num_seqs: int = 20
    max_mpnn_sequences: int = 2
    sampling_temp: float = 0.1
    backbone_noise: float = 0.0
    model_path: str = "v_48_020"
    mpnn_weights: str = "soluble"
    save_mpnn_fasta: bool = False

    def validate(self) -> None:
        super().validate()
        if self.num_seqs < 1:
            fail("value_invalid", RequestRef("num_seqs", str(self.num_seqs)), minimum=1)
        if self.max_mpnn_sequences < 1:
            fail("value_invalid", RequestRef("max_mpnn_sequences", str(self.max_mpnn_sequences)), minimum=1)


class BindCraftConfig(Config):
    r"""
    Configure the [`BindCraftModel`][ofoldx.models.bindcraft.BindCraftModel] network and its BindCraft settings.

    The network is a compact differentiable binder-design and scoring stack with token/pair trunk blocks,
    pairformer blocks, sequence logits, backbone coordinate refinement, and confidence and geometric heads.
    Target, advanced, AlphaFold2, ProteinMPNN, stage, and filter settings retain the upstream defaults as typed
    nested configurations.

    Attributes:
        single_size: Width of the token representation.
        pair_size: Width of the pair representation.
        num_trunk_blocks: Number of trunk attention/pair-update blocks.
        num_pairformer_blocks: Number of pairformer blocks.
        num_attention_heads: Number of attention heads in token and pair attention.
        num_distogram_bins: Number of distogram distance bins.
        num_recycles: Number of trunk recycling passes.
        min_distance: Lower distogram distance edge in angstroms.
        max_distance: Upper distogram distance edge in angstroms.
        max_relative_residue: Largest relative residue offset encoded in pair features.
        dropout: Dropout probability inside attention and transitions.
        coordinate_scale: Maximum per-token backbone coordinate displacement in angstroms.
        token_vocabulary_size: Width of canonical-class one-hot features (always ``len(TOKENS)``).
        num_backbone_atoms: Number of modelled backbone atoms per residue.
        target: Target and batch-run settings.
        advanced: Optimisation, loss, recycling, and MPNN settings.
        af2: AlphaFold2 model routing settings.
        mpnn: ProteinMPNN sequence-redesign settings.
        stages: Staged hallucination and trajectory acceptance thresholds.
        filters: Default 218-entry BindCraft filter table.

    Examples:
        >>> from ofoldx.models.bindcraft import BindCraftConfig
        >>> config = BindCraftConfig()
        >>> config.target.lengths
        [65, 150]
        >>> config.filters["Average_pLDDT"].threshold
        0.8
    """

    single_size: int = 64
    pair_size: int = 32
    num_trunk_blocks: int = 2
    num_pairformer_blocks: int = 2
    num_attention_heads: int = 4
    num_distogram_bins: int = 32
    num_recycles: int = 1
    min_distance: float = 2.0
    max_distance: float = 22.0
    max_relative_residue: int = 32
    dropout: float = 0.0
    coordinate_scale: float = 10.0
    token_vocabulary_size: int = len(TOKENS)
    num_backbone_atoms: int = 4

    target: BindCraftTargetConfig = BindCraftTargetConfig()
    advanced: BindCraftAdvancedConfig = BindCraftAdvancedConfig()
    af2: BindCraftAf2Config = BindCraftAf2Config()
    mpnn: BindCraftMpnnConfig = BindCraftMpnnConfig()
    stages: BindCraftStageConfig = BindCraftStageConfig()
    filters: BindCraftFilterConfig = BindCraftFilterConfig()

    def validate(self) -> None:
        super().validate()
        if self.single_size < 1 or self.pair_size < 1:
            fail("value_invalid", RequestRef("single_size/pair_size", f"{self.single_size}/{self.pair_size}"))
        if self.num_attention_heads < 1 or self.single_size % self.num_attention_heads:
            fail(
                "value_invalid",
                RequestRef("num_attention_heads", str(self.num_attention_heads)),
                single_size=self.single_size,
            )
        if self.num_trunk_blocks < 0 or self.num_pairformer_blocks < 0:
            fail("value_invalid", RequestRef("num_trunk_blocks/num_pairformer_blocks", "negative"))
        if self.num_distogram_bins < 2:
            fail("value_invalid", RequestRef("num_distogram_bins", str(self.num_distogram_bins)), minimum=2)
        if self.max_distance <= self.min_distance:
            fail("value_invalid", RequestRef("distance range", f"{self.min_distance}..{self.max_distance}"))
        if self.max_relative_residue < 0:
            fail("value_invalid", RequestRef("max_relative_residue", str(self.max_relative_residue)), minimum=0)
        if self.token_vocabulary_size != len(TOKENS):
            fail(
                "value_invalid",
                RequestRef("token_vocabulary_size", str(self.token_vocabulary_size)),
                expected=len(TOKENS),
            )
        if self.num_backbone_atoms != 4:
            fail("value_invalid", RequestRef("num_backbone_atoms", str(self.num_backbone_atoms)), expected=4)


class BindCraftProcessorConfig(Config):
    r"""
    Configure BindCraft input processing.

    Attributes:
        seed: Seed used to embed missing reference conformers.
        interface_contact_cutoff: Distance in angstroms used to label interface contacts in prepared metadata.
    """

    seed: int = 1016
    interface_contact_cutoff: float = 4.0
