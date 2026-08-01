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

r"""Behavior of ofoldx.models.boltzgen.pipeline."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ofoldx.analysis import CandidateFilter, analyze_diversity
from ofoldx.data.molecular import AtomSite, ComponentRef
from ofoldx.data.structure import CoordinateEvidence, Structure, replace_coordinates
from ofoldx.errors import InvalidRequestError, UnsupportedError
from ofoldx.models.boltzgen import (
    BoltzGenAtomFeaturesConfig,
    BoltzGenBackbonePipeline,
    BoltzGenCandidateResult,
    BoltzGenDesignCandidate,
    BoltzGenDesignMask,
    BoltzGenInverseFoldingModel,
    BoltzGenInverseFoldingPipeline,
    BoltzGenInverseFoldingProcessor,
    BoltzGenModel,
    BoltzGenPipeline,
    BoltzGenProcessor,
    BoltzGenProcessorConfig,
)
from ofoldx.models.conditions import GeneratedSegment, SymbolicBond
from ofoldx.models.design import PositionSelection
from ofoldx.models.preparation import PreparationContext, PreparedInput, RegenerationScope
from ofoldx.results import FoldPrediction, FoldResult, PairMetric, Score, ScoreResult

PLACEMENT = {"binder": {"binder": GeneratedSegment("protein", 2, 2)}}


@pytest.fixture
def codesigner(design_config):
    def build(samples, processor=None):
        class MarkerModel(BoltzGenModel):
            @torch.inference_mode()
            def sample(self, input, **kwargs):
                output = super().sample(input, **kwargs)
                tokens = torch.where(input.design_mask[0])[0]
                anchors = output.coordinates.new_tensor([[0, 0, 0], [5, 0, 0], [0, 5, 0], [0, 0, 5]])
                markers = {"ALA": (5, 3), "SER": (6, 0), "LYS": (9, 0)}
                for coordinates, identities in zip(output.coordinates[0], samples, strict=True):
                    for position, (token, identity) in enumerate(zip(tokens, identities, strict=True)):
                        rows = input.atom_to_token[0] == token
                        raw = output.coordinates.new_full((14, 3), 20.0 + 10 * position)
                        raw[:4] = anchors + 10 * position
                        if identity == "invalid":
                            raw[4] = raw[1]
                        else:
                            start, anchor = markers[identity]
                            raw[start:] = raw[anchor]
                        coordinates[rows] = raw
                return output

        return BoltzGenBackbonePipeline(
            model=MarkerModel(design_config).eval(), processor=BoltzGenProcessor() if processor is None else processor
        )

    return build


@pytest.fixture
def composite_pipeline(codesigner):
    class InverseFolder:
        def design(self, candidate, *, num_candidates, **options):
            return BoltzGenCandidateResult(tuple(candidate.copied() for _ in range(num_candidates)))

    class Folder:
        def fold(self, structure, **options):
            scores = {"design_to_target_iptm": Score(0.5), "design_ptm": Score(0.5)}
            return FoldResult((FoldPrediction(structure, scores=scores),))

    class AffinityScorer:
        def score(self, structure, **options):
            return ScoreResult(structure)

    def build(identity="ALA", *, esmfold2=None):
        generator = codesigner(((identity, "SER"),))
        return BoltzGenPipeline(
            diverse_generator=generator,
            adherence_generator=generator,
            inverse_folder=InverseFolder(),
            soluble_designer=object(),
            folder=Folder(),
            affinity_scorer=AffinityScorer(),
            esmfold2=object() if esmfold2 is None else esmfold2,
        )

    return build


@pytest.fixture
def redesign_candidates(composite_pipeline, peptide, design_library):
    candidates = tuple(
        BoltzGenDesignCandidate(
            structure=structure,
            source_checkpoint=None,
            designed_positions=(ComponentRef("A", 0),),
            connected_designed_positions=(ComponentRef("A", 0),),
            whole_fold_predictions=(FoldPrediction(structure, scores={"design_to_target_iptm": Score(0.5)}),),
            whole_fold_selected_index=0,
        )
        for structure in (peptide("ALA", "GLY"), peptide("GLY", "GLY"))
    )
    pipeline = composite_pipeline()
    prepared = pipeline.prepare(
        candidates[0].structure, protocol="protein-redesign", inverse_fold_model=None, library=design_library
    )
    return pipeline, prepared, candidates


@pytest.fixture
def screening_poses(peptide):
    scores = {"design_to_target_iptm": Score(0.5), "design_ptm": Score(0.5), "min_design_to_target_pae": Score(2.0)}
    design = (ComponentRef("A", 0),)
    candidates = []
    for residue, loses_contact in (("ALA", True), ("GLY", False)):
        near = peptide(residue, copies=2)
        target_atoms = np.arange(near.system.component_atom_ptr[1], len(near.coordinates))
        scope = np.isin(np.arange(len(near.coordinates)), target_atoms)
        far, _ = replace_coordinates(
            near,
            target_atoms,
            near.coordinates[target_atoms] + [30.0, 0.0, 0.0],
            scope=scope,
            evidence=CoordinateEvidence.PREDICTED,
        )
        original, refolded = (near, far) if loses_contact else (far, near)
        prediction = FoldPrediction(refolded, scores=dict(scores))
        candidates.append(
            BoltzGenDesignCandidate(
                structure=original,
                source_checkpoint=None,
                designed_positions=design,
                connected_designed_positions=design,
                whole_fold_predictions=(prediction,),
                whole_fold_selected_index=0,
                design_fold_predictions=(prediction,),
                design_fold_selected_index=0,
                affinity_result=ScoreResult(refolded, scores={"affinity_probability_binary1": Score(0.5)}),
            )
        )
    return tuple(candidates)


class TestBoltzGenBackbonePipeline:
    def test_decodes_codesign_candidates(self, peptide, design_library, codesigner):
        pipeline = codesigner((("ALA", "SER"), ("invalid", "LYS")))
        source = peptide("ALA", "GLY")
        result = pipeline(
            source,
            placement=PLACEMENT,
            library=design_library,
            num_candidates=2,
            diffusion_batch_size=2,
            num_sampling_steps=1,
            num_recycles=1,
            seed=1016,
        )
        assert len(result.candidates) == 2
        first, second = result.candidates
        assert first.atom14_residue_types == ("ALA", "SER") and first.atom14_recognized == (True, True)
        assert second.atom14_residue_types == ("UNK", "LYS") and second.atom14_recognized == (False, True)
        for candidate in result.candidates:
            assert candidate.designed_positions == (ComponentRef("chain_0", 0), ComponentRef("chain_0", 1))
            assert candidate.connected_designed_positions == candidate.designed_positions
            assert candidate.codesign_structure is candidate.structure
            target = candidate.structure
            for component in range(2):
                for name in ("N", "CA", "C", "O"):
                    site = AtomSite("A", component, name)
                    source_index = source.system.atom_index([site])[0]
                    target_index = target.system.atom_index([site])[0]
                    np.testing.assert_array_equal(target.coordinates[target_index], source.coordinates[source_index])
        for name, row in (("CB", 4), ("OG", 5)):
            site = AtomSite("chain_0", 1, name)
            index = first.structure.system.atom_index([site])[0]
            assert first.structure.coordinate_evidence[index] == CoordinateEvidence.GENERATED
            np.testing.assert_allclose(first.structure.coordinates[index], first.atom14_coordinates[1, row].numpy())
        unknown_cb = second.structure.system.atom_index([AtomSite("chain_0", 0, "CB")])[0]
        assert unknown_cb < 0 or not second.structure.coordinate_mask[unknown_cb]

    @pytest.mark.parametrize(
        ("identity", "fixed_atom", "refuse"),
        (("ALA", "CB", False), ("SER", "CA", False), ("SER", "CB", True)),
    )
    def test_preserves_protected_atoms(self, peptide, design_library, codesigner, identity, fixed_atom, refuse):
        class ProtectedAtomProcessor(BoltzGenProcessor):
            def prepare_input(self, *args, **kwargs):
                prepared = super().prepare_input(*args, **kwargs)
                context = prepared.context
                system = context.structure.system
                atom = system.atom_index([AtomSite("A", 0, fixed_atom)])[0]
                keep = np.zeros(len(system.atom_symbol), dtype=bool)
                keep[atom] = True
                components = system.component_index([ComponentRef("A", 0)])
                scope = RegenerationScope.components(system, components, keep_atoms=keep)
                return PreparedInput(
                    prepared.features,
                    PreparationContext(context.structure, context.slots, scope, context.record, context.spec),
                )

        pipeline = codesigner(((identity,),), processor=ProtectedAtomProcessor())
        source = peptide("ALA", "GLY")
        kwargs = {
            "conditions": (BoltzGenDesignMask((ComponentRef("A", 0),)),),
            "library": design_library,
            "num_sampling_steps": 1,
            "num_recycles": 1,
            "seed": 1016,
        }
        if refuse:
            with pytest.raises(InvalidRequestError, match="scope_violation"):
                pipeline(source, **kwargs)
            return
        candidate = pipeline(source, **kwargs).candidates[0]
        original = source.system.atom_index([AtomSite("A", 0, fixed_atom)])[0]
        preserved = candidate.structure.system.atom_index([AtomSite("A", 0, fixed_atom)])[0]
        np.testing.assert_array_equal(candidate.structure.coordinates[preserved], source.coordinates[original])
        assert candidate.structure.coordinate_evidence[preserved] == source.coordinate_evidence[original]
        names = candidate.structure.system.text("component", candidate.structure.system.component_symbol)
        assert names[0] == identity

    def test_refuses_broken_crosslink(self, peptide, design_library, codesigner):
        pipeline = codesigner((("ALA",),))
        link = SymbolicBond(
            AtomSite("A", 0, "SG"),
            AtomSite("B", 0, "SG"),
            leaving_a=frozenset({"HG"}),
            leaving_b=frozenset({"HG"}),
        )
        conditions = (BoltzGenDesignMask((ComponentRef("A", 0),)), link)
        with pytest.raises(UnsupportedError, match="design_breaks_connection"):
            pipeline(
                peptide("CYS", copies=2),
                conditions=conditions,
                library=design_library,
                num_sampling_steps=1,
                num_recycles=1,
                seed=1016,
            )

    def test_validates_pipeline_requests(self, peptide, design_library, design_config):
        pipeline = BoltzGenBackbonePipeline(model=BoltzGenModel(design_config), processor=BoltzGenProcessor())
        with pytest.raises(InvalidRequestError, match="value_invalid"):
            pipeline.design(peptide("ALA"), placement=PLACEMENT, library=design_library, num_candidates=0)
        design_config.atom_features = BoltzGenAtomFeaturesConfig(element_vocab_size=132)
        mismatch_config = BoltzGenProcessorConfig(atom_features={"atom_name_vocab_size": 65})
        with pytest.raises(InvalidRequestError, match="atom_features"):
            BoltzGenBackbonePipeline(model=BoltzGenModel(design_config), processor=BoltzGenProcessor(mismatch_config))


class TestBoltzGenInverseFoldingPipeline:
    @pytest.fixture
    def pipeline(self, inverse_folding_config) -> BoltzGenInverseFoldingPipeline:
        inverse_folding_config.atom_features = BoltzGenAtomFeaturesConfig(
            element_vocab_size=131, atom_name_vocab_size=67
        )
        torch.manual_seed(1016)
        model = BoltzGenInverseFoldingModel(inverse_folding_config).double().eval()
        processor = BoltzGenInverseFoldingProcessor.from_model(model, dtype=torch.float64)
        return BoltzGenInverseFoldingPipeline(model=model, processor=processor)

    def test_samples_constrained_sequences(self, pipeline, peptide, library):
        result = pipeline.design(
            peptide("ALA", "GLY", "LYS"),
            num_candidates=2,
            global_omit_tokens=tuple("CDEFGHIKLMNPQRSTVWY"),
            temperature=None,
            library=library,
            seed=1016,
        )
        assert len(result.candidates) == 2
        candidate = result.candidates[0]
        system = candidate.structure.system
        assert system.text("component", system.component_symbol).tolist() == ["ALA", "ALA", "ALA"]
        assert candidate.designed_positions == tuple(ComponentRef("A", index) for index in range(3))

    def test_designs_selected_positions(self, pipeline, peptide, library, tmp_path):
        pipeline.save(tmp_path)
        loaded = BoltzGenInverseFoldingPipeline.from_pretrained(tmp_path, dtype=torch.float64, backend="eager")
        result = loaded.design(
            peptide("ALA", "GLY", "LYS"),
            design=PositionSelection(components=(ComponentRef("A", 1),)),
            global_omit_tokens=tuple("CDEFGHIKLMNPQRSTVWY"),
            temperature=None,
            library=library,
            seed=1016,
        )
        system = result.candidates[0].structure.system
        assert system.text("component", system.component_symbol).tolist() == ["ALA", "ALA", "LYS"]


class TestBoltzGenPipeline:
    @pytest.mark.parametrize(("inverse_model", "sequences"), [("auto", 3), (None, 1)])
    def test_expands_candidate_count(self, composite_pipeline, peptide, design_library, inverse_model, sequences):
        pipeline = composite_pipeline()
        prepared = pipeline.prepare(
            peptide("ALA", "GLY"),
            placement=PLACEMENT,
            protocol="protein-small_molecule",
            num_candidates=2,
            num_sequences_per_backbone=sequences,
            inverse_fold_model=inverse_model,
            seed=1016,
            library=design_library,
        )
        candidates = pipeline.forward(prepared, num_sampling_steps=1)
        assert len(candidates) == 2 * sequences
        assert all(candidate.atom14_residue_types == ("ALA", "SER") for candidate in candidates)

    def test_requires_inverse_folding(self, composite_pipeline, peptide, design_library):
        pipeline = composite_pipeline("invalid")
        structure = peptide("ALA", "GLY")
        with pytest.raises(InvalidRequestError, match="num_sequences_per_backbone"):
            pipeline.prepare(structure, inverse_fold_model=None, num_sequences_per_backbone=2)
        prepared = pipeline.prepare(
            structure, placement=PLACEMENT, inverse_fold_model=None, num_candidates=1, seed=1016, library=design_library
        )
        with pytest.raises(InvalidRequestError, match="sequence constraints without inverse folding"):
            pipeline.forward(prepared, global_omit_tokens=("C",))
        with pytest.raises(InvalidRequestError, match="unknown identity requires inverse folding"):
            pipeline.forward(prepared, num_sampling_steps=1)

    def test_resolves_protocol_defaults(self, composite_pipeline, peptide):
        pipeline = composite_pipeline()
        structure = peptide("ALA", "GLY")
        assert pipeline.prepare(structure, protocol="protein-small_molecule").inverse_model == "boltzif"
        assert pipeline.prepare(structure, protocol="protein-anything").inverse_model == "solublempnn"
        no_inverse = pipeline.prepare(structure, protocol="protein-small_molecule", inverse_fold_model=None)
        assert no_inverse.inverse_model is None
        with pytest.raises(InvalidRequestError, match="value_invalid"):
            pipeline.prepare(structure, protocol="protein-small_molecule", inverse_fold_model="solublempnn")
        with pytest.raises(InvalidRequestError, match="value_invalid"):
            pipeline.prepare(structure, inverse_fold_model="invalid")

    @pytest.mark.parametrize(("inverse_model", "first"), [(None, 0), ("boltzif", 1)])
    def test_ranks_by_active_pose(self, composite_pipeline, screening_poses, design_library, inverse_model, first):
        pipeline = composite_pipeline()
        prepared = pipeline.prepare(
            screening_poses[0].structure,
            protocol="protein-small_molecule",
            inverse_fold_model=inverse_model,
            budget=1,
            top_budget=1,
            library=design_library,
        )
        result = pipeline.postprocess(
            prepared,
            screening_poses,
            filter_biased=False,
            refolding_rmsd_threshold=60.0,
            metric_weights={"affinity_probability_binary1": None},
        )
        assert result.top_indices == (first,)

    def test_reports_individual_thresholds(self, composite_pipeline, screening_poses, design_library):
        pipeline = composite_pipeline()
        candidate, _ = screening_poses
        prepared = pipeline.prepare(candidate.structure, protocol="protein-small_molecule", library=design_library)
        filters = (
            CandidateFilter("design_to_target_iptm", 0.4, False),
            CandidateFilter("design_to_target_iptm", 0.8, False),
        )
        result = pipeline.postprocess(prepared, (candidate,), additional_filters=filters)

        outcomes = result.candidates[0].filters
        assert [outcome.passed for outcome in outcomes if outcome.filter in filters] == [True, False]

    @pytest.mark.parametrize(
        ("metric", "options"),
        [
            ("strict_target_delta_sasa_refolded", {"metric_weights": {"strict_target_delta_sasa_refolded": 1.0}}),
            (
                "strict_num_refolded_hydrogen_bonds",
                {"additional_filters": (CandidateFilter("strict_num_refolded_hydrogen_bonds", 1.0, False),)},
            ),
        ],
    )
    def test_refuses_unavailable_screening_metric(
        self, composite_pipeline, screening_poses, design_library, metric, options
    ):
        pipeline = composite_pipeline()
        candidate = screening_poses[1]
        refolded = candidate.whole_refold.structure
        target_oxygen = refolded.system.atom_index([AtomSite("B", 0, "OXT")])[0]
        incomplete, _ = replace_coordinates(
            refolded,
            np.empty(0, dtype=np.int64),
            np.empty((0, 3)),
            scope=np.arange(len(refolded.coordinates)) == target_oxygen,
            evidence=CoordinateEvidence.PREDICTED,
        )
        candidate.whole_refold.structure = incomplete
        prepared = pipeline.prepare(
            candidate.structure,
            protocol="protein-small_molecule",
            library=design_library,
        )
        with pytest.raises(InvalidRequestError, match=metric) as caught:
            pipeline.postprocess(prepared, (candidate,), filter_biased=False, **options)
        assert caught.value.detail["reason"] == "metric_unavailable"

    def test_ranks_redesign_candidates(self, redesign_candidates):
        pipeline, prepared, candidates = redesign_candidates
        with pytest.raises(InvalidRequestError, match="iptm") as caught:
            pipeline.postprocess(prepared, candidates, filter_biased=False, filter_cysteine=False)
        assert caught.value.detail["reason"] == "metric_unavailable"

        for candidate, design_iptm, tie in zip(candidates, (0.9, 0.1), (0.1, 0.9), strict=True):
            candidate.whole_refold.scores.update(
                {
                    "design_residue_iptm": Score(design_iptm),
                    "iptm": Score(0.5),
                    "ptm": Score(0.5),
                    "design_to_target_iptm": Score(tie),
                }
            )
        result = pipeline.postprocess(prepared, candidates, filter_biased=False, filter_cysteine=False)
        assert result.ranked_indices[0] == 0
        result = pipeline.postprocess(
            prepared,
            candidates,
            filter_biased=False,
            filter_cysteine=False,
            metric_weights={"design_residue_iptm": None, "design_to_target_iptm": 1.0},
        )
        assert result.ranked_indices[0] == 1

    def test_computes_esmfold2_ipsae(self, composite_pipeline, polymers):
        system = polymers(("P", "protein", ("ALA",)), ("R", "rna", ("A",)), ("L", "ligand", ("ACT",)))
        designed = ComponentRef("P", 0)
        axis = (ComponentRef("R", 0), ComponentRef("L", 0), designed)
        pae = np.array([[0, 0, 2], [0, 0, 0], [1, 0, 0]], dtype=np.float32)

        class Folder:
            model = SimpleNamespace(backend="auto")

            def fold(self, structure, **options):
                return FoldResult((FoldPrediction(structure, pair_metrics={"pae": PairMetric(pae, axis, axis)}),))

        candidate = BoltzGenDesignCandidate(
            structure=Structure.unobserved(system),
            source_checkpoint=None,
            designed_positions=(designed,),
            connected_designed_positions=(designed,),
        )
        result = composite_pipeline(esmfold2=Folder()).score_esmfold2(candidate)
        prediction = result.esmfold2_refold
        assert prediction is not None
        pairs = prediction.pair_metrics["chain_pair_ipsae"]
        assert pairs.row_axis == pairs.column_axis == ("R", "P")
        assert pairs.values.dtype == pae.dtype
        np.testing.assert_allclose(pairs.values, [[0, 0.5], [0.8, 0]])
        assert prediction.scores["esmfold2_score"].value == pytest.approx(0.5)

    @pytest.mark.parametrize("has_target", [False, True])
    def test_computes_redesign_atomic_metrics(self, redesign_candidates, has_target):
        pipeline, prepared, candidates = redesign_candidates
        connected = (ComponentRef("A", 0), ComponentRef("A", 1))
        candidate = candidates[0].copied(
            designed_positions=connected[:1] if has_target else connected,
            connected_designed_positions=connected,
        )
        candidate.whole_refold.scores.update({"ptm": Score(0.8), "iptm": Score(0.0), "design_residue_iptm": Score(0.0)})
        result = pipeline.postprocess(prepared, (candidate,), filter_biased=False, filter_cysteine=False)
        analysis = result.candidates[0].analysis
        for atomic in (analysis.original_atomic, analysis.refolded_atomic):
            assert atomic.contacts is None and atomic.strict_contacts is None
            assert atomic.contacts_unavailable and atomic.strict_contacts_unavailable
            assert (atomic.sasa is not None) == has_target


class TestBoltzGenDesign:
    def test_diversity_excludes_unplaced_ca(self, composite_pipeline, peptide, design_library):
        placed = peptide("ALA", "GLY", "ALA", "GLY")
        designed = tuple(ComponentRef("A", position) for position in range(4))
        scores = {
            "ptm": Score(0.8),
            "iptm": Score(0.0),
            "design_residue_iptm": Score(0.0),
            "design_to_target_iptm": Score(0.0),
            "design_iptm": Score(0.0),
            "min_interaction_pae": Score(2.0),
        }
        candidate = BoltzGenDesignCandidate(
            structure=placed,
            source_checkpoint=None,
            designed_positions=designed,
            connected_designed_positions=designed,
            whole_fold_predictions=(FoldPrediction(placed, scores=scores),),
            whole_fold_selected_index=0,
        )
        pipeline = composite_pipeline()
        prepared = pipeline.prepare(
            placed, protocol="protein-redesign", inverse_fold_model=None, library=design_library
        )
        result = pipeline.postprocess(prepared, (candidate,), filter_biased=False, filter_cysteine=False)
        scored = result.candidates[0]
        ca = placed.system.atom_index([AtomSite("A", position, "CA") for position in range(4)])
        partial, _ = replace_coordinates(
            placed,
            ca[:0],
            np.empty((0, 3)),
            scope=np.arange(len(placed.coordinates)) == ca[-1],
            evidence=CoordinateEvidence.PREDICTED,
        )
        sample = scored.copied(
            structure=Structure.unobserved(placed.system),
            whole_fold_predictions=(FoldPrediction(partial, scores=scores),),
        ).diversity_sample("target", compute_lddt=False)

        assert sample.original_coordinates.shape == (4, 3)
        assert np.isnan(sample.original_coordinates).all()
        np.testing.assert_array_equal(sample.refolded_coordinates[:3], placed.coordinates[ca[:3]])
        assert np.isnan(sample.refolded_coordinates[-1]).all()
        report = analyze_diversity((sample,))
        assert report.original.num_structures == 0
        assert report.refolded.num_structures == 1
        assert report.refolded.structure.vendi_tm_fixed == 1.0
