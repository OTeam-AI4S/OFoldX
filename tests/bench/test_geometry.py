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

r"""Behavior of ofoldx.bench.geometry."""

from __future__ import annotations

import gzip
import json
from contextlib import contextmanager

import numpy as np
import pytest
import torch

from ofoldx.bench import geometry
from ofoldx.bench.geometry import _load_prediction, score_foldbench
from ofoldx.bench.geometry_targets import TargetGeometryError
from ofoldx.bench.prediction_input import restore_protenix_branches
from ofoldx.chemistry.construction import PolymerSequence, Recipe, build_system
from ofoldx.data.molecular import AtomSite
from ofoldx.data.structure import CoordinateEvidence, Structure, replace_coordinates
from ofoldx.errors import ContradictionError, InsufficientInformationError
from ofoldx.io import parse_source, read_structure, save_structure, write_structure


@pytest.mark.parametrize("fail", [False, True])
def test_worker_scoring_device(tmp_path, monkeypatch, fail):
    active_device = torch.device("cuda:0")
    requested_device = torch.device("cuda:1")

    @contextmanager
    def cuda_device(device):
        nonlocal active_device
        previous = active_device
        active_device = device
        try:
            yield
        finally:
            active_device = previous

    job = geometry._CaseJob("case", tmp_path / "reference.cif", [], [])
    expected = geometry._CaseResult()

    def score(case, *, device):
        assert case is job
        assert device == active_device == requested_device
        if fail:
            raise RuntimeError("score failed")
        return expected

    monkeypatch.setattr(torch.cuda, "device", cuda_device)
    if fail:
        with pytest.raises(RuntimeError, match="score failed"):
            geometry._score_cases([job], (requested_device,), 1, score)
    else:
        assert geometry._score_cases([job], (requested_device,), 1, score) == [expected]
    assert active_device == torch.device("cuda:0")


@pytest.fixture
def monomer_case(tmp_path, monkeypatch, peptide, library, ccd_artifact):
    monkeypatch.setenv("OFOLDX_CCD_ARTIFACT", str(ccd_artifact))
    targets = tmp_path / "targets"
    targets.mkdir()
    (targets / "monomer_protein.csv").write_text("pdb_id,chain_id\nmonomer,A\n", encoding="utf-8")
    references = tmp_path / "references"
    references.mkdir()
    suite = tmp_path / "suite.json"
    suite.write_text(
        json.dumps({"targets_dir": "targets", "reference_root": "references", "target_types": ["monomer_protein"]}),
        encoding="utf-8",
    )

    template = peptide("ALA", "GLY", "ALA", "GLY", "ALA")
    system = template.system
    ca = np.flatnonzero(system.text("atom", system.atom_symbol) == "CA")
    scope = np.ones(len(system.atom_symbol), dtype=bool)

    def place(coordinates, keep):
        structure, _ = replace_coordinates(
            template, ca[keep], coordinates[keep], scope=scope, evidence=CoordinateEvidence.OBSERVED
        )
        return structure

    coords = np.array(
        [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [1.0, 4.0, 0.0], [0.0, 1.0, 5.0], [8.0, 2.0, 3.0]],
        dtype=np.float64,
    )
    write_structure(place(coords, [0, 1, 2, 3]), references / "monomer.cif", identity="assign", library=library)
    rotation = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
    transformed = coords @ rotation + np.array([3.0, -2.0, 8.0])
    save_structure(place(transformed, [0, 1, 2, 3, 4]), tmp_path / "rigid.safetensors")
    damaged = transformed.copy()
    damaged[1, 2] += 3.0
    save_structure(place(damaged, [0, 1, 2, 4]), tmp_path / "damaged.safetensors")

    rows = [
        {"case_id": "monomer", "seed": 1016, "sample": 0, "prediction_path": "rigid.safetensors", "ranking_score": 0.2},
        {
            "case_id": "monomer",
            "seed": 1016,
            "sample": 1,
            "prediction_path": "damaged.safetensors",
            "ranking_score": 0.9,
        },
    ]
    predictions = tmp_path / "predictions.jsonl"

    def write_predictions(candidates):
        predictions.write_text("".join(json.dumps(row) + "\n" for row in candidates), encoding="utf-8")

    def evaluate(**options):
        output = score_foldbench(
            predictions=predictions,
            suite=suite,
            output=tmp_path / "output",
            device="cpu",
            seeds=(1016,),
            samples=2,
            **options,
        )
        return json.loads((output / "report.json").read_text(encoding="utf-8"))

    return rows, write_predictions, evaluate


def test_selects_best_candidate(monomer_case):
    rows, write_predictions, evaluate = monomer_case
    write_predictions(rows)

    report = evaluate()

    assert report["protocol"] == "ofoldx-fixed-mapping-v1"
    assert report["device"] == "cpu"
    assert report["expected_candidates_per_case"] == 2
    assert report["missing_candidates"] == 0
    (target,) = report["targets"]
    assert target["chain_id"] == "A"
    assert target["n_reference_ca"] == 4
    damaged, rigid = target["candidates"]
    assert damaged["sample"] == "1"
    assert damaged["n_matched_ca"] == 3
    assert damaged["rmsd_ca"] > 0
    assert damaged["lddt_ca"] == pytest.approx(0.375)
    assert rigid["sample"] == "0"
    assert rigid["n_matched_ca"] == 4
    assert rigid["rmsd_ca"] == pytest.approx(0.0, abs=1e-5)
    assert rigid["lddt_ca"] == 1.0
    assert target["top1"] == damaged
    assert target["best"]["rmsd_ca"] == rigid
    assert target["best"]["lddt_ca"] == rigid
    assert rigid["gdt_ts"] == pytest.approx(1.0)
    assert rigid["tm_score"] == pytest.approx(1.0)
    assert rigid["lddt"] == 1.0
    assert report["summary"]["monomer_protein"]["top1"]["rmsd"]["n_scored"] == 1


def test_monomer_without_observed_anchors_still_scores_full_lddt(monomer_case, tmp_path, peptide, library):
    rows, write_predictions, evaluate = monomer_case
    template = peptide("ALA", "GLY", "ALA", "GLY", "ALA")
    carbonyl = np.flatnonzero(template.system.text("atom", template.system.atom_symbol) == "C")
    coordinates = np.stack((np.arange(len(carbonyl)) * 3.8, np.zeros(len(carbonyl)), np.zeros(len(carbonyl))), axis=1)
    unanchored, _ = replace_coordinates(
        template,
        carbonyl,
        coordinates,
        scope=np.ones(len(template.system.atom_symbol), dtype=bool),
        evidence=CoordinateEvidence.OBSERVED,
    )
    write_structure(unanchored, tmp_path / "references" / "monomer.cif", identity="assign", library=library)
    for row in rows:
        save_structure(unanchored, tmp_path / row["prediction_path"])
    write_predictions(rows)

    (target,) = evaluate()["targets"]

    assert target["n_reference_anchors"] == 0
    assert target["top1"]["tm_score"] is None
    assert target["top1"]["rmsd"] is None
    assert target["top1"]["lddt"] == pytest.approx(1.0)


def test_reports_missing_candidate(monomer_case):
    rows, write_predictions, evaluate = monomer_case
    write_predictions(rows[:1])

    with pytest.raises(ValueError, match="Missing 1 predictions"):
        evaluate()

    report = evaluate(allow_incomplete=True)
    assert report["missing_candidates"] == 1
    assert len(report["targets"][0]["candidates"]) == 1


@pytest.mark.parametrize("malformed", [False, True])
def test_failed_top1_read_preserves_best_and_coverage(monomer_case, tmp_path, malformed):
    rows, write_predictions, evaluate = monomer_case
    top1_path = tmp_path / rows[1]["prediction_path"]
    if malformed:
        top1_path.write_bytes(b"invalid header")
    else:
        top1_path.unlink()
    write_predictions(rows)

    error_type = ContradictionError if malformed else FileNotFoundError
    with pytest.raises(error_type):
        evaluate()
    report = evaluate(allow_incomplete=True)

    assert report["missing_candidates"] == 0
    assert report["unreadable_candidates"] == 1
    assert report["case_status"] == {"partial": 1}
    (failure,) = report["candidate_read_errors"]
    assert failure["sample"] == "1"
    assert failure["prediction_path"] == str(top1_path)
    assert failure["error"] == error_type.__name__
    if malformed:
        assert failure["code"] == "native_corrupt"
    (target,) = report["targets"]
    assert target["top1"] is None
    assert target["best"]["rmsd"]["sample"] == "0"
    assert target["candidate_counts"] == {"expected": 2, "manifest": 2, "readable": 1, "evaluated": 1}
    assert report["summary"]["monomer_protein"]["top1"]["rmsd"] == {"value": None, "n_scored": 0, "n_expected": 1}


def test_incompatible_candidate_only_fails_its_target(monomer_case, tmp_path, peptide):
    rows, write_predictions, evaluate = monomer_case
    save_structure(peptide("GLY", "GLY", "ALA", "GLY", "ALA"), tmp_path / rows[1]["prediction_path"])
    write_predictions(rows)

    with pytest.raises(ValueError, match="matching residue or ligand identities"):
        evaluate()
    report = evaluate(allow_incomplete=True)

    assert report["unreadable_candidates"] == 0
    (target,) = report["targets"]
    (failure,) = target["candidate_errors"]
    assert failure["error"] == "CandidateIdentityError"
    assert failure["sample"] == "1"
    assert target["top1"] is None
    assert target["best"]["lddt"]["sample"] == "0"
    assert target["candidate_counts"] == {"expected": 2, "manifest": 2, "readable": 2, "evaluated": 1}


def test_incomplete_evaluation_requires_the_shared_ccd(monomer_case, tmp_path, monkeypatch):
    rows, write_predictions, evaluate = monomer_case
    write_predictions(rows)
    monkeypatch.setenv("OFOLDX_CCD_ARTIFACT", str(tmp_path / "missing-components.safetensors"))

    with pytest.raises(FileNotFoundError, match="missing-components.safetensors"):
        evaluate(allow_incomplete=True)


def test_parallel_scoring_restores_order_and_isolates_known_input_errors(monomer_case, tmp_path):
    rows, write_predictions, evaluate = monomer_case
    top1_path = tmp_path / rows[1]["prediction_path"]
    link = tmp_path / "prediction-link.safetensors"
    link.symlink_to(top1_path.name)
    rows[1] = {**rows[1], "prediction_path": link.name}
    targets = tmp_path / "targets" / "monomer_protein.csv"
    contents = "pdb_id,chain_id\nmissing,A\nmonomer,A\nmonomer,B\n"
    targets.write_text(contents, encoding="utf-8")
    write_predictions([{**row, "case_id": "missing"} for row in rows] + rows)
    with pytest.raises(FileNotFoundError):
        evaluate()

    targets.write_text(contents + "no_predictions,A\n", encoding="utf-8")
    serial = evaluate(allow_incomplete=True)
    parallel = evaluate(allow_incomplete=True, workers=2)

    assert parallel["workers"] == 2
    for key in ("targets", "case_status", "case_status_by_id", "summary", "reference_read_errors", "scored_targets"):
        assert serial[key] == parallel[key]
    assert parallel["case_status"] == {"failed": 1, "partial": 1, "no_predictions": 1}
    assert parallel["scored_targets"] == 1
    missing, primary, bad_chain, no_predictions = parallel["targets"]
    assert [target["case_id"] for target in parallel["targets"]] == ["missing", "monomer", "monomer", "no_predictions"]
    assert parallel["reference_read_errors"][0]["case_id"] == "missing"
    assert missing["candidate_counts"] == {"expected": 2, "manifest": 2, "readable": 0, "evaluated": 0}
    assert primary["top1"]["sample"] == "1"
    assert primary["top1"]["prediction_path"] == str(top1_path)
    assert bad_chain["target_error"]["error"] == TargetGeometryError.__name__
    assert no_predictions["candidate_counts"]["manifest"] == 0


def test_rejects_duplicate_candidate(monomer_case):
    rows, write_predictions, evaluate = monomer_case
    write_predictions([rows[0], rows[1], rows[0]])

    with pytest.raises(ValueError, match="duplicate candidate"):
        evaluate(allow_incomplete=True)


def test_clash_gate_requires_evidence():
    from ofoldx.bench.geometry import _summary, _target_summary
    from ofoldx.bench.geometry_targets import Target

    target = Target("interface_protein_protein", ("A", "B"), ("protein", "protein"))
    high = {
        "dockq": 1.0,
        "dockq_success": 1.0,
        "irmsd": 0.0,
        "lrmsd": 0.0,
        "lddt": 1.0,
        "clash_count": 0,
        "clash_complete": False,
    }
    low = {**high, "dockq": 0.9, "clash_complete": True}
    result = _target_summary("case", target, 10, [high, low])
    assert result["top1_plus_clash"]["dockq_success"] is None
    assert result["best_plus_clash"]["dockq"] == low
    assert _summary([result])[target.kind]["top1_plus_clash"]["dockq_success"] == {
        "value": 0,
        "n_scored": 0,
        "n_expected": 1,
    }


def test_failed_ranked_top1_does_not_ungate_the_best_interface_candidate():
    from ofoldx.bench.geometry import _summary, _target_summary
    from ofoldx.bench.geometry_targets import Target

    target = Target("interface_protein_protein", ("A", "B"), ("protein", "protein"))
    clashes = {
        "seed": "1016",
        "sample": "1",
        "dockq": 0.9,
        "dockq_success": 1.0,
        "clash_count": 1,
        "clash_complete": True,
    }
    clear = {**clashes, "sample": "2", "dockq": 0.2, "dockq_success": 0.0, "clash_count": 0}
    result = _target_summary("case", target, 10, [clashes, clear], top1_slot=("1016", "0"))

    assert result["top1_plus_clash"] is None
    assert result["best"]["dockq"] == clashes
    assert result["best_plus_clash"]["dockq"] == clear
    assert _summary([result])[target.kind]["top1_plus_clash"]["dockq_success"]["n_scored"] == 0


def test_interface_rows_share_whole_polymer_complex_rigid_scores(tmp_path, monkeypatch, library, ccd_artifact):
    monkeypatch.setenv("OFOLDX_CCD_ARTIFACT", str(ccd_artifact))
    entities = {
        "A": PolymerSequence("polypeptide(L)", ("ALA", "GLY", "ALA", "ALA")),
        "B": PolymerSequence("polypeptide(L)", ("GLY", "ALA", "GLY", "GLY")),
        "C": PolymerSequence("polydeoxyribonucleotide", ("DA", "DC", "DA", "DC")),
    }
    system, _, _ = build_system(Recipe(entities, {chain: chain for chain in entities}), library)
    sites = [AtomSite(chain, position, "CA") for chain in ("A", "B") for position in range(4)]
    sites += [AtomSite("C", position, "C3'") for position in range(4)]
    indices = system.atom_index(sites)
    scope = np.ones(len(system.atom_symbol), dtype=bool)

    all_atoms = slice(None)

    def place(coordinates, keep=all_atoms):
        structure, _ = replace_coordinates(
            Structure.unobserved(system),
            indices[keep],
            coordinates[keep],
            scope=scope,
            evidence=CoordinateEvidence.OBSERVED,
        )
        return structure

    anchors = np.array([[0, 0, 0], [3, 0, 1], [4, 2, 0], [7, 1, 2]], dtype=np.float64)
    positions = np.concatenate((anchors, anchors + [0, 4, 0], anchors + [0, 0, 4]))
    rotation = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
    rigid = positions @ rotation + [3, -2, 8]
    displaced = rigid.copy()
    displaced[-4:] += [25, -30, 15]

    references = tmp_path / "references"
    references.mkdir()
    write_structure(place(positions), references / "complex.cif", identity="assign", library=library)
    targets = tmp_path / "targets"
    targets.mkdir()
    header = "pdb_id,interface_chain_id_1,interface_chain_id_2,interface_chain_type_1,interface_chain_type_2\n"
    categories = {
        "interface_protein_protein": "complex,A,B,protein,protein\n",
        "interface_protein_dna": "complex,A,C,protein,dna\n",
    }
    for category, row in categories.items():
        (targets / f"{category}.csv").write_text(header + row, encoding="utf-8")
    suite = tmp_path / "suite.json"
    suite.write_text(
        json.dumps({"targets_dir": "targets", "reference_root": "references", "target_types": list(categories)}),
        encoding="utf-8",
    )
    predictions = tmp_path / "predictions.jsonl"
    rows = []
    for i, model in enumerate((place(displaced), place(rigid), place(rigid, slice(-1)))):
        candidate = tmp_path / f"sample-{i}.safetensors"
        save_structure(model, candidate)
        rows.append(
            {
                "case_id": "complex",
                "seed": 1016,
                "sample": i,
                "prediction_path": candidate.name,
                "ranking_score": 1.0 - i / 4,
            }
        )
    predictions.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    output = score_foldbench(
        predictions=predictions, suite=suite, output=tmp_path / "output", device="cpu", seeds=(1016,), samples=len(rows)
    )
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    ab, ac = report["targets"]
    assert ab["chains"] == ["A", "B"]
    assert ac["chains"] == ["A", "C"]
    for category in categories:
        assert set(report["summary"][category]["top1"]) == {"dockq_success", "irmsd", "lrmsd", "lddt"}

    metrics = ("rmsd", "gdt_ts", "tm_score")
    ab_candidates = [{key: candidate[key] for key in metrics} for candidate in ab["candidates"]]
    ac_candidates = [{key: candidate[key] for key in metrics} for candidate in ac["candidates"]]
    assert ab_candidates == ac_candidates
    assert ab["candidates"][0]["dockq"] == pytest.approx(1.0)
    assert ac["candidates"][0]["dockq"] < 0.23
    unaligned, aligned, incomplete = ab_candidates
    assert unaligned["rmsd"] > 1
    assert unaligned["gdt_ts"] < 1
    assert unaligned["tm_score"] < 1
    assert aligned == pytest.approx({"rmsd": 0, "gdt_ts": 1, "tm_score": 1}, abs=1e-5)
    assert incomplete == pytest.approx({"rmsd": 0, "gdt_ts": 11 / 12, "tm_score": 11 / 12}, abs=1e-5)
    assert ab["top1"] == ab["candidates"][0]
    assert ab["best"]["gdt_ts"] == ab["best"]["tm_score"] == ab["candidates"][1]


def test_protenix_branch_recovery_requires_matching_unscored_residue_addresses(
    tmp_path, ccd_artifact, monkeypatch, atom_site
):
    monkeypatch.setenv("OFOLDX_CCD_ARTIFACT", str(ccd_artifact))
    body = "_entity.id 1\n_entity.type {kind}\n_struct_asym.id A\n_struct_asym.entity_id 1\n"
    atoms = atom_site + "HETATM 1 C C1 NAG A 1 1 . 1 2 3 1.0 1 NAG A\nHETATM 2 C C1 NAG A 1 2 . 4 5 6 1.0 2 NAG A\n"
    reference, _ = read_structure(parse_source("data_ref\n" + body.format(kind="branched") + atoms, format="mmcif"))
    prediction = tmp_path / "prediction.cif"
    raw = "data_test_predicted_by_protenix\n" + body.format(kind="non-polymer") + atoms
    prediction.write_text(raw)
    model, _, recovered = _load_prediction(prediction, reference, {"B"})
    assert recovered
    np.testing.assert_array_equal(model.coordinate_mask, reference.coordinate_mask)
    np.testing.assert_array_equal(model.coordinates, reference.coordinates)
    assert prediction.read_text() == raw
    prediction.write_bytes(gzip.compress(raw.encode()))
    _, _, recovered = _load_prediction(prediction, reference, {"B"})
    assert recovered

    with pytest.raises(InsufficientInformationError, match="nonpolymer_address_ambiguous"):
        _load_prediction(prediction, reference, {"A"})
    prediction.write_text(raw.replace("4 5 6 1.0 2 NAG A", "4 5 6 1.0 3 NAG A"))
    assert restore_protenix_branches(prediction, reference, {"B"}) is None
