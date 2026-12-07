"""Workflow acceptance: provenance, failures, missing data, and conditional gaps."""

import json
from pathlib import Path

import pytest

import run_simulations as batch


@pytest.fixture
def setup_batch(tmp_path):
    case = {"id": "tiny", "d": 2, "k": 1, "ell": 1}
    path = tmp_path / "cases.json"
    path.write_text(json.dumps({"validation": [case], "historical": [case]}))
    args = batch.parser().parse_args([
        "--cases-file", str(path), "--output-dir", str(tmp_path / "results"),
        "--formulations", "coherent",
    ])
    return case, args


def fake_record(spec):
    return {
        "schema_version": "split-schur-sdp-v1", "parameters": spec["parameters"],
        "solver": spec["solver"], "solver_options": spec["solver_options"],
        "source_sha256": spec["source_sha256"], "status": "optimal", "objective_value": 1.0,
        "diagnostics": {"validation_passed": True, "acceptance_tolerance": spec["acceptance_tolerance"]},
    }


def test_resume_requires_identical_provenance_and_solver_options(setup_batch, monkeypatch):
    case, args = setup_batch
    hashes = {"solver_common.py": "abc"}
    spec = batch.request_spec(case, "coherent", args, hashes)
    path = args.output_dir / "tiny_coherent_CLARABEL.json"
    path.parent.mkdir()
    path.write_text(json.dumps(fake_record(spec)))
    before = path.read_bytes()
    monkeypatch.setattr(batch, "build_schur_data", lambda *a, **k: pytest.fail("Must resume without building"))
    entry = batch.process_case(case, "coherent", args, hashes)
    assert entry["collection_state"] == "resumed" and entry["validation_passed"]
    args.tolerance = 1e-8
    with pytest.raises(ValueError, match="solver_options"):
        batch.process_case(case, "coherent", args, hashes)
    assert path.read_bytes() == before
    args.tolerance = 1e-9
    with pytest.raises(ValueError, match="source_sha256"):
        batch.process_case(case, "coherent", args, {"solver_common.py": "changed"})


def test_collect_missing_and_stale_results_cannot_pass(setup_batch, monkeypatch):
    case, args = setup_batch
    args.collect_only = True
    hashes = {"code.py": "current"}
    monkeypatch.setattr(batch, "run_model", lambda *a, **k: pytest.fail("Collect must never solve"))
    missing = batch.process_case(case, "coherent", args, hashes)
    assert missing["collection_state"] == "missing" and not missing["validation_passed"]
    spec = batch.request_spec(case, "wrapped", args, {"code.py": "old"})
    path = args.output_dir / "tiny_wrapped_CLARABEL.json"
    path.parent.mkdir()
    path.write_text(json.dumps(fake_record(spec)))
    stale = batch.process_case(case, "wrapped", args, hashes)
    assert stale["collection_state"] == "stale" and not stale["validation_passed"]
    assert not batch.summarize([case], [missing, stale], args)["all_requested_work_succeeded"]


@pytest.mark.parametrize("message,status", [
    ("Full SDP resource guard: max_psd_dimension=900 > 400", "resource_skipped"),
    ("Unexpected construction failure", "error"),
])
def test_build_failures_are_explicit_archives(setup_batch, monkeypatch, message, status):
    case, args = setup_batch
    def fail(*args, **kwargs):
        raise ValueError(message)
    monkeypatch.setattr(batch, "build_schur_data", fail)
    entry = batch.process_case(case, "full_dual", args, {})
    assert entry["status"] == status and not entry["validation_passed"]
    archived = json.loads(Path(entry["archive"]).read_text())
    assert archived["reason"].endswith(message)
    assert archived["objective_value"] is None


def test_gap_summary_distinguishes_unrestricted_and_coherent_claims(setup_batch):
    case, args = setup_batch
    entries = []
    for method, value in (("coherent", 0.5), ("full_primal", 0.5), ("full_dual", 0.5000001)):
        spec = batch.request_spec(case, method, args, {})
        record = fake_record(spec)
        record["objective_value"] = value
        entries.append(batch._entry(case, method, Path("run.json"), record, "collected"))
    summary = batch.summarize([case], entries, args)
    comparisons = {row["comparison"]: row for row in summary["comparisons"]}
    assert comparisons["unrestricted_primal_dual_gap"]["gap_closed_at_acceptance_tolerance"]
    assert "does not rely" in comparisons["unrestricted_primal_dual_gap"]["qualification"]
    assert "theorem" in comparisons["coherent_to_full_dual_gap"]["qualification"]
    entries[2]["validation_passed"] = False
    assert not batch.summarize([case], entries, args)["comparisons"]


def test_estimation_never_calls_solver_and_does_not_create_passing_results(setup_batch, monkeypatch):
    case, args = setup_batch
    args.estimate_only = True
    monkeypatch.setattr(batch, "run_model", lambda *a, **k: pytest.fail("Estimation must never solve"))
    entry = batch.process_case(case, "coherent", args, {})
    assert entry["status"] == "estimated"
    assert not entry["validation_passed"]
    assert Path(entry["archive"]).name.endswith("_estimate.json")
    assert batch.summarize([case], [entry], args)["all_requested_work_succeeded"]
