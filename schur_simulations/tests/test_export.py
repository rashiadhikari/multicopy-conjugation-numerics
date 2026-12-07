"""Interchange tests: exporting must not change a solution or its basis."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from export_coherent_decomposition import (
    decode_matrix, latex_export, load_run, main, markdown_export, save_npz,
)


@pytest.fixture
def run_record():
    # A synthetic Hermitian block. This is an interchange fixture, not a solver run.
    return {
        "schema_version": "split-schur-sdp-v1",
        "parameters": {"d": 2, "k": 2, "ell": 1, "mode": "all", "formulation": "coherent"},
        "conventions": {
            "ordering": "IP:OF", "global_order": "IPOF", "basis": "real_split_Sk_x_Sell",
            "index_origin": 0, "choi_normalization": "unnormalized",
            "label_order": ["alpha", "u", "beta", "a", "r"],
        },
        "status": "synthetic_fixture", "objective_value": 0.75,
        "solver": "none",
        "diagnostics": {"validation_passed": True, "acceptance_tolerance": 1e-7},
        "rank_one_diagnostics": {"before": {"rank": 2}, "after": {"rank": 1}},
        "blocks": [{
            "shape": [2, 1], "specht_dim": 2, "unitary_dim": 2,
            "labels": [
                {"alpha": [1, 1], "u": 0, "beta": [1], "a": 0, "r": 0},
                {"alpha": [2], "u": 0, "beta": [1], "a": 0, "r": 0},
            ],
            "G": {"real": [[1.0, 0.0], [0.0, 0.5]], "imag": [[0.0, 0.25], [-0.25, 0.0]]},
            "objective_contribution": 0.75,
        }],
    }


def write_record(tmp_path, run):
    path = tmp_path / "run.json"
    path.write_text(json.dumps(run, indent=2), encoding="utf-8")
    return path


def test_complex_coefficients_and_archived_order_survive_exports(tmp_path, run_record):
    path = write_record(tmp_path, run_record)
    loaded, source = load_run(path)
    original = copy.deepcopy(loaded)
    markdown = markdown_export(loaded, source, path.name, decimals=4, threshold=0.3)
    latex = latex_export(loaded, source, path.name, decimals=4, threshold=0)
    assert loaded == original
    assert "| 0 | (1,1) | 0 | (1) | 0 | 0 |" in markdown
    assert "| 1 | (2) | 0 | (1) | 0 | 0 |" in markdown
    assert r"0.25\mathrm{i}" in latex
    assert '"rank_one_diagnostics"' in markdown
    archive_path = tmp_path / "coefficients.npz"
    save_npz(archive_path, loaded, source)
    with np.load(archive_path, allow_pickle=False) as archive:
        np.testing.assert_array_equal(
            archive["G_0000_lambda_2_1"], decode_matrix(run_record["blocks"][0]["G"], 2)
        )
        assert archive["source_json"].item() == source
    assert path.read_text(encoding="utf-8") == source


def test_unvalidated_reports_require_explicit_override(tmp_path, run_record):
    run_record["diagnostics"]["validation_passed"] = False
    path = write_record(tmp_path, run_record)
    with pytest.raises(ValueError, match="has not passed"):
        load_run(path)
    loaded, source = load_run(path, allow_unvalidated=True)
    assert "PROVISIONAL" in markdown_export(loaded, source, path.name)
    assert "PROVISIONAL" in latex_export(loaded, source, path.name)


def test_old_or_mismatched_basis_is_rejected(tmp_path, run_record):
    run_record["conventions"]["ordering"] = "PI:OF"
    with pytest.raises(ValueError, match="ordering"):
        load_run(write_record(tmp_path, run_record))


def test_missing_labels_and_imaginary_shape_are_rejected(tmp_path, run_record):
    missing = copy.deepcopy(run_record)
    del missing["blocks"][0]["labels"]
    with pytest.raises(ValueError, match="exact archived split label"):
        load_run(write_record(tmp_path, missing))
    run_record["blocks"][0]["G"]["imag"] = [[0.0]]
    with pytest.raises(ValueError, match="shape"):
        load_run(write_record(tmp_path, run_record))


def test_cli_cannot_overwrite_source(tmp_path, run_record):
    path = write_record(tmp_path, run_record)
    before = path.read_bytes()
    with pytest.raises(SystemExit) as exc:
        main([str(path), "--output", str(path)])
    assert exc.value.code == 2
    assert path.read_bytes() == before
