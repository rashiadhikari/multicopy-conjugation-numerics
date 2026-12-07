"""Actual solve/archive/export round trips, distinct from synthetic fixtures."""

import json

import numpy as np
import pytest

from coherent_models import build_coherent_primal
from full_models import build_full_primal, build_full_dual
from schur_data import build_schur_data
from solver_common import analytical_comparisons, run_model, write_result
from export_coherent_decomposition import load_run, markdown_export, latex_export, save_npz


@pytest.mark.parametrize("builder", [build_coherent_primal, build_full_primal, build_full_dual])
def test_real_solver_archive_schema_and_known_exact(builder, tmp_path):
    data = build_schur_data(2, 1, 1)
    model = builder(data)
    result = run_model(model, data)
    assert result["schema_version"] == "split-schur-sdp-v1"
    assert result["conventions"]["ordering"] == "IP:OF"
    assert result["conventions"]["basis"] == "real_split_Sk_x_Sell"
    assert result["diagnostics"]["validation_passed"] is True
    assert result["diagnostics"]["analytical_checks"]["matches_known_exact_optimum"] is True
    assert result["objective_value"] == pytest.approx(1, abs=2e-6)
    assert result["analytical_comparisons"]["known_exact_optimum"]["exact"] == "1"
    assert result["environment"]["packages"]["cvxpy"]
    assert result["source_sha256"]["solver_common.py"]
    assert result["variables"]
    path = tmp_path / "solved.json"
    write_result(result, path)
    restored = json.loads(path.read_text())
    assert restored == result
    with pytest.raises(FileExistsError):
        write_result(result, path)


def test_real_coherent_archive_export_and_rank_one_candidate(tmp_path):
    data = build_schur_data(2, 1, 2)
    model = build_coherent_primal(data)
    result = run_model(model, data)
    assert result["diagnostics"]["validation_passed"] is True
    assert result["rank_one_diagnostics"]["projected_diagnostics"]["validation_passed"] is True
    assert result["objective_value"] == pytest.approx(0.4665063509461096, abs=2e-6)
    for block in result["blocks"]:
        # rank-one diagnosis must not silently replace the archived optimizer.
        np.testing.assert_array_equal(
            model["variables"]["G"][tuple(block["shape"])].value,
            np.asarray(block["G"]["real"]),
        )
    path = tmp_path / "coherent.json"
    write_result(result, path)
    loaded, source = load_run(path)
    markdown = markdown_export(loaded, source, path.name)
    latex = latex_export(loaded, source, path.name)
    assert "IP:OF" in markdown or "E^" in markdown
    assert "Numerically validated" in markdown
    assert "\\otimes" in latex
    archive_path = tmp_path / "coherent.npz"
    save_npz(archive_path, loaded, source)
    with np.load(archive_path, allow_pickle=False) as archive:
        assert archive["source_json"].item() == source
        assert any(key.startswith("G_") for key in archive)


def test_restricted_coherent_archive_exports_inactive_sectors_safely(tmp_path):
    data = build_schur_data(3, 1, 1)
    result = run_model(build_coherent_primal(data, ((1, 1),)), data, mode="antisymmetric")
    assert result["diagnostics"]["validation_passed"] is True
    assert result["objective_value"] == pytest.approx(1 / 3, abs=2e-6)
    # A restricted optimization is not automatically a global optimum check.
    assert "matches_known_exact_optimum" not in result["diagnostics"]["analytical_checks"]
    path = tmp_path / "restricted.json"
    write_result(result, path)
    loaded, source = load_run(path)
    markdown = markdown_export(loaded, source, path.name)
    assert "antisymmetric" in markdown
    save_npz(tmp_path / "restricted.npz", loaded, source)


def test_known_exact_comparisons_respect_parameter_ranges():
    below_threshold = analytical_comparisons(build_schur_data(4, 1, 1))
    assert below_threshold["known_exact_optimum"]["exact"] == "1/6"
    exact_threshold = analytical_comparisons(build_schur_data(2, 2, 2))
    assert exact_threshold["known_exact_optimum"]["exact"] == "1"
    unknown_multi_target = analytical_comparisons(build_schur_data(3, 2, 2))
    assert unknown_multi_target["known_exact_optimum"] is None
