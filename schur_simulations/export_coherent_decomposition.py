#!/usr/bin/env python3
r"""Export a saved, validated split-basis run without solving or rebuilding bases.

Examples::

    python export_coherent_decomposition.py results/run.json --output results/run.md
    python export_coherent_decomposition.py results/run.json --format latex \
        --output results/run.tex --npz results/run.npz

The input must use ``split-schur-sdp-v1`` and carry its exact query-first split
labels. The report displays the scored operator R(G), not a completed comb.
JSON coefficients are never overwritten, symmetrized, cast to real, or used to
regenerate a different basis. Markdown/LaTeX coefficients are rounded numerical
approximations; optional NPZ preserves all coefficients and the original JSON.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np


SCHEMA_VERSION = "split-schur-sdp-v1"
LABEL_KEYS = ("alpha", "u", "beta", "a", "r")


def _reject_constant(value: str) -> None:
    raise ValueError(f"The JSON contains a non-finite number: {value}")


def _partition(value: Any, name: str, expected_size: int | None = None) -> tuple[int, ...]:
    if not isinstance(value, list) or any(type(x) is not int or x <= 0 for x in value):
        raise ValueError(f"{name} must be a list of positive integer row lengths")
    result = tuple(value)
    if tuple(sorted(result, reverse=True)) != result:
        raise ValueError(f"{name} is not a partition in decreasing order")
    if expected_size is not None and sum(result) != expected_size:
        raise ValueError(f"{name} has size {sum(result)}, expected {expected_size}")
    return result


def _integer(value: Any, name: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def decode_matrix(encoded: Any, dimension: int) -> np.ndarray:
    """Read complex coefficients without changing the stored matrix."""
    if not isinstance(encoded, dict) or "real" not in encoded:
        raise ValueError("G must have a 'real' array and an optional 'imag' array")
    real = np.asarray(encoded["real"], dtype=float)
    imag = np.asarray(encoded.get("imag", np.zeros_like(real)), dtype=float)
    if real.shape != (dimension, dimension) or imag.shape != real.shape:
        raise ValueError(f"G must have shape ({dimension}, {dimension})")
    if not np.all(np.isfinite(real)) or not np.all(np.isfinite(imag)):
        raise ValueError("G contains a non-finite coefficient")
    return real + 1j * imag


def load_run(path: Path, allow_unvalidated: bool = False) -> tuple[dict[str, Any], str]:
    """Validate the interchange contract, not a new numerical solution."""
    # Preserve line endings as well as coefficients so SHA-256 identifies the
    # actual input file and the NPZ contains its exact UTF-8 text.
    source = path.read_bytes().decode("utf-8")
    run = json.loads(source, parse_constant=_reject_constant)
    if not isinstance(run, dict) or run.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Expected JSON schema_version={SCHEMA_VERSION!r}")
    parameters = run.get("parameters", {})
    d = _integer(parameters.get("d"), "d", 2)
    k = _integer(parameters.get("k"), "k", 1)
    ell = _integer(parameters.get("ell"), "ell", 1)
    conventions = run.get("conventions", {})
    required = {
        "ordering": "IP:OF", "global_order": "IPOF",
        "basis": "real_split_Sk_x_Sell", "index_origin": 0,
        "choi_normalization": "unnormalized", "label_order": list(LABEL_KEYS),
    }
    for key, expected in required.items():
        if conventions.get(key) != expected:
            raise ValueError(f"Unsupported or missing convention {key}: expected {expected!r}")
    passed = run.get("diagnostics", {}).get("validation_passed") is True
    if not passed and not allow_unvalidated:
        raise ValueError(
            "The saved run has not passed numerical validation. Inspect its diagnostics; "
            "use --allow-unvalidated only for an explicitly provisional report."
        )
    blocks = run.get("blocks")
    if not isinstance(blocks, list) or not blocks or not any("G" in block for block in blocks):
        raise ValueError("No coherent G blocks were saved; export a coherent run with coefficients")
    seen: set[tuple[int, ...]] = set()
    for block in blocks:
        shape = _partition(block.get("shape"), "lambda", k + ell)
        if shape in seen or len(shape) > d:
            raise ValueError("Duplicate lambda block or lambda has more than d rows")
        seen.add(shape)
        dimension = _integer(block.get("specht_dim"), "specht_dim", 1)
        _integer(block.get("unitary_dim"), "unitary_dim", 1)
        labels = block.get("labels")
        if not isinstance(labels, list) or len(labels) != dimension:
            raise ValueError("Every G row must have its exact archived split label")
        unique_labels = set()
        for label in labels:
            if not isinstance(label, dict) or any(key not in label for key in LABEL_KEYS):
                raise ValueError("Each split label must contain alpha,u,beta,a,r")
            alpha = _partition(label["alpha"], "alpha", k)
            beta = _partition(label["beta"], "beta", ell)
            u = _integer(label["u"], "u")
            a = _integer(label["a"], "a")
            r = _integer(label["r"], "r")
            unique_labels.add((alpha, u, beta, a, r))
        if len(unique_labels) != dimension:
            raise ValueError("A block contains duplicate split labels")
        if "G" in block:
            decode_matrix(block["G"], dimension)
    return run, source


def format_number(value: complex | float, decimals: int, threshold: float = 0.0,
                  latex: bool = False) -> str:
    z = complex(value)
    if abs(z) < threshold:
        return "0"
    real, imag = z.real, z.imag
    if imag == 0:
        return f"{real:.{decimals}g}"
    unit = r"\mathrm{i}" if latex else "i"
    if real == 0:
        return f"{imag:.{decimals}g}{unit}"
    sign = "+" if imag >= 0 else "-"
    return f"({real:.{decimals}g}{sign}{abs(imag):.{decimals}g}{unit})"


def shape_text(shape: Sequence[int], latex: bool = False) -> str:
    return "(" + ",".join(str(x) for x in shape) + ")" if shape else (r"\varnothing" if latex else "()")


def _metadata(run: dict[str, Any]) -> dict[str, Any]:
    # Keep future provenance/validation fields without making the exporter
    # depend on a solver's internal diagnostics vocabulary. Large coefficient
    # payloads remain available in the source JSON and the self-contained NPZ.
    coefficient_keys = {"blocks", "A", "A_blocks", "variables", "coefficients", "dual_variables"}
    return {key: value for key, value in run.items() if key not in coefficient_keys}


def _block_score(block: dict[str, Any], run: dict[str, Any]) -> complex:
    p = run["parameters"]
    matrix = decode_matrix(block["G"], block["specht_dim"])
    return block["unitary_dim"] / p["d"] ** (2 * p["ell"]) * np.sum(matrix)


def _scored_blocks(run: dict[str, Any]) -> list[dict[str, Any]]:
    """Restricted runs retain inactive sector metadata but have no G there."""
    return [block for block in run["blocks"] if "G" in block]


def _source_digest(source: str) -> str:
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def markdown_export(run: dict[str, Any], source: str, source_name: str,
                    decimals: int = 12, threshold: float = 0.0) -> str:
    passed = run.get("diagnostics", {}).get("validation_passed") is True
    qualifier = "Numerically validated" if passed else "PROVISIONAL — VALIDATION NOT PASSED"
    p = run["parameters"]
    lines = [
        "# Coherent scored-operator decomposition", "",
        f"**{qualifier}.** Parameters: d={p['d']}, k={p['k']}, ell={p['ell']}; "
        f"mode={p.get('mode', 'unspecified')}.", "",
        "This is the scored operator R(G) from the saved numerical run. It is not a "
        "unique completed deterministic comb. Numerical validation is not a rigorous "
        "feasibility certificate or proof of optimality.", "",
        r"$$R(G)=\sum_\lambda\sum_{i,j}G^\lambda_{ij}"
        r"E^\lambda_{ij}(IP)\otimes E^\lambda_{ij}(OF).$$", "",
        "The basis is the archived real split basis for S_k × S_ell, ordered "
        "(alpha,u;beta,a;r), with query factors first. All indices below are zero-based. "
        "The displayed labels are copied from the result; no Young paths are regenerated.", "",
        f"Source JSON: `{source_name}`. SHA-256: `{_source_digest(source)}`.", "",
        f"All displayed numbers are numerical approximations rounded to {decimals} "
        f"significant digits. Coefficients with magnitude below {threshold:.17g} are "
        "displayed as zero; this does not assert exact zeros. The original JSON and "
        "optional NPZ preserve every saved coefficient at its original floating-point precision.", "",
        "The Choi convention is unnormalized; each block contributes "
        "F_lambda = m_lambda × sum_ij G^lambda_ij / d^(2 ell). "
        "Completing R can add score; the exporter does not assume the added score is zero.", "",
        "## Run metadata and diagnostics", "", "```json",
        json.dumps(_metadata(run), indent=2, ensure_ascii=False, allow_nan=False), "```", "",
        "## Block contributions", "",
        "| lambda | f_lambda | m_lambda | Recomputed contribution | Archived contribution |",
        "|---|---:|---:|---:|---:|",
    ]
    for block in _scored_blocks(run):
        archived = block.get("objective_contribution")
        lines.append(
            f"| {shape_text(block['shape'])} | {block['specht_dim']} | "
            f"{block['unitary_dim']} | {format_number(_block_score(block, run), decimals)} | "
            f"{format_number(archived, decimals) if archived is not None else 'not saved'} |"
        )
    total = sum(_block_score(block, run) for block in _scored_blocks(run))
    lines += ["", f"Sum of recomputed block contributions: {format_number(total, decimals)}.", ""]
    for block in _scored_blocks(run):
        lines += [f"## Sector lambda={shape_text(block['shape'])}", "",
                  "| i | alpha | u | beta | a | r |", "|---:|---|---:|---|---:|---:|"]
        for i, label in enumerate(block["labels"]):
            lines.append(
                f"| {i} | {shape_text(label['alpha'])} | {label['u']} | "
                f"{shape_text(label['beta'])} | {label['a']} | {label['r']} |"
            )
        matrix = decode_matrix(block["G"], block["specht_dim"])
        rows = ["[" + ", ".join(format_number(x, decimals, threshold) for x in row) + "]"
                for row in matrix]
        lines += ["", "G in the row/column order shown above (rounded approximation):", "",
                  "```text", "[" + ",\n ".join(rows) + "]", "```", ""]
    return "\n".join(lines)


def _tex_escape(value: Any) -> str:
    replacements = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
                    "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
                    "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(replacements.get(c, c) for c in str(value))


def latex_export(run: dict[str, Any], source: str, source_name: str,
                 decimals: int = 12, threshold: float = 0.0) -> str:
    passed = run.get("diagnostics", {}).get("validation_passed") is True
    qualifier = "Numerically validated" if passed else "PROVISIONAL: VALIDATION NOT PASSED"
    p = run["parameters"]
    lines = [
        "% Fragment requires amsmath. All coefficients are numerical approximations.",
        r"\paragraph{Coherent scored-operator decomposition.}",
        r"\textbf{" + qualifier + "}. "
        + f"Parameters $(d,k,\\ell)=({p['d']},{p['k']},{p['ell']})$; mode "
        + _tex_escape(p.get("mode", "unspecified")) + ".",
        "This exports the saved scored operator, not a unique completed deterministic comb. "
        "Numerical validation is not a rigorous feasibility certificate or proof of optimality.",
        r"\[R(G)=\sum_\lambda\sum_{i,j}G^\lambda_{ij}"
        r"E^\lambda_{ij}(IP)\otimes E^\lambda_{ij}(OF).\]",
        r"The real split basis is adapted to $S_k\times S_\ell$, with labels "
        r"$(\alpha,u;\beta,a;r)$ and query factors first. All indices are zero-based. "
        "The labels below are copied from the source JSON, without regenerating Young paths.",
        "Source JSON: " + _tex_escape(source_name) + ".",
        "Source SHA-256: " + r"\texttt{" + _source_digest(source) + "}.",
        f"Displayed coefficients have {decimals} significant digits. Values with magnitude "
        f"below ${threshold:.17g}$ are displayed as zero, without asserting exact zeros. "
        "The original JSON and optional NPZ preserve every saved floating-point coefficient.",
        r"The Choi convention is unnormalized and "
        r"$F_\lambda=m_\lambda\sum_{i,j}G^\lambda_{ij}/d^{2\ell}$. "
        "Completing the scored operator can add fidelity; zero added score is not assumed.",
        r"\paragraph{Run metadata and diagnostics.}", r"\begin{verbatim}",
        # Escape this terminator so metadata strings cannot terminate a TeX environment.
        json.dumps(_metadata(run), indent=2, ensure_ascii=True, allow_nan=False).replace(
            r"\end{verbatim}", "[end-verbatim]"),
        r"\end{verbatim}", r"\paragraph{Block contributions.}",
        r"\begin{tabular}{c r r r}",
        r"$\lambda$ & $f^\lambda$ & $m_\lambda$ & Recomputed contribution \\", r"\hline",
    ]
    for block in _scored_blocks(run):
        lines.append(
            f"${shape_text(block['shape'], True)}$ & {block['specht_dim']} & "
            f"{block['unitary_dim']} & ${format_number(_block_score(block, run), decimals, latex=True)}$ "
            + r"\\"
        )
    lines += [r"\end{tabular}", "Sum of recomputed contributions: $"
              + format_number(sum(_block_score(b, run) for b in _scored_blocks(run)), decimals, latex=True) + "$."]
    for block in _scored_blocks(run):
        lines += [r"\paragraph{Sector $\lambda=" + shape_text(block["shape"], True) + "$ .}",
                  r"\begin{tabular}{r c r c r r}",
                  r"$i$ & $\alpha$ & $u$ & $\beta$ & $a$ & $r$ \\", r"\hline"]
        for i, label in enumerate(block["labels"]):
            lines.append(
                f"{i} & ${shape_text(label['alpha'], True)}$ & {label['u']} & "
                f"${shape_text(label['beta'], True)}$ & {label['a']} & {label['r']} " + r"\\"
            )
        matrix = decode_matrix(block["G"], block["specht_dim"])
        rows = [" & ".join(format_number(x, decimals, threshold, latex=True) for x in row)
                for row in matrix]
        lines += [r"\end{tabular}", r"\[G^\lambda\simeq\begin{pmatrix}",
                  (r" \\" + "\n").join(rows), r"\end{pmatrix}.\]"]
    return "\n".join(lines) + "\n"


def save_npz(path: Path, run: dict[str, Any], source: str) -> None:
    """Save all G entries and the entire source record without pickle objects."""
    payload: dict[str, np.ndarray] = {
        "source_json": np.asarray(source),
        "source_sha256": np.asarray(_source_digest(source)),
    }
    for index, block in enumerate(run["blocks"]):
        if "G" not in block:
            continue
        key = f"G_{index:04d}_lambda_" + "_".join(str(x) for x in block["shape"])
        payload[key] = decode_matrix(block["G"], block["specht_dim"])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        np.savez_compressed(stream, **payload)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path, help="Saved coherent split-schur-sdp-v1 JSON")
    parser.add_argument("--output", type=Path, help="Report path; otherwise write to stdout")
    parser.add_argument("--format", choices=("markdown", "latex"), default="markdown")
    parser.add_argument("--decimals", type=int, default=12, help="Significant digits in report only (1..17)")
    parser.add_argument("--display-threshold", type=float, default=0.0,
                        help="Report coefficients below this magnitude as zero; source data are unchanged")
    parser.add_argument("--npz", type=Path, help="Optional full-precision coefficient archive with original JSON")
    parser.add_argument("--allow-unvalidated", action="store_true",
                        help="Export failed/unvalidated numerical runs with a PROVISIONAL label")
    args = parser.parse_args(argv)
    if not 1 <= args.decimals <= 17:
        parser.error("--decimals must be between 1 and 17")
    if not math.isfinite(args.display_threshold) or args.display_threshold < 0:
        parser.error("--display-threshold must be finite and nonnegative")
    output_paths = [path.resolve() for path in (args.output, args.npz) if path is not None]
    if args.input.resolve() in output_paths or len(set(output_paths)) != len(output_paths):
        parser.error("Input JSON, report, and NPZ paths must be distinct")
    try:
        run, source = load_run(args.input, args.allow_unvalidated)
        renderer = markdown_export if args.format == "markdown" else latex_export
        report = renderer(run, source, args.input.name, args.decimals, args.display_threshold)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(report, encoding="utf-8")
            print(f"Wrote {args.output}")
        else:
            print(report)
        if args.npz:
            save_npz(args.npz, run, source)
            print(f"Wrote {args.npz}", file=sys.stderr if not args.output else sys.stdout)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"Export failed: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
