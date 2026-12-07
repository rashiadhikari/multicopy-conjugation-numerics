#!/usr/bin/env python3
"""Check production coefficient maps against directly indexed manuscript formulas.

This isolated audit builds no solver problem and performs no optimisation.  Its
reference maps read individual split labels, not production groups, selection
matrices, or production partial-trace helpers.  The full trace is checked on
arbitrary symmetric blocks and on an independently embedded coherent family.

Run with the pinned numerical environment, for example:
    /path/to/.venv/bin/python check_formula_maps.py

The JSON report is written beside this script unless --output is supplied.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
import traceback

AUDIT_DIR = Path(__file__).resolve().parent
PACKAGE_DIR = AUDIT_DIR.parent / "schur_simulations"
sys.path.insert(0, str(PACKAGE_DIR))

import cvxpy as cp
import numpy as np

from coherent_models import coherent_B
from full_models import omega_block, trace_F_block, trace_I_block
from schur_data import build_schur_data, lr_coefficient


def symmetric_random(rng, n):
    matrix = rng.standard_normal((n, n))
    return (matrix + matrix.T) / 2


def coherent_b_reference(data, lam, alpha, matrix):
    """Literal corr-S1: match alpha,beta,a,r; retain query indices u,v."""
    sector = data.sectors[lam]
    fa = data.f_query[alpha]
    result = np.zeros((sector.f * fa, sector.f * fa))
    coefficient = sector.m / data.m_query[alpha]
    for j, left in enumerate(sector.labels):
        if left.alpha != alpha:
            continue
        for jp, right in enumerate(sector.labels):
            if (right.alpha == alpha and left.beta == right.beta
                    and left.a == right.a and left.r == right.r):
                result[j * fa + left.u, jp * fa + right.u] += (
                    coefficient * matrix[j, jp])
    return result


def target_trace_reference(data, beta, auxiliary):
    """Literal sum_lambda corr-S2, using both labels of every matrix entry."""
    fb = data.f_target[beta]
    result = np.zeros((fb, fb))
    for lam, sector in data.sectors.items():
        coefficient = sector.m / data.m_target[beta]
        for j, left in enumerate(sector.labels):
            if left.beta != beta:
                continue
            for jp, right in enumerate(sector.labels):
                if (right.beta == beta and left.alpha == right.alpha
                        and left.u == right.u and left.r == right.r):
                    result[left.a, right.a] += coefficient * auxiliary[lam][j, jp]
    return result


def full_trace_reference(data, lam, alpha, blocks):
    """Literal corr-P8 left side, in flattened (p,u),(q,v) coordinates."""
    fl = data.sectors[lam].f
    fa = data.f_query[alpha]
    result = np.zeros((fl * fa, fl * fa))
    for mu, sector in data.sectors.items():
        fm = sector.f
        coefficient = sector.m / data.m_query[alpha]
        matrix = blocks[(lam, mu)]
        for j, left in enumerate(sector.labels):
            if left.alpha != alpha:
                continue
            for jp, right in enumerate(sector.labels):
                if not (right.alpha == alpha and left.beta == right.beta
                        and left.a == right.a and left.r == right.r):
                    continue
                for p in range(fl):
                    for q in range(fl):
                        result[p * fa + left.u, q * fa + right.u] += (
                            coefficient * matrix[p * fm + j, q * fm + jp])
    return result


def coherent_embedding(data, coefficients):
    """Build X^lambda,mu for R(G) directly from |j,j><j',j'| entries."""
    result = {}
    for lam, left in data.sectors.items():
        for mu, right in data.sectors.items():
            matrix = np.zeros((left.f * right.f, left.f * right.f))
            if lam == mu:
                for j in range(left.f):
                    for jp in range(left.f):
                        matrix[j * left.f + j, jp * left.f + jp] = (
                            coefficients[lam][j, jp])
            result[(lam, mu)] = matrix
    return result


def matched_objective_reference(data, blocks):
    """Direct matched-entry physical score from eq:full-objective."""
    result = 0.0
    for lam, sector in data.sectors.items():
        matrix = blocks[(lam, lam)]
        for j in range(sector.f):
            for jp in range(sector.f):
                result += (sector.m / data.d ** (2 * data.ell)
                           * matrix[j * sector.f + j, jp * sector.f + jp])
    return result


def weighted_omega_objective(data, blocks):
    """Physical trace with the production Omega, including irrep trace weights."""
    result = 0.0
    for lam, left in data.sectors.items():
        for mu, right in data.sectors.items():
            omega = omega_block(data, lam, mu)
            # Tr(Omega X) = sum_ab Omega_ab X_ba; both irrep identities trace.
            result += (left.m * right.m
                       * float(omega.multiply(blocks[(lam, mu)].T).sum()))
    return result


def check_case(parameters, seed, tolerance):
    data = build_schur_data(*parameters)
    rng = np.random.default_rng(seed)
    checks = []

    def compare(name, actual, expected, **context):
        actual, expected = np.asarray(actual), np.asarray(expected)
        same_shape = actual.shape == expected.shape
        finite = bool(np.isfinite(actual).all() and np.isfinite(expected).all())
        error = (float(np.max(np.abs(actual - expected), initial=0.0))
                 if same_shape and finite else None)
        checks.append({"name": name, **context, "shape": list(actual.shape),
                       "max_absolute_error": error,
                       "passed": bool(error is not None and error <= tolerance)})

    coefficients = {}
    for lam, sector in data.sectors.items():
        factor = rng.standard_normal((sector.f, sector.f))
        coefficients[lam] = factor @ factor.T / sector.f
    auxiliary = {lam: symmetric_random(rng, sector.f)
                 for lam, sector in data.sectors.items()}
    arbitrary_blocks = {
        (lam, mu): symmetric_random(rng, left.f * right.f)
        for lam, left in data.sectors.items()
        for mu, right in data.sectors.items()
    }
    embedded = coherent_embedding(data, coefficients)

    for lam in data.sectors:
        for alpha in data.query_shapes:
            context = {"lambda": list(lam), "alpha": list(alpha)}
            expected = coherent_b_reference(data, lam, alpha, coefficients[lam])
            actual = coherent_B(data, lam, alpha, cp.Constant(coefficients[lam])).value
            compare("coherent_B_vs_corr_S1", actual, expected, **context)
            compare("full_trace_vs_corr_P8",
                    trace_F_block(data, lam, alpha, arbitrary_blocks).value,
                    full_trace_reference(data, lam, alpha, arbitrary_blocks), **context)
            embedded_trace = trace_F_block(data, lam, alpha, embedded).value
            compare("coherent_embedding_full_trace_vs_corr_S1",
                    embedded_trace, expected, **context)
            compare("coherent_embedding_full_trace_vs_coherent_B",
                    embedded_trace, actual, **context)

    for beta in data.target_shapes:
        compare("target_trace_vs_corr_S2", trace_I_block(data, beta, auxiliary).value,
                target_trace_reference(data, beta, auxiliary), beta=list(beta))

    coherent_score = sum(data.sectors[lam].m / data.d ** (2 * data.ell)
                         * float(cp.sum(cp.Constant(matrix)).value)
                         for lam, matrix in coefficients.items())
    embedded_score = weighted_omega_objective(data, embedded)
    arbitrary_score = weighted_omega_objective(data, arbitrary_blocks)
    compare("coherent_objective_vs_physical_weighted_Omega",
            coherent_score, embedded_score)
    compare("coherent_objective_vs_matched_entry_formula",
            coherent_score, matched_objective_reference(data, embedded))
    compare("arbitrary_full_objective_vs_matched_entry_formula",
            arbitrary_score, matched_objective_reference(data, arbitrary_blocks))

    multiplicity = None
    if parameters == (3, 3, 3):
        shape = (3, 2, 1)
        selected = [label for label in data.sectors[shape].labels
                    if label.alpha == (2, 1) and label.beta == (2, 1)]
        count = lr_coefficient((2, 1), (2, 1), shape)
        multiplicity = {"alpha": [2, 1], "beta": [2, 1], "lambda": list(shape),
                        "coefficient": count, "label_count": len(selected),
                        "labels_per_copy": {str(r): sum(label.r == r for label in selected)
                                            for r in sorted({label.r for label in selected})}}
        compare("required_LR_multiplicity_two", count, 2)
        compare("required_LR_copy_label_count", len(selected), 8)
        compare("required_LR_copy_indices", sorted({label.r for label in selected}), [0, 1])
        for r in (0, 1):
            compare("required_LR_labels_per_copy", sum(label.r == r for label in selected),
                    4, copy=r)
        compare("required_nontrivial_query_dimension", data.f_query[(2, 1)], 2)
        compare("required_nontrivial_target_dimension", data.f_target[(2, 1)], 2)

    return {
        "parameters": {"d": data.d, "k": data.k, "ell": data.ell},
        "seed": seed,
        "sector_count": len(data.sectors),
        "coefficient_dimensions": [sector.f for sector in data.sectors.values()],
        "max_query_multiplicity_dimension": max(data.f_query.values()),
        "max_target_multiplicity_dimension": max(data.f_target.values()),
        "input_matrices": "PSD coherent G; generic real symmetric A and full X",
        "LR_multiplicity_probe": multiplicity,
        "coherent_score_of_test_data": coherent_score,
        "note": "Test arrays need not satisfy causal normalization; this checks linear maps, not fidelities.",
        "check_count": len(checks),
        "max_absolute_error": max(check["max_absolute_error"] or 0.0 for check in checks),
        "passed": all(check["passed"] for check in checks),
        "checks": checks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=AUDIT_DIR / "formula_map_check.json")
    parser.add_argument("--tolerance", type=float, default=1e-11)
    parser.add_argument("--seed", type=int, default=20261013)
    args = parser.parse_args()
    if not np.isfinite(args.tolerance) or args.tolerance <= 0:
        parser.error("--tolerance must be finite and positive")

    sources = [Path(__file__).resolve()] + [PACKAGE_DIR / name for name in
               ("schur_data.py", "coherent_models.py", "full_models.py")]
    report = {
        "schema": "table1-manuscript-formula-map-check-v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "tolerance": args.tolerance,
        "comparison": "absolute entrywise errors; no optimization or numerical rank decisions",
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "cvxpy": cp.__version__},
        "source_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in sources},
        "cases": [],
    }
    for index, parameters in enumerate(((4, 2, 2), (3, 3, 3))):
        try:
            result = check_case(parameters, args.seed + index, args.tolerance)
        except Exception:
            result = {"parameters": dict(zip(("d", "k", "ell"), parameters)),
                      "passed": False, "error": traceback.format_exc()}
        report["cases"].append(result)
    report["passed"] = all(case["passed"] for case in report["cases"])
    report["check_count"] = sum(case.get("check_count", 0) for case in report["cases"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"passed": report["passed"], "check_count": report["check_count"],
                      "output": str(args.output.resolve()),
                      "case_errors": [case.get("max_absolute_error") for case in report["cases"]]}))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
