#!/usr/bin/env python3
"""External strict Clarabel retry driver; production model and gates unchanged.

Only the solver-option factory is temporarily wrapped in this process so the
unchanged production run_model records the exact options it actually passes.
No package file is edited. This driver's hash is saved with every archive.
Use --dry-run to validate option names/types without building or solving SDP.
"""
from __future__ import annotations

import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "schur_simulations"
sys.path.insert(0, str(PKG))
from coherent_models import build_coherent_primal
from full_models import build_full_dual, build_full_primal
from schur_data import build_schur_data, wrapped_shape
import solver_common
from cvxpy.reductions.solvers.conic_solvers.clarabel_conif import CLARABEL

REFINEMENT = {
    "max_threads": 1,
    "iterative_refinement_enable": True,
    "iterative_refinement_reltol": 1e-14,
    "iterative_refinement_abstol": 1e-14,
    "iterative_refinement_max_iter": 50,
}
PROFILES = {
    "refinement": REFINEMENT,
    "low_regularization": REFINEMENT | {
        "static_regularization_constant": 1e-10,
        "dynamic_regularization_eps": 1e-15,
        "dynamic_regularization_delta": 1e-9,
    },
    "qdldl": REFINEMENT | {"direct_solve_method": "qdldl"},
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True)
    parser.add_argument("--method", choices=("coherent", "wrapped", "full_primal", "full_dual"), default="coherent")
    parser.add_argument("--profile", choices=PROFILES, default="refinement")
    parser.add_argument("--tolerance", type=float, default=1e-10)
    parser.add_argument("--acceptance-tolerance", type=float, default=2e-8)
    parser.add_argument("--max-iterations", type=int, default=500)
    parser.add_argument("--output", help="Bundle-relative output JSON; defaults to a profile-specific fresh directory")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not math.isfinite(args.tolerance) or not 0 < args.tolerance <= 1e-10:
        parser.error("Retry solver tolerance must be positive and no looser than 1e-10")
    if not math.isfinite(args.acceptance_tolerance) or not 0 < args.acceptance_tolerance <= 2e-8:
        parser.error("Retry acceptance tolerance must be positive and no looser than 2e-8")
    if args.max_iterations < 500:
        parser.error("Retry iteration budget must be at least the baseline 500")
    cases = json.loads((PKG / "cases.json").read_text())["historical"]
    matches = [case for case in cases if case["id"] == args.case]
    if len(matches) != 1:
        parser.error("--case must name one historical case in cases.json")
    case = matches[0]
    output = ROOT / (args.output or f"schur_simulations/results/retry_clarabel_{args.profile}/{args.case}_{args.method}_CLARABEL.json")
    if output.exists() and not args.dry_run:
        parser.error(f"Refusing to overwrite existing archive: {output}")
    original_factory = solver_common.solver_options
    base = original_factory("CLARABEL", args.tolerance, args.max_iterations)
    options = base | PROFILES[args.profile]
    # Calls the installed adapter's settings parser only: no model or solver.
    CLARABEL.parse_solver_opts(True, dict(options))
    provenance = {
        "driver": str(Path(__file__).relative_to(ROOT)),
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "profile": args.profile,
        "argv": sys.argv[1:],
        "base_options": base,
        "extra_options": PROFILES[args.profile],
        "mechanism": "Temporarily wrap solver_common.solver_options in this process; production run_model receives and archives the merged dictionary.",
        "unchanged_components": "Production model builders, objective, constraints, source files, diagnostics, status acceptance, and rank-one candidate processing.",
        "tolerance_policy": "tol_gap_abs/tol_gap_rel/tol_feas <=1e-10; acceptance <=2e-8; no status or diagnostic override.",
    }
    print(json.dumps({"case": case["id"], "method": args.method, "output": str(output),
                      "solver_options": options, "external_driver": provenance}, indent=2), flush=True)
    if args.dry_run:
        return 0
    data = build_schur_data(case["d"], case["k"], case["ell"])
    if args.method in ("coherent", "wrapped"):
        active = (wrapped_shape(data.N, data.d),) if args.method == "wrapped" else None
        model = build_coherent_primal(data, active)
    else:
        model = (build_full_dual if args.method == "full_dual" else build_full_primal)(data)

    def strict_options(solver, tolerance, max_iterations):
        actual = original_factory(solver, tolerance, max_iterations)
        if solver != "CLARABEL" or actual != base:
            raise ValueError("Unexpected production solver request")
        return actual | PROFILES[args.profile]

    solver_common.solver_options = strict_options
    try:
        payload = solver_common.run_model(
            model, data, mode="wrapped" if args.method == "wrapped" else "all",
            solver="CLARABEL", tolerance=args.tolerance,
            acceptance_tolerance=args.acceptance_tolerance,
            max_iterations=args.max_iterations, verbose=True)
    finally:
        solver_common.solver_options = original_factory
    if payload["solver_options"] != options:
        raise RuntimeError("Archived solver options differ from requested options")
    payload["external_driver"] = provenance
    stats = model["problem"].solver_stats
    payload["external_solver_stats"] = {
        "num_iters": stats.num_iters if stats else None,
        "solve_time": stats.solve_time if stats else None,
        "setup_time": stats.setup_time if stats else None,
    }
    payload["batch_case_id"] = case["id"]
    payload["batch_method"] = args.method
    payload["batch_policy"] = {"allow_large": False, "estimate_only": False,
                               "external_strict_solver_retry": True}
    solver_common.write_result(payload, output)
    print(json.dumps({"archive": str(output), "status": payload["status"],
                      "validation_passed": payload["diagnostics"]["validation_passed"],
                      "objective_value": payload["objective_value"]}), flush=True)
    return 0 if payload["diagnostics"]["validation_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
