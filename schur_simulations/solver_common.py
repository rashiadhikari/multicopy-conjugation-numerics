"""Shared solver configuration, full-precision archives, and acceptance checks."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path
import time
from fractions import Fraction

import cvxpy as cp
import numpy as np

from schur_data import (antisymmetric_fidelity_bound, antisymmetric_completed_fidelity,
                        scalar_path_bound, sector_complement_data)


def json_safe(value):
    if isinstance(value, Fraction):
        return {"exact": str(value), "value": float(value)}
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_safe(x) for x in value]
    return value


def encode_matrix(value):
    value = np.asarray(value)
    result = {"real": value.real.tolist()}
    if np.iscomplexobj(value):
        result["imag"] = value.imag.tolist()
    return result


def source_hashes():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(__file__).parent.glob("*.py"))}


def environment():
    versions = {}
    for name in ("numpy", "scipy", "cvxpy", "clarabel", "scs"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {"python": platform.python_version(), "platform": platform.platform(),
            "packages": versions, "installed_solvers": cp.installed_solvers()}


def solver_options(solver, tolerance, max_iterations):
    if not np.isfinite(tolerance) or tolerance <= 0 or max_iterations <= 0:
        raise ValueError("Solver tolerance and iteration count must be positive")
    if solver == "CLARABEL":
        return {"tol_gap_abs": tolerance, "tol_gap_rel": tolerance,
                "tol_feas": tolerance, "max_iter": max_iterations}
    if solver == "SCS":
        return {"eps_abs": tolerance, "eps_rel": tolerance, "max_iters": max_iterations}
    raise ValueError("Supported reproducible configurations are CLARABEL and SCS")


def _eigen_min(value):
    value = np.asarray(value, dtype=float)
    return float(np.linalg.eigvalsh((value + value.T)/2)[0])


def diagnose(model, acceptance_tolerance):
    """Checks raw solver output; never clips, truncates, or repairs it silently."""
    missing = [str(key) for group in model["variables"].values()
               for key, variable in group.items()
               if variable.value is None or not np.isfinite(variable.value).all()]
    if missing or model["problem"].value is None:
        return {"validation_passed": False, "reason": "Missing or nonfinite solver data",
                "missing_variables": missing, "acceptance_tolerance": acceptance_tolerance}
    by_constraint = {}
    for name, constraints in model["named_constraints"].items():
        by_constraint[name] = max((float(np.max(np.abs(c.violation()))) for c in constraints), default=0.)
    expression_checks = {}
    min_eigs = [_eigen_min(v.value) for group in model["variables"].values() for v in group.values()]
    for name, expressions in model["expressions"].items():
        if name == "objective_by_sector":
            continue
        if name in ("trace_I", "trace_F"):
            expression_checks[name] = {"max_entry_residual": max(
                (float(np.max(np.abs(v.value))) for v in expressions.values()), default=0.)}
        else:
            minima = [_eigen_min(v.value) for v in expressions.values()]
            min_eigs.extend(minima)
            expression_checks[name] = {"min_slack_eigenvalue": min(minima, default=0.)}
    recomputed = float(sum(float(v.value) for v in model["expressions"]["objective_by_sector"].values()))
    error = abs(recomputed - float(model["problem"].value))
    violation = max(by_constraint.values(), default=0.)
    minimum = min(min_eigs, default=0.)
    passed = (model["problem"].status == cp.OPTIMAL and np.isfinite(recomputed)
              and violation <= acceptance_tolerance and minimum >= -acceptance_tolerance
              and error <= acceptance_tolerance)
    return {"validation_passed": bool(passed), "acceptance_tolerance": acceptance_tolerance,
            "max_constraint_violation": violation, "constraint_violations": by_constraint,
            "physical_expression_checks": expression_checks, "min_eigenvalue": minimum,
            "objective_recomputed": recomputed, "objective_discrepancy": error,
            "qualification": "Numerical feasibility checks; no interval-arithmetic certificate."}


def analytical_comparisons(data):
    bound, shapes = scalar_path_bound(data.d, data.k, data.ell)
    exact = None
    if data.k >= (data.d-1)*data.ell:
        exact = Fraction(1)
    elif data.ell == 1:
        exact = Fraction(data.k+1, data.d*(data.d-data.k))
    return json_safe({"scalar_path_upper_bound": bound, "scalar_path_maximizers": shapes,
                      "antisymmetric_branch_lower_bound": antisymmetric_fidelity_bound(data.d,data.k,data.ell),
                      "antisymmetric_completed_lower_bound": antisymmetric_completed_fidelity(data.d,data.k,data.ell),
                      "sector_complement": sector_complement_data(data.d,data.k,data.ell),
                      "known_exact_optimum": exact})


def run_model(model, data, *, mode="all", solver="CLARABEL", tolerance=1e-9,
              acceptance_tolerance=2e-6, max_iterations=None, verbose=False):
    solver = solver.upper()
    if solver not in cp.installed_solvers():
        raise ValueError(f"Solver {solver} is not installed; found {cp.installed_solvers()}")
    if not np.isfinite(acceptance_tolerance) or acceptance_tolerance <= 0:
        raise ValueError("Acceptance tolerance must be positive")
    options = solver_options(solver, tolerance, max_iterations if max_iterations is not None
                             else (500 if solver=="CLARABEL" else 200000))
    started = time.perf_counter()
    solve_error = None
    try:
        model["problem"].solve(solver=solver, verbose=verbose, **options)
    except cp.error.SolverError as exc:
        solve_error = str(exc)
    elapsed = time.perf_counter()-started
    diagnostics = diagnose(model, acceptance_tolerance)
    if solve_error:
        diagnostics.update(validation_passed=False, solver_error=solve_error)
    formulation = model["metadata"]["formulation"]
    payload = {"schema_version": "split-schur-sdp-v1",
               "parameters": {"d":data.d,"k":data.k,"ell":data.ell,"mode":mode,"formulation":formulation},
               "conventions": {"ordering":"IP:OF","global_order":"IPOF","basis":"real_split_Sk_x_Sell",
                               "index_origin":0,"choi_normalization":"unnormalized",
                               "label_order":["alpha","u","beta","a","r"],
                               "label_enumeration":["alpha","beta","r","a","u"]},
               "status": model["problem"].status, "solver":solver, "solver_options":options,
               "objective_value": (float(model["problem"].value) if model["problem"].value is not None
                                    and np.isfinite(model["problem"].value) else None),
               "elapsed_seconds":elapsed,"diagnostics":diagnostics,
               "analytical_comparisons":analytical_comparisons(data),
               "environment":environment(),"source_sha256":source_hashes(),
               "model_metadata":json_safe(model["metadata"]), "split_manifest":data.to_dict(),
               "blocks":[],"variables":{},"rank_one_diagnostics":{}}
    payload["conventions"]["basis_gauge"] = (
        "An arbitrary fixed real orthonormal subgroup-adapted basis, paired on IP and OF; "
        "no computational-basis intertwiners are supplied.")
    for name, values in model["variables"].items():
        payload["variables"][name] = [{"key":json_safe(key),"matrix":encode_matrix(v.value)}
                                      for key,v in values.items()
                                      if v.value is not None and np.isfinite(v.value).all()]
    for lam, sector in data.sectors.items():
        block = {"shape":list(lam),"specht_dim":sector.f,"unitary_dim":sector.m,
                 "labels":[label.to_dict() for label in sector.labels]}
        for name in ("G","A"):
            variable = model["variables"].get(name,{}).get(lam)
            if variable is not None and variable.value is not None and np.isfinite(variable.value).all():
                block[name] = encode_matrix(variable.value)
        contribution = model["expressions"]["objective_by_sector"].get(lam) if formulation!="full_dual" else None
        if contribution is not None and contribution.value is not None and np.isfinite(contribution.value):
            block["objective_contribution"] = float(contribution.value)
        payload["blocks"].append(block)
    if formulation == "coherent_primal" and diagnostics.get("validation_passed"):
        originals, candidates = {}, []
        for lam, variable in model["variables"]["G"].items():
            G = variable.value.copy()
            originals[lam] = G
            mass = float(G.sum())
            g = G.sum(axis=1)/np.sqrt(mass) if mass > 1e-14 else np.zeros(G.shape[0])
            # CVXPY's symmetric variable accepts this exactly symmetric product.
            variable.value = np.outer(g,g)
            candidates.append({"shape":list(lam),"g":encode_matrix(g),
                               "mass_before":mass,"mass_after":float(variable.value.sum()),
                               "min_eigenvalue_G_minus_ggT":_eigen_min(G-variable.value)})
        projected = diagnose(model, acceptance_tolerance)
        for lam,G in originals.items():
            model["variables"]["G"][lam].value = G
        payload["rank_one_diagnostics"] = {
            "formula":"g=G1/sqrt(1^T G1); zero vector if mass <= 1e-14",
            "qualification":"Candidate from floating-point optimizer; separately checked, not exact algebraic coefficients.",
            "blocks":candidates,"projected_diagnostics":projected}
    # Domain upper/exact checks apply to the global problem only. A restricted
    # sector may lie below the global lower bound or exact value legitimately.
    objective = payload["objective_value"]
    if objective is not None:
        upper = min(1., payload["analytical_comparisons"]["scalar_path_upper_bound"]["value"])
        checks = {"within_unit_interval": -acceptance_tolerance <= objective <= 1+acceptance_tolerance}
        if formulation != "full_dual":
            checks["below_analytical_upper"] = objective <= upper + acceptance_tolerance
        exact = payload["analytical_comparisons"]["known_exact_optimum"]
        if exact is not None and mode=="all":
            checks["matches_known_exact_optimum"] = abs(objective-exact["value"]) <= acceptance_tolerance
        if mode == "all":
            references = payload["analytical_comparisons"]
            lower = references["sector_complement"]["completed_mixed_fidelity"]["value"]
            antisymmetric = references["antisymmetric_completed_lower_bound"]
            if antisymmetric is not None:
                lower = max(lower, antisymmetric["value"])
            checks["above_constructive_lower_bound"] = objective >= lower - acceptance_tolerance
        payload["diagnostics"]["analytical_checks"] = checks
        payload["diagnostics"]["validation_passed"] &= all(checks.values())
    return payload


def write_result(payload, path, *, force=False):
    path = Path(path)
    if path.exists() and not force:
        raise FileExistsError(f"Refusing to overwrite {path}; use --force")
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(payload,indent=2,allow_nan=False)+"\n")
