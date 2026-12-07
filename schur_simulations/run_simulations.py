#!/usr/bin/env python3
"""Run reproducible case suites, or collect existing archives without solving.

Each requested case/method gets an explicit record. Skipped resources, missing
archives, stale archives, and failed numerical checks are never reported as
successful simulations. Summary values are numerical evidence, not rigorous
interval-arithmetic bounds.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import sys

from coherent_models import build_coherent_primal, estimate_coherent_resources
from full_models import build_full_primal, build_full_dual, estimate_full_resources
from schur_data import build_schur_data, wrapped_shape
from solver_common import run_model, solver_options, source_hashes, write_result


METHODS = ("coherent", "wrapped", "full_primal", "full_dual")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", choices=("validation", "historical"), default="validation")
    p.add_argument("--case", action="append", default=[], help="Run only this case ID; repeat for more IDs")
    p.add_argument("--cases-file", type=Path, default=Path(__file__).with_name("cases.json"))
    p.add_argument("--formulations", default="coherent,wrapped,full_dual",
                   help="Comma-separated coherent,wrapped,full_primal,full_dual")
    p.add_argument("--solver", choices=("CLARABEL", "SCS"), default="CLARABEL")
    p.add_argument("--output-dir", type=Path, default=Path("results"))
    group = p.add_mutually_exclusive_group()
    group.add_argument("--estimate-only", action="store_true")
    group.add_argument("--collect-only", action="store_true", help="Summarize existing archives without solving")
    p.add_argument("--allow-large", action="store_true")
    p.add_argument("--force", action="store_true", help="Replace archives instead of resuming compatible records")
    p.add_argument("--tolerance", type=float, default=1e-9)
    p.add_argument("--acceptance-tolerance", type=float, default=2e-6)
    p.add_argument("--max-iterations", type=int)
    p.add_argument("--verbose", action="store_true")
    return p


def load_cases(path, suite, selected):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    cases = raw.get(suite)
    if not isinstance(cases, list):
        raise ValueError(f"cases.json must contain the list {suite!r}")
    seen = set()
    for case in cases:
        case_id = case.get("id")
        if not isinstance(case_id, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", case_id):
            raise ValueError("Case IDs must contain only letters, digits, underscores, dots or hyphens")
        if case_id in seen:
            raise ValueError(f"Duplicate case ID: {case_id}")
        seen.add(case_id)
        for name, minimum in (("d", 2), ("k", 1), ("ell", 1)):
            if type(case.get(name)) is not int or case[name] < minimum:
                raise ValueError(f"Case {case_id} has invalid {name}")
    unknown = set(selected) - seen
    if unknown:
        raise ValueError(f"Unknown case IDs in {suite}: {sorted(unknown)}")
    result = [case for case in cases if not selected or case["id"] in selected]
    if not result:
        raise ValueError("The selected suite is empty")
    return result


def request_spec(case, method, args, hashes):
    mode = "wrapped" if method == "wrapped" else "all"
    formulation = "coherent_primal" if method in ("coherent", "wrapped") else method
    iterations = args.max_iterations or (500 if args.solver == "CLARABEL" else 200000)
    return {
        "parameters": {key: case[key] for key in ("d", "k", "ell")} | {
            "mode": mode, "formulation": formulation,
        },
        "solver": args.solver,
        "solver_options": solver_options(args.solver, args.tolerance, iterations),
        "acceptance_tolerance": args.acceptance_tolerance,
        "source_sha256": hashes,
    }


def compatibility_errors(record, spec):
    errors = []
    for name in ("parameters", "solver", "solver_options", "source_sha256"):
        if record.get(name) != spec[name]:
            errors.append(name)
    if record.get("diagnostics", {}).get("acceptance_tolerance") != spec["acceptance_tolerance"]:
        errors.append("acceptance_tolerance")
    return errors


def _empty_record(spec, status, reason, estimate=None):
    return {
        "schema_version": "split-schur-batch-record-v1",
        "parameters": spec["parameters"], "solver": spec["solver"],
        "solver_options": spec["solver_options"], "source_sha256": spec["source_sha256"],
        "status": status, "reason": reason, "objective_value": None,
        "diagnostics": {"validation_passed": False, "acceptance_tolerance": spec["acceptance_tolerance"]},
        "resource_estimate": estimate,
    }


def _entry(case, method, path, record, state, reason=None):
    return {
        "case_id": case["id"], "d": case["d"], "k": case["k"], "ell": case["ell"],
        "method": method, "archive": str(path), "collection_state": state,
        "status": record.get("status"), "objective_value": record.get("objective_value"),
        "validation_passed": bool(record.get("diagnostics", {}).get("validation_passed") is True
                                  and state not in ("missing", "stale", "unreadable")),
        "diagnostics": record.get("diagnostics", {}),
        "reason": reason or record.get("reason"),
        "resource_estimate": record.get("resource_estimate")
                             or record.get("model_metadata", {}).get("resource_estimate"),
    }


def process_case(case, method, args, hashes):
    spec = request_spec(case, method, args, hashes)
    suffix = "_estimate" if args.estimate_only else ""
    path = args.output_dir / f"{case['id']}_{method}_{args.solver}{suffix}.json"
    if path.exists() and (not args.force or args.collect_only):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            if args.collect_only:
                return _entry(case, method, path, {}, "unreadable", str(exc))
            raise ValueError(f"Unreadable archive {path}; use --force to replace it: {exc}") from exc
        errors = compatibility_errors(record, spec)
        if errors:
            reason = "Archive does not match current " + ", ".join(errors)
            if args.collect_only:
                return _entry(case, method, path, record, "stale", reason)
            raise ValueError(f"{path}: {reason}; use --force to replace it")
        # A previous resource skip may be retried with a newly explicit override.
        retry_resource = record.get("status") == "resource_skipped" and args.allow_large and not args.collect_only
        if not retry_resource:
            return _entry(case, method, path, record, "resumed" if not args.collect_only else "collected")
    if args.collect_only:
        return _entry(case, method, path, {}, "missing", "No archive exists for this requested simulation")
    estimate = None
    try:
        data = build_schur_data(case["d"], case["k"], case["ell"],
                                max_sector_dimension=None if args.allow_large else 400)
        active = (wrapped_shape(data.N, data.d),) if method == "wrapped" else None
        estimate = (estimate_coherent_resources(data, active) if method in ("coherent", "wrapped")
                    else estimate_full_resources(data, method))
        if args.estimate_only:
            record = _empty_record(spec, "estimated", "No optimization was run", estimate)
        else:
            if method in ("coherent", "wrapped"):
                model = build_coherent_primal(data, active, allow_large=args.allow_large)
            else:
                builder = build_full_primal if method == "full_primal" else build_full_dual
                model = builder(data, allow_large=args.allow_large)
            record = run_model(model, data, mode=spec["parameters"]["mode"], solver=args.solver,
                               tolerance=args.tolerance, acceptance_tolerance=args.acceptance_tolerance,
                               max_iterations=args.max_iterations, verbose=args.verbose)
    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}"
        resource = isinstance(exc, MemoryError) or "resource guard" in message or "above cap" in message
        record = _empty_record(spec, "resource_skipped" if resource else "error", message, estimate)
    record["batch_case_id"] = case["id"]
    record["batch_method"] = method
    record["batch_policy"] = {"allow_large": args.allow_large, "estimate_only": args.estimate_only}
    write_result(record, path, force=args.force or path.exists())
    return _entry(case, method, path, record, "written")


def summarize(cases, entries, args):
    comparisons = []
    by_case = {case["id"]: {} for case in cases}
    for entry in entries:
        by_case[entry["case_id"]][entry["method"]] = entry
    for case in cases:
        row = by_case[case["id"]]
        for primal, label in (("full_primal", "unrestricted_primal_dual_gap"),
                              ("coherent", "coherent_to_full_dual_gap")):
            left, right = row.get(primal), row.get("full_dual")
            ready = left and right and left["validation_passed"] and right["validation_passed"]
            if ready and left["objective_value"] is not None and right["objective_value"] is not None:
                gap = right["objective_value"] - left["objective_value"]
                tolerance = 2 * args.acceptance_tolerance
                comparisons.append({
                    "case_id": case["id"], "comparison": label, "gap": gap,
                    "consistent_with_nonnegative_gap": gap >= -tolerance,
                    "gap_closed_at_acceptance_tolerance": abs(gap) <= tolerance,
                    "comparison_tolerance": tolerance,
                    "qualification": (
                        "Unrestricted primal versus independent full dual; does not rely on coherent exactness. "
                        "Both solutions satisfy numerical checks only."
                        if primal == "full_primal" else
                        "Coherent scored-subcomb versus independent full dual. Calling the coherent program "
                        "the unrestricted optimum relies on the coherent-exactness theorem; this comparison "
                        "alone does not prove that theorem. Numerical checks only."
                    ),
                })
    successful = (all(e["status"] == "estimated" for e in entries) if args.estimate_only
                  else all(e["validation_passed"] for e in entries))
    successful &= all(c["consistent_with_nonnegative_gap"] for c in comparisons)
    return {
        "schema_version": "split-schur-batch-summary-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "suite": args.suite, "solver": args.solver,
        "all_requested_work_succeeded": bool(successful),
        "estimate_only": args.estimate_only, "collect_only": args.collect_only,
        "qualification": "Numerical evidence only. Missing, stale, resource-skipped, or unvalidated "
                         "results do not count as passing. No rigorous interval-arithmetic certificates.",
        "entries": entries, "comparisons": comparisons,
    }


def markdown_summary(summary):
    lines = ["# Simulation run summary", "", summary["qualification"], "",
             f"Suite: {summary['suite']}; solver: {summary['solver']}. "
             f"All requested work succeeded: {summary['all_requested_work_succeeded']}.", "",
             "| Case | Method | Numerical objective | Validation | Status | Archive |",
             "|---|---|---:|---|---|---|"]
    for entry in summary["entries"]:
        value = entry["objective_value"]
        value = "—" if value is None else f"{value:.12g}"
        status = str(entry["status"] or entry["collection_state"])
        if entry["collection_state"] in ("stale", "missing", "unreadable"):
            status = entry["collection_state"]
        lines.append(f"| {entry['case_id']} | {entry['method']} | {value} | "
                     f"{entry['validation_passed']} | {status} | `{Path(entry['archive']).name}` |")
    lines += ["", "Displayed objectives are rounded; each archive preserves the full saved floating-point data.", ""]
    for entry in summary["entries"]:
        if entry["reason"]:
            lines.append(f"- {entry['case_id']} / {entry['method']}: {entry['reason']}")
    lines += ["", "## Primal and dual comparisons", ""]
    if not summary["comparisons"]:
        lines.append("No compatible pair of validated archives was available; no gap is reported.")
    for comparison in summary["comparisons"]:
        lines += [f"- {comparison['case_id']} / {comparison['comparison']}: "
                  f"gap = {comparison['gap']:.12g}; closes at the stated tolerance: "
                  f"{comparison['gap_closed_at_acceptance_tolerance']}. " + comparison["qualification"]]
    return "\n".join(lines) + "\n"


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    methods = args.formulations.split(",")
    if not methods or len(set(methods)) != len(methods) or any(m not in METHODS for m in methods):
        p.error("--formulations must be a nonempty list of distinct supported methods")
    if any(not math.isfinite(x) or x <= 0 for x in (args.tolerance, args.acceptance_tolerance)):
        p.error("Tolerances must be finite and positive")
    if args.max_iterations is not None and args.max_iterations <= 0:
        p.error("--max-iterations must be positive")
    try:
        cases = load_cases(args.cases_file, args.suite, args.case)
        hashes = source_hashes()
        entries = []
        for case in cases:
            for method in methods:
                print(f"{case['id']}: {method}", flush=True)
                entries.append(process_case(case, method, args, hashes))
        summary = summarize(cases, entries, args)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        suffix = "_estimate" if args.estimate_only else ""
        stem = f"summary_{args.suite}_{args.solver}{suffix}"
        json_path = args.output_dir / f"{stem}.json"
        json_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        md_path = args.output_dir / f"{stem}.md"
        md_path.write_text(markdown_summary(summary), encoding="utf-8")
        print(f"Wrote {json_path} and {md_path}")
        return 0 if summary["all_requested_work_succeeded"] else 2
    except (ValueError, OSError, KeyError) as exc:
        print(f"Batch failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
