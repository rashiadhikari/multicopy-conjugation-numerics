#!/usr/bin/env python3
"""Replay the displayed coherent/full/dual solves without replacing evidence.

Each worker uses the unchanged production models, the selected archive's exact
solver options and acceptance tolerance, and a new output path. Pending cells
are explicitly excluded. Run from any directory with the pinned environment.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import time

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PKG = ROOT / "schur_simulations"
LEDGER = ROOT / "reports" / "accepted_results.json"
TABLE = ROOT / "reports" / "manuscript_table.csv"
METHODS = ("coherent", "full_primal", "full_dual")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def stop_worker(process):
    # Only signal the new process group created for this solver run.
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def worker(reference_path, output_path, manuscript=None):
    sys.path.insert(0, str(PKG))
    from coherent_models import build_coherent_primal
    from full_models import build_full_primal, build_full_dual
    from schur_data import build_schur_data
    import solver_common

    reference = json.loads(reference_path.read_text())
    if not reference.get("diagnostics", {}).get("validation_passed"):
        raise ValueError("Replay source is not an accepted numerical archive")
    if solver_common.source_hashes() != reference["source_sha256"]:
        raise ValueError("Current production hashes differ from selected source")
    if output_path.exists():
        raise FileExistsError(output_path)
    parameters = reference["parameters"]
    data = build_schur_data(*(parameters[key] for key in ("d", "k", "ell")))
    builder = {"coherent_primal": build_coherent_primal,
               "full_primal": build_full_primal,
               "full_dual": build_full_dual}[parameters["formulation"]]
    model = builder(data)
    options = reference["solver_options"]
    solver = reference["solver"]
    tolerance = options["tol_gap_abs" if solver == "CLARABEL" else "eps_abs"]
    max_iterations = options["max_iter" if solver == "CLARABEL" else "max_iters"]
    original = solver_common.solver_options

    def replay_options(requested_solver, requested_tolerance, requested_iterations):
        if (requested_solver, requested_tolerance, requested_iterations) != (
                solver, tolerance, max_iterations):
            raise ValueError("Unexpected solver request during replay")
        return dict(options)

    solver_common.solver_options = replay_options
    try:
        payload = solver_common.run_model(
            model, data, mode="all", solver=solver, tolerance=tolerance,
            acceptance_tolerance=reference["diagnostics"]["acceptance_tolerance"],
            max_iterations=max_iterations, verbose=True)
    finally:
        solver_common.solver_options = original
    payload["verification_provenance"] = {
        "reference_archive": str(reference_path.relative_to(ROOT)),
        "reference_archive_sha256": sha(reference_path),
        "runner_sha256": sha(__file__),
        "table_snapshot_sha256": sha(TABLE),
        "manuscript_sha256": sha(manuscript) if manuscript is not None else None,
        "solver_options_replayed_exactly": payload["solver_options"] == options,
        "production_hashes_match_reference": payload["source_sha256"] == reference["source_sha256"],
        "reference_objective": reference["objective_value"],
        "objective_difference": (payload["objective_value"] - reference["objective_value"]
                                 if payload["objective_value"] is not None else None),
        "thread_limits": {key: os.environ[key] for key in
                          ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")},
    }
    solver_common.write_result(payload, output_path)
    return 0 if payload["diagnostics"]["validation_passed"] else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs" / "replay",
                        help="Write fresh runs and logs here; archived runs are never overwritten")
    parser.add_argument("--manuscript", type=Path, help="Optionally record the hash of a supplied manuscript")
    parser.add_argument("--case", action="append", default=[], help="Repeat to select several cases")
    parser.add_argument("--formulations", default=",".join(METHODS), help="Comma-separated subset of coherent,full_primal,full_dual")
    parser.add_argument("--list", action="store_true", help="List selected runs without importing a solver or writing files")
    parser.add_argument("--wall-seconds", type=float, default=1800)
    parser.add_argument("--rss-limit-gib", type=float, default=22)
    args = parser.parse_args()
    if args.manuscript is not None:
        args.manuscript = args.manuscript.resolve()
        if not args.manuscript.is_file():
            parser.error(f"Cannot read supplied manuscript: {args.manuscript}")
    if args.worker:
        if args.output is None:
            parser.error("--worker requires --output")
        return worker(args.worker.resolve(), args.output.resolve(), args.manuscript)
    methods = args.formulations.split(",")
    if len(set(methods)) != len(methods) or any(method not in METHODS for method in methods):
        parser.error("--formulations must be a nonempty comma-separated subset")
    if not all(0 < n < float("inf") for n in (args.wall_seconds, args.rss_limit_gib)):
        parser.error("Resource limits must be finite and positive")
    ledger = json.loads(LEDGER.read_text())
    if set(args.case) - set(ledger["cases"]):
        parser.error("Unknown case: " + ", ".join(sorted(set(args.case) - set(ledger["cases"]))))
    jobs, pending = [], []
    for case, row in ledger["cases"].items():
        if args.case and case not in args.case:
            continue
        for method in methods:
            value = row["values"][method]
            if not value["accepted"]:
                pending.append({"case": case, "method": method,
                                "reason": "No printed numerical value; remains pending"})
                continue
            reference_path = ROOT / value["archive"]
            reference = json.loads(reference_path.read_text())
            jobs.append((reference.get("elapsed_seconds", 0), case, method, reference_path))
    jobs.sort()
    if not jobs:
        parser.error("No accepted solver records match this selection.")
    if args.list:
        print(json.dumps({"planned": [{"case": case, "method": method,
                                        "reference": str(reference.relative_to(ROOT))}
                                       for _, case, method, reference in jobs],
                          "pending_not_replayed": pending}, indent=2))
        return 0
    output_root = args.output_dir.resolve()
    if output_root.is_relative_to(HERE) or output_root.is_relative_to(PKG / "results"):
        parser.error("Choose a new output directory outside the archived results.")
    inventory_path = output_root / "fresh_run_inventory.json"
    inventory = {"started_utc": datetime.now(timezone.utc).isoformat(),
                 "python": sys.version, "executable": sys.executable,
                 "platform": platform.platform(),
                 "runner_sha256": sha(__file__), "ledger_sha256": sha(LEDGER),
                 "table_snapshot_sha256": sha(TABLE),
                 "manuscript_sha256": sha(args.manuscript) if args.manuscript is not None else None,
                 "pending_cells": pending, "runs": [],
                 "controls": {"sequential_workers": True,
                              "wall_seconds_per_worker": args.wall_seconds,
                              "rss_limit_gib": args.rss_limit_gib}}
    sample_rss = True
    for _, case, method, reference_path in jobs:
        reference = json.loads(reference_path.read_text())
        output = output_root / "fresh_runs" / f"{case}_{method}_{reference['solver']}.json"
        log_path = output_root / "logs" / f"{case}_{method}_{reference['solver']}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {"case": case, "method": method,
                 "reference": str(reference_path.relative_to(ROOT)),
                 "archive": str(output.relative_to(output_root)),
                 "log": str(log_path.relative_to(output_root)), "state": "running"}
        inventory["runs"].append(entry)
        write_json(inventory_path, inventory)
        if output.exists():
            record = json.loads(output.read_text())
            provenance = record.get("verification_provenance", {})
            if (provenance.get("runner_sha256") != sha(__file__) or
                    provenance.get("reference_archive_sha256") != sha(reference_path) or
                    provenance.get("manuscript_sha256") != inventory["manuscript_sha256"] or
                    provenance.get("table_snapshot_sha256") != inventory["table_snapshot_sha256"]):
                raise ValueError(f"Existing replay is incompatible; choose a new --output-dir: {output}")
            entry.update(state="resumed", returncode=None)
        else:
            print(f"START {case} {method} {reference['solver']}", flush=True)
            started, peak_rss, stopped = time.monotonic(), 0, None
            with log_path.open("w") as log:
                command = [sys.executable, str(Path(__file__).resolve()), "--worker",
                           str(reference_path), "--output", str(output)]
                if args.manuscript is not None:
                    command.extend(["--manuscript", str(args.manuscript)])
                process = subprocess.Popen(
                    command,
                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                try:
                    while process.poll() is None:
                        if time.monotonic() - started > args.wall_seconds:
                            stopped = "wall_time_limit"
                            break
                        if sample_rss:
                            try:
                                sample = subprocess.run(["ps", "-o", "rss=", "-p", str(process.pid)],
                                                        capture_output=True, text=True, timeout=2)
                                if sample.returncode or not sample.stdout.strip():
                                    if process.poll() is not None:
                                        break
                                    raise OSError("ps could not read the worker's resident memory")
                                rss = int(sample.stdout.strip()) * 1024
                                peak_rss = max(peak_rss, rss)
                                if rss > args.rss_limit_gib * 1024**3:
                                    stopped = "resident_memory_limit"
                                    break
                            except (OSError, ValueError, subprocess.TimeoutExpired):
                                sample_rss = False
                                print("Warning: no RSS sampling available; only the wall-time limit is enforced.",
                                      file=sys.stderr, flush=True)
                        try:
                            process.wait(timeout=1)
                        except subprocess.TimeoutExpired:
                            continue
                finally:
                    if process.poll() is None:
                        stop_worker(process)
                returncode = process.wait()
            entry.update(state=stopped or "completed", returncode=returncode,
                         wall_seconds=time.monotonic()-started, peak_rss_bytes=peak_rss or None,
                         rss_guard_available=sample_rss)
        if output.exists():
            record = json.loads(output.read_text())
            selection = ledger["cases"][case]["values"][method]
            objective = record.get("objective_value")
            entry.update(status=record.get("status"), objective=record.get("objective_value"),
                         validation_passed=record.get("diagnostics", {}).get("validation_passed", False),
                         printed_matches_reference=(objective is not None and
                             f'{objective:.{selection["digits"]}f}' == selection["printed"]),
                         difference_from_reference=record.get("verification_provenance", {}).get("objective_difference"),
                         archive_sha256=sha(output))
        else:
            entry.update(validation_passed=False, status="no_archive")
        write_json(inventory_path, inventory)
        print(f"DONE {case} {method}: {entry.get('objective')} "
              f"accepted={entry['validation_passed']}", flush=True)
    inventory["finished_utc"] = datetime.now(timezone.utc).isoformat()
    inventory["all_displayed_cells_reproduced"] = all(
        e["validation_passed"] and e.get("printed_matches_reference") for e in inventory["runs"])
    write_json(inventory_path, inventory)
    return 0 if inventory["all_displayed_cells_reproduced"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
