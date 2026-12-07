#!/usr/bin/env python3
"""Check selected numerical records and their displayed decimals. No solves."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
METHODS = ("wrapped", "coherent", "full_primal", "full_dual")
TABLE_LABEL = r"\label{tab:all_numerical_formulations}"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_table(manuscript, table):
    if manuscript is None:
        with table.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != ["case", *METHODS]:
                raise ValueError("Unexpected CSV columns: " + table.name)
            rows = [(row["case"], {method: row[method] for method in METHODS})
                    for row in reader]
    else:
        content = manuscript.read_text(encoding="utf-8")
        idx = content.index(TABLE_LABEL)
        start = content.rindex(r"\begin{table}", 0, idx)
        rows = []
        for line in content[start:idx].splitlines():
            match = re.match(r"\s*\$\((\d+)\s*,\s*(\d+)\s*,\s*(\d+)\)\$\s*&", line)
            if match:
                d, k, ell = match.groups()
                parts = line.strip().removesuffix(r"\\").split("&")[1:]
                if len(parts) != len(METHODS):
                    raise ValueError(f"Unexpected number of entries in numerical table at {(d, k, ell)}")
                cells = [part.strip().strip("$").strip() for part in parts]
                rows.append((f"d{d}_k{k}_ell{ell}", dict(zip(METHODS, [
                    "pending" if val in (r"\textemdash", "---", r"\text{pending}") else val
                    for val in cells]))))
    if not rows or len(dict(rows)) != len(rows):
        raise ValueError("Numerical table is empty or has duplicate cases")
    return dict(rows)


def audit(table):
    ledger_path = REPORTS / "accepted_results.json"
    ledger = read(ledger_path)
    revision = read(REPORTS / "source_revision.json")
    prior_audit = read(REPORTS / "audit_selected.json")
    provenance = read(REPORTS / "release_provenance.json")
    prior_records = {record["archive"]: record for record in prior_audit["records"]}
    errors = []
    if set(table) != set(ledger["cases"]):
        errors.append("Table cases do not match the ledger; check that this is the corresponding manuscript revision.")
    if sha(ledger_path) != provenance["published_ledger_sha256"]:
        errors.append("Release ledger SHA-256 does not match release provenance.")
    if (prior_audit["selected_manifest"]["sha256"] !=
            provenance["path_metadata_removed_from"]["reports/accepted_results.json"]):
        errors.append("Original ledger SHA-256 does not match the historical audit.")
    for name, digest in revision.items():
        if sha(ROOT / "schur_simulations" / name) != digest:
            errors.append(f"Production source changed: {name}")
    for name, record in prior_records.items():
        if sha(ROOT / name) != record["archive_sha256"]:
            errors.append(f"Previously audited archive changed: {name}")
    accepted = pending = 0
    for case, row in ledger["cases"].items():
        for method in METHODS:
            item = row["values"][method]
            path = ROOT / item["archive"]
            archive = read(path)
            expected = table.get(case, {}).get(method)
            checks = {
                "display": item["printed"] == expected,
                "solver status": item["status"] == archive["status"],
            }
            if item["accepted"]:
                accepted += 1
                checks.update({
                    "archive SHA-256": sha(path) == item["archive_sha256"],
                    "production source hashes": archive["source_sha256"] == revision,
                    "solver options": archive["solver_options"] == item["solver_options"],
                    "stored acceptance": archive["diagnostics"]["validation_passed"],
                    "historical independent audit": prior_records[item["archive"]]["audit_passed"],
                    "stored objective": archive["objective_value"] == item["objective"],
                    "rounded objective": f'{archive["objective_value"]:.{item["digits"]}f}' == expected,
                })
            else:
                pending += 1
                checks["not reported"] = expected == "pending"
            errors.extend(f"{case} {method}: {name} mismatch"
                          for name, passed in checks.items() if not passed)
    return {
        "cases": len(table), "reported_cells": accepted, "unreported_cells": pending,
        "historically_audited_archives_checked": len(prior_records),
        "production_files_checked": len(revision), "passed": not errors, "errors": errors,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--manuscript", type=Path, help="Compare against the labelled numerical table in this .tex file")
    group.add_argument("--table", type=Path, default=REPORTS / "manuscript_table.csv",
                       help="Compare against a CSV (default: the bundled table)")
    args = parser.parse_args()
    try:
        report = audit(load_table(args.manuscript, args.table))
    except (OSError, ValueError, KeyError) as exc:
        print(f"Audit failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
