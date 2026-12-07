#!/usr/bin/env python3
"""Independently check saved IP:OF SDP arrays against the manuscript formulas.

Only NumPy and the standard library are used. No production model, trace map,
CVXPY expression, cached diagnostics, or optimization routine is imported.
Archive labels determine all matrix indices; duplicate manifests, hook formulas,
complete sector lists, and local trace normalizations are checked separately.

With no positional paths, check the 21 accepted coherent/full-primal/full-dual
Table I entries selected by reports/accepted_results.json. Explicit paths check
fresh archives instead. Example:
  python check_saved_feasibility.py --output saved_feasibility.json
  python check_saved_feasibility.py fresh.json --output fresh_feasibility.json

Floating-point checks are not interval certificates or an optimality proof.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from fractions import Fraction
import hashlib
import json
from math import factorial
import os
from pathlib import Path
import sys
import time

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")
import numpy as np

PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def key(value):
    return tuple(key(x) for x in value) if isinstance(value, list) else value


def partitions(n, rows, largest=None):
    if n == 0:
        yield ()
    elif rows:
        for first in range(min(n, n if largest is None else largest), 0, -1):
            for rest in partitions(n - first, rows - 1, first):
                yield (first,) + rest


def dimensions(shape, d):
    hook_product, content_product = 1, 1
    for row, width in enumerate(shape):
        for col in range(width):
            hook_product *= width - col + sum(x > col for x in shape[row + 1:])
            content_product *= d + col - row
    f, m = Fraction(factorial(sum(shape)), hook_product), Fraction(content_product, hook_product)
    assert f.denominator == m.denominator == 1, "Nonintegral hook formula"
    return int(f), int(m)


def label_key(label):
    return (tuple(label["alpha"]), label["u"], tuple(label["beta"]), label["a"], label["r"])


def parse_manifest(payload):
    """Use the block labels, cross-checking the separately archived manifest."""
    d, k, ell = (payload["parameters"][x] for x in ("d", "k", "ell"))
    manifest = payload["split_manifest"]
    assert manifest["parameters"] == {"d": d, "k": k, "ell": ell, "N": k + ell}
    assert manifest["tensor_order"] == "IP:OF" and manifest["index_base"] == 0
    assert payload["conventions"]["global_order"] == "IPOF"
    assert payload["conventions"]["choi_normalization"] == "unnormalized"
    query = {tuple(x["shape"]): (x["f"], x["m"]) for x in manifest["query_sectors"]}
    target = {tuple(x["shape"]): (x["f"], x["m"]) for x in manifest["target_sectors"]}
    assert set(query) == set(partitions(k, d)) and set(target) == set(partitions(ell, d))
    for shape, dims in list(query.items()) + list(target.items()):
        assert dims == dimensions(shape, d), ("Wrong local dimensions", shape)
    blocks = {tuple(x["shape"]): x for x in payload["blocks"]}
    sectors = {tuple(x["shape"]): x for x in manifest["sectors"]}
    assert len(blocks) == len(payload["blocks"]) and len(sectors) == len(manifest["sectors"])
    assert set(blocks) == set(sectors) == set(partitions(k + ell, d))
    data = {}
    for shape, block in blocks.items():
        source = sectors[shape]
        f, m = dimensions(shape, d)
        assert (block["specht_dim"], block["unitary_dim"]) == (f, m) == (source["f"], source["m"])
        assert block["labels"] == source["labels"], ("Duplicated labels disagree", shape)
        labels = [label_key(x) for x in block["labels"]]
        assert len(labels) == len(set(labels)) == f
        query_groups, target_groups, copies = defaultdict(list), defaultdict(list), defaultdict(set)
        for j, (alpha, u, beta, a, r) in enumerate(labels):
            assert alpha in query and beta in target
            assert 0 <= u < query[alpha][0] and 0 <= a < target[beta][0] and r >= 0
            query_groups[(alpha, beta, a, r)].append((u, j))
            target_groups[(alpha, u, beta, r)].append((a, j))
            copies[(alpha, beta)].add(r)
        for (alpha, beta), rs in copies.items():
            assert rs == set(range(len(rs))), ("Missing LR copy", shape, alpha, beta)
            for r in rs:
                assert all((alpha, beta, a, r) in query_groups for a in range(target[beta][0]))
                assert all((alpha, u, beta, r) in target_groups for u in range(query[alpha][0]))
        for group, pairs in query_groups.items():
            pairs.sort()
            assert [u for u, _ in pairs] == list(range(query[group[0]][0]))
        for group, pairs in target_groups.items():
            pairs.sort()
            assert [a for a, _ in pairs] == list(range(target[group[2]][0]))
        archived_groups = {(tuple(g["alpha"]), tuple(g["beta"]), g["a"], g["r"]): g["indices"]
                           for g in source["trace_F_groups"]}
        assert archived_groups == {g: [j for _, j in pairs] for g, pairs in query_groups.items()}
        data[shape] = {"f": f, "m": m, "labels": labels,
                       "query": query_groups, "target": target_groups}
    # Exact partial traces of the identity, without any stored trace operators.
    for alpha, (_, ma) in query.items():
        total = sum(Fraction(s["m"], ma) for s in data.values()
                    for g in s["query"] if g[0] == alpha)
        assert total == d ** ell, ("Query identity trace fails", alpha, total)
    for beta, (_, mb) in target.items():
        total = sum(Fraction(s["m"], mb) for s in data.values()
                    for g in s["target"] if g[2] == beta)
        assert total == d ** k, ("Target identity trace fails", beta, total)
    return d, k, ell, data, query, target


def check_payload(payload, *, tolerance=None, max_block_dimension=1024):
    started = time.perf_counter()
    d, k, ell, sectors, query, target = parse_manifest(payload)
    D = d ** ell
    formulation = payload["parameters"]["formulation"]
    tol = float(tolerance if tolerance is not None else payload["diagnostics"]["acceptance_tolerance"])
    assert np.isfinite(tol) and tol > 0
    minima, residuals, counts, worst = {}, {}, defaultdict(int), {}
    symmetry_error, imaginary_error, max_dimension = 0., 0., 0

    def psd(group, matrix, block):
        nonlocal max_dimension
        n = matrix.shape[0]
        assert n <= max_block_dimension, f"Block {block} dimension {n} exceeds safety cap"
        max_dimension = max(max_dimension, n)
        value = float(np.linalg.eigvalsh((matrix + matrix.T) / 2)[0])
        counts[group] += 1
        if group not in minima or value < minima[group]:
            minima[group], worst[group] = value, str(block)
        return value

    def equality(group, matrix, block):
        value = float(np.max(np.abs(matrix)))
        counts[group] += 1
        if group not in residuals or value > residuals[group]:
            residuals[group], worst[group] = value, str(block)

    variables = {}
    for name, entries in payload["variables"].items():
        values = {}
        for entry in entries:
            index, encoded = key(entry["key"]), entry["matrix"]
            assert index not in values, ("Duplicate matrix", name, index)
            matrix = np.asarray(encoded["real"], dtype=float)
            assert matrix.ndim == 2 and matrix.shape[0] == matrix.shape[1]
            assert np.isfinite(matrix).all(), ("Nonfinite matrix", name, index)
            if "imag" in encoded:
                imag = np.asarray(encoded["imag"], dtype=float)
                assert imag.shape == matrix.shape and np.isfinite(imag).all()
                imaginary_error = max(imaginary_error, float(np.max(np.abs(imag))))
            symmetry_error = max(symmetry_error, float(np.max(np.abs(matrix - matrix.T))))
            values[index] = matrix
            psd("variable_" + name, matrix, index)
        variables[name] = values

    def require_shape(name, index, n):
        assert variables[name][index].shape == (n, n), ("Wrong matrix shape", name, index)

    # Reconstruct Tr_I A or the adjoint lift of Z using the target label a.
    def target_trace(A):
        out = {b: np.zeros((fb, fb)) for b, (fb, _) in target.items()}
        for lam, matrix in A.items():
            sector = sectors[lam]
            for (_, _, beta, _), pairs in sector["target"].items():
                js = [j for _, j in pairs]
                out[beta] += sector["m"] / target[beta][1] * matrix[np.ix_(js, js)]
        return out

    objective = 0.
    if formulation == "coherent_primal":
        assert set(variables) == {"G", "A"}
        G, A = variables["G"], variables["A"]
        assert set(G) == set(A) and set(G) <= set(sectors)
        if payload["parameters"]["mode"] == "all":
            assert set(G) == set(sectors)
        for lam in G:
            sector = sectors[lam]
            f, m = sector["f"], sector["m"]
            require_shape("G", lam, f)
            require_shape("A", lam, f)
            objective += m / D ** 2 * float(G[lam].sum())
            for alpha, (fa, ma) in query.items():
                B = np.zeros((f * fa, f * fa))
                for (ga, _, _, _), pairs in sector["query"].items():
                    if ga == alpha:
                        us, js = zip(*pairs)
                        matched = np.asarray(js) * fa + np.asarray(us)
                        B[np.ix_(matched, matched)] += m / ma * G[lam][np.ix_(js, js)]
                psd("trace_F_slack", np.kron(A[lam], np.eye(fa)) - B, (lam, alpha))
        for beta, value in target_trace(A).items():
            psd("trace_I_slack", np.eye(target[beta][0]) - value, beta)
    elif formulation == "full_primal":
        assert set(variables) == {"X", "A"}
        X, A = variables["X"], variables["A"]
        assert set(A) == set(sectors)
        assert set(X) == {(lam, mu) for lam in sectors for mu in sectors}
        for (lam, mu) in X:
            require_shape("X", (lam, mu), sectors[lam]["f"] * sectors[mu]["f"])
        for lam, left in sectors.items():
            fl = left["f"]
            require_shape("A", lam, fl)
            ids = np.arange(fl) * (fl + 1)
            objective += left["m"] / D ** 2 * float(X[(lam, lam)][np.ix_(ids, ids)].sum())
            for alpha, (fa, ma) in query.items():
                trace = np.zeros((fl * fa, fl * fa))
                for mu, right in sectors.items():
                    for (ga, _, _, _), pairs in right["query"].items():
                        if ga == alpha:
                            js = np.asarray([j for _, j in pairs])
                            ids = (np.arange(fl)[:, None] * right["f"] + js).ravel()
                            trace += right["m"] / ma * X[(lam, mu)][np.ix_(ids, ids)]
                equality("trace_F", trace - np.kron(A[lam], np.eye(fa)), (lam, alpha))
        for beta, value in target_trace(A).items():
            equality("trace_I", value - np.eye(target[beta][0]), beta)
    elif formulation == "full_dual":
        assert set(variables) == {"Y", "Z"}
        Y, Z = variables["Y"], variables["Z"]
        assert set(Y) == {(lam, alpha) for lam in sectors for alpha in query}
        assert set(Z) == set(target)
        for (lam, alpha) in Y:
            require_shape("Y", (lam, alpha), sectors[lam]["f"] * query[alpha][0])
        for beta, (fb, mb) in target.items():
            require_shape("Z", beta, fb)
            objective += mb * float(np.trace(Z[beta]))
        for lam, left in sectors.items():
            fl, ml = left["f"], left["m"]
            for mu, right in sectors.items():
                fm = right["f"]
                slack = np.zeros((fl * fm, fl * fm))
                for (alpha, _, _, _), pairs in right["query"].items():
                    js = np.asarray([j for _, j in pairs])
                    ids = (np.arange(fl)[:, None] * fm + js).ravel()
                    # Identity insertion is the physical weighted adjoint:
                    # no m_mu/m_alpha factor is present here.
                    slack[np.ix_(ids, ids)] += Y[(lam, alpha)]
                if lam == mu:
                    ids = np.arange(fl) * (fl + 1)
                    slack[np.ix_(ids, ids)] -= 1 / (D ** 2 * ml)
                psd("omega_domination", slack, (lam, mu))
                # Rebuild the solver scaling, rather than trusting archived diagnostics.
                psd("scaled_omega_domination", (D ** 2 * ml) * slack, (lam, mu))
            lift = np.zeros((fl, fl))
            for (_, _, beta, _), pairs in left["target"].items():
                js = [j for _, j in pairs]
                lift[np.ix_(js, js)] += Z[beta]
            trace = np.zeros((fl, fl))
            for alpha, (fa, ma) in query.items():
                for u in range(fa):
                    ids = np.arange(fl) * fa + u
                    trace += ma * Y[(lam, alpha)][np.ix_(ids, ids)]
            psd("causal_domination", lift - trace, lam)
            psd("scaled_causal_domination", D * (lift - trace), lam)
    else:
        raise ValueError("Unsupported formulation: " + formulation)

    archived_objective = float(payload["objective_value"])
    assert np.isfinite(archived_objective) and np.isfinite(objective)
    discrepancy = abs(objective - archived_objective)
    maximum_violation = max([0., symmetry_error, imaginary_error, discrepancy]
                            + list(residuals.values()) + [-v for v in minima.values()])
    passed = maximum_violation <= tol
    return {
        "parameters": payload["parameters"], "solver": payload.get("solver"),
        "status": payload["status"], "acceptance_tolerance": tol,
        "manifest_and_exact_dimension_checks_passed": True,
        "independent_feasibility_passed": passed,
        "independent_acceptance_passed": passed and payload["status"] == "optimal",
        "objective_recomputed": objective, "objective_archived": archived_objective,
        "objective_discrepancy": discrepancy, "max_symmetry_error": symmetry_error,
        "max_imaginary_entry": imaginary_error, "min_eigenvalues": minima,
        "max_equality_residuals": residuals, "maximum_violation": maximum_violation,
        "worst_blocks": worst, "checked_block_counts": dict(counts),
        "largest_checked_matrix_dimension": max_dimension,
        "elapsed_seconds": time.perf_counter() - started,
        "qualification": "Independent floating-point formula evaluation; not an interval certificate or optimality proof.",
    }


def selected_archives(ledger):
    content = json.loads(ledger.read_text())
    root = ledger.parent.parent
    selected = []
    for case, row in content["cases"].items():
        for method in ("coherent", "full_primal", "full_dual"):
            entry = row["values"][method]
            if entry.get("accepted"):
                selected.append((root / entry["archive"], {"case": case, "method": method,
                                                         "printed": entry.get("printed")}))
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", nargs="*", type=Path)
    parser.add_argument("--ledger", type=Path, default=PACKAGE_ROOT / "reports/accepted_results.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--tolerance", type=float, help="Override archived acceptance tolerance")
    parser.add_argument("--max-block-dimension", type=int, default=1024)
    args = parser.parse_args()
    selected = [(p, {}) for p in args.archives] if args.archives else selected_archives(args.ledger)
    results = []
    for path, metadata in selected:
        try:
            raw = path.read_bytes()
            result = check_payload(json.loads(raw), tolerance=args.tolerance,
                                   max_block_dimension=args.max_block_dimension)
            result.update(archive=str(path.resolve()), archive_sha256=hashlib.sha256(raw).hexdigest(), **metadata)
        except Exception as exc:
            result = {"archive": str(path.resolve()), **metadata,
                      "independent_acceptance_passed": False,
                      "error": type(exc).__name__ + ": " + str(exc)}
        results.append(result)
        print(f"{'PASS' if result['independent_acceptance_passed'] else 'FAIL'} {path.name}", file=sys.stderr, flush=True)
    report = {"checker_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "python": sys.version, "numpy": np.__version__, "count": len(results),
              "passed": sum(r["independent_acceptance_passed"] for r in results),
              "all_passed": bool(results) and all(r["independent_acceptance_passed"] for r in results),
              "results": results}
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
        print(f"Saved {args.output}; {report['passed']}/{report['count']} passed.", file=sys.stderr)
    else:
        print(text, end="")
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
