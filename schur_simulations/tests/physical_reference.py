"""Small independent physical Choi SDP, without Schur/split trace maps.

The Haar performance operator is constructed algebraically from the span of
tensor permutations.  Exact Fraction arithmetic selects an independent basis
and inverts its Hilbert--Schmidt Gram matrix; only the final coefficients are
converted to floating point.  No Haar sampling or quadrature is used.

This deliberately expensive reference is limited to d**(2*(k+ell)) <= 64.
It uses the physical tensor order I,P,O,F and independently imposes
Tr_F(S) = A_IP tensor I_O and Tr_I(A) = I_P.
"""

from __future__ import annotations

import argparse
from fractions import Fraction
from itertools import permutations
import json

import numpy as np


def tensor_permutation(d: int, permutation: tuple[int, ...]) -> np.ndarray:
    """Return a tensor-factor permutation in the computational basis."""
    n = len(permutation)
    dim = d**n
    if n == 0:
        return np.ones((1, 1), dtype=np.int64)
    indices = np.indices((d,) * n).reshape(n, -1)
    targets = np.ravel_multi_index(indices[list(permutation)], (d,) * n)
    matrix = np.zeros((dim, dim), dtype=np.int64)
    matrix[targets, np.arange(dim)] = 1
    return matrix


def _pivot_columns(matrix: list[list[Fraction]]) -> list[int]:
    work = [row[:] for row in matrix]
    row = 0
    pivots = []
    for col in range(len(work[0])):
        pivot = next((i for i in range(row, len(work)) if work[i][col]), None)
        if pivot is None:
            continue
        work[row], work[pivot] = work[pivot], work[row]
        denominator = work[row][col]
        work[row] = [entry / denominator for entry in work[row]]
        for i in range(row + 1, len(work)):
            multiplier = work[i][col]
            if multiplier:
                work[i] = [x - multiplier * y for x, y in zip(work[i], work[row])]
        pivots.append(col)
        row += 1
        if row == len(work):
            break
    return pivots


def _inverse(matrix: list[list[Fraction]]) -> list[list[Fraction]]:
    n = len(matrix)
    work = [row[:] + [Fraction(i == j) for j in range(n)] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = next(i for i in range(col, n) if work[i][col])
        work[col], work[pivot] = work[pivot], work[col]
        denominator = work[col][col]
        work[col] = [x / denominator for x in work[col]]
        for i in range(n):
            if i != col:
                multiplier = work[i][col]
                if multiplier:
                    work[i] = [x - multiplier * y for x, y in zip(work[i], work[col])]
    return [row[n:] for row in work]


def physical_performance_operator(d: int, k: int, ell: int) -> tuple[np.ndarray, int]:
    """Return Omega in IP:OF order and the exact permutation-span dimension.

    If P_a form an independent real basis of the commutant and
    H_ab = Tr(P_a.T P_b), then
      Omega = d**(-2*ell) sum_ab (H**(-1))_ab P_a tensor P_b.
    This is the basis-independent Haar expression sum_i B_i tensor bar(B_i)
    for a Hilbert--Schmidt orthonormal commutant basis B_i.
    """
    if not all(isinstance(x, int) for x in (d, k, ell)) or d < 1 or k < 0 or ell < 0:
        raise ValueError("Require integer d>=1, k>=0, ell>=0.")
    n = k + ell
    dimension = d ** (2 * n)
    if dimension > 64 or n > 4:
        raise ValueError("Physical reference is restricted to dimension <=64 and k+ell<=4.")
    operators = [tensor_permutation(d, p) for p in permutations(range(n))]
    gram = [[Fraction(int(np.sum(a * b))) for b in operators] for a in operators]
    pivots = _pivot_columns(gram)
    inverse = _inverse([[gram[i][j] for j in pivots] for i in pivots])
    basis = [operators[i] for i in pivots]
    omega = np.zeros((dimension, dimension), dtype=float)
    for i, a in enumerate(basis):
        for j, b in enumerate(basis):
            omega += float(inverse[i][j] / d ** (2 * ell)) * np.kron(a, b)
    if not np.allclose(omega, omega.T, atol=1e-13, rtol=0):
        raise AssertionError("The algebraic performance operator is not symmetric.")
    return (omega + omega.T) / 2, len(pivots)


def partial_trace_numpy(matrix: np.ndarray, dims: tuple[int, ...], axis: int) -> np.ndarray:
    """Direct computational-basis trace, independent of any production map."""
    remaining = dims[:axis] + dims[axis + 1:]
    tensor = matrix.reshape(dims + dims)
    return np.trace(tensor, axis1=axis, axis2=axis + len(dims)).reshape(
        int(np.prod(remaining)), int(np.prod(remaining))
    )


def build_physical_reference(d: int, k: int, ell: int):
    import cvxpy as cp

    omega, commutant_dimension = physical_performance_operator(d, k, ell)
    query_dimension, target_dimension = d**k, d**ell
    side_dimension = query_dimension * target_dimension
    s = cp.Variable(omega.shape, symmetric=True, name="S_physical_IPOF")
    a = cp.Variable((side_dimension, side_dimension), symmetric=True, name="A_physical_IP")
    constraints = [s >> 0, a >> 0]
    constraints.append(
        cp.partial_trace(s, (side_dimension * query_dimension, target_dimension), axis=1)
        == cp.kron(a, np.eye(query_dimension))
    )
    constraints.append(
        cp.partial_trace(a, (query_dimension, target_dimension), axis=0)
        == np.eye(target_dimension)
    )
    problem = cp.Problem(cp.Maximize(cp.trace(omega @ s)), constraints)
    return problem, s, a, omega, commutant_dimension


def solve_physical_reference(d: int, k: int, ell: int, solver: str = "CLARABEL", **solver_options) -> dict:
    problem, s, a, omega, commutant_dimension = build_physical_reference(d, k, ell)
    if solver == "SCS":
        options = {"eps": 1e-7, "max_iters": 100000, **solver_options}
    elif solver == "CLARABEL":
        options = {"tol_gap_abs": 1e-8, "tol_gap_rel": 1e-8, "tol_feas": 1e-8, **solver_options}
    else:
        options = solver_options
    problem.solve(solver=solver, **options)
    result = {
        "d": d, "k": k, "ell": ell, "status": problem.status,
        "value": None if problem.value is None else float(problem.value),
        "solver": solver, "physical_dimension": omega.shape[0],
        "commutant_dimension": commutant_dimension,
        "omega_trace": float(np.trace(omega)),
        "omega_min_eigenvalue": float(np.linalg.eigvalsh(omega)[0]),
        "construction": "exact rational permutation Gram inverse; physical comb SDP",
    }
    if s.value is not None and a.value is not None:
        sv = (s.value + s.value.T) / 2
        av = (a.value + a.value.T) / 2
        q, t = d**k, d**ell
        residual_first = partial_trace_numpy(sv, (q, t, q, t), 3) - np.kron(av, np.eye(q))
        residual_second = partial_trace_numpy(av, (q, t), 0) - np.eye(t)
        result["residuals"] = {
            "min_eigenvalue_S": float(np.linalg.eigvalsh(sv)[0]),
            "min_eigenvalue_A": float(np.linalg.eigvalsh(av)[0]),
            "first_comb_max_abs": float(np.max(np.abs(residual_first))),
            "second_comb_max_abs": float(np.max(np.abs(residual_second))),
            "trace_S_error": float(abs(np.trace(sv) - d ** (k + ell))),
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--d", type=int, default=2)
    parser.add_argument("--k", type=int, default=1)
    parser.add_argument("--ell", type=int, default=2)
    parser.add_argument("--solver", default="CLARABEL")
    args = parser.parse_args()
    print(json.dumps(solve_physical_reference(args.d, args.k, args.ell, args.solver), indent=2))
