"""Independent full covariant primal and dual SDPs in real IP:OF coordinates.

Every representation block is retained.  No coherent-sector exactness theorem
is used here.  ``X[(lam, mu)]`` is the coefficient matrix of the full comb in
``E^lam_IP tensor E^mu_OF``; its row index is ``p * f_mu + j``.

The real formulation is exact: all data and all linear maps are real, and
averaging a Hermitian feasible point with its complex conjugate preserves
feasibility and the objective.  Split-label multiplicities are exact integers.

Returned ``variables`` are physical (unscaled) coefficient expressions.  The
dual's internal variables are H[lam,alpha] = d**(2*ell)*m_lam*Y[lam,alpha]
and W[beta] = d**ell*Z[beta].  Both dual PSD constraints are expressed directly
in these well-scaled variables.  Unscaled expressions are returned too so
diagnostics can report physical as well as solver-scaled residuals.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable

import numpy as np
from scipy import sparse

try:
    import cvxpy as cp
except ImportError:  # The resource estimator can still be imported.
    cp = None


DEFAULT_MAX_PSD_DIMENSION = 400
DEFAULT_MAX_SCALAR_VARIABLES = 1_000_000
DEFAULT_MAX_PSD_ENTRIES = 2_000_000


def _cp_required() -> None:
    if cp is None:
        raise RuntimeError("CVXPY is required to build an SDP. Install requirements.txt.")


def _shape_name(shape: tuple[int, ...]) -> str:
    return "_".join(map(str, shape)) or "empty"


def selection_matrix(indices: Iterable[int], source_dim: int) -> sparse.csr_matrix:
    """Real matrix selecting the listed coordinates, in their given order."""
    indices = tuple(int(i) for i in indices)
    if any(i < 0 or i >= source_dim for i in indices):
        raise IndexError("A split-basis selection index is outside its sector.")
    return sparse.csr_matrix(
        (np.ones(len(indices)), (np.arange(len(indices)), indices)),
        shape=(len(indices), source_dim),
    )


def query_selections(sector: Any, alpha: tuple[int, ...]):
    """Select query index u at fixed (alpha,beta,a,r); each Q has f_alpha rows."""
    for (group_alpha, _beta, _a, _r), indices in sector.groups.items():
        if group_alpha == alpha:
            yield selection_matrix(indices, sector.f)


def target_selections(sector: Any, beta: tuple[int, ...]):
    """Select target index a at fixed (alpha,u,beta,r); each Q has f_beta rows."""
    grouped: dict[tuple, list[tuple[int, int]]] = defaultdict(list)
    for j, label in enumerate(sector.labels):
        if label.beta == beta:
            grouped[(label.alpha, label.u, label.r)].append((label.a, j))
    for pairs in grouped.values():
        pairs.sort()
        if [a for a, _ in pairs] != list(range(len(pairs))):
            raise ValueError("Noncontiguous target index in a split-basis group.")
        yield selection_matrix((j for _, j in pairs), sector.f)


def _sum_matrices(terms: Iterable[Any], dim: int):
    terms = list(terms)
    if not terms:
        return cp.Constant(np.zeros((dim, dim)))
    result = sum(terms[1:], terms[0])
    return result if isinstance(result, cp.Expression) else cp.Constant(result)


def trace_F_block(data: Any, lam: tuple, alpha: tuple, X: dict):
    """Coefficient of Tr_F S in the (lambda,alpha) IP:O block."""
    left = data.sectors[lam]
    dim = left.f * data.f_query[alpha]
    terms = []
    left_identity = sparse.eye(left.f, format="csr")
    for mu, right in data.sectors.items():
        coefficient = right.m / data.m_query[alpha]
        for Q in query_selections(right, alpha):
            V = sparse.kron(left_identity, Q, format="csr")
            terms.append(coefficient * (V @ X[(lam, mu)] @ V.T))
    return _sum_matrices(terms, dim)


def trace_I_block(data: Any, beta: tuple, A: dict):
    """Coefficient of Tr_I A in the beta target block."""
    terms = []
    for lam, sector in data.sectors.items():
        coefficient = sector.m / data.m_target[beta]
        for Q in target_selections(sector, beta):
            terms.append(coefficient * (Q @ A[lam] @ Q.T))
    return _sum_matrices(terms, data.f_target[beta])


def embed_Y_block(data: Any, lam: tuple, mu: tuple, Y: dict):
    """Physical coefficient of Y_IPO tensor I_F in the (lambda,mu) block.

    In particular, there are NO m_mu/m_alpha weights in this embedding.
    Those occur in the primal partial trace, and cancel against the physical
    trace inner products when its adjoint is written in coefficient matrices.
    """
    left, right = data.sectors[lam], data.sectors[mu]
    left_identity = sparse.eye(left.f, format="csr")
    terms = []
    for alpha in data.query_shapes:
        for Q in query_selections(right, alpha):
            V = sparse.kron(left_identity, Q, format="csr")
            terms.append(V.T @ Y[(lam, alpha)] @ V)
    return _sum_matrices(terms, left.f * right.f)


def trace_O_block(data: Any, lam: tuple, Y: dict):
    """Physical coefficient of Tr_O Y in the lambda block on IP."""
    f_lam = data.sectors[lam].f
    terms = []
    for alpha in data.query_shapes:
        f_alpha = data.f_query[alpha]
        for u in range(f_alpha):
            Q = selection_matrix((p * f_alpha + u for p in range(f_lam)),
                                 f_lam * f_alpha)
            terms.append(data.m_query[alpha] * (Q @ Y[(lam, alpha)] @ Q.T))
    return _sum_matrices(terms, f_lam)


def embed_Z_block(data: Any, lam: tuple, Z: dict):
    """Coefficient L_lambda(Z) of I_I tensor Z_P in the lambda block."""
    sector = data.sectors[lam]
    terms = []
    for beta in data.target_shapes:
        for Q in target_selections(sector, beta):
            terms.append(Q.T @ Z[beta] @ Q)
    return _sum_matrices(terms, sector.f)


def omega_block(data: Any, lam: tuple, mu: tuple) -> sparse.csr_matrix:
    """Physical Omega coefficient, including its inverse m_lambda weight."""
    f_lam, f_mu = data.sectors[lam].f, data.sectors[mu].f
    n = f_lam * f_mu
    if lam != mu:
        return sparse.csr_matrix((n, n))
    indices = np.arange(f_lam) * (f_lam + 1)
    e = sparse.csr_matrix((np.ones(f_lam), (indices, np.zeros(f_lam))), shape=(n, 1))
    return (e @ e.T) / (data.d ** (2 * data.ell) * data.sectors[lam].m)


def estimate_full_resources(data: Any, formulation: str = "full_primal") -> dict[str, int | str]:
    """Count matrix sizes before allocating CVXPY variables or expressions.

    These are cone/variable counts, not a prediction of peak solver RAM.
    Dense Newton systems and canonicalization may require much more memory.
    """
    sectors = list(data.sectors.values())
    full_dims = [left.f * right.f for left in sectors for right in sectors]
    if formulation == "full_primal":
        variable_dims = full_dims + [sector.f for sector in sectors]
        psd_dims = variable_dims
        equality_entries = (
            sum(sector.f ** 2 for sector in sectors)
            * sum(data.f_query[alpha] ** 2 for alpha in data.query_shapes)
            + sum(data.f_target[beta] ** 2 for beta in data.target_shapes)
        )
    elif formulation == "full_dual":
        variable_dims = [sector.f * data.f_query[alpha]
                         for sector in sectors for alpha in data.query_shapes]
        variable_dims += [data.f_target[beta] for beta in data.target_shapes]
        psd_dims = full_dims + [sector.f for sector in sectors]
        equality_entries = 0
    else:
        raise ValueError("formulation must be 'full_primal' or 'full_dual'")
    return {
        "formulation": formulation,
        "scalar_variables": sum(n * (n + 1) // 2 for n in variable_dims),
        "psd_blocks": len(psd_dims),
        "max_psd_dimension": max(psd_dims, default=0),
        "psd_entries": sum(n * n for n in psd_dims),
        "equality_entries": equality_entries,
        "dense_psd_storage_bytes": 8 * sum(n * n for n in psd_dims),
    }


def _check_resources(estimate: dict, *, allow_large: bool, max_psd_dimension: int,
                     max_scalar_variables: int, max_psd_entries: int) -> None:
    if allow_large:
        return
    limits = {"max_psd_dimension": max_psd_dimension,
              "scalar_variables": max_scalar_variables,
              "psd_entries": max_psd_entries}
    exceeded = [f"{key}={estimate[key]:,} > {limit:,}"
                for key, limit in limits.items() if estimate[key] > limit]
    if exceeded:
        raise ValueError("Full SDP resource guard: " + "; ".join(exceeded)
                         + ". Use a smaller case or explicitly set allow_large=True after reviewing resources.")


def build_full_primal(data: Any, *, allow_large: bool = False,
                      max_psd_dimension: int = DEFAULT_MAX_PSD_DIMENSION,
                      max_scalar_variables: int = DEFAULT_MAX_SCALAR_VARIABLES,
                      max_psd_entries: int = DEFAULT_MAX_PSD_ENTRIES) -> dict:
    """Build the unrestricted full covariant primal without solving it."""
    _cp_required()
    estimate = estimate_full_resources(data, "full_primal")
    _check_resources(estimate, allow_large=allow_large,
                     max_psd_dimension=max_psd_dimension,
                     max_scalar_variables=max_scalar_variables, max_psd_entries=max_psd_entries)
    X, A = {}, {}
    named = {name: [] for name in ("psd_X", "psd_A", "trace_F", "trace_I")}
    expressions = {"trace_F": {}, "trace_I": {}, "objective_by_sector": {}}
    for lam, sector in data.sectors.items():
        A[lam] = cp.Variable((sector.f, sector.f), symmetric=True,
                             name=f"A_{_shape_name(lam)}")
        named["psd_A"].append(A[lam] >> 0)
        for mu, right in data.sectors.items():
            n = sector.f * right.f
            X[(lam, mu)] = cp.Variable((n, n), symmetric=True,
                                        name=f"X_{_shape_name(lam)}__{_shape_name(mu)}")
            named["psd_X"].append(X[(lam, mu)] >> 0)
    for lam in data.sectors:
        for alpha in data.query_shapes:
            residual = trace_F_block(data, lam, alpha, X) - cp.kron(
                A[lam], sparse.eye(data.f_query[alpha], format="csr"))
            expressions["trace_F"][(lam, alpha)] = residual
            named["trace_F"].append(residual == 0)
    for beta in data.target_shapes:
        residual = trace_I_block(data, beta, A) - np.eye(data.f_target[beta])
        expressions["trace_I"][beta] = residual
        named["trace_I"].append(residual == 0)
    for lam, sector in data.sectors.items():
        diagonal_indices = np.arange(sector.f) * (sector.f + 1)
        selector = selection_matrix(diagonal_indices, sector.f ** 2)
        contribution = sector.m / data.d ** (2 * data.ell) * cp.sum(
            selector @ X[(lam, lam)] @ selector.T)
        expressions["objective_by_sector"][lam] = contribution
    objective = sum(expressions["objective_by_sector"].values())
    constraints = [constraint for group in named.values() for constraint in group]
    return {"problem": cp.Problem(cp.Maximize(objective), constraints),
            "variables": {"X": X, "A": A}, "constraints": constraints,
            "named_constraints": named, "expressions": expressions,
            "metadata": {"formulation": "full_primal", "ordering": "IP:OF",
                         "basis": "real_split_Sk_x_Sell", "resource_estimate": estimate,
                         "independent_of_coherent_exactness": True}}


def build_full_dual(data: Any, *, allow_large: bool = False,
                    max_psd_dimension: int = DEFAULT_MAX_PSD_DIMENSION,
                    max_scalar_variables: int = DEFAULT_MAX_SCALAR_VARIABLES,
                    max_psd_entries: int = DEFAULT_MAX_PSD_ENTRIES) -> dict:
    """Build the full physical dual; feasibility bounds every feasible comb."""
    _cp_required()
    estimate = estimate_full_resources(data, "full_dual")
    _check_resources(estimate, allow_large=allow_large,
                     max_psd_dimension=max_psd_dimension,
                     max_scalar_variables=max_scalar_variables, max_psd_entries=max_psd_entries)
    D = data.d ** data.ell
    H, W, Y, Z = {}, {}, {}, {}
    named = {name: [] for name in ("omega_domination", "causal_domination")}
    expressions = {"omega_domination": {}, "causal_domination": {},
                   "objective_by_sector": {}}
    for lam, sector in data.sectors.items():
        for alpha in data.query_shapes:
            n = sector.f * data.f_query[alpha]
            H[(lam, alpha)] = cp.Variable((n, n), symmetric=True,
                                          name=f"H_{_shape_name(lam)}__{_shape_name(alpha)}")
            Y[(lam, alpha)] = H[(lam, alpha)] / (D * D * sector.m)
    for beta in data.target_shapes:
        n = data.f_target[beta]
        W[beta] = cp.Variable((n, n), symmetric=True, name=f"W_{_shape_name(beta)}")
        Z[beta] = W[beta] / D
        expressions["objective_by_sector"][beta] = data.m_target[beta] * cp.trace(Z[beta])
    for lam, sector in data.sectors.items():
        for mu in data.sectors:
            scale = D * D * sector.m
            scaled_slack = embed_Y_block(data, lam, mu, H) - scale * omega_block(data, lam, mu)
            expressions["omega_domination"][(lam, mu)] = scaled_slack / scale
            named["omega_domination"].append(scaled_slack >> 0)
        scaled_slack = embed_Z_block(data, lam, W) - trace_O_block(data, lam, H) / (D * sector.m)
        expressions["causal_domination"][lam] = scaled_slack / D
        named["causal_domination"].append(scaled_slack >> 0)
    objective = sum(expressions["objective_by_sector"].values())
    constraints = [constraint for group in named.values() for constraint in group]
    return {"problem": cp.Problem(cp.Minimize(objective), constraints),
            "variables": {"Y": Y, "Z": Z}, "constraints": constraints,
            "internal_variables": {"H": H, "W": W},
            "named_constraints": named, "expressions": expressions,
            "metadata": {"formulation": "full_dual", "ordering": "IP:OF",
                         "basis": "real_split_Sk_x_Sell", "resource_estimate": estimate,
                         "omega_constraint_scale": "d**(2*ell) * m_lambda",
                         "causal_constraint_scale": "d**ell",
                         "internal_variable_scaling": "H_lambdaalpha=d**(2*ell)*m_lambda*Y_lambdaalpha; W_beta=d**ell*Z_beta",
                         "independent_of_coherent_exactness": True}}
