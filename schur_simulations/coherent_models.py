"""Lossless coherent finite SDP in the common real IP:OF split basis.

The inequalities are the probabilistic-comb constraints. The constructive
completion in Section 11 turns their optimum into a deterministic optimum.
No Young-prefix relabelling or numerical recoupling matrices enter this code.
"""
from __future__ import annotations

import cvxpy as cp
import numpy as np
from scipy import sparse

from full_models import (selection_matrix, trace_I_block, embed_Z_block,
                         trace_O_block, _check_resources)


def coherent_B(data, lam, alpha, G):
    """B_{lambda,alpha}: G -> Tr_F of its coherent block."""
    sector = data.sectors[lam]
    fa = data.f_query[alpha]
    terms = []
    for (a, _beta, _target, _r), indices in sector.groups.items():
        if a != alpha:
            continue
        Q = selection_matrix(indices, sector.f)
        # |j_u,u> in lambda multiplicity tensor query multiplicity.
        V = selection_matrix((j * fa + u for u, j in enumerate(indices)),
                             sector.f * fa).T
        terms.append((sector.m / data.m_query[alpha]) * V @ (Q @ G @ Q.T) @ V.T)
    return sum(terms[1:], terms[0]) if terms else cp.Constant(np.zeros((sector.f*fa,)*2))


def estimate_coherent_resources(data, active_shapes=None):
    active = tuple(data.sectors if active_shapes is None else active_shapes)
    dims = [data.sectors[s].f for s in active]
    psd_dims = dims + dims + [data.sectors[s].f * data.f_query[a]
                            for s in active for a in data.query_shapes]
    psd_dims += [data.f_target[b] for b in data.target_shapes]
    return {"formulation": "coherent_primal",
            "scalar_variables": sum(n*(n+1) for n in dims),
            "psd_blocks": len(psd_dims), "max_psd_dimension": max(psd_dims, default=0),
            "psd_entries": sum(n*n for n in psd_dims), "equality_entries": 0,
            "dense_psd_storage_bytes": 8*sum(n*n for n in psd_dims)}


def build_coherent_primal(data, active_shapes=None, *, allow_large=False,
                         max_psd_dimension=400, max_scalar_variables=1_000_000,
                         max_psd_entries=2_000_000):
    active = tuple(data.sectors if active_shapes is None else active_shapes)
    if not active or len(set(active)) != len(active) or any(s not in data.sectors for s in active):
        raise ValueError("active_shapes must be distinct existing sectors and nonempty")
    estimate = estimate_coherent_resources(data, active)
    _check_resources(estimate, allow_large=allow_large,
                     max_psd_dimension=max_psd_dimension,
                     max_scalar_variables=max_scalar_variables, max_psd_entries=max_psd_entries)
    G, A = {}, {}
    named = {s: [] for s in ("psd_G", "psd_A", "trace_F_slack", "trace_I_slack")}
    expressions = {s: {} for s in ("trace_F_slack", "trace_I_slack", "objective_by_sector")}
    # An inactive sector contributes no G. Its A can be set to zero: removing
    # it only relaxes the second inequality and leaves all active constraints.
    for lam, sector in data.sectors.items():
        if lam in active:
            G[lam] = cp.Variable((sector.f, sector.f), symmetric=True, name=f"G_{lam}")
            A[lam] = cp.Variable((sector.f, sector.f), symmetric=True, name=f"A_{lam}")
            named["psd_G"].append(G[lam] >> 0)
            named["psd_A"].append(A[lam] >> 0)
        else:
            A[lam] = cp.Constant(np.zeros((sector.f, sector.f)))
    for lam in active:
        for alpha in data.query_shapes:
            slack = cp.kron(A[lam], sparse.eye(data.f_query[alpha], format="csr")) - coherent_B(data, lam, alpha, G[lam])
            expressions["trace_F_slack"][(lam, alpha)] = slack
            named["trace_F_slack"].append(slack >> 0)
        expressions["objective_by_sector"][lam] = data.sectors[lam].m / data.d**(2*data.ell) * cp.sum(G[lam])
    for beta in data.target_shapes:
        slack = np.eye(data.f_target[beta]) - trace_I_block(data, beta, A)
        expressions["trace_I_slack"][beta] = slack
        named["trace_I_slack"].append(slack >> 0)
    constraints = [c for values in named.values() for c in values]
    return {"problem": cp.Problem(cp.Maximize(sum(expressions["objective_by_sector"].values())), constraints),
            "variables": {"G": G, "A": A}, "constraints": constraints,
            "named_constraints": named, "expressions": expressions,
            "metadata": {"formulation": "coherent_primal", "resource_estimate": estimate,
                         "active_shapes": active, "independent_of_coherent_exactness": False}}
