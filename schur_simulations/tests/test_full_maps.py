"""Regression tests for full covariance, physical trace weights, and duality."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import cvxpy as cp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from schur_data import build_schur_data
from full_models import (build_full_dual, build_full_primal, embed_Y_block,
                         embed_Z_block, estimate_full_resources, trace_F_block,
                         trace_I_block, trace_O_block)


def _symmetric(rng, n):
    M = rng.normal(size=(n, n))
    return (M + M.T) / 2


class FullMapsTests(unittest.TestCase):
    def test_partial_traces_of_identity(self):
        # f_alpha and f_beta can both exceed one, and LR multiplicities occur.
        data = build_schur_data(3, 3, 3)
        X = {(lam, mu): np.eye(left.f * right.f)
             for lam, left in data.sectors.items()
             for mu, right in data.sectors.items()}
        A = {lam: np.eye(sector.f) for lam, sector in data.sectors.items()}
        for lam, sector in data.sectors.items():
            for alpha in data.query_shapes:
                actual = trace_F_block(data, lam, alpha, X).value
                expected = data.d ** data.ell * np.eye(sector.f * data.f_query[alpha])
                np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-11)
        for beta in data.target_shapes:
            actual = trace_I_block(data, beta, A).value
            expected = data.d ** data.k * np.eye(data.f_target[beta])
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-11)

    def test_first_trace_physical_adjoint(self):
        data = build_schur_data(3, 3, 2)
        rng = np.random.default_rng(8372)
        X = {(lam, mu): _symmetric(rng, left.f * right.f)
             for lam, left in data.sectors.items()
             for mu, right in data.sectors.items()}
        Y = {(lam, alpha): _symmetric(rng, sector.f * data.f_query[alpha])
             for lam, sector in data.sectors.items() for alpha in data.query_shapes}
        left = sum(sector.m * data.m_query[alpha]
                   * np.trace(Y[(lam, alpha)] @ trace_F_block(data, lam, alpha, X).value)
                   for lam, sector in data.sectors.items() for alpha in data.query_shapes)
        right = sum(left_sector.m * right_sector.m
                    * np.trace(embed_Y_block(data, lam, mu, Y).value @ X[(lam, mu)])
                    for lam, left_sector in data.sectors.items()
                    for mu, right_sector in data.sectors.items())
        self.assertAlmostEqual(left / max(1, abs(left)), right / max(1, abs(left)), places=12)

    def test_second_trace_physical_adjoint(self):
        data = build_schur_data(3, 2, 3)
        rng = np.random.default_rng(1909)
        A = {lam: _symmetric(rng, sector.f) for lam, sector in data.sectors.items()}
        Z = {beta: _symmetric(rng, data.f_target[beta]) for beta in data.target_shapes}
        left = sum(data.m_target[beta] * np.trace(Z[beta] @ trace_I_block(data, beta, A).value)
                   for beta in data.target_shapes)
        right = sum(sector.m * np.trace(embed_Z_block(data, lam, Z).value @ A[lam])
                    for lam, sector in data.sectors.items())
        self.assertAlmostEqual(left / max(1, abs(left)), right / max(1, abs(left)), places=12)

    def test_trace_O_physical_adjoint(self):
        data = build_schur_data(3, 3, 2)
        rng = np.random.default_rng(23)
        A = {lam: _symmetric(rng, sector.f) for lam, sector in data.sectors.items()}
        Y = {(lam, alpha): _symmetric(rng, sector.f * data.f_query[alpha])
             for lam, sector in data.sectors.items() for alpha in data.query_shapes}
        left = sum(sector.m * np.trace(A[lam] @ trace_O_block(data, lam, Y).value)
                   for lam, sector in data.sectors.items())
        right = sum(sector.m * data.m_query[alpha]
                    * np.trace(np.kron(A[lam], np.eye(data.f_query[alpha])) @ Y[(lam, alpha)])
                    for lam, sector in data.sectors.items() for alpha in data.query_shapes)
        self.assertAlmostEqual(left / max(1, abs(left)), right / max(1, abs(left)), places=12)

    def test_resource_guard_precedes_model_allocation(self):
        data = build_schur_data(2, 1, 2)
        estimate = estimate_full_resources(data)
        self.assertGreater(estimate["scalar_variables"], 1)
        with self.assertRaisesRegex(ValueError, "resource guard"):
            build_full_primal(data, max_scalar_variables=1)
        with self.assertRaisesRegex(ValueError, "resource guard"):
            build_full_dual(data, max_psd_dimension=1)

    def test_small_full_primal_dual_agree(self):
        available = cp.installed_solvers()
        solver = next((s for s in ("CLARABEL", "CVXOPT", "SCS") if s in available), None)
        if solver is None:
            self.skipTest("No SDP solver installed")
        kwargs = {"solver": solver}
        if solver == "SCS":
            kwargs.update(eps=1e-8, max_iters=100_000)
        for d, k, ell, expected in ((3, 1, 1, 1 / 3), (2, 1, 2, None)):
            with self.subTest(d=d, k=k, ell=ell):
                data = build_schur_data(d, k, ell)
                primal, dual = build_full_primal(data), build_full_dual(data)
                primal["problem"].solve(**kwargs)
                dual["problem"].solve(**kwargs)
                self.assertIn(primal["problem"].status, ("optimal", "optimal_inaccurate"))
                self.assertIn(dual["problem"].status, ("optimal", "optimal_inaccurate"))
                self.assertAlmostEqual(primal["problem"].value, dual["problem"].value, places=6)
                if expected is not None:
                    self.assertAlmostEqual(primal["problem"].value, expected, places=6)
                for constraint in primal["constraints"] + dual["constraints"]:
                    self.assertLess(float(np.max(np.abs(constraint.violation()))), 2e-6)


if __name__ == "__main__":
    unittest.main()
