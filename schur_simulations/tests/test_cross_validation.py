"""Independent physical-coordinate validation of the corrected reduced SDPs."""

import unittest

import numpy as np

from schur_data import build_schur_data
from full_models import build_full_primal, build_full_dual
from coherent_models import build_coherent_primal
try:
    from .physical_reference import physical_performance_operator, solve_physical_reference
except ImportError:
    from physical_reference import physical_performance_operator, solve_physical_reference


def _solve(model):
    problem = model["problem"]
    problem.solve(solver="CLARABEL", tol_gap_abs=1e-9,
                  tol_gap_rel=1e-9, tol_feas=1e-9)
    if problem.status != "optimal":
        raise AssertionError(f"Unexpected numerical status {problem.status}")
    return float(problem.value)


class IndependentPhysicalReferenceTests(unittest.TestCase):
    def test_exact_haar_operator_normalization(self):
        for d, k, ell, rank in ((2, 1, 1, 2), (2, 1, 2, 5), (2, 2, 1, 5)):
            omega, actual_rank = physical_performance_operator(d, k, ell)
            self.assertEqual(actual_rank, rank)
            self.assertAlmostEqual(float(np.trace(omega)), d ** (k - ell), places=12)
            self.assertGreater(float(np.linalg.eigvalsh(omega)[0]), -1e-12)

    def test_physical_vs_split_primal_dual_and_coherent(self):
        # (2,1,2) exercises the non-tail Tr_I map.  The other two instances
        # recover known exact one-target implementations, including surplus
        # queries, and verify normalization of the independent Haar operator.
        for d, k, ell in ((2, 1, 1), (2, 1, 2), (2, 2, 1)):
            with self.subTest(d=d, k=k, ell=ell):
                physical = solve_physical_reference(d, k, ell)
                self.assertEqual(physical["status"], "optimal")
                residuals = physical["residuals"]
                self.assertGreater(residuals["min_eigenvalue_S"], -1e-7)
                self.assertGreater(residuals["min_eigenvalue_A"], -1e-7)
                self.assertLess(residuals["first_comb_max_abs"], 1e-7)
                self.assertLess(residuals["second_comb_max_abs"], 1e-7)
                data = build_schur_data(d, k, ell)
                primal = _solve(build_full_primal(data))
                dual = _solve(build_full_dual(data))
                coherent = _solve(build_coherent_primal(data))
                self.assertAlmostEqual(primal, physical["value"], delta=2e-6)
                self.assertAlmostEqual(coherent, physical["value"], delta=2e-6)
                self.assertAlmostEqual(dual, primal, delta=2e-6)
                if ell == 1:
                    self.assertAlmostEqual(primal, 1.0, delta=2e-6)


if __name__ == "__main__":
    unittest.main()
