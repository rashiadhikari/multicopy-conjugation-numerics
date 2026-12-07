"""Exact, representation-theoretic checks independent of the SDP solvers."""

from fractions import Fraction
import json
import unittest

from schur_data import (
    antisymmetric_completed_fidelity, antisymmetric_fidelity_bound,
    build_schur_data, label_manifest, lr_coefficient, partitions,
    scalar_path_bound, sector_complement_data, skew_path_count,
    specht_dimension, unitary_dimension, wrapped_shape,
)


class ExactSchurDataTests(unittest.TestCase):
    def test_small_dimensions_and_schur_weyl_identity(self):
        self.assertEqual(partitions(4, 3), ((4,), (3, 1), (2, 2), (2, 1, 1)))
        self.assertEqual(specht_dimension((3, 2, 1)), 16)
        self.assertEqual(unitary_dimension((2, 1), 3), 8)
        self.assertEqual(unitary_dimension((1, 1, 1), 2), 0)
        for d in (2, 3, 4):
            for n in range(0, 8):
                self.assertEqual(sum(specht_dimension(lam) * unitary_dimension(lam, d)
                                     for lam in partitions(n, d)), d ** n)

    def test_lr_multiplicity_and_tensor_product_dimensions(self):
        self.assertEqual(lr_coefficient((2, 1), (2, 1), (3, 2, 1)), 2)
        self.assertEqual(lr_coefficient((2,), (2,), (2, 2)), 1)
        self.assertEqual(lr_coefficient((2,), (2,), (2, 1, 1)), 0)
        self.assertEqual(lr_coefficient((), (2, 1), (2, 1)), 1)
        # Tensor-product dimension identities check coefficients beyond the
        # multiplicity-free Pieri regime.
        for d in (2, 3, 4):
            for k, ell in ((1, 3), (2, 2), (3, 3), (3, 4)):
                for alpha in partitions(k, d):
                    for beta in partitions(ell, d):
                        total = sum(lr_coefficient(alpha, beta, lam) * unitary_dimension(lam, d)
                                    for lam in partitions(k + ell, d))
                        self.assertEqual(total, unitary_dimension(alpha, d) * unitary_dimension(beta, d))
                        for lam in partitions(k + ell, d):
                            self.assertEqual(lr_coefficient(alpha, beta, lam),
                                             lr_coefficient(beta, alpha, lam))

    def test_restriction_dimensions_and_lr_copy_labels(self):
        data = build_schur_data(3, 3, 3)
        for lam, sector in data.sectors.items():
            self.assertEqual(sector.f, len(sector.labels))
            self.assertEqual(sector.f,
                             sum(lr_coefficient(alpha, beta, lam) * data.f_query[alpha] * data.f_target[beta]
                                 for alpha in data.query_shapes for beta in data.target_shapes))
            self.assertEqual(len(set(sector.labels)), sector.f)
            for (alpha, beta, a, r), indices in sector.groups.items():
                self.assertEqual([sector.labels[j].u for j in indices], list(range(data.f_query[alpha])))
                self.assertTrue(all((sector.labels[j].alpha, sector.labels[j].beta,
                                     sector.labels[j].a, sector.labels[j].r) == (alpha, beta, a, r)
                                    for j in indices))
        labels = [j for j in data.sectors[(3, 2, 1)].labels
                  if j.alpha == (2, 1) and j.beta == (2, 1)]
        self.assertEqual(len(labels), 8)
        self.assertEqual({j.r for j in labels}, {0, 1})

    def test_both_exact_trace_normalizations(self):
        # Apply each split partial-trace formula to the full identity.  The
        # answers must be d^ell I_I and d^k I_P, respectively.
        for d, k, ell in ((2, 1, 2), (3, 2, 3), (3, 3, 3), (4, 3, 2)):
            data = build_schur_data(d, k, ell)
            for alpha in data.query_shapes:
                for u in range(data.f_query[alpha]):
                    trace_f = sum(Fraction(sector.m, data.m_query[alpha])
                                  for sector in data.sectors.values()
                                  for j in sector.labels if j.alpha == alpha and j.u == u)
                    self.assertEqual(trace_f, d ** ell)
            for beta in data.target_shapes:
                for a in range(data.f_target[beta]):
                    trace_i = sum(Fraction(sector.m, data.m_target[beta])
                                  for sector in data.sectors.values()
                                  for j in sector.labels if j.beta == beta and j.a == a)
                    self.assertEqual(trace_i, d ** k)

    def test_skew_counts_independent_restriction_identity(self):
        for n in range(7):
            for lam in partitions(n):
                self.assertEqual(skew_path_count(lam, ()), specht_dimension(lam))
                self.assertEqual(skew_path_count(lam, lam), 1)
                for k in range(n + 1):
                    self.assertEqual(sum(skew_path_count(lam, alpha) * specht_dimension(alpha)
                                         for alpha in partitions(k)), specht_dimension(lam))
        self.assertEqual(skew_path_count((2, 1), (2, 2)), 0)

    def test_exact_analytical_values_and_empty_core(self):
        self.assertEqual(antisymmetric_fidelity_bound(4, 1, 2), Fraction(3, 128))
        self.assertEqual(antisymmetric_completed_fidelity(4, 1, 2), Fraction(53, 2048))
        self.assertIsNone(antisymmetric_fidelity_bound(2, 2, 1))
        empty = sector_complement_data(4, 1, 1)
        self.assertEqual(empty["p"], 0)
        self.assertEqual(empty["completed_mixed_fidelity"], Fraction(1, 16))
        self.assertIsNone(empty["q"])
        self.assertEqual(empty["formal_q"], -1)
        partial = sector_complement_data(4, 2, 2)
        self.assertEqual(partial["p"], Fraction(3, 8))
        self.assertEqual(partial["branch_fidelity"], Fraction(9, 64))
        self.assertEqual(partial["completed_mixed_fidelity"], Fraction(293, 2048))
        exact = sector_complement_data(3, 4, 2)
        self.assertEqual(exact["p"], 1)
        self.assertEqual(exact["completed_mixed_fidelity"], 1)
        for d in (2, 3, 4, 5):
            for k in range(1, d):
                value, maximizers = scalar_path_bound(d, k, 1)
                self.assertEqual(value, Fraction(k + 1, d * (d - k)))
                self.assertIn((1,) * (k + 1), maximizers)

    def test_manifest_and_wrapped_shape(self):
        self.assertEqual(wrapped_shape(7, 3), (3, 2, 2))
        self.assertEqual(wrapped_shape(2, 4), (1, 1))
        self.assertEqual(wrapped_shape(0, 4), ())
        data = build_schur_data(3, 2, 2)
        self.assertEqual(data.sector_shapes, partitions(4, 3))
        self.assertEqual(label_manifest(data), json.loads(json.dumps(data.to_dict())))
        self.assertEqual(label_manifest(data), label_manifest(build_schur_data(3, 2, 2)))
        with self.assertRaises(ValueError):
            build_schur_data(3, 2, 2, max_sector_dimension=1)
        with self.assertRaises(ValueError):
            sector_complement_data(3, 1, 1, s=2)


if __name__ == "__main__":
    unittest.main()
