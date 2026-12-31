"""Run from the repository root with python -m unittest discover -s test."""

import unittest

from extras.mpmath_shell_fractional_laplacian import fractional_laplacian


class TestFractionalLaplacian(unittest.TestCase):
    def test_higher_orders(self):
        # Same noninteger orders and reference values as test/fractional_laplacian.jl.
        for s, ref in (("1.3", 15.232746559), ("1.7", -14.7341267399),
                       ("2.3", -1566.18352197), ("2.7", 2130.215069)):
            with self.subTest(s=s):
                value = fractional_laplacian(2, s, ".5", ".8", ".3", ".7")
                self.assertLess(abs(value / ref - 1), 1e-10)

    def test_removable_limits(self):
        # Half order, 2s = p + 1, and the local biharmonic operator.
        for s, p, q, ref in ((".5", ".3", ".3", 2.04581669047634),
                             (".75", ".5", ".3", 3.48892542384668),
                             ("2", "3", "3", 68.268096)):
            with self.subTest(s=s):
                value = fractional_laplacian(2, s, ".5", ".8", p, q)
                self.assertLess(abs(value / ref - 1), 1e-11)

    def test_unconverged_sums(self):
        for r in (".4999", "1.0002", ".71"):
            with self.subTest(r=r), self.assertRaises(ArithmeticError):
                fractional_laplacian(2, ".3", ".5", r, 0, 0)

    def test_direct_series_domain(self):
        with self.assertRaisesRegex(ValueError, "direct KdF"):
            fractional_laplacian(2, ".3", ".5", ".6", ".3", ".3")
