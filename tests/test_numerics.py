"""Проверки операторов и методов на задачах с доступным эталоном."""

import hashlib
import json
import unittest
from pathlib import Path

import numpy as np

from nir import algorithms
from nir.imaging import Blur, div2, grad2, prox_tv, prox_tv_nonneg, tv
from nir.problems import Cosh, KLDeconvolution, PoissonRegression, Quartic


class Quadratic:
    """F(x) = ‖x − b‖²/2 + λ‖x‖₁, минимум известен точно."""

    def __init__(self):
        self.b = np.array([2.0, -1.0, 0.1])
        self.lam = 0.3
        self.x0 = np.array([-2.0, 1.0, 4.0])
        self.c0, self.c1, self.Gh = 1.0, 0.0, self.lam * np.sqrt(3)

    def f(self, x):
        return 0.5 * np.sum((x - self.b) ** 2)

    def grad(self, x):
        return x - self.b

    def F(self, x):
        return self.f(x) + self.lam * np.abs(x).sum()

    def prox(self, x, alpha):
        return np.sign(x) * np.maximum(np.abs(x) - alpha * self.lam, 0.0)

    def clip_s(self, x, gr):
        return np.linalg.norm(gr)

    def project_y(self, x):
        return x


class NumericalTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(17)

    def test_problem_gradients(self):
        rng = self.rng
        X = rng.normal(size=(15, 5))
        problems = [
            Quartic(5, 0.1, 2, rng),
            Cosh(5, 3, 0.1, 2, rng),
            KLDeconvolution(np.ones(5) * 3, 1.5, 1, 0.1, "const", rng),
            PoissonRegression(X, np.arange(15) % 3, np.ones(15), 0.1, "zero", rng),
        ]
        for problem in problems:
            with self.subTest(problem=type(problem).__name__):
                x = problem.x0.copy()
                v = rng.normal(size=x.shape)
                v /= np.linalg.norm(v)
                h = 1e-6
                finite_difference = (problem.f(x + h * v) - problem.f(x - h * v)) / (2 * h)
                np.testing.assert_allclose(
                    problem.grad(x) @ v, finite_difference, rtol=2e-6, atol=1e-7
                )

    def test_blur_adjoint(self):
        blur = Blur(16, 2)
        x, y = self.rng.normal(size=(2, 16, 16))
        np.testing.assert_allclose(np.sum(blur.A(x) * y), np.sum(x * blur.At(y)), atol=1e-12)
        np.testing.assert_allclose(blur.A(np.ones_like(x)), 1, atol=1e-12)

    def test_difference_adjoint(self):
        u, px, py = self.rng.normal(size=(3, 12, 12))
        gx, gy = grad2(u)
        np.testing.assert_allclose(np.sum(gx * px + gy * py), -np.sum(u * div2(px, py)), atol=1e-11)

    def test_tv_prox_primal_dual_gap(self):
        z = self.rng.normal(size=(12, 12))
        tau = 0.2
        u, (px, py) = prox_tv(z, tau, 1000)
        primal = 0.5 * np.sum((u - z) ** 2) + tau * tv(u)
        dual = 0.5 * np.sum(z**2) - 0.5 * np.sum((z + tau * div2(px, py)) ** 2)
        self.assertLess(abs(primal - dual), 1e-5)
        self.assertLessEqual(np.max(np.hypot(px, py)), 1 + 1e-12)

    def test_nonnegative_tv_prox(self):
        z = self.rng.normal(size=(12, 12))
        u, _ = prox_tv_nonneg(z, 0.2, 500)
        self.assertGreaterEqual(u.min(), 0)
        feasible = np.maximum(z, 0)

        def objective(x):
            return 0.5 * np.sum((x - z) ** 2) + 0.2 * tv(x)

        self.assertLessEqual(objective(u), objective(feasible) + 1e-8)

    def test_methods_reach_known_minimum(self):
        problem = Quadratic()
        solution = problem.prox(problem.b, 1)
        optimum = problem.F(solution)
        methods = [
            algorithms.proximal_gradient,
            algorithms.prox_adgd,
            algorithms.fista,
            lambda p, n: algorithms.clipped_gradient(p, n, "A"),
            lambda p, n: algorithms.similar_triangles(p, n, "adapt"),
        ]
        for method in methods:
            with self.subTest(method=method):
                history = method(problem, 150)
                self.assertTrue(np.all(np.isfinite(history.F)))
                self.assertLess(abs(min(history.F) - optimum), 1e-4)
                self.assertEqual(len(history.F), 151)
                self.assertTrue(np.all(np.diff(history.calls) > 0))

    def test_proximal_gradient_descent(self):
        problem = Cosh(10, 3, 0.1, 5, self.rng)
        history = algorithms.proximal_gradient(problem, 100)
        self.assertTrue(np.all(np.diff(history.F) < 1e-9))

    def test_inexact_gradient_curvature_bound(self):
        problem = Quadratic()
        for delta in [0.0, 1e-3, 0.1]:
            with self.subTest(delta=delta):
                history = algorithms.prox_adgd_inexact(
                    problem, 200, 5, delta, "thresh", 1.0, self.rng
                )
                self.assertEqual(history.viol_hat, 0)
                self.assertTrue(np.all(history.alphas <= 1.0))
                self.assertLess(min(history.F) - problem.F(problem.prox(problem.b, 1)), 0.1)

    def test_regression_step_does_not_change_other_problems(self):
        problem = Quartic(5, 0.1, 2, self.rng)
        before = algorithms.clipped_gradient(problem, 10, "A").F
        X = self.rng.normal(size=(10, 5))
        regression = PoissonRegression(X, np.ones(10), np.ones(10), 0.1, "zero", self.rng)
        algorithms.clipped_gradient(regression, 10, "A")
        np.testing.assert_array_equal(before, algorithms.clipped_gradient(problem, 10, "A").F)


class SavedResultsTests(unittest.TestCase):
    def test_checksums(self):
        directory = Path(__file__).resolve().parents[1] / "results"
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        for filename, expected in manifest["files"].items():
            with self.subTest(file=filename):
                self.assertEqual(
                    hashlib.sha256((directory / filename).read_bytes()).hexdigest(), expected
                )

    def test_series_sizes_and_unique_instances(self):
        directory = Path(__file__).resolve().parents[1] / "results"
        sizes = {
            "comparison/results.jsonl": 1240,
            "regression/results.jsonl": 120,
            "regression/results_extra.jsonl": 40,
            "step_bounds/results.jsonl": 120,
            "local_curvature/synthetic.jsonl": 120,
            "local_curvature/regression.jsonl": 24,
            "curvature_proxy/results.jsonl": 344,
            "accelerated/acceleration.jsonl": 178,
            "accelerated/inexact.jsonl": 12,
        }
        for filename, size in sizes.items():
            with self.subTest(file=filename):
                records = [
                    json.loads(s)
                    for s in (directory / filename).read_text(encoding="utf-8").splitlines()
                ]
                self.assertEqual(len(records), size)
                self.assertEqual(len({r["uid"] for r in records}), size)


if __name__ == "__main__":
    unittest.main()
