"""Небольшой пример сравнения методов на задаче cosh с l1-регуляризацией."""

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from nir import algorithms
from nir.problems import Cosh


def run_demo(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    problem = Cosh(d=30, kappa=10, lam=0.03, R=8, rng=np.random.default_rng(42))
    n = 800
    histories = {
        "Бэктрекинг": algorithms.proximal_gradient(problem, n),
        "Отсечение": algorithms.clipped_gradient(problem, n, "A"),
        "prox-AdGD": algorithms.prox_adgd(problem, n),
        "FISTA": algorithms.fista(problem, n),
        "Подобные треугольники": algorithms.similar_triangles(problem, n, "adapt"),
    }
    reference = min(min(h.F) for h in [*histories.values(), algorithms.fista(problem, 4000)])
    initial_gap = problem.F(problem.x0) - reference
    fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    summary = {}
    for name, history in histories.items():
        gap = (np.array(history.F) - reference) / initial_gap
        ax.semilogy(history.calls, np.maximum(gap, 1e-14), label=name)
        summary[name] = {"relative_gap": float(gap[-1]), "calls": history.calls[-1]}
    ax.set(xlabel="Число вычислений f и ∇f", ylabel="Относительная численная невязка")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.savefig(output / "convergence.png", dpi=160)
    plt.close(fig)
    with (output / "summary.json").open("w", encoding="utf-8") as stream:
        json.dump(
            {"seed": 42, "iterations": n, "reference_value": reference, "methods": summary},
            stream,
            ensure_ascii=False,
            indent=2,
        )
    print(output.resolve())
