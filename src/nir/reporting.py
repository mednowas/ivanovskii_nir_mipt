"""Таблицы и профили производительности по сохранённым результатам."""

import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from nir.paths import figure_dir, result_dir

LABELS = {
    "bt": "Бэктрекинг",
    "clipA": "Безопасный шаг с отсечением",
    "clipG": "Отсечение (Gorbunov et al.)",
    "aclip": "Адаптивное отсечение",
    "adgd": "prox-AdGD",
    "fista": "FISTA",
    "fix": "Шаг 1/L",
    "stm_reset": "Подобные треугольники, сброс",
    "stm_adapt": "Подобные треугольники, адаптивный старт",
}


def load(series, filename="results.jsonl"):
    with (result_dir(series) / filename).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def cost(record, method, eps="0.0001"):
    data = record["methods"].get(method)
    if data is None:
        return np.inf
    value = data["reach"][eps]["calls"] if "reach" in data else data["reach_calls"][eps]
    return np.inf if value is None else float(value)


def format_number(value):
    return "∞" if not np.isfinite(value) else f"{value:g}"


def table(records, methods, grouping, filename):
    lines = [
        "| Семейство | Задач | " + " | ".join(LABELS[m] for m in methods) + " |",
        "|---|---:|" + "---:|" * len(methods),
    ]
    for name in dict.fromkeys(grouping(r) for r in records):
        group = [r for r in records if grouping(r) == name]
        values = [format_number(np.median([cost(r, m) for r in group])) for m in methods]
        lines.append(f"| {name} | {len(group)} | " + " | ".join(values) + " |")
    text = (
        "Медиана числа вычислений f и ∇f до относительной невязки 10⁻⁴. "
        "∞ означает, что медианная стоимость не достигнута в пределах бюджета.\n\n"
        + "\n".join(lines)
        + "\n"
    )
    (figure_dir() / filename).write_text(text, encoding="utf-8")
    print(text)


def draw_profile(ax, records, methods):
    costs = np.array([[cost(r, m) for m in methods] for r in records])
    best = costs.min(axis=1)
    ratios = np.full_like(costs, np.inf)
    valid = np.isfinite(best) & (best > 0)
    ratios[valid] = costs[valid] / best[valid, None]
    # Если стартовая точка уже достигла допуска, нулевая стоимость считается лучшей.
    zero = best == 0
    ratios[zero] = np.where(costs[zero] == 0, 1.0, np.inf)
    tau = np.geomspace(1, 100, 300)
    for j, method in enumerate(methods):
        ax.semilogx(tau, [(ratios[:, j] <= t).mean() for t in tau], label=LABELS[method])
    ax.set(xlabel="Отношение стоимости к лучшему методу, τ", ylabel="Доля задач", ylim=(0, 1.02))
    ax.grid(alpha=0.25)


def profile(records, methods, filename):
    fig, ax = plt.subplots(figsize=(7.2, 4.2), layout="constrained")
    draw_profile(ax, records, methods)
    ax.legend(fontsize=8)
    fig.savefig(figure_dir() / filename)
    plt.close(fig)


def family(record):
    name = record.get("family", record.get("fam"))
    if name == "P1":
        return f"P1, κ = {record['kappa']}"
    if name == "PR" or "dataset" in record:
        return f"{record['dataset']}, {record['scaling']}"
    return name


def comparison():
    records = load("comparison")
    methods = ["bt", "clipA", "clipG", "aclip", "adgd", "fista"]
    table(records, methods, family, "comparison.md")
    profile(records, methods, "comparison_profiles.pdf")
    p1 = [r for r in records if r["family"] == "P1"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for ax, kappa in zip(axes.flat, [1, 10, 100, 1000]):
        draw_profile(ax, [r for r in p1 if r["kappa"] == kappa], methods)
        ax.set_title(f"P1, κ = {kappa}")
    axes[0, 0].legend(fontsize=7)
    fig.savefig(figure_dir() / "cosh_profiles.pdf")
    plt.close(fig)
    bounds = [
        r["convergence_bound"]["max_ratio_gap_over_bound"]
        for r in records
        if "convergence_bound" in r
    ]
    fig, ax = plt.subplots(figsize=(6, 3.8), layout="constrained")
    ax.hist(np.log10(bounds), bins=30)
    ax.axvline(0, color="C3", linestyle="--")
    ax.set(xlabel="log₁₀ максимального отношения невязки к оценке", ylabel="Число задач")
    fig.savefig(figure_dir() / "convergence_bound.pdf")
    plt.close(fig)


def regression():
    records = load("regression")
    methods = ["bt", "clipA", "clipG", "aclip", "adgd", "fista"]
    table(records, methods, family, "regression.md")
    profile(records, methods, "regression_profiles.pdf")


def accelerated():
    records = load("accelerated", "acceleration.jsonl")
    methods = ["stm_reset", "stm_adapt", "fista", "adgd"]

    def group(record):
        return f"PR, {record['scaling']}" if record["family"] == "PR" else family(record)

    table(records, methods, group, "accelerated.md")
    profile(records, methods, "accelerated_profiles.pdf")
    records = load("accelerated", "inexact.jsonl")
    record = next(r for r in records if r["family"] == "P1" and r["kappa"] == 10 and r["seed"] == 0)
    directory = result_dir("accelerated") / "hist"
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    uid = record["uid"]
    files = [(f"B_{uid}_exact.npz", "Точный градиент")]
    for rule, cap, name in [
        ("naive", 0, "Наивная оценка"),
        ("naive", 1, "Наивная оценка, ограничение шага"),
        ("thresh", 1, "Пороговая оценка, ограничение шага"),
    ]:
        files.append((f"B_{uid}_r0.01_{rule}_{cap}.npz", name))
    for filename, name in files:
        with np.load(directory / filename) as history:
            axes[0].semilogy(np.maximum(history["F"] - history["F_star"], 1e-16), label=name)
            axes[1].semilogy(history["alphas"], label=name)
    axes[0].set(ylabel="Численная невязка F(xᵏ) − Fref", xlabel="Итерация k")
    axes[1].set(ylabel="Длина шага αₖ", xlabel="Итерация k")
    axes[0].legend(fontsize=7)
    for axis in axes:
        axis.grid(alpha=0.25)
    fig.savefig(figure_dir() / "inexact_gradient.pdf")
    plt.close(fig)


def curvature_proxy():
    records = load("curvature_proxy")
    lines = [
        "| Семейство | Задач | Нарушений (K1) | Нарушений условия роста | Медиана L/κ* | Медиана коротких шагов |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in ("KL", "PR"):
        group = [r for r in records if r["fam"] == name]
        ratios = [r["ratio_Lglob_kappa"] for r in group if r["ratio_Lglob_kappa"] is not None]
        ratio = f"{np.median(ratios):.3g}" if ratios else "∞"
        lines.append(
            f"| {name} | {len(group)} | {sum(r['k1_viol'] for r in group)} | "
            f"{sum(r['k3_viol'] for r in group)} | {ratio} | "
            f"{np.median([r['n_small'] for r in group]):.0f} |"
        )
    text = "\n".join(lines) + "\n"
    (figure_dir() / "curvature_proxy.md").write_text(text, encoding="utf-8")
    print(text)


def step_bounds():
    records = load("step_bounds")
    lines = [
        "| Семейство | Задач | Нарушений оценки шага | Нарушений оценки кривизны | Нарушений оценки невязки |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in dict.fromkeys(family(r) for r in records):
        group = [r for r in records if family(r) == name]
        lines.append(
            f"| {name} | {len(group)} | {sum(r['viol_C'] for r in group)} | "
            f"{sum(r['viol_D'] for r in group)} | {sum(r['viol_A'] for r in group)} |"
        )
    text = (
        "\n".join(lines) + "\n\nПроверки выполняются до уровня округления, заданного в сценарии. "
    )
    text += "Невязки и расстояния рассчитаны относительно численного эталона.\n"
    (figure_dir() / "step_bounds.md").write_text(text, encoding="utf-8")
    print(text)


def local_curvature():
    records = load("local_curvature", "synthetic.jsonl")
    lines = [
        "Медиана числа вычислений градиента до относительной невязки 10⁻⁴.\n",
        "| Семейство | Задач | c = 2 | c = 4 |",
        "|---|---:|---:|---:|",
    ]
    for name in dict.fromkeys(family(r) for r in records):
        group = [r for r in records if family(r) == name]
        values = [
            format_number(
                np.median(
                    [np.inf if r[c]["reach_1e-4"] is None else r[c]["reach_1e-4"] for r in group]
                )
            )
            for c in ["c2", "c4"]
        ]
        lines.append(f"| {name} | {len(group)} | " + " | ".join(values) + " |")
    violations = sum(r["curvature_bound"]["violations"] for r in records)
    checked = sum(r["curvature_bound"]["checked_points"] for r in records)
    lines.append(f"\nНарушений оценки невязки: {violations}; проверено точек: {checked}.")
    lines.append(
        f"Оценка суммы квадратов шагов при c = 4 выполнена в "
        f"{sum(r['c4']['step_sum_bound_ok'] for r in records)} из {len(records)} задач."
    )
    text = "\n".join(lines) + "\n"
    (figure_dir() / "local_curvature.md").write_text(text, encoding="utf-8")
    print(text)
