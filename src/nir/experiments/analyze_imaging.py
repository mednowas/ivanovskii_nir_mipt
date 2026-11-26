"""Рисунки деконволюции по сохранённым траекториям."""

import json
import os

import matplotlib
import numpy as np

from nir.paths import figure_dir, result_dir

matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.chdir(result_dir("imaging"))
OUT = str(figure_dir())
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 9,
        "axes.labelsize": 9,
        "legend.fontsize": 7,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "lines.linewidth": 1.3,
        "savefig.bbox": "tight",
        "figure.dpi": 150,
    }
)
W1, W2 = (3.3, 6.6)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    plt.close(fig)
    print("saved", name)


if os.path.exists("gaussian_histories.npz"):
    H = np.load("gaussian_histories.npz")
    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.5), sharey=True)
    for a, method, ttl in [(ax[0], "ista", "ISTA"), (ax[1], "fista", "FISTA")]:
        for n_inner, col in [(1, "C3"), (5, "C1"), (20, "C0")]:
            for warm, ls in [(False, "--"), (True, "-")]:
                k = f"{method}_inner{n_inner}_{('warm' if warm else 'cold')}"
                a.semilogy(
                    np.maximum(H[k], 1e-08),
                    ls,
                    color=col,
                    label=f"{n_inner} итер., {('тёплый' if warm else 'холодный')}",
                )
        a.set_title(ttl)
        a.set_xlabel("внешняя итерация $k$")
    ax[0].set_ylabel("$F(u_k)-F^*$")
    ax[1].legend(ncol=1, loc="upper right")
    save(fig, "gaussian_inexact_prox")
    fig, ax = plt.subplots(1, 3, figsize=(W2, 2.3))
    for a, key, ttl in zip(
        ax, ["u_true", "b", "u_ref"], ["исходное", "размытое + шум", "FISTA-TV (эталон)"]
    ):
        a.imshow(H[key], cmap="gray", vmin=0, vmax=1)
        a.set_title(ttl)
        a.axis("off")
    save(fig, "gaussian_images")
if os.path.exists("poisson_histories.npz"):
    H = np.load("poisson_histories.npz")
    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.6), sharey=True)
    for a, beta, mk in [(ax[0], 1.0, "o"), (ax[1], 0.1, "s")]:
        sg, sm, c = (H[f"curv_b{beta}_s_grad"], H[f"curv_b{beta}_s_map"], H[f"curv_b{beta}_c"])
        a.loglog(sg, c, mk, ms=2.5, mfc="none", color="C0", label="по $\\|\\nabla f(u)\\|$")
        a.loglog(sm, c, mk, ms=2.5, mfc="none", color="C1", label="по норме град. отображения")
        Lg = json.load(open("poisson.json", encoding="utf-8"))["cases"][f"beta={beta}"]["L_global"]
        a.axhline(Lg, color="C3", ls="--", lw=1, label=f"глобальная $L={Lg:g}$")
        a.set_title(f"$\\beta={beta:g}$")
        a.set_xlabel("норма")
    ax[0].set_ylabel("$\\lambda_{\\max}(\\nabla^2 f(u_k))$")
    ax[0].legend(loc="center left")
    save(fig, "poisson_curvature")
    names = [
        ("PG_1/L", "PG, шаг $1/L$", "C7", ":"),
        ("PG_backtracking", "PG, бэктрекинг", "C0", "-"),
        ("PG_(L0,L1)_grad", "PG-$(L_0,L_1)$, по $\\|\\nabla f\\|$", "C2", "-."),
        ("PG_(L0,L1)_map", "PG-$(L_0,L_1)$, по отображению", "C8", "--"),
        ("FISTA_bt_inner20", "FISTA, prox 20 итер.", "C3", "-"),
        ("FISTA_bt_inner1", "FISTA, prox 1 итер.", "C1", "-"),
    ]
    for beta in [1.0, 0.1]:
        fig, ax = plt.subplots(1, 2, figsize=(W2, 2.5), sharey=True)
        for a, start, ttl in [
            (ax[0], "zero", "старт $u_0=0$"),
            (ax[1], "const", "старт $u_0=$const"),
        ]:
            for key, lab, col, ls in names:
                g = H[f"b{beta}_{start}_{key}_gap"]
                a.semilogy(np.maximum(g, 0.001), ls, color=col, label=lab)
            a.set_title(ttl)
            a.set_xlabel("итерация $k$")
        ax[0].set_ylabel("$F(u_k)-F^*$")
        fig.legend(
            *ax[0].get_legend_handles_labels(),
            loc="upper center",
            ncol=3,
            bbox_to_anchor=(0.5, -0.09),
            frameon=False,
        )
        save(fig, f"poisson_convergence_beta{beta:g}")
    fig, ax = plt.subplots(1, 4, figsize=(W2, 1.9))
    for a, key, ttl in zip(
        ax,
        ["img_true", "img_obs", "img_rl_best", "img_star"],
        ["исходный фрагмент", "наблюдение", "Р–Л (ранняя остановка)", "KL + TV"],
    ):
        a.imshow(np.sqrt(np.maximum(H[key], 0)), cmap="gray")
        a.set_title(ttl, fontsize=7)
        a.axis("off")
    save(fig, "poisson_images")
if os.path.exists("adaptive_histories.npz"):
    H = np.load("adaptive_histories.npz")
    names = [
        ("PG-bt", "PG, бэктрекинг", "C0", "-"),
        (
            "PG-clip-bt(k=0.01,grad)",
            "адапт. отсечение, $\\zeta=10^{-2}$, $\\|\\nabla f\\|$",
            "C2",
            "-.",
        ),
        ("PG-clip-bt(k=0.01,map)", "адапт. отсечение, $\\zeta=10^{-2}$, отображение", "C8", "--"),
        ("prox-AdGD", "prox-AdGD", "C4", "-"),
        ("FISTA-bt", "FISTA, бэктрекинг", "C3", "-"),
    ]
    for beta in [1.0, 0.1]:
        fig, ax = plt.subplots(1, 2, figsize=(W2, 2.5), sharey=True)
        for a, start, ttl in [
            (ax[0], "zero", "старт $u_0=0$"),
            (ax[1], "const", "старт $u_0=$const"),
        ]:
            for key, lab, col, ls in names:
                g = H[f"b{beta}_{start}_{key}_gap"]
                n = H[f"b{beta}_{start}_{key}_nprox"]
                a.semilogy(n, np.maximum(g, 0.001), ls, color=col, label=lab)
            a.set_title(ttl)
            a.set_xlabel("вызовы prox")
        ax[0].set_ylabel("$F(u_k)-F^*$")
        fig.legend(
            *ax[0].get_legend_handles_labels(),
            loc="upper center",
            ncol=3,
            bbox_to_anchor=(0.5, -0.09),
            frameon=False,
        )
        save(fig, f"adaptive_beta{beta:g}")
