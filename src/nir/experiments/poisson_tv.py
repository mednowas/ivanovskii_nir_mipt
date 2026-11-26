"""Пуассоновская деконволюция с TV-регуляризацией и неотрицательностью."""

import os

from nir.paths import result_dir

os.chdir(result_dir("imaging"))

import json
import time

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import linprog

from nir.imaging import Blur, PoissonKL, load_hubble, prox_tv_nonneg, psnr, tv

N, SIGMA, PEAK, NU, NIT = (256, 2.0, 1000.0, 0.56, 300)
rng = np.random.default_rng(20261121)
u_true = PEAK * load_hubble(N, r0=300, c0=400)
B = Blur(N, SIGMA)


class Prox:
    def __init__(self, lam, n_inner):
        self.lam, self.n_inner, self.p = (lam, n_inner, None)

    def __call__(self, z, eta):
        u, self.p = prox_tv_nonneg(z, eta * self.lam, self.n_inner, self.p)
        return u


def Fval(problem, u, lam):
    return problem.f(u) + lam * tv(u)


def track(problem, u, lam, h, q):
    h.append(Fval(problem, u, lam))
    q.append(psnr(u, u_true))


def pg_const(problem, u0, lam, n, L, n_inner=20):
    pr = Prox(lam, n_inner)
    u = u0.copy()
    h, q = ([], [])
    for _ in range(n):
        u = pr(u - problem.grad(u) / L, 1 / L)
        track(problem, u, lam, h, q)
    return (u, h, q, {})


def pg_bt(problem, u0, lam, n, L_init=1.0, n_inner=20, traj=None):
    pr = Prox(lam, n_inner)
    u = u0.copy()
    Lk = L_init
    h, q, Ls = ([], [], [])
    for k in range(n):
        g = problem.grad(u)
        fu = problem.f(u)
        Lk *= 0.7
        while True:
            p_save = pr.p
            v = pr(u - g / Lk, 1 / Lk)
            d = v - u
            if problem.f(v) <= fu + np.sum(g * d) + Lk / 2 * np.sum(d * d) + 1e-09 * abs(fu):
                break
            pr.p = p_save
            Lk *= 2
        if traj is not None and k % 3 == 0:
            traj.append((u.copy(), float(np.linalg.norm(g)), float(Lk * np.linalg.norm(d))))
        u = v
        Ls.append(Lk)
        track(problem, u, lam, h, q)
    return (u, h, q, {"L_median": float(np.median(Ls)), "L_last": Lk})


def pg_l0l1(problem, u0, lam, n, L0, L1, mode, n_inner=20):
    pr = Prox(lam, n_inner)
    u = u0.copy()
    h, q, etas = ([], [], [])
    r = None
    viol = 0
    for _ in range(n):
        g = problem.grad(u)
        fu = problem.f(u)
        s = np.linalg.norm(g) if mode == "grad" or r is None else r
        G = L0 + L1 * s
        eta = NU / G
        v = pr(u - eta * g, eta)
        d = v - u
        if not np.isfinite(problem.f(v)) or problem.f(v) > fu + np.sum(
            g * d
        ) + np.e * G / 2 * np.sum(d * d):
            viol += 1
        r = np.linalg.norm(d) / eta
        u = v
        etas.append(eta)
        track(problem, u, lam, h, q)
    return (u, h, q, {"eta_first": etas[0], "eta_last": etas[-1], "descent_violations": viol})


def fista_bt(problem, u0, lam, n, n_inner=20, decrease=0.9, L_init=1.0):
    pr = Prox(lam, n_inner)
    u = u0.copy()
    y = u.copy()
    t = 1.0
    Lk = L_init
    h, q = ([], [])
    for _ in range(n):
        Lk *= decrease
        g = problem.grad(y)
        fy = problem.f(y)
        while True:
            p_save = pr.p
            v = pr(y - g / Lk, 1 / Lk)
            d = v - y
            if problem.f(v) <= fy + np.sum(g * d) + Lk / 2 * np.sum(d * d) + 1e-09 * abs(fy):
                break
            pr.p = p_save
            Lk *= 2
        t_new = (1 + np.sqrt(1 + 4 * t * t)) / 2
        y = np.maximum(v + (t - 1) / t_new * (v - u), 0.0)
        u, t = (v, t_new)
        track(problem, u, lam, h, q)
    return (u, h, q, {"L_last": Lk})


def rl(problem, u0, lam, n):
    u = np.maximum(u0.copy(), 1e-06)
    h, q = ([], [])
    At1 = problem.B.At(np.ones_like(u))
    for _ in range(n):
        u = u * problem.B.At(problem.b / problem.t(u)) / At1
        track(problem, u, lam, h, q)
    return (u, h, q, {})


def fit_l0l1(s, c):
    s, c = (np.asarray(s), np.asarray(c))
    r = linprog(
        [1.0, np.median(s)], A_ub=-np.c_[np.ones_like(s), s], b_ub=-c, bounds=[(0, None), (0, None)]
    )
    return (float(r.x[0]), float(r.x[1]))


T0 = time.time()
HIST = {}
out = {"N": N, "sigma_psf": SIGMA, "peak_photons": PEAK, "nu": NU, "n_iter": NIT, "cases": {}}
for beta in [1.0, 0.1]:
    b = rng.poisson(B.A(u_true) + beta).astype(float)
    problem = PoissonKL(B, b, beta)
    u_c = np.full_like(b, max(b.mean() - beta, 0.001))
    case = {
        "beta": beta,
        "L_global": problem.global_L(),
        "psnr_observed": psnr(np.maximum(b - beta, 0), u_true),
    }
    best = None
    for lam in [0.03, 0.1, 0.3, 1.0, 3.0]:
        u_l, _, _, _ = fista_bt(problem, u_c, lam, 1000, n_inner=30)
        qv = psnr(u_l, u_true)
        case.setdefault("lam_search_psnr_1000it", {})[str(lam)] = qv
        if best is None or qv > best[1]:
            best = (lam, qv)
    lam = best[0]
    case["lam"] = lam
    u_star, h_star, _, _ = fista_bt(problem, u_c, lam, 4000, n_inner=50)
    F_star = min(h_star)
    case.update(
        {
            "F_star": F_star,
            "psnr_star": psnr(u_star, u_true),
            "grad_norm_at_star": float(np.linalg.norm(problem.grad(u_star))),
        }
    )
    traj = []
    for u0 in [np.zeros_like(b), u_c]:
        pg_bt(problem, u0, lam, NIT, traj=traj)
    s_g = np.array([t[1] for t in traj])
    s_m = np.array([t[2] for t in traj])
    c = np.array([problem.lam_max(t[0]) for t in traj])
    L0g, L1g = fit_l0l1(s_g, c)
    L0m, L1m = fit_l0l1(s_m, c)
    HIST[f"curv_b{beta}_s_grad"] = s_g
    HIST[f"curv_b{beta}_s_map"] = s_m
    HIST[f"curv_b{beta}_c"] = c
    case.update(
        {
            "n_points": len(traj),
            "curv_range": [float(c.min()), float(c.max())],
            "grad_norm_range": [float(s_g.min()), float(s_g.max())],
            "map_norm_range": [float(s_m.min()), float(s_m.max())],
            "fit_grad": [L0g, L1g],
            "fit_map": [L0m, L1m],
            "L0+L1*G_star(grad)": L0g + L1g * case["grad_norm_at_star"],
        }
    )
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
    for a, s, (L0_, L1_), nm in [
        (ax[0], s_g, (L0g, L1g), "||grad f(u)||"),
        (ax[1], s_m, (L0m, L1m), "||градиентное отображение||"),
    ]:
        a.loglog(s, c, ".", ms=4)
        ss = np.logspace(np.log10(max(s.min(), 1e-06)), np.log10(s.max()), 50)
        a.loglog(ss, L0_ + L1_ * ss, "-", label=f"L0={L0_:.3g}, L1={L1_:.3g}")
        a.axhline(problem.global_L(), color="r", ls="--", label=f"глоб. L={problem.global_L():.3g}")
        a.set_xlabel(nm)
        a.set_ylabel("lambda_max(Hess f)")
        a.legend(fontsize=7)
    fig.suptitle(f"Пуассоновская деконволюция: кривизна, beta={beta}", fontsize=9)
    plt.tight_layout()
    plt.savefig(f"poisson_curvature_beta{beta}.png", dpi=130)
    plt.close()
    for start_name, u0 in [("zero", np.zeros_like(b)), ("const", u_c)]:
        runs = {
            "PG_1/L": pg_const(problem, u0, lam, NIT, problem.global_L()),
            "PG_backtracking": pg_bt(problem, u0, lam, NIT),
            "PG_(L0,L1)_grad": pg_l0l1(problem, u0, lam, NIT, L0g, L1g, "grad"),
            "PG_(L0,L1)_map": pg_l0l1(problem, u0, lam, NIT, L0m, L1m, "map"),
            "FISTA_bt_inner20": fista_bt(problem, u0, lam, NIT, n_inner=20),
            "FISTA_bt_inner1": fista_bt(problem, u0, lam, NIT, n_inner=1),
            "Richardson-Lucy": rl(problem, u0, lam, NIT),
        }
        rr = {}
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for name, (u, h, q, info) in runs.items():
            gap = np.array(h) - F_star
            q = np.array(q)
            HIST[f"b{beta}_{start_name}_{name}_gap"] = gap
            HIST[f"b{beta}_{start_name}_{name}_psnr"] = q
            rr[name] = {
                "gap_10": float(gap[9]),
                "gap_50": float(gap[49]),
                "gap_end": float(gap[-1]),
                "psnr_end": float(q[-1]),
                "psnr_best": float(q.max()),
                "psnr_best_iter": int(q.argmax()) + 1,
                **info,
            }
            ax[0].semilogy(np.maximum(gap, 1e-06), label=name)
            ax[1].plot(q, label=name)
        ax[0].set_xlabel("итерация")
        ax[0].set_ylabel("F(u_k) - F*")
        ax[1].set_xlabel("итерация")
        ax[1].set_ylabel("PSNR, дБ")
        ax[1].set_ylim(15, 35)
        ax[0].legend(fontsize=7)
        fig.suptitle(f"Пуассоновская деконволюция: beta={beta}, старт {start_name}", fontsize=9)
        plt.tight_layout()
        plt.savefig(f"poisson_curves_beta{beta}_{start_name}.png", dpi=130)
        plt.close()
        case[f"start_{start_name}"] = rr
        if beta == 1.0 and start_name == "const":
            u_rl_best = None
            u_tmp = np.maximum(u0.copy(), 1e-06)
            At1 = B.At(np.ones_like(u_tmp))
            for _ in range(rr["Richardson-Lucy"]["psnr_best_iter"]):
                u_tmp = u_tmp * B.At(b / problem.t(u_tmp)) / At1
            fig, ax = plt.subplots(1, 4, figsize=(12, 3.4))
            show = [
                (u_true, "исходный фрагмент XDF"),
                (b, "наблюдение (Пуассон)"),
                (u_tmp, f"Р–Л, лучшая итерация {rr['Richardson-Lucy']['psnr_best_iter']}"),
                (u_star, f"KL + TV, lam={lam}"),
            ]
            HIST["img_true"] = u_true
            HIST["img_obs"] = b
            HIST["img_rl_best"] = u_tmp
            HIST["img_star"] = u_star
            for a, (im, ttl) in zip(ax, show):
                a.imshow(np.sqrt(np.maximum(im, 0)), cmap="gray")
                a.set_title(ttl, fontsize=8)
                a.axis("off")
            plt.tight_layout()
            plt.savefig("poisson_images.png", dpi=130)
            plt.close()
    out["cases"][f"beta={beta}"] = case
np.savez("poisson_histories.npz", **HIST)
out["time_s"] = time.time() - T0
with open("poisson.json", "w", encoding="utf-8") as fh:
    json.dump(out, fh, indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
