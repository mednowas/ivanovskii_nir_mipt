"""Адаптивные методы для пуассоновской деконволюции с TV-регуляризацией."""

import os

from nir.paths import result_dir

os.chdir(result_dir("imaging"))

import json
import time

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from nir.imaging import Blur, PoissonKL, load_hubble, prox_tv_nonneg, psnr, tv

N, SIGMA, PEAK, LAM, NIT, INNER = (256, 2.0, 1000.0, 0.01, 300, 20)
rng = np.random.default_rng(20261121)
u_true = PEAK * load_hubble(N, r0=300, c0=400)
B = Blur(N, SIGMA)


class Counter:
    def __init__(self, problem):
        self.problem, self.nf, self.ng, self.nprox, self.p = (problem, 0, 0, 0, None)

    def f(self, u):
        self.nf += 1
        return self.problem.f(u)

    def grad(self, u):
        self.ng += 1
        return self.problem.grad(u)

    def prox(self, z, eta, keep=True):
        self.nprox += 1
        u, p = prox_tv_nonneg(z, eta * LAM, INNER, self.p)
        if keep:
            self.p = p
        return (u, p)


def F(problem, u):
    return problem.f(u) + LAM * tv(u)


def record(C, u, log):
    log["F"].append(F(C.problem, u))
    log["psnr"].append(psnr(u, u_true))
    log["nprox"].append(C.nprox)
    log["ng"].append(C.ng)
    log["nf"].append(C.nf)


def new_log():
    return {"F": [], "psnr": [], "nprox": [], "ng": [], "nf": [], "eta": []}


def pg_clip_bt(problem, u0, kappa=0.0, s_mode="grad", n=NIT):
    C = Counter(problem)
    u = u0.copy()
    M = 1.0
    r = None
    log = new_log()
    for _ in range(n):
        g = C.grad(u)
        fu = C.f(u)
        s = np.linalg.norm(g) if s_mode == "grad" or r is None else r
        M *= 0.7
        while True:
            eta = 1.0 / (M * (1 + kappa * s))
            v, p = C.prox(u - eta * g, eta, keep=False)
            d = v - u
            if C.f(v) <= fu + np.sum(g * d) + np.sum(d * d) / (2 * eta) + 1e-09 * abs(fu):
                C.p = p
                break
            M *= 2
        r = np.linalg.norm(d) / eta
        u = v
        log["eta"].append(eta)
        record(C, u, log)
    return (u, log)


def prox_adgd(problem, u0, n=NIT, eta0=0.001):
    C = Counter(problem)
    log = new_log()
    u_prev = u0.copy()
    g_prev = C.grad(u_prev)
    u, _ = C.prox(u_prev - eta0 * g_prev, eta0)
    a_prev, theta = (eta0, 1.0 / 3.0)
    record(C, u, log)
    log["eta"].append(eta0)
    for _ in range(n - 1):
        g = C.grad(u)
        dx = np.linalg.norm(u - u_prev)
        dg = np.linalg.norm(g - g_prev)
        Lk = dg / dx if dx > 0 else 0.0
        q = 2 * a_prev**2 * Lk**2 - 1
        a = min(
            np.sqrt(2.0 / 3.0 + theta) * a_prev,
            a_prev / np.sqrt(q) if q > 0 else np.inf,
            10000000000.0,
        )
        v, _ = C.prox(u - a * g, a)
        theta = a / a_prev
        u_prev, g_prev, a_prev, u = (u, g, a, v)
        log["eta"].append(a)
        record(C, u, log)
    return (u, log)


def prox_adgd_2020(problem, u0, n=NIT, eta0=0.001):
    C = Counter(problem)
    log = new_log()
    u_prev = u0.copy()
    g_prev = C.grad(u_prev)
    u, _ = C.prox(u_prev - eta0 * g_prev, eta0)
    eta_prev, theta = (eta0, 1000000000000.0)
    record(C, u, log)
    log["eta"].append(eta0)
    for _ in range(n - 1):
        g = C.grad(u)
        dg = np.linalg.norm(g - g_prev)
        cand = np.linalg.norm(u - u_prev) / (2 * dg) if dg > 0 else np.inf
        eta = min(np.sqrt(1 + theta) * eta_prev, cand)
        v, _ = C.prox(u - eta * g, eta)
        theta = eta / eta_prev
        u_prev, g_prev, eta_prev, u = (u, g, eta, v)
        log["eta"].append(eta)
        record(C, u, log)
    return (u, log)


def fista_bt(problem, u0, n=NIT):
    C = Counter(problem)
    u = u0.copy()
    y = u.copy()
    t = 1.0
    Lk = 1.0
    log = new_log()
    for _ in range(n):
        Lk *= 0.9
        g = C.grad(y)
        fy = C.f(y)
        while True:
            v, p = C.prox(y - g / Lk, 1 / Lk, keep=False)
            d = v - y
            if C.f(v) <= fy + np.sum(g * d) + Lk / 2 * np.sum(d * d) + 1e-09 * abs(fy):
                C.p = p
                break
            Lk *= 2
        t_new = (1 + np.sqrt(1 + 4 * t * t)) / 2
        y = np.maximum(v + (t - 1) / t_new * (v - u), 0.0)
        u, t = (v, t_new)
        log["eta"].append(1 / Lk)
        record(C, u, log)
    return (u, log)


def first_reach(log, F_star, tol):
    gap = np.array(log["F"]) - F_star
    idx = np.where(gap <= tol)[0]
    if len(idx) == 0:
        return None
    i = int(idx[0])
    return {"iter": i + 1, "nprox": log["nprox"][i], "ng": log["ng"][i], "nf": log["nf"][i]}


HIST = {}
T0 = time.time()
out = {
    "N": N,
    "sigma_psf": SIGMA,
    "peak": PEAK,
    "lam": LAM,
    "n_iter": NIT,
    "inner": INNER,
    "cases": {},
}
for beta in [1.0, 0.1]:
    b = rng.poisson(B.A(u_true) + beta).astype(float)
    problem = PoissonKL(B, b, beta)
    u_c = np.full_like(b, max(b.mean() - beta, 0.001))
    u_star, log_star = fista_bt(problem, u_c, n=4000)
    F_star = min(log_star["F"])
    case = {
        "beta": beta,
        "L_global": problem.global_L(),
        "F_star": F_star,
        "psnr_star": psnr(u_star, u_true),
    }
    tol = 1e-06 * abs(F_star)
    case["tol_abs"] = tol
    for start_name, u0 in [("zero", np.zeros_like(b)), ("const", u_c)]:
        runs = {"PG-bt": pg_clip_bt(problem, u0, 0.0)}
        for kappa in [0.001, 0.01, 0.1]:
            for s_mode in ["grad", "map"]:
                runs[f"PG-clip-bt(k={kappa:g},{s_mode})"] = pg_clip_bt(problem, u0, kappa, s_mode)
        runs["prox-AdGD"] = prox_adgd(problem, u0)
        runs["prox-AdGD-2020"] = prox_adgd_2020(problem, u0)
        runs["FISTA-bt"] = fista_bt(problem, u0)
        rr = {}
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
        for name, (u, log) in runs.items():
            gap = np.array(log["F"]) - F_star
            HIST[f"b{beta}_{start_name}_{name}_gap"] = gap
            HIST[f"b{beta}_{start_name}_{name}_nprox"] = np.array(log["nprox"])
            HIST[f"b{beta}_{start_name}_{name}_eta"] = np.array(log["eta"])
            rr[name] = {
                "gap_50": float(gap[49]),
                "gap_end": float(gap[-1]),
                "psnr_end": float(log["psnr"][-1]),
                "psnr_best": float(max(log["psnr"])),
                "prox_calls": log["nprox"][-1],
                "f_evals": log["nf"][-1],
                "grad_evals": log["ng"][-1],
                "eta_median": float(np.median(log["eta"])),
                "eta_last": float(log["eta"][-1]),
                "reach_rel1e-6": first_reach(log, F_star, tol),
                "monotone_violations": int(np.sum(np.diff(log["F"]) > 1e-09 * abs(F_star))),
            }
            ls = "--" if "map" in name else "-"
            ax[0].semilogy(log["nprox"], np.maximum(gap, 1e-06), ls, label=name)
            ax[1].semilogy(log["eta"], ls, label=name)
        ax[0].set_xlabel("вызовы prox (каждый = 20 итераций TV)")
        ax[0].set_ylabel("F - F*")
        ax[1].set_xlabel("итерация")
        ax[1].set_ylabel("шаг eta")
        ax[0].legend(fontsize=6)
        fig.suptitle(f"Адаптивные методы: beta={beta}, старт {start_name}", fontsize=9)
        plt.tight_layout()
        plt.savefig(f"adaptive_beta{beta}_{start_name}.png", dpi=130)
        plt.close()
        case[f"start_{start_name}"] = rr
    out["cases"][f"beta={beta}"] = case
np.savez("adaptive_histories.npz", **HIST)
out["time_s"] = time.time() - T0
with open("adaptive.json", "w", encoding="utf-8") as fh:
    json.dump(out, fh, indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
