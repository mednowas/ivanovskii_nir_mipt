"""Выбор коэффициента TV-регуляризации по PSNR восстановленного изображения."""

import os

from nir.paths import result_dir

os.chdir(result_dir("imaging"))

import json

import numpy as np

from nir.imaging import Blur, PoissonKL, load_hubble, prox_tv_nonneg, psnr

N, SIGMA, PEAK = (256, 2.0, 1000.0)
rng = np.random.default_rng(20261121)
u_true = PEAK * load_hubble(N, r0=300, c0=400)
B = Blur(N, SIGMA)
beta = 1.0
b = rng.poisson(B.A(u_true) + beta).astype(float)
problem = PoissonKL(B, b, beta)
u_c = np.full_like(b, max(b.mean() - beta, 0.001))


def fista(lam, n, n_inner=30):
    u = u_c.copy()
    y = u.copy()
    t = 1.0
    Lk = 1.0
    p = None
    for _ in range(n):
        Lk *= 0.9
        g = problem.grad(y)
        fy = problem.f(y)
        while True:
            v, p_new = prox_tv_nonneg(y - g / Lk, lam / Lk, n_inner, p)
            d = v - y
            if problem.f(v) <= fy + np.sum(g * d) + Lk / 2 * np.sum(d * d) + 1e-09 * abs(fy):
                break
            Lk *= 2
        p = p_new
        t_new = (1 + np.sqrt(1 + 4 * t * t)) / 2
        y = np.maximum(v + (t - 1) / t_new * (v - u), 0.0)
        u, t = (v, t_new)
    return u


res = {str(lam): psnr(fista(lam, 1000), u_true) for lam in [0.003, 0.01, 0.03]}
with open("regularization.json", "w", encoding="utf-8") as fh:
    json.dump({"beta": beta, "psnr_1000it": res}, fh, indent=1)
print(res)
