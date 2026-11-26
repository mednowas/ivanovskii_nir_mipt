"""Гауссова деконволюция: влияние точности проксимального оператора TV."""

import os

from nir.paths import result_dir

os.chdir(result_dir("imaging"))

import json
import time

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from nir.imaging import Blur, load_camera, prox_tv, psnr, tv

rng = np.random.default_rng(20261121)
N, SIGMA, NOISE, LAM = (256, 2.0, 0.02, 0.002)
u_true = load_camera(N)
B = Blur(N, SIGMA)
b = B.A(u_true) + NOISE * rng.standard_normal((N, N))
L = B.norm**2


def F(u):
    r = B.A(u) - b
    return 0.5 * np.sum(r * r) + LAM * tv(u)


def run(method, n_outer, n_inner, warm):
    u = b.copy()
    y = u.copy()
    t = 1.0
    p = None
    hist = []
    for k in range(n_outer):
        g = B.At(B.A(y) - b)
        u_new, p_new = prox_tv(y - g / L, LAM / L, n_inner, p if warm else None)
        p = p_new
        if method == "fista":
            t_new = (1 + np.sqrt(1 + 4 * t * t)) / 2
            y = u_new + (t - 1) / t_new * (u_new - u)
            t = t_new
        else:
            y = u_new
        u = u_new
        hist.append(F(u))
    return (u, np.array(hist))


out = {
    "N": N,
    "sigma_psf": SIGMA,
    "noise_std": NOISE,
    "lambda": LAM,
    "L": L,
    "psnr_blurred": psnr(b, u_true),
}
out["note_quadratic"] = (
    "Hessian = A^T A const; at the LS minimizer grad = 0, so L0 >= ||A||^2 = L; (L0,L1)-step nu/(L0+L1||g||) with L1=0 is just a shorter 1/L step."
)
t0 = time.time()
u_ref, h_ref = run("fista", 1500, 100, True)
F_star = h_ref.min()
out["F_star"] = F_star
out["psnr_ref"] = psnr(u_ref, u_true)
out["time_ref_s"] = time.time() - t0
res = {}
HIST = {}
plt.figure(figsize=(7, 4.5))
for method in ["ista", "fista"]:
    for n_inner in [1, 5, 20]:
        for warm in [False, True]:
            u, h = run(method, 300, n_inner, warm)
            key = f"{method}_inner{n_inner}_{('warm' if warm else 'cold')}"
            gap = h - F_star
            HIST[key] = gap
            res[key] = {
                "F_gap_final": float(gap[-1]),
                "F_gap_min": float(gap.min()),
                "F_gap_at_50": float(gap[49]),
                "psnr": psnr(u, u_true),
                "monotone_violations": int(np.sum(np.diff(h) > 1e-12)),
            }
            ls = "-" if warm else "--"
            col = {
                "ista": {1: "#9ecae1", 5: "#3182bd", 20: "#08306b"},
                "fista": {1: "#fdae6b", 5: "#e6550d", 20: "#7f2704"},
            }[method][n_inner]
            plt.semilogy(np.maximum(gap, 1e-10), ls, color=col, label=key)
out["runs"] = res
plt.xlabel("внешняя итерация")
plt.ylabel("F(u_k) - F*")
plt.title("Гауссова деконволюция: TV-деблюр, точность prox (сплошные — тёплый старт)")
plt.legend(fontsize=6, ncol=2)
plt.tight_layout()
plt.savefig("gaussian_curves.png", dpi=130)
fig, ax = plt.subplots(1, 3, figsize=(10, 3.6))
for a, im, ttl in zip(
    ax,
    [u_true, b, u_ref],
    [
        "исходное",
        f"размыто+шум, {out['psnr_blurred']:.1f} дБ",
        f"FISTA-TV, {out['psnr_ref']:.1f} дБ",
    ],
):
    a.imshow(im, cmap="gray", vmin=0, vmax=1)
    a.set_title(ttl, fontsize=9)
    a.axis("off")
plt.tight_layout()
plt.savefig("gaussian_images.png", dpi=130)
np.savez("gaussian_histories.npz", u_true=u_true, b=b, u_ref=u_ref, **HIST)
with open("gaussian.json", "w", encoding="utf-8") as fh:
    json.dump(out, fh, indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
