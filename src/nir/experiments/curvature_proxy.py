"""Заместитель кривизны для сепарабельных членов данных."""

from nir import algorithms
from nir.experiments import comparison
from nir.paths import result_dir

HERE = str(result_dir("curvature_proxy"))
E7DIR = str(result_dir("comparison"))

import argparse
import json
import math
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np

C = 4.0
E = math.e
NIT = 3000
NIT_REF = 20000
THETA, A_K3 = (2 * E, 4 * E)
RHO = math.sqrt(2 / 3 + math.sqrt(2 / 3))


def kl_setup(problem):
    n = problem.d
    I = np.eye(n)
    A = np.column_stack([problem.Aop(I[:, j]) for j in range(n)])
    rhoA = float(np.sqrt((A**2).sum(1)).max())

    def kappa(u):
        t = A @ u + problem.beta
        D = problem.b / t**2
        return float(np.linalg.eigvalsh(A.T * D @ A)[-1])

    M = 2.0 / problem.beta
    Lglob = float(np.linalg.norm(A, 2) ** 2 * problem.b.max() / problem.beta**2)
    return (kappa, M * rhoA, Lglob)


def pr_setup(problem):
    X = problem.X
    rhoA = float(np.sqrt((X**2).sum(1)).max())

    def kappa(u):
        with np.errstate(over="ignore"):
            w = problem.e * np.exp(X @ u) / problem.n
        return float(np.linalg.eigvalsh(X.T * w @ X)[-1])

    return (kappa, 1.0 * rhoA, None)


def subgrad_nonneg_l1(problem, x, g, nonneg):
    lam = problem.lam
    if nonneg:
        return np.where(x > 0, g + lam, np.minimum(g + lam, 0.0))
    return np.where(x != 0, g + lam * np.sign(x), np.sign(g) * np.maximum(np.abs(g) - lam, 0.0))


def adgd_c(problem, n, c, alpha0, kappa):
    x_prev = problem.x0.copy()
    g_prev = problem.grad(x_prev)
    a_prev = alpha0
    theta = 1.0 / 3.0
    x = problem.prox(x_prev - a_prev * g_prev, a_prev)
    F = [problem.F(x_prev), problem.F(x)]
    al = [alpha0]
    Lk_l = [np.nan]
    dn = [np.linalg.norm(x - x_prev)]
    kap = [kappa(x_prev), kappa(x)]
    xn = [np.linalg.norm(x)]
    for _ in range(n - 1):
        gr = problem.grad(x)
        dx = np.linalg.norm(x - x_prev)
        dg = np.linalg.norm(gr - g_prev)
        Lk = dg / dx if dx > 0 else 0.0
        t1 = math.sqrt(2.0 / 3.0 + theta) * a_prev
        qq = c * a_prev**2 * Lk**2 - 1
        t2 = a_prev / math.sqrt(qq) if qq > 0 else math.inf
        a = min(t1, t2, 1000000000000.0)
        x_new = problem.prox(x - a * gr, a)
        theta = a / a_prev
        Lk_l.append(Lk)
        al.append(a)
        x_prev, g_prev, a_prev, x = (x, gr, a, x_new)
        F.append(problem.F(x))
        dn.append(np.linalg.norm(x - x_prev))
        kap.append(kappa(x))
        xn.append(np.linalg.norm(x))
        if not np.isfinite(F[-1]):
            break
    return dict(
        F=np.array(F),
        al=np.array(al),
        Lk=np.array(Lk_l),
        dn=np.array(dn),
        kap=np.array(kap),
        xn=np.array(xn),
        x=x,
    )


def n0_theory(Lhat, R, ell0, c=C, theta=THETA, a=A_K3):
    K1 = c * Lhat**2 * R**2 / (c - 2)
    K2 = 3 * a * E * c**1.5 * Lhat**2 * R**2 / (2 * (c - 2))
    Cpot = a * math.sqrt(c) * (1 + 3 * c / (2 * (c - 2)))
    lr = math.log(RHO)
    return (
        1
        + (2 + (1 + 0.5 * math.log(1.5)) / lr) * (K1 + K2)
        + Cpot * Lhat**2 * R**2 / lr
        + ell0 / lr
    )


def run(spec):
    t0 = time.time()
    if spec["fam"] == "KL":
        problem = comparison.build({"family": "P2", **spec})
        kappa, Lhat, Lglob = kl_setup(problem)
        nonneg = True
    else:
        from nir.experiments import regression

        problem = regression.build(spec)
        kappa, Lhat, Lglob = pr_setup(problem)
        nonneg = False
    g0 = problem.grad(problem.x0)
    alpha0 = 0.001 / (1.0 + np.linalg.norm(g0))
    r = adgd_c(problem, spec.get("nit", NIT), C, alpha0, kappa)
    ref = algorithms.fista(problem, spec.get("nit_ref", NIT_REF))
    xs = ref.x_final if problem.F(ref.x_final) <= problem.F(r["x"]) else r["x"]
    F_star = float(min(np.nanmin(r["F"]), np.nanmin(ref.F), problem.F(xs)))
    kstar = kappa(xs)
    w0 = subgrad_nonneg_l1(problem, problem.x0, g0, nonneg)
    R2 = float(
        np.sum((problem.x0 - xs) ** 2)
        + 2 * alpha0**2 * np.sum(w0**2)
        + alpha0 * (problem.F(problem.x0) - F_star)
    )
    R = math.sqrt(R2)
    a_low = math.sqrt(2 / 3) / (E * THETA * math.sqrt(C) * kstar)
    ell0 = max(0.0, math.log(a_low / alpha0))
    N0 = n0_theory(Lhat, R, ell0)
    F, al, Lk, dn, kap, xn = (r["F"], r["al"], r["Lk"], r["dn"], r["kap"], r["xn"])
    K = len(al)
    k1_fwd, k1_bwd = (0.0, 0.0)
    k1_viol = 0
    for k in range(1, min(K, len(kap))):
        d = dn[k - 1]
        if not d > 1e-10 * (1 + xn[k - 1]) or not np.isfinite(Lk[k]):
            continue
        ex = math.exp(min(Lhat * d, 700))
        rf = Lk[k] / (kap[k] * ex)
        rb = Lk[k] / (kap[k - 1] * ex)
        k1_fwd = max(k1_fwd, rf)
        k1_bwd = max(k1_bwd, rb)
        if rf > 1 + 1e-09 or rb > 1 + 1e-09:
            k1_viol += 1
    gap = F[: len(kap)] - F_star
    big = kap >= THETA * kstar
    k3_ratios = gap[big] * A_K3 * Lhat**2 / kap[big]
    k3_min = float(k3_ratios.min()) if k3_ratios.size else None
    k3_viol = int((k3_ratios < 1 - 1e-09).sum()) if k3_ratios.size else 0
    n_small = int((al[1:] < a_low).sum())
    q = al[int(0.75 * K) :]
    conv = bool(gap[-1] <= 1e-06 * max(gap[0], 1e-300))
    out = {
        **spec,
        "F_star": F_star,
        "gap0": float(gap[0]),
        "gap_final_rel": float(gap[-1] / max(gap[0], 1e-300)),
        "converged": conv,
        "kappa_star": kstar,
        "L_glob": Lglob,
        "ratio_Lglob_kappa": Lglob / kstar if Lglob else None,
        "kappa_x0": float(kap[0]),
        "kappa_max": float(np.nanmax(kap)),
        "Lhat": Lhat,
        "R": R,
        "Lambda": Lhat * R,
        "N0": N0,
        "alpha_low": a_low,
        "n_small": n_small,
        "k1_fwd_max": k1_fwd,
        "k1_bwd_max": k1_bwd,
        "k1_viol": k1_viol,
        "k3_n_tested": int(big.sum()),
        "k3_min": k3_min,
        "k3_viol": k3_viol,
        "lastq_min_alpha_kappa": float(q.min() * kstar),
        "lastq_med_alpha_kappa": float(np.median(q) * kstar),
        "lastq_all_ge_alow": bool((q >= a_low).all()),
        "time_s": time.time() - t0,
    }
    return out


def grid(smoke=False):
    specs, uid = ([], 0)
    sig_ids = range(0, 40, 8) if smoke else range(40)
    for si in sig_ids:
        for blur in [1.5, 4.0]:
            for beta in [1.0, 0.1]:
                for lam in [0.01, 0.1]:
                    specs.append(
                        {
                            "fam": "KL",
                            "uid": 900000 + uid,
                            "signal_idx": si,
                            "blur": blur,
                            "beta": beta,
                            "lam": lam,
                            "start": "zero",
                            "seed": si,
                        }
                    )
                    uid += 1
    u2 = 50000
    for ds, nsub in [("fremtpl2", 20000), ("bike", None)]:
        for q in [0.01, 0.001]:
            for st in ["zero", "far"]:
                for sd in range(3):
                    specs.append(
                        {
                            "fam": "PR",
                            "uid": u2,
                            "dataset": ds,
                            "n_sub": nsub,
                            "scaling": "std",
                            "q": q,
                            "start": st,
                            "seed": sd,
                        }
                    )
                    u2 += 1
    if smoke:
        specs = specs[:6] + [s for s in specs if s["fam"] == "PR"][:2]
        for s in specs:
            s["nit"], s["nit_ref"] = (400, 2000)
    return specs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=14)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    specs = grid(a.smoke)
    out = os.path.join(HERE, "results_smoke.jsonl" if a.smoke else "results.jsonl")
    from multiprocessing import Pool

    t0 = time.time()
    with Pool(a.procs) as pool, open(out, "w", encoding="utf-8") as fh:
        for res in pool.imap_unordered(run, specs):
            fh.write(json.dumps(res, ensure_ascii=False) + "\n")
            fh.flush()
    print(f"done {len(specs)} tasks in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
