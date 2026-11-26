"""Влияние параметра c на шаг и локальную кривизну prox-AdGD_c."""

from nir import algorithms, problems
from nir.experiments import regression
from nir.paths import result_dir

HERE = str(result_dir("local_curvature"))

import json
import math
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

SEED = 20261124
NIT = 3000
Q = math.sqrt(2 / 3 + math.sqrt(2 / 3))


def adgd_c(problem, n, c, alpha0):
    x_prev = problem.x0.copy()
    g_prev = problem.grad(x_prev)
    a_prev = alpha0
    theta = 1.0 / 3.0
    x = problem.prox(x_prev - a_prev * g_prev, a_prev)
    F = [problem.F(x_prev), problem.F(x)]
    D2 = [float(np.sum((x - x_prev) ** 2))]
    al = [alpha0]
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
        x_prev, g_prev, a_prev, x = (x, gr, a, x_new)
        F.append(problem.F(x))
        D2.append(float(np.sum((x - x_prev) ** 2)))
        al.append(a)
        if not np.isfinite(F[-1]):
            break
    return (np.array(F), np.array(D2), np.array(al), x)


def min_norm_subgrad(problem, x):
    g = problem.grad(x)
    lam = problem.lam
    return np.where(x != 0, g + lam * np.sign(x), np.sign(g) * np.maximum(np.abs(g) - lam, 0.0))


def reach(F, F_star, eps):
    rel = (F - F_star) / max(F[0] - F_star, 1e-300)
    idx = np.where(rel <= eps)[0]
    return int(idx[0]) if idx.size else None


def part1(spec):
    rng = np.random.default_rng([SEED, spec["uid"]])
    problem = (
        problems.Quartic(spec["d"], spec["lam"], spec["R"], rng)
        if spec["fam"] == "P0"
        else problems.Cosh(spec["d"], spec["kappa"], spec["lam"], spec["R"], rng)
    )
    alpha0 = 0.001 / (1.0 + np.linalg.norm(problem.grad(problem.x0)))
    runs = {c: adgd_c(problem, NIT, c, alpha0) for c in (2.0, 4.0)}
    ref = algorithms.fista(problem, 20000)
    F_star = min([np.nanmin(r[0]) for r in runs.values()] + [np.nanmin(ref.F)])
    x_bar = ref.x_final if np.all(np.isfinite(ref.x_final)) else runs[4.0][3]
    L0, L1 = (problem.c0, problem.c1)
    Gh = problem.lam * math.sqrt(problem.d)
    Gstar = float(np.linalg.norm(problem.grad(x_bar)))
    w0 = min_norm_subgrad(problem, problem.x0)
    u0 = alpha0**2 * float(w0 @ w0)
    out = {**spec, "L0": L0, "L1": L1, "Gh": Gh, "G_star": Gstar}
    for c, (F, D2, al, _) in runs.items():
        R2 = float(np.sum((problem.x0 - x_bar) ** 2) + 2 * u0 + alpha0 * (F[0] - F_star))
        sumD2 = float(np.sum(D2))
        bound_b = R2 / (1 - 2 / c) if c > 2 else math.inf
        out[f"c{c:g}"] = {
            "reach_1e-4": reach(F, F_star, 0.0001),
            "reach_1e-6": reach(F, F_star, 1e-06),
            "R2": R2,
            "sumD2": sumD2,
            "sumD2_over_R2": sumD2 / R2,
            "step_sum_bound_ok": bool(sumD2 <= bound_b * (1 + 1e-09)) if c > 2 else None,
        }
        if c == 4.0:
            R = math.sqrt(R2)
            Lt0 = L0 + L1 * Gh
            tau = 1.0
            kap = math.sqrt(2 / 3) * math.exp(-tau) / math.sqrt(c)
            A = 1 / (math.sqrt(c) * Lt0)
            K = L1**2 * R2 / ((1 - 2 / c) * tau**2)
            logLR = math.log(L0 + L1 * Gstar + L1 * (L0 + L1 * Gstar) * R) + L1 * R
            log_inv_amin = max(-math.log(alpha0), 0.5 * math.log(1.5 * c) + logLR)
            m = 1 + math.ceil(
                max(0.0, (0.5 * math.log(1.5) + math.log(A) + log_inv_amin) / math.log(Q))
            )
            m0 = 1 + math.ceil(max(0.0, math.log(A / alpha0) / math.log(Q)))
            N0 = 4 * ((m + 1) * K + m0) + 32 * (m + 1) ** 2 * L1**2 * R2 / kap**2
            Ns = np.arange(1, len(F))
            best = np.minimum.accumulate(F[1:]) - F_star
            den = kap * (Ns - (m + 1) * K - m0) - (m + 1) * L1 * R * np.sqrt(Ns / (1 - 2 / c))
            ok = den > 0
            viol = int(np.sum(best[ok] > Lt0 * R2 / (2 * den[ok]) * (1 + 1e-09)))
            out["curvature_bound"] = {
                "Ltilde0": Lt0,
                "K": K,
                "m": m,
                "m0": m0,
                "N0": N0,
                "kappa": kap,
                "first_N_bound_finite": int(Ns[ok][0]) if ok.any() else None,
                "violations": viol,
                "checked_points": int(ok.sum()),
            }
    return out


def part2(spec):
    problem = regression.build({**spec, "uid": spec["uid"]})
    alpha0 = 0.001 / (1.0 + np.linalg.norm(problem.grad(problem.x0)))
    runs = {c: adgd_c(problem, 2000, c, alpha0) for c in (2.0, 4.0)}
    ref = algorithms.fista(problem, 6000)
    F_star = min([np.nanmin(r[0]) for r in runs.values()] + [np.nanmin(ref.F)])
    return {
        **spec,
        **{
            f"c{c:g}": {
                "reach_1e-4": reach(F, F_star, 0.0001),
                "reach_1e-6": reach(F, F_star, 1e-06),
            }
            for c, (F, _, _, _) in runs.items()
        },
    }


def grid1():
    s, uid = ([], 0)
    for lam in [0.0, 0.03, 0.3]:
        for R in [1.0, 10.0]:
            for sd in range(5):
                s.append({"uid": uid, "fam": "P0", "d": 100, "lam": lam, "R": R, "seed": sd})
                uid += 1
    for kappa in [1, 10, 100]:
        for lam in [0.0, 0.03, 0.3]:
            for R in [2.0, 8.0]:
                for sd in range(5):
                    s.append(
                        {
                            "uid": uid,
                            "fam": "P1",
                            "d": 100,
                            "kappa": kappa,
                            "lam": lam,
                            "R": R,
                            "seed": sd,
                        }
                    )
                    uid += 1
    return s


def grid2():
    s, uid = ([], 50000)
    for ds, nsub in [("fremtpl2", 20000), ("bike", None)]:
        for q in [0.01, 0.001]:
            for st in ["zero", "far"]:
                for sd in range(3):
                    s.append(
                        {
                            "uid": uid,
                            "dataset": ds,
                            "n_sub": nsub,
                            "scaling": "std",
                            "q": q,
                            "start": st,
                            "seed": sd,
                        }
                    )
                    uid += 1
    return s


def med(v):
    v = [np.inf if x is None else x for x in v]
    return float(np.median(v))


if __name__ == "__main__":
    from multiprocessing import Pool

    with Pool(int(os.environ.get("NIR_WORKERS", "1"))) as pool:
        r1 = pool.map(part1, grid1())
        r2 = pool.map(part2, grid2())
    for name, rr in [("synthetic.jsonl", r1), ("regression.jsonl", r2)]:
        with open(os.path.join(HERE, name), "w", encoding="utf-8") as fh:
            for r in rr:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    L = []
    L.append(f"Часть 1: {len(r1)} задач P0/P1")
    L.append(
        "оценка суммы квадратов шагов для c=4: выполнена в %d из %d"
        % (sum((r["c4"]["step_sum_bound_ok"] for r in r1)), len(r1))
    )
    L.append(
        "c=2: max Σ||Δ||²/R² = %.3f (без гарантии)" % max((r["c2"]["sumD2_over_R2"] for r in r1))
    )
    L.append(
        "c=4: max Σ||Δ||²/R² = %.3f (гарантия ≤ 2)" % max((r["c4"]["sumD2_over_R2"] for r in r1))
    )
    L.append(
        "оценка локальной кривизны: нарушений %d; проверено точек %d; задач, где оценка стала конечной за %d итераций: %d"
        % (
            sum((r["curvature_bound"]["violations"] for r in r1)),
            sum((r["curvature_bound"]["checked_points"] for r in r1)),
            NIT,
            sum((r["curvature_bound"]["first_N_bound_finite"] is not None for r in r1)),
        )
    )
    L.append(
        "N0 (медиана) = %.3g; m (медиана) = %.0f; K (медиана) = %.3g"
        % (
            np.median([r["curvature_bound"]["N0"] for r in r1]),
            np.median([r["curvature_bound"]["m"] for r in r1]),
            np.median([r["curvature_bound"]["K"] for r in r1]),
        )
    )
    for fam, key in [("P0", None), ("P1", 1), ("P1", 10), ("P1", 100)]:
        ss = [r for r in r1 if r["fam"] == fam and (key is None or r.get("kappa") == key)]
        L.append(
            f"{fam} κ={key}: вызовы до 1e-4 медиана c=2 {med([r['c2']['reach_1e-4'] for r in ss]):.0f}, c=4 {med([r['c4']['reach_1e-4'] for r in ss]):.0f}; до 1e-6: c=2 {med([r['c2']['reach_1e-6'] for r in ss]):.0f}, c=4 {med([r['c4']['reach_1e-6'] for r in ss]):.0f}"
        )
    L.append(f"\nЧасть 2: {len(r2)} задач эксперимент (std)")
    for ds in ["fremtpl2", "bike"]:
        for q in [0.01, 0.001]:
            ss = [r for r in r2 if r["dataset"] == ds and r["q"] == q]
            L.append(
                f"{ds} q={q}: до 1e-4 c=2 {med([r['c2']['reach_1e-4'] for r in ss]):.0f}, c=4 {med([r['c4']['reach_1e-4'] for r in ss]):.0f}; до 1e-6 c=2 {med([r['c2']['reach_1e-6'] for r in ss]):.0f}, c=4 {med([r['c4']['reach_1e-6'] for r in ss]):.0f}"
            )
    txt = "\n".join(L)
    open(os.path.join(HERE, "summary.txt"), "w", encoding="utf-8").write(txt)
    print(txt)
