"""Проверка оценок шага и сходимости prox-AdGD."""

from nir import algorithms, problems
from nir.paths import result_dir

HERE = str(result_dir("step_bounds"))

import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

NIT = 5000
SEED = 20261123


def adgd_logged(problem, n, alpha0):
    xs = [problem.x0.copy()]
    g_prev = problem.grad(problem.x0)
    a_prev = alpha0
    theta = 1.0 / 3.0
    x = problem.prox(problem.x0 - a_prev * g_prev, a_prev)
    xs.append(x.copy())
    alphas = [alpha0]
    Ls = [np.nan]
    grads = [np.linalg.norm(g_prev)]
    steps = [np.nan]
    F = [problem.F(problem.x0), problem.F(x)]
    x_prev = problem.x0.copy()
    x_good = x.copy()
    for _ in range(n - 1):
        gr = problem.grad(x)
        dx = np.linalg.norm(x - x_prev)
        dg = np.linalg.norm(gr - g_prev)
        Lk = dg / dx if dx > 0 else 0.0
        t1 = np.sqrt(2.0 / 3.0 + theta) * a_prev
        q = 2 * a_prev**2 * Lk**2 - 1
        t2 = a_prev / np.sqrt(q) if q > 0 else np.inf
        a = min(t1, t2)
        x_new = problem.prox(x - a * gr, a)
        theta = a / a_prev
        alphas.append(a)
        Ls.append(Lk)
        grads.append(np.linalg.norm(gr))
        steps.append(dx)
        x_prev, g_prev, a_prev, x = (x, gr, a, x_new)
        F.append(problem.F(x))
        xs.append(x.copy()) if len(xs) < 3 else None
        if np.isfinite(F[-1]) and np.all(np.isfinite(x)):
            x_good = x.copy()
    return (np.array(alphas), np.array(Ls), np.array(grads), np.array(steps), np.array(F), x_good)


def lam_max_hess(problem, x):
    if isinstance(problem, problems.Quartic):
        y = x - problem.c
        return 3 * float(y @ y)
    z = problem.A @ x - problem.cvec
    H = problem.A.T * np.cosh(z) @ problem.A
    return float(np.linalg.eigvalsh(H).max())


def min_norm_subgrad_F(problem, x):
    g = problem.grad(x)
    lam = problem.lam
    v = np.where(x != 0, g + lam * np.sign(x), np.sign(g) * np.maximum(np.abs(g) - lam, 0.0))
    return np.linalg.norm(v)


def run(spec):
    rng = np.random.default_rng([SEED, spec["uid"]])
    problem = (
        problems.Quartic(spec["d"], spec["lam"], spec["R"], rng)
        if spec["fam"] == "P0"
        else problems.Cosh(spec["d"], spec["kappa"], spec["lam"], spec["R"], rng)
    )
    alpha0 = 0.001 / (1.0 + np.linalg.norm(problem.grad(problem.x0)))
    al, Ls, gn, st, F, xN = adgd_logged(problem, NIT, alpha0)
    ref = algorithms.fista(problem, 20000)
    F_star = min(np.nanmin(F), np.nanmin(ref.F))
    ref_ok = np.all(np.isfinite(ref.x_final)) and np.nanmin(ref.F) <= np.nanmin(F)
    x_bar = ref.x_final if ref_ok else xN
    L0, L1 = (problem.c0, problem.c1)
    Gstar = float(np.linalg.norm(problem.grad(x_bar)))
    gap0 = max(F[0] - F_star, 1e-300)
    relgap = (F - F_star) / gap0
    rg = relgap[: len(al)]
    bad = np.where(~np.isfinite(rg) | (rg <= 1e-11) | ~np.isfinite(al))[0]
    K = int(bad[0]) if bad.size else len(al)
    K = max(K, 3)
    al, Ls, gn, st, F = (al[:K], Ls[:K], gn[:K], st[:K], F[: K + 1])
    relgap = relgap[: K + 1]
    runmax = np.maximum.accumulate(np.nan_to_num(Ls, nan=0.0))
    lbC = np.minimum(alpha0, np.where(runmax > 0, 1 / (np.sqrt(3) * runmax), np.inf))
    viol_C = int(np.sum(al[1:] < lbC[1:] * (1 - 1e-09)))
    with np.errstate(over="ignore"):
        rhsD = (L0 + L1 * gn[1:]) * np.exp(L1 * st[1:])
    viol_D = int(np.sum(Ls[1:] > rhsD * (1 + 1e-09)))
    R2 = float(
        np.linalg.norm(problem.x0 - x_bar) ** 2
        + 2 * alpha0**2 * min_norm_subgrad_F(problem, problem.x0) ** 2
        + alpha0 * (F[0] - F_star)
    )
    R = np.sqrt(R2)
    with np.errstate(over="ignore"):
        GR = Gstar + (L0 + L1 * Gstar) * R * np.exp(L1 * R)
    LR = L0 + L1 * GR
    k = np.arange(1, len(F))
    best = np.minimum.accumulate(F[1:]) - F_star
    boundA = max(1 / alpha0, np.sqrt(3) * LR) * R2 / (2 * k)
    viol_A = int(np.sum(best > boundA * (1 + 1e-09))) if np.isfinite(LR) else 0
    near = np.where((relgap[:K] <= 1e-05) & (relgap[:K] > 1e-11))[0]
    tail = al[near] if near.size >= 10 else al[K // 2 :]
    ratio_B = float(tail.min() * np.sqrt(3) * (L0 + L1 * Gstar))
    ratio_B_last = float(al[K - 1] * np.sqrt(3) * (L0 + L1 * Gstar))
    ratio_B_lastq = float(np.min(al[max(1, 3 * K // 4) : K]) * np.sqrt(3) * (L0 + L1 * Gstar))
    lam_true = lam_max_hess(problem, x_bar)
    ratio_true = float(tail.min() * np.sqrt(3) * lam_true)
    return {
        **spec,
        "L0": L0,
        "L1": L1,
        "G_star": Gstar,
        "R": R,
        "L_R": float(LR) if np.isfinite(LR) else None,
        "viol_C": viol_C,
        "viol_D": viol_D,
        "viol_A": viol_A,
        "A_finite": bool(np.isfinite(LR)),
        "ratio_B": ratio_B,
        "ratio_B_last": ratio_B_last,
        "ratio_B_lastq": ratio_B_lastq,
        "alpha_tail_min": float(tail.min()),
        "alpha_tail_median": float(np.median(tail)),
        "L0+L1G*": L0 + L1 * Gstar,
        "lam_max_hess_star": lam_true,
        "ratio_true": ratio_true,
        "gap_final_rel": float(relgap[-1]),
        "alpha0": alpha0,
        "K_valid": K,
        "near_count": int(near.size),
    }


def grid():
    specs, uid = ([], 0)
    for lam in [0.0, 0.03, 0.3]:
        for R in [1.0, 10.0]:
            for s in range(5):
                specs.append({"uid": uid, "fam": "P0", "d": 100, "lam": lam, "R": R, "seed": s})
                uid += 1
    for kappa in [1, 10, 100]:
        for lam in [0.0, 0.03, 0.3]:
            for R in [2.0, 8.0]:
                for s in range(5):
                    specs.append(
                        {
                            "uid": uid,
                            "fam": "P1",
                            "d": 100,
                            "kappa": kappa,
                            "lam": lam,
                            "R": R,
                            "seed": s,
                        }
                    )
                    uid += 1
    return specs


if __name__ == "__main__":
    from multiprocessing import Pool

    specs = grid()
    with Pool(int(os.environ.get("NIR_WORKERS", "1"))) as pool:
        res = pool.map(run, specs)
    with open(os.path.join(HERE, "results.jsonl"), "w", encoding="utf-8") as fh:
        for r in res:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("задач:", len(res))
    print(
        "нарушений леммы C:",
        sum((r["viol_C"] for r in res)),
        "| леммы D:",
        sum((r["viol_D"] for r in res)),
        "| теоремы A:",
        sum((r["viol_A"] for r in res)),
        "(A конечна в",
        sum((r["A_finite"] for r in res)),
        "задачах)",
    )
    rb = np.array([r["ratio_B_lastq"] for r in res])
    rt = np.array([r["ratio_true"] for r in res])
    bad = [r for r in res if not np.isfinite(r["ratio_B_lastq"])]
    print(
        "нечисловых ratio:",
        len(bad),
        [(r["fam"], r["lam"], r["K_valid"], r["alpha_tail_min"], r["G_star"]) for r in bad[:3]],
    )
    print("теорема B (все): min", rb.min(), "медиана", np.median(rb), "доля ≥1:", np.mean(rb >= 1))
    slow = [r for r in res if r["K_valid"] >= 100]
    rbs = np.array([r["ratio_B_lastq"] for r in slow])
    print(
        "теорема B (K ≥ 100 итераций до уровня округления, асимптотика наступает):",
        len(slow),
        "задач; min",
        rbs.min(),
        "медиана",
        np.median(rbs),
        "доля ≥1:",
        np.mean(rbs >= 1),
    )
    fast = [r for r in res if r["K_valid"] < 100]
    print(
        "быстрые задачи (K < 100):",
        len(fast),
        "; медиана ratio_last",
        np.median([r["ratio_B_last"] for r in fast]),
    )
    print("истинная кривизна: min ratio_true =", rt.min(), "медиана", np.median(rt))
    for fam in ["P0", "P1"]:
        for key in [None] if fam == "P0" else [1, 10, 100]:
            sub = [r for r in res if r["fam"] == fam and (key is None or r.get("kappa") == key)]
            for lam in [0.0, 0.03, 0.3]:
                ss = [r for r in sub if r["lam"] == lam]
                print(
                    fam,
                    key,
                    lam,
                    "K %d | ratio_B(посл. четверть) median %.2f min %.2f | ratio_last median %.2f | (L0+L1G*)/λmax median %.1f | gap %.1e"
                    % (
                        np.median([r["K_valid"] for r in ss]),
                        np.nanmedian([r["ratio_B_lastq"] for r in ss]),
                        np.nanmin([r["ratio_B_lastq"] for r in ss]),
                        np.nanmedian([r["ratio_B_last"] for r in ss]),
                        np.median([r["L0+L1G*"] / max(r["lam_max_hess_star"], 1e-300) for r in ss]),
                        np.median([r["gap_final_rel"] for r in ss]),
                    ),
                )
