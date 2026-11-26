"""Ускоренный адаптивный метод и prox-AdGD_c с неточным градиентом."""

from nir import algorithms, problems
from nir.experiments import regression
from nir.paths import result_dir

HERE = str(result_dir("accelerated"))
E7DIR = str(result_dir("comparison"))

import argparse
import json
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np

E = np.e
BASE_SEED = 20261126
EPS = [0.0001, 1e-06]
M_FLOOR = 1e-12


def reach(lg, F_star, gap0):
    F = np.array(lg.F)
    calls = np.array(lg.calls)
    rel = (F - F_star) / gap0 if gap0 > 0 else np.zeros_like(F)
    out = {}
    for eps in EPS:
        idx = np.where(rel <= eps)[0]
        out[f"{eps:g}"] = {
            "calls": int(calls[idx[0]]) if idx.size else None,
            "iter": int(idx[0]) if idx.size else None,
        }
    return (out, rel)


def acceleration_bound(problem, lg_reset, x_star, F_star, gap0):
    L0, L1 = (problem.c0, problem.c1)
    gstar = problem.grad(x_star)
    G = float(np.linalg.norm(gstar))
    Lb = L0 + L1 * G
    R = float(np.linalg.norm(problem.x0 - x_star))
    eps = 0.0001 * gap0
    M1 = lg_reset.diag[0][3]
    Llog = 1 + max(np.log(R**2 * M1 / eps), 0.0)
    K_th = (
        1
        + 4 * E * np.sqrt(Lb * R**2 / eps)
        + 2 * L1 * R * Llog
        + (8 * np.sqrt(2) + E * np.sqrt(8 / np.log(2))) * L1 * R * np.sqrt(Llog)
    )
    F = np.array(lg_reset.F)
    idx = np.where(F - F_star <= eps)[0]
    K_act = int(idx[0]) if idx.size else None
    n_cond = n_viol = 0
    worst = 0.0
    for doubled, aA, dxy, M, y in lg_reset.diag:
        if doubled and 2 * L1 * R * aA <= 1 and (L1 * dxy <= 0.125):
            n_cond += 1
            bound = 2 * E**2 * (Lb + L1 * np.linalg.norm(problem.grad(y) - gstar))
            worst = max(worst, M / bound)
            n_viol += int(M >= bound)
    return {
        "R": R,
        "G_star": G,
        "Lbar0": Lb,
        "M1": M1,
        "Llog": Llog,
        "K_theory": float(K_th),
        "K_actual": K_act,
        "ratio": K_act / K_th if K_act is not None else None,
        "backtracking_bound_checked": n_cond,
        "backtracking_bound_viol": n_viol,
        "backtracking_bound_max_M_over_bound": worst,
    }


def build_A(spec):
    rng = np.random.default_rng([BASE_SEED, spec["uid"]])
    fam = spec["family"]
    if fam == "P0":
        return problems.Quartic(spec["d"], spec["lam"], spec["R"], rng)
    if fam == "P1":
        return problems.Cosh(spec["d"], spec["kappa"], spec["lam"], spec["R"], rng)
    if fam == "P2":
        sig = np.load(os.path.join(E7DIR, "signals.npy"))[spec["signal_idx"]]
        return problems.KLDeconvolution(sig, spec["blur"], spec["beta"], spec["lam"], "zero", rng)
    return regression.build(
        {
            "uid": spec["uid"],
            "dataset": spec["dataset"],
            "scaling": spec["scaling"],
            "n_sub": spec["n_sub"],
            "q": spec["q"],
            "start": "zero",
            "seed": spec["seed"],
        }
    )


def run_A(spec):
    t0 = time.time()
    problem = build_A(spec)
    n = spec.get("nit", 2000)
    known = spec["family"] in ("P0", "P1")
    logs = {
        "stm_reset": algorithms.similar_triangles(problem, n, "reset", diag=known),
        "stm_adapt": algorithms.similar_triangles(problem, n, "adapt"),
        "fista": algorithms.fista(problem, n),
        "adgd": algorithms.prox_adgd(problem, n),
    }
    ref = algorithms.fista(problem, spec.get("nit_ref", 6000))
    F_star = min((np.nanmin(lg.F) for lg in list(logs.values()) + [ref]))
    F0 = logs["fista"].F[0]
    gap0 = F0 - F_star
    out = {**spec, "F0": F0, "F_star": F_star, "gap0": gap0, "methods": {}}
    for name, lg in logs.items():
        r, rel = reach(lg, F_star, gap0)
        out["methods"][name] = {
            "reach": r,
            "rel_final": float(rel[-1]) if np.isfinite(rel[-1]) else None,
            "calls_total": int(lg.calls[-1]),
        }
    if known:
        x_star = min(
            [
                logs["stm_reset"].x_final,
                logs["stm_adapt"].x_final,
                ref.x_final,
                logs["fista"].x_final,
            ],
            key=lambda z: problem.F(z),
        )
        out["acceleration_bound"] = acceleration_bound(
            problem, logs["stm_reset"], x_star, F_star, gap0
        )
    out["time_s"] = time.time() - t0
    if spec.get("save_hist"):
        os.makedirs(os.path.join(HERE, "hist"), exist_ok=True)
        np.savez_compressed(
            os.path.join(HERE, "hist", f"A_{spec['uid']}.npz"),
            F_star=F_star,
            gap0=gap0,
            **{f"{k}_F": np.array(v.F) for k, v in logs.items()},
            **{f"{k}_calls": np.array(v.calls) for k, v in logs.items()},
        )
    return out


def hess_norm(problem, x, iters=60, seed=0):
    rng = np.random.default_rng(seed)
    u = rng.standard_normal(x.size)
    u /= np.linalg.norm(u)
    lam = 0.0
    t = 1e-05 * (1 + np.linalg.norm(x))
    for _ in range(iters):
        w = (problem.grad(x + t * u) - problem.grad(x - t * u)) / (2 * t)
        lam = float(np.linalg.norm(w))
        if lam == 0:
            break
        u = w / lam
    return lam


def build_B(spec):
    rng = np.random.default_rng([BASE_SEED, 2, spec["uid"]])
    if spec["family"] == "P1":
        return problems.Cosh(spec["d"], spec["kappa"], spec["lam"], spec["R"], rng)
    return regression.build(
        {
            "uid": spec["uid"],
            "dataset": spec["dataset"],
            "scaling": "std",
            "n_sub": spec["n_sub"],
            "q": spec["q"],
            "start": "zero",
            "seed": 0,
        }
    )


def run_B(spec):
    t0 = time.time()
    problem = build_B(spec)
    n = spec.get("nit", 3000)
    c = 5.0
    ref = algorithms.fista(problem, spec.get("nit_ref", 6000))
    exact = algorithms.prox_adgd_inexact(
        problem, n, c, 0.0, "exact", np.inf, np.random.default_rng(0)
    )
    x_star = min([ref.x_final, exact.x_final], key=lambda z: problem.F(z))
    F_star0 = min(np.nanmin(ref.F), np.nanmin(exact.F))
    kap = hess_norm(problem, x_star)
    amax = 2.0 / kap
    R0 = float(np.linalg.norm(problem.x0 - x_star))
    g0 = float(np.linalg.norm(problem.grad(problem.x0)))
    out = {**spec, "hess_norm_star": kap, "alpha_max": amax, "R0": R0, "grad0": g0, "runs": []}
    a_exact_last = float(np.median(exact.alphas[-n // 4 :]))
    out["exact"] = {
        "gap_min": float(np.nanmin(exact.F) - F_star0),
        "alpha_last_median": a_exact_last,
    }
    for r in spec["r_list"]:
        delta = r * g0
        for rule, cap in [("naive", np.inf), ("naive", amax), ("thresh", amax)]:
            rng = np.random.default_rng(
                [
                    BASE_SEED,
                    3,
                    spec["uid"],
                    int(round(-np.log10(r))),
                    int(rule == "thresh"),
                    int(np.isfinite(cap)),
                ]
            )
            lg = algorithms.prox_adgd_inexact(problem, n, c, delta, rule, cap, rng)
            F = np.array(lg.F)
            al = lg.alphas
            out["runs"].append(
                {
                    "r": r,
                    "delta": delta,
                    "rule": rule,
                    "cap": bool(np.isfinite(cap)),
                    "gap_min": float(np.nanmin(F) - F_star0),
                    "gap_last": float(F[-1] - F_star0),
                    "alpha_min_2nd_half": float(al[n // 2 :].min()),
                    "alpha_median_last_q": float(np.median(al[-n // 4 :])),
                    "floor_ratio": float((np.nanmin(F) - F_star0) / (delta * R0)),
                    "viol_hat": lg.viol_hat,
                }
            )
            if spec.get("save_hist"):
                os.makedirs(os.path.join(HERE, "hist"), exist_ok=True)
                np.savez_compressed(
                    os.path.join(
                        HERE, "hist", f"B_{spec['uid']}_r{r:g}_{rule}_{int(np.isfinite(cap))}.npz"
                    ),
                    F=F,
                    alphas=al,
                    F_star=F_star0,
                    delta=delta,
                    R0=R0,
                )
    if spec.get("save_hist"):
        np.savez_compressed(
            os.path.join(HERE, "hist", f"B_{spec['uid']}_exact.npz"),
            F=np.array(exact.F),
            alphas=exact.alphas,
            F_star=F_star0,
        )
    out["time_s"] = time.time() - t0
    return out


def grid_A(smoke=False):
    specs, uid = ([], 0)
    seeds = range(1) if smoke else range(5)
    for lam in [0.0, 0.03, 0.3]:
        for R in [1.0, 10.0]:
            for s in seeds:
                specs.append(
                    {
                        "series": "A",
                        "family": "P0",
                        "uid": uid,
                        "d": 100,
                        "lam": lam,
                        "R": R,
                        "seed": s,
                    }
                )
                uid += 1
    for kappa in [1, 10, 100]:
        for lam in [0.03, 0.3]:
            for R in [2.0, 8.0]:
                for s in seeds:
                    specs.append(
                        {
                            "series": "A",
                            "family": "P1",
                            "uid": uid,
                            "d": 100,
                            "kappa": kappa,
                            "lam": lam,
                            "R": R,
                            "seed": s,
                        }
                    )
                    uid += 1
    sig_ids = range(0, 40, 8) if smoke else range(0, 40, 2)
    for si in sig_ids:
        for blur in [1.5, 4.0]:
            for beta in [1.0, 0.1]:
                specs.append(
                    {
                        "series": "A",
                        "family": "P2",
                        "uid": uid,
                        "signal_idx": si,
                        "blur": blur,
                        "beta": beta,
                        "lam": 0.01,
                        "seed": si,
                    }
                )
                uid += 1
    for ds, nsub in [("fremtpl2", 20000), ("bike", None)]:
        for sc in ["std", "raw"]:
            for s in range(1) if smoke else range(2):
                specs.append(
                    {
                        "series": "A",
                        "family": "PR",
                        "uid": uid,
                        "dataset": ds,
                        "n_sub": nsub,
                        "scaling": sc,
                        "q": 0.01,
                        "seed": s,
                    }
                )
                uid += 1
    for sp in specs:
        sp["save_hist"] = sp["seed"] == 0
        if smoke:
            sp["nit"], sp["nit_ref"] = (300, 900)
    return specs


def grid_B(smoke=False):
    specs, uid = ([], 1000)
    r_list = [1e-06, 0.0001, 0.01]
    for kappa in [1, 10]:
        for s in range(1) if smoke else range(5):
            specs.append(
                {
                    "series": "B",
                    "family": "P1",
                    "uid": uid,
                    "d": 100,
                    "kappa": kappa,
                    "lam": 0.03,
                    "R": 2.0,
                    "seed": s,
                    "r_list": r_list,
                }
            )
            uid += 1
    for ds, nsub in [("fremtpl2", 20000), ("bike", None)]:
        specs.append(
            {
                "series": "B",
                "family": "PR",
                "uid": uid,
                "dataset": ds,
                "n_sub": nsub,
                "q": 0.01,
                "seed": 0,
                "r_list": r_list,
            }
        )
        uid += 1
    for sp in specs:
        sp["save_hist"] = sp["seed"] == 0
        if smoke:
            sp["nit"], sp["nit_ref"] = (300, 900)
    return specs


def run_any(spec):
    return run_A(spec) if spec["series"] == "A" else run_B(spec)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--procs", type=int, default=14)
    a = ap.parse_args()
    specs = grid_A(a.smoke) + grid_B(a.smoke)
    specs.sort(key=lambda s: 0 if s["family"] == "PR" else 1)
    suf = "_smoke" if a.smoke else ""
    T0 = time.time()
    from multiprocessing import Pool

    with (
        Pool(a.procs) as pool,
        open(os.path.join(HERE, f"acceleration{suf}.jsonl"), "w", encoding="utf-8") as fA,
        open(os.path.join(HERE, f"inexact{suf}.jsonl"), "w", encoding="utf-8") as fB,
    ):
        for i, res in enumerate(pool.imap_unordered(run_any, specs)):
            (fA if res["series"] == "A" else fB).write(
                json.dumps(res, ensure_ascii=False, default=float) + "\n"
            )
            fA.flush()
            fB.flush()
            if (i + 1) % 20 == 0 or i + 1 == len(specs):
                print(f"{i + 1}/{len(specs)}  {time.time() - T0:.0f} s", flush=True)
    import platform

    import scipy

    json.dump(
        {
            "n_instances": len(specs),
            "time_s": time.time() - T0,
            "smoke": a.smoke,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "base_seed": BASE_SEED,
        },
        open(os.path.join(HERE, f"run_meta{suf}.json"), "w"),
        indent=1,
    )
