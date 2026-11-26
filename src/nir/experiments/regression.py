"""Пуассоновская регрессия с логарифмической связью и l1-регуляризацией."""

from nir import algorithms, problems
from nir.experiments import comparison
from nir.paths import result_dir

HERE = str(result_dir("regression"))
import argparse
import json
import os
import time

from nir.paths import data_dir

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np

BASE_SEED = 20261122
EPS = comparison.EPS
NIT, NIT_REF = (2000, 6000)
_DATA = {}


def load(name):
    if name not in _DATA:
        _DATA[name] = dict(np.load(os.path.join(str(data_dir()), name + ".npz")))
    return _DATA[name]


def build(spec):
    rng = np.random.default_rng([BASE_SEED, spec["uid"]])
    D = load(f"{spec['dataset']}_{spec['scaling']}")
    X, y, e = (D["X"], D["y"], D["expo"])
    if spec["n_sub"] and spec["n_sub"] < len(y):
        idx = np.random.default_rng([BASE_SEED, 7, spec["seed"]]).choice(
            len(y), spec["n_sub"], replace=False
        )
        X, y, e = (X[idx], y[idx], e[idx])
    return problems.PoissonRegression(X, y, e, spec["q"], spec["start"], rng)


def run_instance(spec):
    t0 = time.time()
    problem = build(spec)
    nit = spec.get("nit", NIT)
    logs = {
        "bt": algorithms.proximal_gradient(problem, nit),
        "clipA": algorithms.clipped_gradient(problem, nit, "A"),
        "clipG": algorithms.clipped_gradient(problem, nit, "G"),
        "aclip": algorithms.adaptive_clipping(problem, nit),
        "adgd": algorithms.prox_adgd(problem, nit),
        "fista": algorithms.fista(problem, nit),
    }
    ref = algorithms.fista(problem, spec.get("nit_ref", NIT_REF))
    F_star = min((np.nanmin(lg.F) for lg in list(logs.values()) + [ref]))
    F0 = logs["bt"].F[0]
    gap0 = F0 - F_star
    out = {
        **spec,
        "n": problem.n,
        "d": problem.d,
        "lam": problem.lam,
        "lam_max": problem.lam_max,
        "F0": F0,
        "F_star": F_star,
        "gap0": gap0,
        "nnz_star": int(np.sum(np.abs(ref.x_final) > 1e-10)),
        "methods": {},
    }
    for name, lg in logs.items():
        F = np.array(lg.F)
        calls = np.array(lg.calls)
        rel = (F - F_star) / gap0 if gap0 > 0 else np.zeros_like(F)
        reach = {}
        for eps in EPS:
            idx = np.where(rel <= eps)[0]
            reach[f"{eps:g}"] = int(calls[idx[0]]) if idx.size else None
        out["methods"][name] = {
            "rel_final": float(rel[-1]) if np.isfinite(rel[-1]) else None,
            "calls_total": int(calls[-1]),
            "reach_calls": reach,
            "monotone_violations": lg.viol,
            "finite": bool(np.isfinite(F[-1])),
        }
    out["clipA_eta_min"] = float(logs["clipA"].etas.min())
    out["clipA_eta_last"] = float(logs["clipA"].etas[-1])
    out["time_s"] = time.time() - t0
    if spec.get("save_hist"):
        os.makedirs(os.path.join(HERE, "hist"), exist_ok=True)
        np.savez_compressed(
            os.path.join(HERE, "hist", f"{spec['uid']}.npz"),
            F_star=F_star,
            **{f"{k}_F": np.array(v.F) for k, v in logs.items()},
            **{f"{k}_calls": np.array(v.calls) for k, v in logs.items()},
        )
    return out


def grid_extra():
    specs, uid = ([], 10000)
    for ds, nsub in [("fremtpl2", 20000), ("bike", None)]:
        for sc in ["std", "raw"]:
            for st in ["zero", "far"]:
                for s in range(5):
                    specs.append(
                        {
                            "uid": uid,
                            "dataset": ds,
                            "n_sub": nsub,
                            "scaling": sc,
                            "q": 0.001,
                            "start": st,
                            "seed": s,
                            "save_hist": s == 0,
                        }
                    )
                    uid += 1
    return specs


def grid(smoke=False):
    specs, uid = ([], 0)
    seeds = range(1) if smoke else range(5)
    sets = [("fremtpl2", 20000), ("fremtpl2", 200000), ("bike", None)]
    if smoke:
        sets = [("fremtpl2", 5000), ("bike", 5000)]
    for ds, nsub in sets:
        for sc in ["std", "raw"]:
            for q in [0.01, 0.1]:
                for st in ["zero", "far"]:
                    for s in seeds:
                        specs.append(
                            {
                                "uid": uid,
                                "dataset": ds,
                                "n_sub": nsub,
                                "scaling": sc,
                                "q": q,
                                "start": st,
                                "seed": s,
                                "save_hist": s == 0,
                            }
                        )
                        uid += 1
    if smoke:
        for sp in specs:
            sp["nit"], sp["nit_ref"] = (300, 900)
    return specs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--procs", type=int, default=14)
    ap.add_argument("--extra", action="store_true")
    a = ap.parse_args()
    specs = grid_extra() if a.extra else grid(a.smoke)
    specs.sort(key=lambda s: -(s["n_sub"] or 17379))
    out_path = os.path.join(
        HERE,
        "results_extra.jsonl" if a.extra else "results_smoke.jsonl" if a.smoke else "results.jsonl",
    )
    T0 = time.time()
    from multiprocessing import Pool

    with Pool(a.procs) as pool, open(out_path, "w", encoding="utf-8") as fh:
        for i, res in enumerate(pool.imap_unordered(run_instance, specs)):
            fh.write(json.dumps(res, ensure_ascii=False) + "\n")
            fh.flush()
            if (i + 1) % 10 == 0 or i + 1 == len(specs):
                print(f"{i + 1}/{len(specs)}  {time.time() - T0:.0f} s", flush=True)
    json.dump(
        {
            "n_instances": len(specs),
            "time_s": time.time() - T0,
            "smoke": a.smoke,
            "nit": NIT,
            "nit_ref": NIT_REF,
            "numpy": np.__version__,
            "base_seed": BASE_SEED,
        },
        open(
            os.path.join(
                HERE,
                "run_meta_extra.json"
                if a.extra
                else "run_meta_smoke.json"
                if a.smoke
                else "run_meta.json",
            ),
            "w",
        ),
        indent=1,
    )
