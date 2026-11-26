"""Сравнение методов на семействах P0, P1 и P2."""

from nir import algorithms, problems
from nir.paths import result_dir

HERE = str(result_dir("comparison"))

import argparse
import json
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np

E = np.e
NU = 0.567143290409784
BASE_SEED = 20261121
EPS = [0.01, 0.0001, 1e-06]
NIT = 2000
NIT_REF = 6000
M_FLOOR = 1e-10
A_CAP = 10000000000.0


def build(spec):
    rng = np.random.default_rng([BASE_SEED, spec["uid"]])
    if spec["family"] == "P0":
        return problems.Quartic(spec["d"], spec["lam"], spec["R"], rng)
    if spec["family"] == "P1":
        return problems.Cosh(spec["d"], spec["kappa"], spec["lam"], spec["R"], rng)
    sig = np.load(SIGNALS_PATH)[spec["signal_idx"]]
    return problems.KLDeconvolution(
        sig, spec["blur"], spec["beta"], spec["lam"], spec["start"], rng
    )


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
    if problem.has_L:
        logs["fix"] = algorithms.constant_step(problem, nit)
    ref = algorithms.fista(problem, spec.get("nit_ref", NIT_REF))
    F_star = min((np.nanmin(lg.F) for lg in list(logs.values()) + [ref]))
    F0 = logs["bt"].F[0]
    gap0 = F0 - F_star
    out = {**spec, "F0": F0, "F_star": F_star, "gap0": gap0, "time_s": None, "methods": {}}
    for name, lg in logs.items():
        F = np.array(lg.F)
        calls = np.array(lg.calls)
        rel = (F - F_star) / gap0 if gap0 > 0 else np.zeros_like(F)
        reach = {}
        for eps in EPS:
            idx = np.where(rel <= eps)[0]
            reach[f"{eps:g}"] = int(calls[idx[0]]) if idx.size else None
        out["methods"][name] = {
            "rel_final": float(rel[-1]),
            "calls_total": int(calls[-1]),
            "reach_calls": reach,
            "monotone_violations": lg.viol,
            "finite": bool(np.isfinite(F[-1])),
        }
    if problem.theory_valid:
        x_star = ref.x_final
        R = float(np.linalg.norm(problem.x0 - x_star))
        Delta = F0 - 0.0 - problem.f_inf
        Gam = (2 * problem.c1 * Delta + np.sqrt(2 * NU * problem.c0 * Delta)) / NU
        C = E * problem.c0 + (E + 1) * problem.c1 * Gam + problem.c1 * problem.Gh
        N = np.arange(1, len(logs["clipA"].F))
        gaps = np.array(logs["clipA"].F[1:]) - F_star
        bound = C * R**2 / (2 * N)
        out["convergence_bound"] = {
            "R": R,
            "Delta": Delta,
            "Gamma": Gam,
            "max_ratio_gap_over_bound": float(np.max(gaps / bound)),
            "violations": int(np.sum(gaps > bound)),
            "eta_min_theory": 1.0 / C,
            "eta_clipA_min_seen": float(logs["clipA"].etas.min()),
        }
    out["time_s"] = time.time() - t0
    if spec.get("save_hist"):
        os.makedirs("hist", exist_ok=True)
        np.savez_compressed(
            os.path.join("hist", f"{spec['family']}_{spec['uid']}.npz"),
            F_star=F_star,
            **{f"{k}_F": np.array(v.F) for k, v in logs.items()},
            **{f"{k}_calls": np.array(v.calls) for k, v in logs.items()},
        )
    return out


SIGNALS_PATH = str(result_dir("comparison") / "signals.npy")


def make_signals():
    from skimage import color, data, transform

    imgs = {
        "camera": data.camera(),
        "moon": data.moon(),
        "hubble": color.rgb2gray(data.hubble_deep_field()),
        "cell": data.cell(),
        "astronaut": color.rgb2gray(data.astronaut()),
    }
    rng = np.random.default_rng(BASE_SEED)
    sigs, meta = ([], [])
    for name, im in imgs.items():
        im = transform.resize(np.asarray(im, float), (256, 256), anti_aliasing=True)
        for r in sorted(rng.choice(256, 8, replace=False)):
            row = im[r] - im[r].min()
            row = 1000.0 * row / row.max() if row.max() > 0 else np.zeros(256)
            sigs.append(row)
            meta.append({"image": name, "row": int(r)})
    np.save(SIGNALS_PATH, np.array(sigs))
    return meta


def grid(smoke=False):
    specs = []
    uid = 0
    seeds = range(2) if smoke else range(10)
    for d in [50] if smoke else [100, 1000]:
        for lam in [0.0, 0.03, 0.3]:
            for R in [1.0, 10.0]:
                for s in seeds:
                    specs.append(
                        {"family": "P0", "uid": uid, "d": d, "lam": lam, "R": R, "seed": s}
                    )
                    uid += 1
    for kappa in [1, 10, 100, 1000]:
        for d in [50] if smoke else [100, 1000]:
            for lam in [0.0, 0.03, 0.3]:
                for R in [2.0, 8.0]:
                    for s in seeds:
                        specs.append(
                            {
                                "family": "P1",
                                "uid": uid,
                                "kappa": kappa,
                                "d": d,
                                "lam": lam,
                                "R": R,
                                "seed": s,
                            }
                        )
                        uid += 1
    meta = make_signals()
    sig_ids = range(0, len(meta), 8) if smoke else range(len(meta))
    for si in sig_ids:
        for blur in [1.5, 4.0]:
            for beta in [1.0, 0.1]:
                for lam in [0.01, 0.1]:
                    for start in ["zero", "const"]:
                        specs.append(
                            {
                                "family": "P2",
                                "uid": uid,
                                "signal_idx": si,
                                **meta[si],
                                "blur": blur,
                                "beta": beta,
                                "lam": lam,
                                "start": start,
                                "seed": si,
                            }
                        )
                        uid += 1
    for sp in specs:
        sp["save_hist"] = sp["seed"] == 0 or (sp["family"] == "P2" and sp["signal_idx"] % 8 == 0)
        if smoke:
            sp["nit"], sp["nit_ref"] = (300, 900)
    return specs


if __name__ == "__main__":
    os.chdir(HERE)
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--procs", type=int, default=14)
    a = ap.parse_args()
    specs = grid(a.smoke)
    out_path = "results_smoke.jsonl" if a.smoke else "results.jsonl"
    T0 = time.time()
    from multiprocessing import Pool

    specs.sort(key=lambda s: -(s.get("d", 256) ** 2))
    with Pool(a.procs) as pool, open(out_path, "w", encoding="utf-8") as fh:
        for i, res in enumerate(pool.imap_unordered(run_instance, specs)):
            fh.write(json.dumps(res, ensure_ascii=False) + "\n")
            fh.flush()
            if (i + 1) % 25 == 0 or i + 1 == len(specs):
                print(f"{i + 1}/{len(specs)}  {time.time() - T0:.0f} s", flush=True)
    import platform

    import scipy
    import skimage

    json.dump(
        {
            "n_instances": len(specs),
            "time_s": time.time() - T0,
            "smoke": a.smoke,
            "nit": NIT,
            "nit_ref": NIT_REF,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "skimage": skimage.__version__,
            "base_seed": BASE_SEED,
        },
        open("run_meta_smoke.json" if a.smoke else "run_meta.json", "w"),
        indent=1,
    )
