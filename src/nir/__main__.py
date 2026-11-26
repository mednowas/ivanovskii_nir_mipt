"""Запуск примера, экспериментов и построения рисунков."""

import argparse
import os
import runpy
import subprocess
import sys
from pathlib import Path

SERIES = (
    "comparison",
    "regression",
    "step_bounds",
    "local_curvature",
    "curvature_proxy",
    "accelerated",
    "gaussian_tv",
    "poisson_tv",
    "adaptive_tv",
    "regularization",
)
ANALYSES = (
    "imaging",
    "comparison",
    "regression",
    "step_bounds",
    "local_curvature",
    "curvature_proxy",
    "accelerated",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="небольшой пример без загрузки данных")
    demo.add_argument("--output", type=Path, default=Path("runs/demo"))
    figures = commands.add_parser("figures", help="рисунки и таблицы по сохранённым результатам")
    figures.add_argument("--output", type=Path, default=Path("figures"))
    commands.add_parser("prepare-data", help="загрузка и подготовка данных OpenML")
    run = commands.add_parser("run", help="полный пересчёт выбранной серии")
    run.add_argument("series", choices=SERIES)
    run.add_argument("--workers", type=int, default=1)
    run.add_argument("--smoke", action="store_true", help="сокращённая сетка параметров")
    run.add_argument("--extra", action="store_true", help="регрессия при q = 0.001")
    run.add_argument("--output", type=Path, default=Path("runs"))
    args = parser.parse_args()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    if args.command == "demo":
        from nir.demo import run_demo

        run_demo(args.output)
    elif args.command == "prepare-data":
        runpy.run_module("nir.experiments.prepare_regression", run_name="__main__")
    elif args.command == "figures":
        os.environ["NIR_FIGURES"] = str(args.output.resolve())
        for name in ANALYSES:
            subprocess.run([sys.executable, "-m", f"nir.experiments.analyze_{name}"], check=True)
    else:
        if args.workers < 1:
            parser.error("--workers должен быть положительным")
        short_grid = {"comparison", "regression", "curvature_proxy", "accelerated"}
        if args.smoke and args.series not in short_grid:
            parser.error(
                "--smoke доступен для comparison, regression, curvature_proxy, accelerated"
            )
        if args.extra and args.series != "regression":
            parser.error("--extra доступен только для regression")
        os.environ["NIR_RESULTS"] = str(args.output.resolve())
        os.environ["NIR_WORKERS"] = str(args.workers)
        from nir.paths import ROOT, result_dir

        if args.series in {"comparison", "curvature_proxy", "accelerated"}:
            import shutil

            source = ROOT / "results/comparison/signals.npy"
            destination = result_dir("comparison") / "signals.npy"
            if not destination.exists():
                shutil.copyfile(source, destination)
        if args.series in short_grid:
            arguments = ["--procs", str(args.workers)]
            if args.smoke:
                arguments.append("--smoke")
            if args.extra:
                arguments.append("--extra")
        else:
            arguments = []
        subprocess.run(
            [sys.executable, "-m", f"nir.experiments.{args.series}", *arguments], check=True
        )


if __name__ == "__main__":
    main()
