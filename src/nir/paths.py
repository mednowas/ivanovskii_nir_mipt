"""Каталоги данных, численных результатов и рисунков."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def result_dir(series):
    path = Path(os.environ.get("NIR_RESULTS", ROOT / "results")) / series
    path.mkdir(parents=True, exist_ok=True)
    return path.resolve()


def figure_dir():
    path = Path(os.environ.get("NIR_FIGURES", ROOT / "figures"))
    path.mkdir(parents=True, exist_ok=True)
    return path.resolve()


def data_dir():
    path = Path(os.environ.get("NIR_DATA", ROOT / "data"))
    path.mkdir(parents=True, exist_ok=True)
    return path.resolve()
