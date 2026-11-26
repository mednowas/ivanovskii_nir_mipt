"""Подготовка матриц признаков из проверенных ARFF-файлов OpenML."""

import csv
import hashlib
import io
import os

import numpy as np

from nir.datasets import download_regression
from nir.paths import data_dir

download_regression()
RAW = str(data_dir() / "raw")
OUT = str(data_dir())
os.makedirs(OUT, exist_ok=True)
MD5 = {
    "freMTPL2freq.arff": "f8875568bf0ca622929105197e2db613",
    "Bike_Sharing_Demand.arff": "d1f84b9ec74c54c1dfbca165452a5154",
}


def read_arff(path):
    names, rows, data = ([], [], False)
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s or s.startswith("%"):
                continue
            if not data:
                if s.lower().startswith("@attribute"):
                    names.append(s.split()[1])
                elif s.lower().startswith("@data"):
                    data = True
                continue
            rows.append(s)
    reader = csv.reader(io.StringIO("\n".join(rows)), quotechar="'", skipinitialspace=True)
    return (names, [r for r in reader])


def design(cols_num, cols_cat, table, scaling):
    blocks, names = ([np.ones((len(table[cols_num[0]]), 1))], ["intercept"])
    for c in cols_num:
        v = np.asarray(table[c], float)
        if scaling == "std":
            v = (v - v.mean()) / v.std()
        blocks.append(v[:, None])
        names.append(c)
    for c in cols_cat:
        v = np.asarray(table[c])
        levels = sorted(set(v))
        for lv in levels[1:]:
            blocks.append((v == lv).astype(float)[:, None])
            names.append(f"{c}={lv}")
    return (np.hstack(blocks), names)


for fn, md5 in MD5.items():
    h = hashlib.md5(open(os.path.join(RAW, fn), "rb").read()).hexdigest()
    assert h == md5, (fn, h)
names, rows = read_arff(os.path.join(RAW, "freMTPL2freq.arff"))
T = {n: [r[i] for r in rows] for i, n in enumerate(names)}
y = np.minimum(np.asarray(T["ClaimNb"], float), 4.0)
expo = np.minimum(np.asarray(T["Exposure"], float), 1.0)
for sc in ["std", "raw"]:
    X, cn = design(
        ["VehPower", "VehAge", "DrivAge", "BonusMalus", "Density"],
        ["Area", "VehBrand", "VehGas", "Region"],
        T,
        sc,
    )
    np.savez_compressed(
        os.path.join(OUT, f"fremtpl2_{sc}.npz"), X=X, y=y, expo=expo, names=np.array(cn)
    )
    print(
        "fremtpl2",
        sc,
        X.shape,
        "y mean",
        y.mean(),
        "cond(XᵀX) ~",
        f"{np.linalg.cond(X[:20000].T @ X[:20000]):.2e}",
    )
names, rows = read_arff(os.path.join(RAW, "Bike_Sharing_Demand.arff"))
T = {n: [r[i] for r in rows] for i, n in enumerate(names)}
y = np.asarray(T["count"], float)
expo = np.ones_like(y)
for k in ["holiday", "workingday"]:
    T[k] = [1.0 if v == "True" else 0.0 for v in T[k]]
for sc in ["std", "raw"]:
    X, cn = design(
        ["year", "temp", "feel_temp", "humidity", "windspeed", "holiday"],
        ["month", "hour", "weekday", "weather"],
        T,
        sc,
    )
    np.savez_compressed(
        os.path.join(OUT, f"bike_{sc}.npz"), X=X, y=y, expo=expo, names=np.array(cn)
    )
    print("bike", sc, X.shape, "y mean", y.mean(), "cond(XᵀX) ~", f"{np.linalg.cond(X.T @ X):.2e}")
