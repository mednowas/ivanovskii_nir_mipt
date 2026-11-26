"""Загрузка исходных данных OpenML с проверкой контрольных сумм."""

import hashlib
from urllib.request import urlopen

from nir.paths import data_dir

DATASETS = {
    "freMTPL2freq.arff": (20649148, "f8875568bf0ca622929105197e2db613"),
    "Bike_Sharing_Demand.arff": (22044627, "d1f84b9ec74c54c1dfbca165452a5154"),
}


def download_regression():
    directory = data_dir() / "raw"
    directory.mkdir(exist_ok=True)
    for name, (file_id, expected) in DATASETS.items():
        path = directory / name
        if path.exists():
            content = path.read_bytes()
        else:
            url = f"https://openml.org/data/v1/download/{file_id}/{name}"
            with urlopen(url, timeout=120) as response:
                content = response.read()
        actual = hashlib.md5(content).hexdigest()
        if actual != expected:
            raise ValueError(f"Контрольная сумма {name}: {actual}, ожидалась {expected}")
        if not path.exists():
            path.write_bytes(content)
