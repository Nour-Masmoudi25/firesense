"""Décompresse les CSV de share/ dans data/ pour le tableau de bord."""

import gzip
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]


def main():
    data = ROOT / "data"
    data.mkdir(exist_ok=True)
    for source in sorted((ROOT / "share").glob("*.csv.gz")):
        destination = data / source.stem
        if destination.exists():
            continue
        with TemporaryDirectory(dir=data) as scratch:
            temporary = Path(scratch) / destination.name
            with gzip.open(source, "rb") as compressed, temporary.open("wb") as plain:
                shutil.copyfileobj(compressed, plain)
            temporary.replace(destination)
        print(f"Décompressé : {destination.name}")


if __name__ == "__main__":
    main()
