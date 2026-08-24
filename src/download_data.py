"""Download the MetroPT-3 compressor dataset from the UCI ML Repository.

Fetches the zip archive, extracts the largest CSV (the sensor data), and stores
it under data/raw/. Skips work if the CSV is already present.

Uses stdlib only so it runs before `pip install -r requirements.txt` if needed.
"""
from __future__ import annotations

import io
import sys
import urllib.request
import zipfile
from pathlib import Path

DATASET_URL = "https://archive.ics.uci.edu/static/public/791/metropt+3+dataset.zip"
RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
TARGET = RAW_DIR / "MetroPT3.csv"


def download(force: bool = False) -> Path:
    if TARGET.exists() and not force:
        size_mb = TARGET.stat().st_size / 1e6
        print(f"[skip] {TARGET.name} already present ({size_mb:.1f} MB) — pass --force to re-download")
        return TARGET

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[fetch] {DATASET_URL}")
    with urllib.request.urlopen(DATASET_URL) as resp:
        payload = resp.read()
    print(f"[fetch] received {len(payload) / 1e6:.1f} MB")

    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        csvs = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not csvs:
            raise RuntimeError(f"no CSV found in archive; contents: {zf.namelist()}")
        # Largest CSV = sensor data; smaller ones are metadata.
        main = max(csvs, key=lambda n: zf.getinfo(n).file_size)
        with zf.open(main) as src, TARGET.open("wb") as dst:
            dst.write(src.read())

    print(f"[done] wrote {TARGET} ({TARGET.stat().st_size / 1e6:.1f} MB)")
    return TARGET


if __name__ == "__main__":
    force = "--force" in sys.argv
    try:
        download(force=force)
    except Exception as exc:
        print(f"[error] {exc}", file=sys.stderr)
        print(
            f"[hint] you can download manually from "
            f"https://archive.ics.uci.edu/dataset/791/metropt+3+dataset\n"
            f"       and place the CSV at: {TARGET}",
            file=sys.stderr,
        )
        sys.exit(1)
