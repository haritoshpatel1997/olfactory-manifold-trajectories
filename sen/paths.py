"""Location of the input data and of generated outputs.

The repository expects the data archive to be unzipped next to it::

    parent/
        Data/   <- data archive (Zenodo)
        SRC/    <- this repository

Set ``SEN_DATA_DIR`` or ``SEN_OUTPUT_DIR`` to use other locations.
"""
from __future__ import annotations

import os
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("SEN_DATA_DIR", SRC_DIR.parent / "Data")).resolve()
OUTPUT_DIR = Path(os.environ.get("SEN_OUTPUT_DIR", SRC_DIR / "outputs")).resolve()

PURE_ANALYTES_DIR = DATA_DIR / "pure_analytes"
CALIBRATION_DIR = DATA_DIR / "calibration"
HUMIDITY_DIR = DATA_DIR / "humidity"
BINARY_MIXTURE_DIR = DATA_DIR / "binary_mixture"


def output_dir(name: str) -> Path:
    """Return (and create) the output folder for one figure or table."""
    path = OUTPUT_DIR / name
    path.mkdir(parents=True, exist_ok=True)
    return path
