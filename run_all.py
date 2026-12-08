"""Regenerate every data-derived figure panel and computed table of the manuscript.

Usage (from this folder, with the data archive unzipped to ../Data):

    python run_all.py                 # all analyses, in manuscript order
    python run_all.py fig7 tableS3    # selected modules (name prefixes)

Outputs are written to ./outputs/<Figure or Table>/ (see README.md for the mapping).
"""
from __future__ import annotations

import importlib
import sys
import time

from sen import paths

MODULES = [
    # Response dynamics and calibration (Figs. 2-3, S1-S2, S9; Table S1)
    "fig2_dynamic_responses",
    "figS1_dynamic_responses_all_channels",
    "fig3_concentration_scaling",
    "figS2_btex_scaling",
    "tableS1_calibration",
    "figS9_btex_trajectories",
    # Analyte identity (Fig. 4A-D; Figs. S3, S8, S16; representation hierarchy)
    "fig4_identity",
    "table_identity_hierarchy",
    "figS3_identity_controls",
    "figS8_matched_identity",
    "figS16_channel_contribution",
    # Concentration prediction and trajectory geometry (Figs. 4E, 5; Figs. S4-S7)
    "fig4e_concentration_holdout",
    "fig5_trajectories",
    "figS4_concentration_holdout",
    "figS5_geometric_descriptors",
    "figS6_trajectory_families",
    "figS7_shared_state_space",
    # Humidity (Fig. 6; Figs. S10-S11)
    "fig6_humidity",
    "figS10_humidity_channels",
    "figS11_humidity_alignment",
    # Binary benzene:toluene mixture (Fig. 7; Figs. S12-S13; Table S3)
    "fig7_binary_mixture",
    "tableS3_mixture_benchmark",
    "figS12_mixture_variability",
    "figS13_recovery_order",
]


def main(selection: list[str]) -> None:
    if not paths.DATA_DIR.exists():
        sys.exit(f"Data folder not found: {paths.DATA_DIR}\nUnzip the data archive next to this repository "
                 "or set SEN_DATA_DIR.")
    modules = [m for m in MODULES if not selection or any(m.startswith(s) for s in selection)]
    print(f"Data:    {paths.DATA_DIR}\nOutputs: {paths.OUTPUT_DIR}\n")
    total = time.perf_counter()
    for name in modules:
        start = time.perf_counter()
        print(f"[{name}] running ...", flush=True)
        importlib.import_module(f"figures.{name}").main()
        print(f"[{name}] done in {time.perf_counter() - start:.0f} s\n", flush=True)
    print(f"Completed {len(modules)} analyses in {(time.perf_counter() - total) / 60:.1f} min.")


if __name__ == "__main__":
    main(sys.argv[1:])
