"""Table S1: per-channel calibration and response metrics for benzene, formaldehyde, toluene and BTEX.

Inputs: ``Data/calibration/per_sensor_cycles/*.xlsx`` (τr, τf, SNR) and
``Data/calibration/dilution_series/*/*.csv`` (β, R², 3σ estimate).
Method: τr, τf and SNR are taken from the replicate-mean response at the 0.5 ppm level (500 ppb for
formaldehyde) as defined in ``sen.calibration.response_dynamics``; β and R² come from the log-log fit of
Smax versus concentration and the 3σ estimate is the concentration where that fit reaches three times
the mean baseline SD (``sen.calibration.scaling_fit``).
Outputs (``outputs/TableS1``): ``tableS1_calibration.csv`` (table layout, rounded as published) and
``tableS1_calibration_full.csv`` (full precision, long format), plus ``tableS1_dynamics_all_levels.csv``
with τr, τf and SNR for every concentration.
"""
import pandas as pd

from sen import paths
from sen.calibration import SCALING_SENSORS, dynamics_table, scaling_fit

DYNAMICS_LEVEL_PPM = 0.5
TABLE_SENSORS = ["SGP41", "ENS160 R0", "ENS160 R2", "ENS160 R3", "MQ138", "MiCS5524", "SEN0566"]
TABLE_ANALYTES = {"benzene": "Benzene", "formaldehyde": "Formaldehyde", "toluene": "Toluene", "btex": "BTEX"}
METRICS = [  # (column, row label, decimals)
    ("tau_rise_s", "τr (s)", 0),
    ("tau_fall_s", "τf (s)", 0),
    ("snr", "SNR", 2),
    ("sigma3_estimate_ppm", "3σ estimate (ppm)", 4),
    ("slope", "β (calibration slope)", 4),
    ("r2", "R2", 4),
]


def main() -> None:
    out = paths.output_dir("TableS1")
    dynamics = dynamics_table(TABLE_SENSORS, list(TABLE_ANALYTES))
    dynamics.to_csv(out / "tableS1_dynamics_all_levels.csv", index=False)
    level = dynamics[dynamics["concentration_ppm"] == DYNAMICS_LEVEL_PPM].set_index(["sensor", "analyte"])

    rows = []
    for analyte in TABLE_ANALYTES:
        fit = scaling_fit(analyte)
        for sensor in TABLE_SENSORS:
            j = SCALING_SENSORS.index(sensor)
            dyn = level.loc[(sensor, analyte)]
            rows.append({"sensor": sensor, "analyte": analyte, "dynamics_level_ppm": DYNAMICS_LEVEL_PPM,
                         "tau_rise_s": dyn["tau_rise_s"], "tau_fall_s": dyn["tau_fall_s"], "snr": dyn["snr"],
                         "sigma3_estimate_ppm": fit.lod_ppm[j], "slope": fit.slope[j], "r2": fit.r2[j]})
    full = pd.DataFrame(rows)
    full.to_csv(out / "tableS1_calibration_full.csv", index=False)

    table = []
    for sensor in TABLE_SENSORS:
        for column, label, decimals in METRICS:
            row = {"Sensor": sensor, "Metric": label}
            for analyte, header in TABLE_ANALYTES.items():
                value = full.loc[(full["sensor"] == sensor) & (full["analyte"] == analyte), column].iloc[0]
                row[header] = f"{value:.{decimals}f}"
            table.append(row)
    pd.DataFrame(table).to_csv(out / "tableS1_calibration.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
