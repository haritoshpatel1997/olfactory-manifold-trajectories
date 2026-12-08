"""Figure S11: humidity trajectories in benzene PC space before and after rigid Rodrigues alignment.

Inputs: Data/humidity/analysis_ready/per_sensor workbooks and Data/pure_analytes/Benzene (PCA basis), as in Fig. 6B.
Method: the midpoint-origin R_max elevation phi is fitted linearly against RH; each trajectory is rotated about
its midpoint origin by -(phi_hat(RH) - phi_hat(10)) around the axis k(theta) = [sin theta, -cos theta, 0], which
changes elevation only. Both panels share axis limits computed from the pre- and post-alignment trajectories.
Outputs: outputs/FigS11/FigS11A.png (before), FigS11B.png (after) and CSVs of the rotation parameters,
RH dependence of the elevation (Spearman rho, linear slope), trajectory RMSE to the 10% RH reference, and
preservation of rotation-invariant descriptors (R_max, path length, Rg, convex-hull volume).
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import linregress, spearmanr

from sen import humidity as hum
from sen import paths

PRESERVED = ["R_max__mid", "path_length", "Rg", "hull_volume"]


def _rmse(traj: np.ndarray, ref: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum((traj - ref) ** 2, axis=1))))


def main() -> None:
    plt.rcParams.update(hum.RC_PARAMS)
    out = paths.output_dir("FigS11")
    trajs, pca, _ = hum.humidity_trajectories()
    before = hum.features_table(trajs)

    a, b = hum.fit_phi_vs_humidity(before)
    phi_ref = a * 10.0 + b
    aligned, rot_rows = {}, []
    for rh in hum.HUMIDITIES:
        delta = (a * rh + b) - phi_ref
        cal = hum.align_trajectory(trajs[rh], delta)
        aligned[rh] = cal["traj"]
        R = cal["R"]
        rot_rows.append({
            "humidity_rh": rh, "phi_measured_pre_deg": cal["phi_pre"], "phi_fit_deg": a * rh + b,
            "phi_ref_10_fit_deg": phi_ref, "delta_phi_deg": delta, "theta_pre_deg": cal["theta_pre"],
            "theta_post_deg": cal["theta_post"], "phi_post_deg": cal["phi_post"],
            **{f"origin_mid_pc{i + 1}": cal["origin"][i] for i in range(3)},
            **{f"rotation_axis_k{c}": cal["axis"][i] for i, c in enumerate("xyz")},
            **{f"R{i + 1}{j + 1}": R[i, j] for i in range(3) for j in range(3)},
            "orthogonality_error": float(np.max(np.abs(R.T @ R - np.eye(3)))), "determinant": float(np.linalg.det(R)),
        })
    pd.DataFrame(rot_rows).to_csv(out / "FigS11_rotation_params.csv", index=False)
    after = hum.features_table(aligned)

    rh = before["humidity_rh"].to_numpy(float)
    phi_before = before["R_max_elev_deg__mid"].to_numpy(float)
    phi_after = after["R_max_elev_deg__mid"].to_numpy(float)
    rho_b, p_b = spearmanr(rh, phi_before)
    rho_a, p_a = spearmanr(rh, phi_after)
    slope_b, slope_a = linregress(rh, phi_before).slope, linregress(rh, phi_after).slope
    pd.DataFrame({"humidity_rh": rh, "elevation_before_deg": phi_before, "elevation_after_deg": phi_after}).to_csv(
        out / "FigS11_elevation_by_rh.csv", index=False)
    pd.DataFrame([
        {"stage": "before", "spearman_rho": rho_b, "spearman_p": p_b, "linear_slope_deg_per_pctRH": slope_b},
        {"stage": "after", "spearman_rho": rho_a, "spearman_p": p_a, "linear_slope_deg_per_pctRH": slope_a},
    ]).to_csv(out / "FigS11_humidity_dependence.csv", index=False)

    ref_rows = []
    for r in hum.HUMIDITIES:
        e_b, e_a = _rmse(trajs[r], trajs[10]), _rmse(aligned[r], aligned[10])
        ref_rows.append({"humidity_rh": r, "trajectory_rmse_to_10pct_before": e_b,
                         "trajectory_rmse_to_10pct_after": e_a,
                         "trajectory_rmse_reduction_pct": (1.0 - e_a / e_b) * 100.0 if e_b > 0 else np.nan})
    pd.DataFrame(ref_rows).to_csv(out / "FigS11_reference_alignment.csv", index=False)

    sig = before[["humidity_rh"]].copy()
    for f in PRESERVED:
        sig[f"{f}_before"], sig[f"{f}_after"] = before[f], after[f]
        sig[f"{f}_ratio_after_before"] = after[f] / before[f]
    sig.to_csv(out / "FigS11_signal_preservation.csv", index=False)

    limits = hum.axis_limits(np.vstack(list(trajs.values()) + list(aligned.values())))
    hum.plot_trajectories_3d(trajs, pca, limits, out / "FigS11A.png")
    hum.plot_trajectories_3d(aligned, pca, limits, out / "FigS11B.png")


if __name__ == "__main__":
    main()
