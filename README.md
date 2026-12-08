# Olfactory manifold trajectories — analysis code

Analysis code for the article:

> **Olfactory manifold trajectories of time-series sensor data enable interpretable chemical sensing**
>
> Haritosh Patel, Ethan A. Ye, Vicente Garrido Portilla, Jack Alvarenga, Jacopo Movilli, Michael Aizenberg,
> Owen Gibbs, Anna V. Shneidman, Venkatesh N. Murthy, Alexander Tropsha, and Joanna Aizenberg
>
> *Science Advances* (in press; article DOI will be added upon publication)

**Data archive (Zenodo):** https://doi.org/10.5281/zenodo.24967644

This repository regenerates every data-derived figure panel and every computed table of the article and its
Supplementary Information from the raw sensor recordings in the data archive.

## Abstract

Volatile organic compounds in indoor air threaten health, yet continuous monitoring remains difficult because low-cost gas sensors are cross-reactive and sensitive to changing conditions. Here, we treat each chemical exposure as the evolving response of an entire sensor array and compare three linked representations: the full multichannel time series, an ordered low-dimensional trajectory, and compact geometric descriptors. This trajectory view reveals a useful geometric organization of chemical information: identity is reflected in characteristic trajectory organization and morphology, whereas quantity prominently modulates trajectory extent, displacement, and scale, without requiring these effects to be strictly independent. Using a modular sensor array, we studied benzene, formaldehyde, and toluene across multiple concentration levels. The full temporal response identified the three VOCs with 99.5% accuracy, while the reduced trajectory retained 93.4% accuracy and geometric descriptors retained 77.8%, revealing a progressive trade-off among predictive information, compression, and interpretability. The reduced trajectory also preserved quantitative information across concentration levels not used for model fitting, with performance comparable to the full time series. Extending the framework beyond single compounds, benzene:toluene mixtures formed composition-dependent trajectories, while controlled humidity changes produced structured shifts in trajectory orientation that could be geometrically aligned. Together, these results show how cross-reactive sensor arrays can reorganize chemical identity, quantity, mixture composition, and environmental variation into interpretable population-level dynamics.

## Code and data model

The manuscript represents each exposure of a cross-reactive sensor array at three linked levels — the full
multichannel response S(t), its ordered low-dimensional PCA trajectory z_k(t), and scalar geometric descriptors
g_k — and evaluates them for analyte identification, concentration prediction, humidity perturbation, and
binary-mixture composition estimation.

## Setup

1. Download the data archive from Zenodo (https://doi.org/10.5281/zenodo.24967644) and unzip it next to this repository:

   ```
   parent/
   ├── Data/   ← data archive
   └── SRC/    ← this repository
   ```

   (Alternatively set the environment variable `SEN_DATA_DIR` to the data folder.)

2. Create the environment (Python 3.9):

   ```
   pip install -r requirements.txt
   ```

   The reported results were produced with the pinned versions. Models with randomness use fixed seeds, so
   results are deterministic for a given environment.

## Run

```
python run_all.py                 # everything, in manuscript order (about 45 min on a laptop CPU)
python run_all.py fig5 figS7      # selected analyses (module-name prefixes)
python -m figures.fig7_binary_mixture   # a single module
```

Each module writes its panels (PNG, plus SVG/PDF where useful) and the plotted values and metrics (CSV) to
`outputs/<Figure or Table>/`. Panel letters, molecule icons, schematic elements, and annotation arrows were
added during figure assembly and are not drawn by the code.

## Figure and table map

| Manuscript item | Module (`figures/`) | Data |
|---|---|---|
| Fig. 2A–C | `fig2_dynamic_responses` | `calibration/per_sensor_cycles` |
| Fig. 3A–C | `fig3_concentration_scaling` | `calibration/dilution_series` |
| Fig. 4A–D | `fig4_identity` | `pure_analytes` |
| Fig. 4E | `fig4e_concentration_holdout` | `pure_analytes` |
| Fig. 5A, C–E (5B schematic) | `fig5_trajectories` | `pure_analytes` |
| Fig. 6A–D (incl. 6B inset) | `fig6_humidity` | `humidity/analysis_ready`, `pure_analytes/Benzene` |
| Fig. 7A–D | `fig7_binary_mixture` | `binary_mixture` |
| Identity hierarchy (S(t), z₂(t), g_k accuracies) | `table_identity_hierarchy` | `pure_analytes` |
| Fig. S1 | `figS1_dynamic_responses_all_channels` | `calibration/per_sensor_cycles` |
| Fig. S2 | `figS2_btex_scaling` | `calibration/dilution_series/BTEX` |
| Table S1 | `tableS1_calibration` | `calibration` |
| Fig. S3 | `figS3_identity_controls` | `pure_analytes` |
| Fig. S4 | `figS4_concentration_holdout` | `pure_analytes` |
| Fig. S5 | `figS5_geometric_descriptors` | `pure_analytes` |
| Fig. S6 | `figS6_trajectory_families` | `pure_analytes` |
| Fig. S7 | `figS7_shared_state_space` | `pure_analytes` |
| Fig. S8 | `figS8_matched_identity` | `pure_analytes` |
| Fig. S9 | `figS9_btex_trajectories` | `calibration/dilution_series/BTEX` |
| Fig. S10 | `figS10_humidity_channels` | `humidity/analysis_ready` |
| Fig. S11 | `figS11_humidity_alignment` | `humidity/analysis_ready`, `pure_analytes/Benzene` |
| Fig. S12 | `figS12_mixture_variability` | `binary_mixture` |
| Fig. S13 | `figS13_recovery_order` | `binary_mixture` |
| Table S3 | `tableS3_mixture_benchmark` | `binary_mixture` |
| Fig. S16 | `figS16_channel_contribution` | `pure_analytes` |

Fig. 1, Fig. 5B, and Figs. S14–S15 are schematics or photographs.

## Code organization

- `sen/paths.py` — locations of the data and outputs.
- `sen/calibration.py` — readers for the calibration series, response dynamics, and log–log scaling fits.
- `sen/identity.py` — pure-analyte trial loading, representations, and grouped trial-level validation for identity.
- `sen/trajectories.py` — PCA trajectories, geometric descriptors, and concentration-holdout regression.
- `sen/humidity.py` — humidity response tables, benzene PCA basis, trajectory orientation, and Rodrigues alignment.
- `sen/mixture.py` — dose-segment detection from the flow log, trial alignment, mixture composition, and the
  repeated stratified five-fold benchmark shared by Fig. 7D and Table S3.
- `figures/` — one module per figure or table; each exposes `main()`.

## Validation design (summary)

Predictive analyses use complete exposure trials as the experimental unit. Scaling, PCA, and model selection are
fitted on training trials only and applied unchanged to held-out trials; all-data PCA is used only for descriptive
visualizations. Analyte identity uses repeated stratified five-fold cross-validation (three repeats);
pure-analyte concentration prediction holds out one concentration level at a time; binary-mixture composition
uses repeated stratified five-fold cross-validation with 20 repeats and nested model selection. Details are
given in the module docstrings and in SI Section S7 (Tables S5–S6).

PCA component signs are arbitrary. Where a panel's orientation depends on them, the code sets the sign
explicitly (largest-magnitude loading positive); elsewhere they follow the pinned scikit-learn version.

## License

PolyForm Noncommercial 1.0.0 (see `LICENSE`) — free to use, modify, and share for noncommercial purposes. Please cite the article when using this code.
