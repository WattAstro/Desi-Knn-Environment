# kNN Environment Recovery from DESI DR1 Spectra

Code for **"The Limitations of kNN Environment Recovery in DESI DR1: A Negative, but Insightful Result on Spectrum–Density Regression"** (J. R. Watt, 2026, preprint, [doi:10.13140/RG.2.2.22530.52160](https://doi.org/10.13140/RG.2.2.22530.52160)).

The project asks whether a galaxy's full rest-frame spectrum can predict its local environment density. About 55,000 DESI DR1 galaxy spectra (0.05 < z < 0.40, 498 HEALPix pixels around RA = 150°, Dec = 0°) are reduced to a common rest-frame grid, compressed with PCA, and regressed onto k-nearest-neighbor densities with gradient-boosted trees.

**Result.** Raw density appears predictable, with test R² rising from 0.32 at k = 5 to 0.53 at k ≥ 5,000. Once the survey's redshift trend n̄(z) is removed, R² falls to about 0.03 at every scale, for PCA scores and for the full 1,844-pixel spectra alike. The regressor had learned the survey selection function, not local clustering. Project page: [jameswatt.dev/research/desi-spectra-environment](https://jameswatt.dev/research/desi-spectra-environment/).

## Pipeline

| Step | Script | Input | Output |
|---|---|---|---|
| 1 | `pipeline/download_desi.py` | `data/pixels_ra150_dec0.txt` | `coadd-main-dark-{pixel}.fits` |
| 2 | `pipeline/reduce_spectra.py` | coadds + DR1 zcatalog | `spectra.npy`, `metadata.csv`, `wavelength_grid.npy` |
| 3 | `pipeline/environment_density.py` | DR1 zcatalog | `environment_lcdm_{density,ratios,logdelta}.csv` |
| 4 | `pipeline/pca_spectra.py` | reduced spectra | `pca_model.joblib`, `pca_scores.npy`, diagnostic figures |
| 5 | `pipeline/pca_interpret.py` | reduced spectra | loadings with line markers, extreme exemplars, reconstructions |
| 6 | `pipeline/pca_physical_correlations.py` | reduced spectra + PCA | Lick, D4000, emission-line indices and their PC correlations |
| 7 | `pipeline/gbr_multiout.py` | features + environment csv | per-k train/test R², permutation importances, model |
| — | `plotting/plot_zcancellation.py` | environment csvs | raw density vs overdensity vs ratios against z (paper Fig. 3) |
| — | `plotting/plot_r2_overlay.py` | `gbr_multiout` summaries | R²(k) curves for several runs on one axis |

**Reduction.** Each fiber's B, R, and Z arms are masked, resampled onto a common log-wavelength grid, and combined by inverse-variance weighting. Spectra are shifted to the rest frame (1500–7000 Å), median-normalized, clipped to the wavelength window every spectrum covers, and min–max scaled per wavelength bin. Cuts: `SPECTYPE = GALAXY`, `ZWARN = 0`, good fiber status, a median-SNR threshold, and at most 40% negative flux.

**Environment.** Reference positions come from the full DR1 zcatalog (`ZCAT_PRIMARY`, main/dark, `GALAXY`, `ZWARN = 0`), not from the spectral sample, so the density field does not inherit the SNR cut. Each galaxy gets n_k = k / (4/3 π d_k³) at every requested k, the density ratios n_ka / n_kb for every pair, and log δ_k, the log density minus its median in its redshift bin.

**Regression.** `HistGradientBoostingRegressor` wrapped in `MultiOutputRegressor`, one model per target, with an 80/20 train/test split and a fixed seed. PCA is fit on a high-SNR subset and applied to the larger regression sample, matched onto the PCA wavelength grid when the two grids differ.

## Data

Spectra and catalogs are public DESI DR1 products and are not included here.

- Coadds: `https://data.desi.lbl.gov/public/dr1/spectro/redux/iron/healpix/main/dark/` (fetched by step 1)
- Redshift catalog: `zall-pix-iron.fits` from `https://data.desi.lbl.gov/public/dr1/spectro/redux/iron/zcatalog/`

`data/pixels_ra150_dec0.txt` lists the 500 NSIDE = 64 nested HEALPix pixels within 12° of pixel 27238.

## Running the pipeline

The settings below follow the paper's methods: a high-SNR PCA training subset (SNR ≥ 8, N = 2,621), a regression sample (SNR ≥ 1), and nine neighbor scales.

```bash
pip install -r requirements.txt

python pipeline/download_desi.py --pixel-list data/pixels_ra150_dec0.txt --outdir spectra

python pipeline/reduce_spectra.py --fits-dir spectra --zcatalog zall-pix-iron.fits --outdir reduced_snr8 --min-snr 8 --z-max 0.40
python pipeline/reduce_spectra.py --fits-dir spectra --zcatalog zall-pix-iron.fits --outdir reduced_snr1 --min-snr 1 --z-max 0.40

python pipeline/environment_density.py --zcatalog zall-pix-iron.fits --outdir env --k 5 10 20 50 100 500 1000 5000 10000

python pipeline/pca_spectra.py --reduced-dir reduced_snr8 --outdir figures/pca
python pipeline/pca_interpret.py --reduced-dir reduced_snr8 --outdir figures/pca_interp
python pipeline/pca_physical_correlations.py --reduced-dir reduced_snr8 --pca-model reduced_snr8/pca_model.joblib --outdir figures/pca_physical

python pipeline/gbr_multiout.py --reduced-dir reduced_snr1 --env-file env/environment_lcdm_density.csv --pca-model reduced_snr8/pca_model.joblib --outdir gbr/pca_density
python pipeline/gbr_multiout.py --reduced-dir reduced_snr1 --env-file env/environment_lcdm_logdelta.csv --pca-model reduced_snr8/pca_model.joblib --outdir gbr/pca_logdelta
python pipeline/gbr_multiout.py --reduced-dir reduced_snr1 --env-file env/environment_lcdm_ratios.csv --pca-model reduced_snr8/pca_model.joblib --outdir gbr/pca_ratio
python pipeline/gbr_multiout.py --reduced-dir reduced_snr1 --env-file env/environment_lcdm_logdelta.csv --use-raw-spectra --outdir gbr/raw_logdelta

python plotting/plot_zcancellation.py --env-dir env --outpath figures/env_zcancellation.png
python plotting/plot_r2_overlay.py --logx --outpath figures/r2_overlay.png --run "gbr/pca_density/mout_summary_PCA_lcdm_density.csv:PCA→density" --run "gbr/pca_logdelta/mout_summary_PCA_lcdm_logdelta.csv:PCA→log_delta" --run "gbr/raw_logdelta/mout_summary_RAW_lcdm_logdelta.csv:RAW→log_delta"
```

The environment step builds a k-d tree over about a million galaxies and queries 10,001 neighbors each. The original runs used UF's HiPerGator cluster. `reduce_spectra.py` writes intermediate chunks and resumes after an interruption.

## Requirements

Python ≥ 3.10 with numpy, scipy, pandas, astropy, scikit-learn, matplotlib, joblib, requests, and tqdm (`requirements.txt`). The cleaned scripts were checked end to end on synthetic DESI-format files with Python 3.11, numpy 2.2, scikit-learn 1.8, and astropy 7.2. Their outputs matched the original project scripts exactly.

## Citation

```bibtex
@misc{watt2026desiknn,
  author = {Watt, James R.},
  title  = {The Limitations of kNN Environment Recovery in DESI DR1: A Negative, but Insightful Result on Spectrum--Density Regression},
  year   = {2026},
  note   = {Preprint},
  doi    = {10.13140/RG.2.2.22530.52160}
}
```

This work uses public data from the Dark Energy Spectroscopic Instrument (DESI) Data Release 1. It was completed as the term project for AST7939 Machine Learning in Astronomy at the University of Florida, Spring 2026.

© 2026 James R. Watt. Released under the MIT License.
