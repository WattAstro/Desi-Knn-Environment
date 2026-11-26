import os
import argparse
from collections import OrderedDict
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.decomposition import PCA
from scipy.stats import spearmanr

_trapezoid = getattr(np, "trapezoid", None) or np.trapz

#----------------------------------------------------
#index definitions (rest-frame angstroms)
#----------------------------------------------------

LICK_INDICES = []
LICK_INDICES.append({"name": "HdA", "blue": (4041.60, 4079.75), "cen": (4083.50, 4122.25), "red": (4128.50, 4161.00)})
LICK_INDICES.append({"name": "HgA", "blue": (4283.50, 4319.75), "cen": (4319.75, 4363.50), "red": (4367.25, 4419.75)})
LICK_INDICES.append({"name": "G4300", "blue": (4266.375, 4282.625), "cen": (4281.375, 4316.375), "red": (4318.875, 4335.125)})
LICK_INDICES.append({"name": "Mgb", "blue": (5142.625, 5161.375), "cen": (5160.125, 5192.625), "red": (5191.375, 5206.375)})
LICK_INDICES.append({"name": "Fe5270", "blue": (5233.150, 5248.150), "cen": (5245.650, 5285.650), "red": (5285.650, 5318.150)})
LICK_INDICES.append({"name": "Fe5335", "blue": (5304.625, 5315.875), "cen": (5312.125, 5352.125), "red": (5353.375, 5363.375)})
LICK_INDICES.append({"name": "NaD", "blue": (5860.625, 5875.625), "cen": (5876.875, 5909.375), "red": (5922.125, 5948.125)})
LICK_INDICES.append({"name": "CaII_K", "blue": (3902.0, 3922.0), "cen": (3924.0, 3944.0), "red": (3946.0, 3966.0)})

BREAK_INDICES = [{"name": "Dn4000", "blue": (3850, 3950), "red": (4000, 4100)}, {"name": "D4000", "blue": (3750, 3950), "red": (4050, 4250)}]

EMISSION_LINES = []
EMISSION_LINES.append({"name": "Halpha", "blue": (6470, 6520), "cen": (6553, 6573), "red": (6620, 6670)})
EMISSION_LINES.append({"name": "Hbeta", "blue": (4815, 4845), "cen": (4856, 4866), "red": (4880, 4910)})
EMISSION_LINES.append({"name": "OIII5007", "blue": (4960, 4990), "cen": (5000, 5014), "red": (5020, 5050)})
EMISSION_LINES.append({"name": "OII3727", "blue": (3680, 3710), "cen": (3722, 3736), "red": (3745, 3775)})
EMISSION_LINES.append({"name": "NII6584", "blue": (6470, 6520), "cen": (6580, 6600), "red": (6620, 6670)})


# bool mask for a wavelength range
def _band_mask(wave, lo, hi):
    return (wave >= lo) & (wave <= hi)


# mean flux in a band, optionally converted to f_nu
def _mean_band(spectra, wave, lo, hi, fnu=False):
    m = _band_mask(wave, lo, hi)
    if not m.any():
        return None
    if fnu:
        return (spectra[:, m] * wave[m] ** 2).mean(axis=1)
    return spectra[:, m].mean(axis=1)


# linear continuum through the blue and red sidebands
def _continuum_at(spectra, wave, blue, red, central_wave):
    blue_band = _band_mask(wave, *blue)
    red_band = _band_mask(wave, *red)
    if not (blue_band.any() and red_band.any()):
        return None
    flux_blue = spectra[:, blue_band].mean(axis=1)
    flux_red = spectra[:, red_band].mean(axis=1)
    wave_blue = wave[blue_band].mean()
    wave_red = wave[red_band].mean()
    slope = (flux_red - flux_blue) / (wave_red - wave_blue)
    return flux_blue[:, None] + slope[:, None] * (central_wave[None, :] - wave_blue)


# 4000 A break as red over blue f_nu
def measure_break(spectra, wave, blue, red):
    flux_blue = _mean_band(spectra, wave, *blue, fnu=True)
    flux_red = _mean_band(spectra, wave, *red, fnu=True)
    if flux_blue is None or flux_red is None:
        return np.full(spectra.shape[0], np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(flux_blue > 0, flux_red / flux_blue, np.nan)


# equivalent width over the central band
def measure_ew(spectra, wave, blue, central, red):
    central_band = _band_mask(wave, *central)
    if not central_band.any():
        return np.full(spectra.shape[0], np.nan)
    central_wave = wave[central_band]
    continuum = _continuum_at(spectra, wave, blue, red, central_wave)
    if continuum is None:
        return np.full(spectra.shape[0], np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        integrand = 1.0 - spectra[:, central_band] / continuum
    return _trapezoid(integrand, central_wave, axis=1)


# integrated flux above the continuum
def measure_lineflux(spectra, wave, blue, central, red):
    central_band = _band_mask(wave, *central)
    if not central_band.any():
        return np.full(spectra.shape[0], np.nan)
    central_wave = wave[central_band]
    continuum = _continuum_at(spectra, wave, blue, red, central_wave)
    if continuum is None:
        return np.full(spectra.shape[0], np.nan)
    return _trapezoid(spectra[:, central_band] - continuum, central_wave, axis=1)


# power-law continuum slope between two anchor bands
def measure_slope(spectra, wave, lam1=4500, lam2=6500, half_window=25):
    flux_1 = _mean_band(spectra, wave, lam1 - half_window, lam1 + half_window)
    flux_2 = _mean_band(spectra, wave, lam2 - half_window, lam2 + half_window)
    if flux_1 is None or flux_2 is None:
        return np.full(spectra.shape[0], np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where((flux_1 > 0) & (flux_2 > 0), np.log(flux_2 / flux_1) / np.log(lam2 / lam1), np.nan)


# every physical index for every spectrum
def measure_all(spectra, wave):
    props = OrderedDict()
    for idx in LICK_INDICES:
        props[f"EW_{idx['name']}"] = measure_ew(spectra, wave, idx["blue"], idx["cen"], idx["red"])
    for idx in BREAK_INDICES:
        props[idx["name"]] = measure_break(spectra, wave, idx["blue"], idx["red"])
    for line in EMISSION_LINES:
        props[f"EW_{line['name']}"] = measure_ew(spectra, wave, line["blue"], line["cen"], line["red"])
        props[f"F_{line['name']}"] = measure_lineflux(spectra, wave, line["blue"], line["cen"], line["red"])
    props["alpha_continuum"] = measure_slope(spectra, wave, 4500, 6500)

    with np.errstate(divide="ignore", invalid="ignore"):
        log_o3_hb = np.log10(props["F_OIII5007"] / props["F_Hbeta"])
        log_n2_ha = np.log10(props["F_NII6584"] / props["F_Halpha"])
    props["BPT_logO3Hb"] = np.where(np.isfinite(log_o3_hb), log_o3_hb, np.nan)
    props["BPT_logN2Ha"] = np.where(np.isfinite(log_n2_ha), log_n2_ha, np.nan)
    props["O3N2"] = props["BPT_logO3Hb"] - props["BPT_logN2Ha"]
    props["12_logOH_PP04"] = 8.73 - 0.32 * props["O3N2"]
    return pd.DataFrame(props)


# load a saved pca, or fit a fresh one
def load_or_fit_pca(args, spectra):
    if args.pca_model:
        pca = joblib.load(args.pca_model)
        scores = pca.transform(spectra).astype(np.float32)
    else:
        pca = PCA(n_components=args.n_pca, random_state=args.seed)
        scores = pca.fit_transform(spectra).astype(np.float32)
    return pca, scores


# pearson and spearman r for every pc and property
def correlate_pcs_props(scores, props_df):
    rows = []
    for j in range(scores.shape[1]):
        x = scores[:, j]
        for col in props_df.columns:
            y = props_df[col].values.astype(np.float64)
            valid = np.isfinite(x) & np.isfinite(y)
            n = int(valid.sum())
            if n < 10:
                pearson = np.nan
                spearman = np.nan
            else:
                pearson = float(np.corrcoef(x[valid], y[valid])[0, 1])
                spearman = float(spearmanr(x[valid], y[valid]).correlation)
            rows.append({"PC": j + 1, "property": col, "n_valid": n, "pearson_r": pearson, "spearman_r": spearman})
    return pd.DataFrame(rows)


# write fig to disk and close
def _save_fig(fig, outdir, fname):
    path = os.path.join(outdir, fname)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {path}")


# pc by property pearson r heatmap
def fig_heatmap(corr_df, outdir, fname="fig_correlation_heatmap.png", max_pcs=8):
    table = corr_df.pivot(index="PC", columns="property", values="pearson_r").sort_index().iloc[:max_pcs]
    pcs = table.index.values
    props = table.columns.values

    fig, ax = plt.subplots(figsize=(max(8, len(props) * 0.45), max(4, len(pcs) * 0.30)))
    vmax = max(0.05, np.nanmax(np.abs(table.values)))
    im = ax.imshow(table.values, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(np.arange(len(props)))
    ax.set_xticklabels(props, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(np.arange(len(pcs)))
    ax.set_yticklabels([f"PC{p}" for p in pcs], fontsize=7)
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("Pearson r")
    ax.set_title("PC scores vs physical properties (Pearson r)", fontsize=10)
    plt.tight_layout()
    _save_fig(fig, outdir, fname)


# strongest properties for each of the first pcs
def fig_top_per_pc(corr_df, outdir, top_pcs=5, top_props=8, fname="fig_pc_top_correlations.png"):
    pcs_to_plot = sorted(corr_df["PC"].unique())[:top_pcs]
    fig, axes = plt.subplots(len(pcs_to_plot), 1, figsize=(8, max(3, len(pcs_to_plot) * 2.0)))
    if len(pcs_to_plot) == 1:
        axes = [axes]
    for ax, pc in zip(axes, pcs_to_plot):
        sub = corr_df[corr_df["PC"] == pc].copy()
        sub["abs_r"] = sub["pearson_r"].abs()
        sub = sub.sort_values("abs_r", ascending=False).head(top_props)
        colors = ["steelblue" if r > 0 else "firebrick" for r in sub["pearson_r"]]
        ax.barh(sub["property"][::-1], sub["pearson_r"].values[::-1], color=colors[::-1], alpha=0.8)
        ax.axvline(0, color="k", lw=0.4)
        ax.set_xlim(-1, 1)
        ax.set_title(f"PC{pc} — top |r| properties", fontsize=9)
        ax.tick_params(labelsize=7)
    axes[-1].set_xlabel("Pearson r (blue = +, red = −)")
    plt.tight_layout()
    _save_fig(fig, outdir, fname)


# read flags from cli
def parse_args():
    p = argparse.ArgumentParser(description="measure literature spectral indices and correlate them with pca scores")
    p.add_argument("--reduced-dir", required=True, help="folder with rest-frame spectra, metadata, wavelength grid")
    p.add_argument("--pca-model", default=None, help="pre-fit pca (else fit fresh)")
    p.add_argument("--n-pca", type=int, default=50, help="components for a fresh pca")
    p.add_argument("--top-pcs", type=int, default=5)
    p.add_argument("--top-props", type=int, default=8)
    p.add_argument("--outdir", default=None)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


# run everything
def main():
    args = parse_args()
    outdir = args.outdir or os.path.join(args.reduced_dir, "PCA_physical")
    os.makedirs(outdir, exist_ok=True)

    spectra = np.load(os.path.join(args.reduced_dir, "spectra.npy")).astype(np.float32)
    wave = np.load(os.path.join(args.reduced_dir, "wavelength_grid.npy")).astype(np.float64)
    metadata = pd.read_csv(os.path.join(args.reduced_dir, "metadata.csv"))

    props = measure_all(spectra, wave)
    if "targetid" in metadata.columns and len(metadata) == len(props):
        props.insert(0, "targetid", metadata["targetid"].values)
    props_path = os.path.join(outdir, "physical_indices.csv")
    props.to_csv(props_path, index=False)
    print(f"saved {props_path}")

    pca, scores = load_or_fit_pca(args, spectra)
    prop_cols = [c for c in props.columns if c != "targetid"]
    corr_df = correlate_pcs_props(scores, props[prop_cols])
    corr_path = os.path.join(outdir, "pc_property_correlations.csv")
    corr_df.to_csv(corr_path, index=False)
    print(f"saved {corr_path}")

    fig_heatmap(corr_df, outdir)
    fig_top_per_pc(corr_df, outdir, top_pcs=args.top_pcs, top_props=args.top_props)


if __name__ == "__main__":
    main()
