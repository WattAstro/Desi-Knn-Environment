import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

REST_LINES = {"Lyα": 1216, "CIV": 1549, "CIII]": 1909, "MgII": 2800, "[OII]": 3727, "Balmer brk": 3646, "CaII K": 3934, "CaII H": 3968, "D4000": 4000, "Hδ": 4102, "G-band": 4304}
REST_LINES.update({"Hγ": 4341, "[OIII]4363": 4363, "Hβ": 4861, "[OIII]4959": 4959, "[OIII]5007": 5007, "Mg b": 5175, "Na D": 5896, "Hα": 6563, "[NII]6584": 6584, "[SII]6716": 6716, "[SII]6731": 6731})


# read flags from cli
def parse_args():
    p = argparse.ArgumentParser(description="interpret pca components against rest-frame spectral lines")
    p.add_argument("--reduced-dir", default="./Reduced_data")
    p.add_argument("--n-components", type=int, default=20, help="pcs to fit")
    p.add_argument("--top-n", type=int, default=5, help="pcs to draw")
    p.add_argument("--n-extremes", type=int, default=20, help="highest and lowest scoring galaxies per pc")
    p.add_argument("--outdir", default="./Figures/PCA_interp")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


# read spectra, metadata, wavelength grid
def load_data(reduced_dir):
    spectra = np.load(os.path.join(reduced_dir, "spectra.npy"))
    metadata = pd.read_csv(os.path.join(reduced_dir, "metadata.csv"))
    wave = np.load(os.path.join(reduced_dir, "wavelength_grid.npy"))
    return spectra, metadata, wave


# draw rest-frame line markers
def overlay_lines(ax, wave_lo, wave_hi, label_top=True):
    for name, w0 in REST_LINES.items():
        if wave_lo < w0 < wave_hi:
            ax.axvline(w0, color="firebrick", lw=0.4, alpha=0.5, zorder=0)
            if label_top:
                ax.text(w0, ax.get_ylim()[1], name, rotation=90, fontsize=6, ha="right", va="top", color="firebrick", alpha=0.8)


# write fig to disk and close
def _save_fig(fig, outdir, fname):
    path = os.path.join(outdir, fname)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {path}")


# top pc loadings with line markers
def fig_loadings(pca, wave, outdir, top_n):
    evr = pca.explained_variance_ratio_
    fig, axes = plt.subplots(top_n, 1, figsize=(13, 2.0 * top_n), sharex=True)
    if top_n == 1:
        axes = [axes]
    for i, ax in enumerate(axes):
        ax.plot(wave, pca.components_[i], lw=0.7, color="steelblue")
        ax.axhline(0, color="k", lw=0.4, ls="--", alpha=0.5)
        ax.set_ylabel(f"PC{i + 1}\n({evr[i] * 100:.2f}%)", fontsize=9)
        ax.tick_params(labelsize=7)
        overlay_lines(ax, wave[0], wave[-1], label_top=(i == 0))
    axes[-1].set_xlabel("Rest-frame wavelength (Å)")
    fig.suptitle("PCA loading vectors with rest-frame line markers", fontsize=11)
    plt.tight_layout()
    _save_fig(fig, outdir, "interp_loadings.png")


# mean spectra of the highest and lowest scoring galaxies per pc
def fig_extremes(spectra, scores, wave, outdir, top_n, n_extremes):
    fig, axes = plt.subplots(top_n, 2, figsize=(15, 2.5 * top_n), sharex=True, gridspec_kw={"width_ratios": [2, 1]})
    if top_n == 1:
        axes = axes[np.newaxis, :]

    for i in range(top_n):
        order = np.argsort(scores[:, i])
        mean_lo = spectra[order[:n_extremes]].mean(axis=0)
        mean_hi = spectra[order[-n_extremes:]].mean(axis=0)
        ax_main = axes[i, 0]
        ax_diff = axes[i, 1]

        ax_main.plot(wave, mean_lo, lw=0.7, color="navy", label=f"PC{i + 1} low ({n_extremes})")
        ax_main.plot(wave, mean_hi, lw=0.7, color="firebrick", label=f"PC{i + 1} high ({n_extremes})")
        ax_main.set_ylabel(f"PC{i + 1}\nmean spec", fontsize=9)
        ax_main.tick_params(labelsize=7)
        ax_main.legend(fontsize=7, loc="upper right")
        overlay_lines(ax_main, wave[0], wave[-1], label_top=(i == 0))

        ax_diff.plot(wave, mean_hi - mean_lo, lw=0.7, color="black")
        ax_diff.axhline(0, color="gray", lw=0.4, ls="--")
        ax_diff.set_ylabel("high − low", fontsize=8)
        ax_diff.tick_params(labelsize=7)
        overlay_lines(ax_diff, wave[0], wave[-1], label_top=False)

    axes[-1, 0].set_xlabel("Rest-frame wavelength (Å)")
    axes[-1, 1].set_xlabel("Rest-frame wavelength (Å)")
    fig.suptitle(f"Extreme exemplars — top vs bottom {n_extremes} galaxies per PC", fontsize=11)
    plt.tight_layout()
    _save_fig(fig, outdir, "interp_extremes.png")


# cumulative reconstruction of low, mid, high z examples
def fig_reconstruction(spectra, scores, pca, wave, metadata, outdir, ks=(1, 2, 3, 5, 10, 20), seed=42):
    z = metadata["z"].values
    rng = np.random.default_rng(seed)
    z_bands = [("low z", z < np.quantile(z, 0.20)), ("mid z", (z > np.quantile(z, 0.40)) & (z < np.quantile(z, 0.60))), ("high z", z > np.quantile(z, 0.80))]

    examples = []
    for label, in_band in z_bands:
        candidates = np.flatnonzero(in_band)
        if len(candidates):
            pick = int(rng.choice(candidates))
            examples.append((label, pick, float(z[pick])))

    fig, axes = plt.subplots(len(examples), 1, figsize=(13, 2.6 * len(examples)), sharex=True)
    if len(examples) == 1:
        axes = [axes]
    ks_used = [k for k in ks if k <= pca.components_.shape[0]]
    colors = plt.cm.viridis(np.linspace(0.1, 0.95, len(ks)))

    for ax, (label, idx, z_val) in zip(axes, examples):
        ax.plot(wave, spectra[idx], lw=0.6, color="black", alpha=0.6, label="original")
        for k, color in zip(ks_used, colors):
            recon = scores[idx, :k] @ pca.components_[:k] + pca.mean_
            ax.plot(wave, recon, lw=0.7, color=color, alpha=0.8, label=f"k={k}")
        ax.set_ylabel(f"{label}\nz={z_val:.3f}", fontsize=9)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=6, loc="upper right", ncol=len(ks_used) + 1)
        overlay_lines(ax, wave[0], wave[-1], label_top=False)

    axes[-1].set_xlabel("Rest-frame wavelength (Å)")
    fig.suptitle("Cumulative PCA reconstruction", fontsize=11)
    plt.tight_layout()
    _save_fig(fig, outdir, "interp_reconstruction.png")


# closest known line to a wavelength
def nearest_line(wavelength, tol_ang=30.0):
    best_name = None
    best_dist = np.inf
    for name, w0 in REST_LINES.items():
        d = abs(wavelength - w0)
        if d < best_dist:
            best_dist = d
            best_name = name
    if best_dist <= tol_ang:
        return f"{best_name} (Δ={best_dist:.1f}Å)"
    return ""


# csv of metadata correlations and strongest loadings per pc
def correlations_table(pca, scores, metadata, wave, outdir, top_n_peaks=3):
    cols_to_correlate = [c for c in ("z", "median_snr", "n_valid_pix", "ra", "dec") if c in metadata.columns]
    rows = []
    for i in range(pca.components_.shape[0]):
        row = {"PC": i + 1, "explained_var": float(pca.explained_variance_ratio_[i])}
        for c in cols_to_correlate:
            row[f"corr_{c}"] = float(np.corrcoef(scores[:, i], metadata[c].values)[0, 1])
        loading = pca.components_[i]
        peak_idx = np.argsort(np.abs(loading))[::-1][:top_n_peaks]
        for j, pi in enumerate(peak_idx):
            row[f"peak{j + 1}_wave"] = float(wave[pi])
            row[f"peak{j + 1}_load"] = float(loading[pi])
            row[f"peak{j + 1}_line"] = nearest_line(float(wave[pi]))
        rows.append(row)

    df = pd.DataFrame(rows)
    path = os.path.join(outdir, "interp_correlations.csv")
    df.to_csv(path, index=False)
    print(f"saved {path}")
    return df


# run everything
def main():
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    spectra, metadata, wave = load_data(args.reduced_dir)
    pca = PCA(n_components=args.n_components, random_state=args.seed)
    scores = pca.fit_transform(spectra)

    np.save(os.path.join(args.outdir, "pca_components.npy"), pca.components_.astype(np.float32))
    np.save(os.path.join(args.outdir, "pca_mean.npy"), pca.mean_.astype(np.float32))
    np.save(os.path.join(args.outdir, "pca_explained_variance_ratio.npy"), pca.explained_variance_ratio_.astype(np.float32))
    np.save(os.path.join(args.outdir, "pca_scores.npy"), scores.astype(np.float32))

    fig_loadings(pca, wave, args.outdir, args.top_n)
    fig_extremes(spectra, scores, wave, args.outdir, args.top_n, args.n_extremes)
    fig_reconstruction(spectra, scores, pca, wave, metadata, args.outdir, seed=args.seed)
    correlations_table(pca, scores, metadata, wave, args.outdir)


if __name__ == "__main__":
    main()
