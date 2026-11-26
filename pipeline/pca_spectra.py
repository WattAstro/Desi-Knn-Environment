import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.decomposition import PCA


# read flags from cli
def parse_args():
    p = argparse.ArgumentParser(description="pca baseline on reduced spectra")
    p.add_argument("--reduced-dir", default="./Reduced_data", help="folder with spectra, metadata, wavelength grid")
    p.add_argument("--n-components", type=int, default=50, help="pca components")
    p.add_argument("--outdir", default=None, help="folder for figures (else show)")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


# read spectra, metadata, wavelength grid
def load_data(reduced_dir):
    spectra = np.load(os.path.join(reduced_dir, "spectra.npy"))
    metadata = pd.read_csv(os.path.join(reduced_dir, "metadata.csv"))
    wave = np.load(os.path.join(reduced_dir, "wavelength_grid.npy"))
    return spectra, metadata, wave


# write fig or show interactively
def _save_or_show(fig, outdir, fname):
    if outdir:
        os.makedirs(outdir, exist_ok=True)
        path = os.path.join(outdir, fname)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"saved {path}")
    else:
        plt.show()
    plt.close(fig)


# per-component and cumulative explained variance
def fig_scree(pca, outdir):
    evr = pca.explained_variance_ratio_
    cumvar = np.cumsum(evr)
    n = len(evr)

    fig, (ax_bar, ax_cum) = plt.subplots(1, 2, figsize=(12, 4))
    ax_bar.bar(range(1, n + 1), evr * 100, color="steelblue", alpha=0.8)
    ax_bar.set_xlabel("Principal Component")
    ax_bar.set_ylabel("Explained variance (%)")
    ax_bar.set_title("Per-component explained variance")
    ax_bar.set_xlim(0.5, n + 0.5)

    ax_cum.plot(range(1, n + 1), cumvar * 100, marker="o", ms=3, color="steelblue")
    ax_cum.axhline(90, color="red", ls="--", lw=0.8, label="90%")
    ax_cum.axhline(95, color="orange", ls="--", lw=0.8, label="95%")
    ax_cum.set_xlabel("Number of Components")
    ax_cum.set_ylabel("Cumulative explained variance (%)")
    ax_cum.set_title("Cumulative explained variance")
    ax_cum.legend(fontsize=8)
    ax_cum.set_xlim(0.5, n + 0.5)
    ax_cum.set_ylim(0, 101)

    n90 = int(np.searchsorted(cumvar, 0.90)) + 1
    n95 = int(np.searchsorted(cumvar, 0.95)) + 1
    print(f"PC1: {evr[0] * 100:.1f}%, PC1+2: {cumvar[1] * 100:.1f}%, 90%: n={n90}, 95%: n={n95}")

    fig.suptitle("PCA Scree Plot — DESI DR1 Spectra", fontsize=12)
    plt.tight_layout()
    _save_or_show(fig, outdir, "pca_fig1_scree.png")


# pc scores colored by a metadata column
def _fig_scores(scores, values, cmap, label, fname, outdir, vmin=None, vmax=None):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, (i, j) in zip(axes, [(0, 1), (1, 2)]):
        sc = ax.scatter(scores[:, i], scores[:, j], c=values, cmap=cmap, s=1, alpha=0.4, vmin=vmin, vmax=vmax, rasterized=True)
        plt.colorbar(sc, ax=ax, label=label)
        ax.set_xlabel(f"PC{i + 1}")
        ax.set_ylabel(f"PC{j + 1}")
        ax.set_title(f"PC{i + 1} vs PC{j + 1} — colored by {label.lower()}")
    fig.suptitle(f"PCA Score Space — Colored by {label}", fontsize=12)
    plt.tight_layout()
    _save_or_show(fig, outdir, fname)


# first n pc eigenspectra
def fig_eigenspectra(pca, wave, outdir, n_show=6):
    evr = pca.explained_variance_ratio_
    fig, axes = plt.subplots(n_show, 1, figsize=(14, n_show * 2), sharex=True)
    for i, ax in enumerate(axes):
        ax.plot(wave, pca.components_[i], lw=0.6, color="steelblue")
        ax.axhline(0, color="gray", lw=0.5, ls="--")
        ax.set_ylabel(f"PC{i + 1}\n({evr[i] * 100:.1f}%)", fontsize=8)
        ax.tick_params(labelsize=7)
    axes[-1].set_xlabel("Rest-frame wavelength (Å)")
    fig.suptitle(f"First {n_show} Principal Component Eigenspectra", fontsize=12)
    plt.tight_layout()
    _save_or_show(fig, outdir, "pca_fig4_eigenspectra.png")


# redshift histogram of the sample
def fig_redshift_dist(metadata, outdir):
    z = metadata["z"].values
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(z, bins=80, color="steelblue", alpha=0.8, edgecolor="none")
    ax.set_xlabel("Redshift z")
    ax.set_ylabel("Count")
    ax.set_title(f"Redshift distribution — {len(z):,} spectra")
    plt.tight_layout()
    _save_or_show(fig, outdir, "pca_fig5_redshift_dist.png")


# run pca and write every figure
def main():
    args = parse_args()
    spectra, metadata, wave = load_data(args.reduced_dir)

    pca = PCA(n_components=args.n_components, random_state=args.seed)
    scores = pca.fit_transform(spectra)

    fig_scree(pca, args.outdir)
    fig_redshift_dist(metadata, args.outdir)
    _fig_scores(scores, metadata["z"].values, "plasma", "Redshift z", "pca_fig2_scores_redshift.png", args.outdir)
    if "median_snr" in metadata.columns:
        snr = metadata["median_snr"].values
        _fig_scores(scores, snr, "viridis", "Median SNR", "pca_fig3_scores_snr.png", args.outdir, vmin=np.percentile(snr, 2), vmax=np.percentile(snr, 98))
    fig_eigenspectra(pca, wave, args.outdir)

    scores_path = os.path.join(args.reduced_dir, "pca_scores.npy")
    np.save(scores_path, scores.astype(np.float32))
    print(f"saved {scores_path}")

    model_path = os.path.join(args.reduced_dir, "pca_model.joblib")
    joblib.dump(pca, model_path)
    print(f"saved {model_path}")


if __name__ == "__main__":
    main()
