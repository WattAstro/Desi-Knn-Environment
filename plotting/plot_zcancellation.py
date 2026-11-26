import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

K_SHOW = [5, 50, 500, 5000]
K_COLORS = {5: "#1f77b4", 50: "#2ca02c", 500: "#d62728", 5000: "#9467bd"}
RATIO_SHOW = [("k5_over_k50", "n_5 / n_{50}", "#1f77b4"), ("k50_over_k500", "n_{50} / n_{500}", "#2ca02c"), ("k500_over_k5000", "n_{500} / n_{5000}", "#d62728")]


# read flags from cli
def parse_args():
    p = argparse.ArgumentParser(description="running median of raw density, log overdensity, and density ratios vs z")
    p.add_argument("--env-dir", required=True, help="folder with environment_lcdm_{density,logdelta,ratios}.csv")
    p.add_argument("--outpath", required=True)
    p.add_argument("--n-bins", type=int, default=50)
    p.add_argument("--dpi", type=int, default=150)
    return p.parse_args()


# median and 16-84 percentile band in z bins
def running_median(z, y, n_bins):
    good = np.isfinite(z) & np.isfinite(y)
    edges = np.linspace(z[good].min(), z[good].max(), n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    medians = np.full(n_bins, np.nan)
    p16 = np.full(n_bins, np.nan)
    p84 = np.full(n_bins, np.nan)
    for i in range(n_bins):
        in_bin = good & (z >= edges[i]) & (z < edges[i + 1])
        if in_bin.sum() > 10:
            medians[i] = np.median(y[in_bin])
            p16[i] = np.percentile(y[in_bin], 16)
            p84[i] = np.percentile(y[in_bin], 84)
    return centers, medians, p16, p84


# draw one running-median curve with its band
def draw_curve(ax, z, y, n_bins, color, label):
    centers, medians, p16, p84 = running_median(z, y, n_bins)
    ax.fill_between(centers, p16, p84, color=color, alpha=0.15, linewidth=0)
    ax.plot(centers, medians, color=color, lw=2.0, label=label)


# log10 of a positive column, nan elsewhere
def safe_log10(values):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(values > 0, np.log10(values), np.nan)


# run everything
def main():
    args = parse_args()
    density = pd.read_csv(os.path.join(args.env_dir, "environment_lcdm_density.csv"))
    logdelta = pd.read_csv(os.path.join(args.env_dir, "environment_lcdm_logdelta.csv"))
    ratios = pd.read_csv(os.path.join(args.env_dir, "environment_lcdm_ratios.csv"))

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.2))

    for k in K_SHOW:
        draw_curve(axes[0], density["z"].values, safe_log10(density[f"density_k{k}"].values), args.n_bins, K_COLORS[k], f"k={k}")
    axes[0].axhline(0, color="0.6", lw=0.5, ls=":")
    axes[0].set_ylabel(r"$\log_{10}\,n_k$  [gal/Mpc$^3$]")
    axes[0].set_title(r"Raw density:  strong $\bar n(z)$ trend")

    for k in K_SHOW:
        draw_curve(axes[1], logdelta["z"].values, logdelta[f"log_delta_k{k}"].values.astype(np.float64), args.n_bins, K_COLORS[k], f"k={k}")
    axes[1].axhline(0, color="0.4", lw=0.8, ls="--")
    axes[1].set_ylabel(r"$\log_{10}(1+\delta_k)$")
    axes[1].set_title(r"Over-density: $\bar n(z)$ analytically removed")

    for suffix, label, color in RATIO_SHOW:
        draw_curve(axes[2], ratios["z"].values, safe_log10(ratios[f"density_ratio_{suffix}"].values), args.n_bins, color, f"${label}$")
    axes[2].axhline(0, color="0.6", lw=0.5, ls=":")
    axes[2].set_ylabel(r"$\log_{10}(n_{k_a}/n_{k_b})$")
    axes[2].set_title("Density ratios: shared smooth factor cancels")

    for ax in axes:
        ax.set_xlabel("Redshift  z")
        ax.legend(fontsize=8, loc="upper right")

    fig.suptitle(r"Cancelling the survey selection trend: raw $n_k$ vs. $\log_{10}(1+\delta_k)$ vs. ratios" + f"   (full-footprint zcatalog, N={len(density):,})", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])

    os.makedirs(os.path.dirname(os.path.abspath(args.outpath)), exist_ok=True)
    fig.savefig(args.outpath, dpi=args.dpi, bbox_inches="tight")
    print(f"saved {args.outpath}")


if __name__ == "__main__":
    main()
