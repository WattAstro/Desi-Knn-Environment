import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

GBR_PARAMS = {"max_iter": 500, "max_depth": 4, "learning_rate": 0.05, "min_samples_leaf": 10, "random_state": 42}


# read flags from cli
def parse_args():
    p = argparse.ArgumentParser(description="multi-output HistGradientBoosting: spectral features to environment")
    p.add_argument("--reduced-dir", required=True, help="folder with spectra.npy, metadata.csv, wavelength_grid.npy")
    p.add_argument("--env-file", required=True, help="environment csv from environment_density.py")
    p.add_argument("--target-type", choices=["auto", "density", "ratio", "logdelta"], default="auto", help="target family to fit")
    p.add_argument("--latents", default=None, help="latent features .npy (else pca)")
    p.add_argument("--use-raw-spectra", action="store_true", help="use the full reduced spectra as features")
    p.add_argument("--pca-model", default=None, help="pre-fit pca .joblib (e.g. from the high-snr subset)")
    p.add_argument("--pca-wavelength-grid", default=None, help="wavelength grid the pca was fit on")
    p.add_argument("--n-pca", type=int, default=50, help="components for a fresh pca")
    p.add_argument("--include-z", action="store_true", help="add redshift as a feature")
    p.add_argument("--feature-label", default=None, help="label used in output file names")
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--outdir", default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--perm-n-repeats", type=int, default=10, help="permutation shuffles")
    p.add_argument("--perm-n-eval", type=int, default=None, help="test rows used for permutation importance")
    p.add_argument("--perm-n-jobs", type=int, default=-1, help="permutation jobs (-1 = all cores)")
    p.add_argument("--skip-perm", action="store_true", help="skip permutation importance")
    return p.parse_args()


# write fig to disk and close
def _save_fig(fig, outdir, fname):
    path = os.path.join(outdir, fname)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {path}")


# nearest-bin match of new spectra onto the pca wavelength grid
def _align_spectra_to_pca_grid(spectra, src_wave, tgt_wave, fill_row, tol=0.5):
    if spectra.shape[1] == len(tgt_wave) and len(src_wave) == len(tgt_wave) and np.allclose(src_wave, tgt_wave, atol=tol):
        return spectra

    aligned = np.empty((spectra.shape[0], len(tgt_wave)), dtype=spectra.dtype)
    aligned[:] = fill_row.astype(spectra.dtype)

    j = np.clip(np.searchsorted(tgt_wave, src_wave), 1, len(tgt_wave) - 1)
    dist_right = np.abs(tgt_wave[j] - src_wave)
    dist_left = np.abs(tgt_wave[j - 1] - src_wave)
    nearest = np.where(dist_left < dist_right, j - 1, j)
    matched = np.minimum(dist_left, dist_right) < tol

    src_idx = np.where(matched)[0]
    tgt_idx = nearest[matched]
    aligned[:, tgt_idx] = spectra[:, src_idx]
    return aligned


# build the raw, pca, or latent feature matrix
def load_features(args, outdir, metadata):
    spectra_path = os.path.join(args.reduced_dir, "spectra.npy")
    wave_path = os.path.join(args.reduced_dir, "wavelength_grid.npy")

    if args.use_raw_spectra:
        label = args.feature_label or "RAW"
        spectra = np.load(spectra_path).astype(np.float32)
        if os.path.exists(wave_path):
            feature_names = [f"{w:.1f}A" for w in np.load(wave_path)]
        else:
            feature_names = [f"bin_{j:04d}" for j in range(spectra.shape[1])]
        return spectra, feature_names, label

    if args.latents is not None:
        label = args.feature_label or "VAE"
        features = np.load(args.latents).astype(np.float32)
        feature_names = [f"dim_{j}" for j in range(features.shape[1])]
    else:
        label = args.feature_label or "PCA"
        spectra = np.load(spectra_path).astype(np.float32)
        if args.pca_model is not None:
            pca = joblib.load(args.pca_model)
            if spectra.shape[1] != pca.components_.shape[1]:
                pca_grid_path = args.pca_wavelength_grid or os.path.join(os.path.dirname(os.path.abspath(args.pca_model)), "wavelength_grid.npy")
                src_wave = np.load(wave_path).astype(np.float64)
                tgt_wave = np.load(pca_grid_path).astype(np.float64)
                spectra = _align_spectra_to_pca_grid(spectra, src_wave, tgt_wave, fill_row=pca.mean_)
            features = pca.transform(spectra).astype(np.float32)
            feature_names = [f"PC{i + 1}" for i in range(pca.components_.shape[0])]
        else:
            pca = PCA(n_components=args.n_pca, random_state=args.seed)
            features = pca.fit_transform(spectra).astype(np.float32)
            feature_names = [f"PC{i + 1}" for i in range(args.n_pca)]
            if outdir:
                joblib.dump(pca, os.path.join(outdir, "pca_model_mout.joblib"))

    if args.include_z:
        z_column = metadata["z"].values.astype(np.float32).reshape(-1, 1)
        features = np.column_stack([features, z_column])
        feature_names.append("z")
    return features, feature_names, label


# join spectra to environment rows on targetid
def align_data(metadata, env_df, features):
    index_frame = metadata[["targetid"]].copy()
    index_frame["_i"] = np.arange(len(metadata))
    merged = index_frame.merge(env_df, on="targetid", how="inner")
    rows = merged["_i"].values
    return features[rows], merged.drop(columns=["_i"])


# which target families the env csv holds
def detect_target_type(env_df):
    families = []
    if any(c.startswith("density_k") for c in env_df.columns):
        families.append("density")
    if any(c.startswith("density_ratio_") for c in env_df.columns):
        families.append("ratio")
    if any(c.startswith("log_delta_k") for c in env_df.columns):
        families.append("logdelta")
    return families


# k integer from a density column name
def _density_k_index(col):
    return int(col.replace("density_k", ""))


# k integer from a log_delta column name
def _log_delta_k_index(col):
    return int(col.replace("log_delta_k", ""))


# pick the env columns to fit
def select_target_columns(env_df, target_type):
    if target_type == "density":
        cols = sorted([c for c in env_df.columns if c.startswith("density_k")], key=_density_k_index)
        return cols, [c.replace("density_", "") for c in cols], "log10_density"
    if target_type == "ratio":
        cols = sorted([c for c in env_df.columns if c.startswith("density_ratio_")])
        return cols, [c.replace("density_ratio_", "").replace("_over_", "/") for c in cols], "log10_ratio"
    if target_type == "logdelta":
        cols = sorted([c for c in env_df.columns if c.startswith("log_delta_k")], key=_log_delta_k_index)
        return cols, [c.replace("log_delta_", "") for c in cols], "log_delta"
    raise ValueError(f"unknown target type {target_type}")


# stack target columns into one Y matrix, log10 for density and ratio
def build_target_matrix(env_aligned, target_cols, target_type):
    raw = np.column_stack([env_aligned[c].values.astype(np.float64) for c in target_cols])
    if target_type == "logdelta":
        finite = np.all(np.isfinite(raw), axis=1)
        Y = raw
    else:
        finite = np.all(np.isfinite(raw) & (raw > 0), axis=1)
        Y = np.full_like(raw, np.nan)
        Y[finite] = np.log10(raw[finite])
    return Y[finite], finite


# cosmology label from the csv or its file name
def detect_cosmology(env_df, env_path):
    if "cosmology" in env_df.columns and env_df["cosmology"].nunique() == 1:
        return str(env_df["cosmology"].iloc[0])
    stem = os.path.basename(env_path).rsplit(".", 1)[0]
    if stem.startswith("environment_"):
        stem = stem[len("environment_"):]
    for suffix in ("_density", "_ratios", "_logdelta"):
        if stem.endswith(suffix):
            stem = stem[:-len(suffix)]
            break
    return stem or "unknown"


# one hgbr per target on shared features, plus permutation importance
def train_multiout(X_train, X_test, Y_train, Y_test, seed, perm_n_repeats=10, perm_n_eval=None, perm_n_jobs=-1, skip_perm=False):
    model = MultiOutputRegressor(HistGradientBoostingRegressor(**GBR_PARAMS), n_jobs=-1)
    model.fit(X_train, Y_train)

    Y_pred_train = model.predict(X_train)
    Y_pred_test = model.predict(X_test)
    r2_train = [r2_score(Y_train[:, j], Y_pred_train[:, j]) for j in range(Y_train.shape[1])]
    r2_test = [r2_score(Y_test[:, j], Y_pred_test[:, j]) for j in range(Y_test.shape[1])]

    if skip_perm:
        return model, Y_pred_test, r2_train, r2_test, np.zeros(X_test.shape[1])

    if perm_n_eval is not None and perm_n_eval < len(X_test):
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(X_test), perm_n_eval, replace=False)
        X_perm = X_test[idx]
        Y_perm = Y_test[idx]
    else:
        X_perm = X_test
        Y_perm = Y_test

    perm = permutation_importance(model, X_perm, Y_perm, n_repeats=perm_n_repeats, random_state=seed, n_jobs=perm_n_jobs)
    return model, Y_pred_test, r2_train, r2_test, perm.importances_mean


# predicted vs actual scatter per target
def fig_predicted_vs_actual(Y_test, Y_pred, target_names, cosmo, feature_label, outdir, value_label):
    n = len(target_names)
    ncols = min(4, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4, nrows * 4))
    axes = np.array(axes).flatten()

    for j, name in enumerate(target_names):
        ax = axes[j]
        y_true = Y_test[:, j]
        y_pred = Y_pred[:, j]
        r2 = r2_score(y_true, y_pred)
        limits = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
        ax.scatter(y_true, y_pred, s=2, alpha=0.25, rasterized=True, color="steelblue")
        ax.plot(limits, limits, "r--", lw=0.8)
        ax.set_xlabel(f"Actual {value_label}")
        ax.set_ylabel(f"Predicted {value_label}")
        ax.set_title(f"{cosmo}  {name}   R²={r2:.3f}", fontsize=9)

    for j in range(n, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle(f"Multi-output GBR: {feature_label} → {cosmo}  ({value_label}, test set)", fontsize=11)
    plt.tight_layout()
    _save_fig(fig, outdir, "mout_fig1_predicted_vs_actual.png")


# train and test r2 per target
def fig_r2_by_target(r2_train, r2_test, target_names, cosmo, feature_label, value_label, outdir):
    x = np.arange(len(target_names))
    width = 0.35
    fig, ax = plt.subplots(figsize=(max(6, len(target_names) * 1.0), 4))
    ax.bar(x - width / 2, r2_train, width, label="Train R²", color="steelblue", alpha=0.8)
    ax.bar(x + width / 2, r2_test, width, label="Test R²", color="coral", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(target_names, rotation=30, ha="right")
    ax.set_ylabel("R²")
    ax.set_title(f"Multi-output GBR: {feature_label} → {cosmo} ({value_label})")
    ax.legend()
    ax.axhline(0, color="black", lw=0.5)
    plt.tight_layout()
    _save_fig(fig, outdir, "mout_fig2_r2_by_target.png")


# top permutation importances
def fig_importances(importances, feature_names, feature_label, outdir, top_n=25):
    order = np.argsort(importances)[-top_n:][::-1]
    n_show = min(top_n, len(order))
    fig, ax = plt.subplots(figsize=(7, max(4, n_show * 0.32)))
    ax.barh([feature_names[j] for j in order[:n_show]], importances[order[:n_show]], color="steelblue", alpha=0.8)
    ax.invert_yaxis()
    ax.set_xlabel("Permutation importance (avg over targets and repeats)")
    ax.set_title(f"{feature_label} importances — multi-output GBR (top {n_show})")
    plt.tight_layout()
    _save_fig(fig, outdir, "mout_fig3_feature_importances.png")


# test r2 across k scales
def fig_r2_vs_k_line(r2_test, target_names, cosmo, feature_label, target_type, outdir):
    if target_type not in ("density", "logdelta"):
        return
    k_values = []
    r2_values = []
    for name, r2 in zip(target_names, r2_test):
        if name.startswith("k"):
            k_values.append(int(name.replace("k", "")))
            r2_values.append(r2)
    if len(k_values) < 2:
        return

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(k_values, r2_values, "o-", color="steelblue", lw=1.5, ms=7)
    for k, r2 in zip(k_values, r2_values):
        ax.annotate(f"{r2:.2f}", (k, r2), textcoords="offset points", xytext=(5, 4), fontsize=9)
    ax.set_xlabel("k (neighbor scale)")
    ax.set_ylabel("Test R²")
    ax.set_title(f"{feature_label} → {cosmo}: {target_type} R² vs scale")
    ax.axhline(0, color="black", lw=0.5, ls="--")
    plt.tight_layout()
    _save_fig(fig, outdir, "mout_fig4_r2_vs_scale.png")


# run everything
def main():
    args = parse_args()

    metadata = pd.read_csv(os.path.join(args.reduced_dir, "metadata.csv"))
    env_df = pd.read_csv(args.env_file)
    cosmo_label = detect_cosmology(env_df, args.env_file)

    if args.target_type == "auto":
        target_type = detect_target_type(env_df)[0]
    else:
        target_type = args.target_type
    target_cols, target_names, value_label = select_target_columns(env_df, target_type)

    outdir = args.outdir or os.path.join(args.reduced_dir, f"GBR_mout_{cosmo_label}_{target_type}")
    os.makedirs(outdir, exist_ok=True)

    features, feature_names, feature_label = load_features(args, outdir, metadata)
    X, env_aligned = align_data(metadata, env_df, features)
    Y, finite = build_target_matrix(env_aligned, target_cols, target_type)
    X = X[finite]

    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=args.test_size, random_state=args.seed)

    skip_perm = args.skip_perm or args.use_raw_spectra
    model, Y_pred, r2_train, r2_test, importances = train_multiout(X_train, X_test, Y_train, Y_test, args.seed, perm_n_repeats=args.perm_n_repeats, perm_n_eval=args.perm_n_eval, perm_n_jobs=args.perm_n_jobs, skip_perm=skip_perm)

    model_path = os.path.join(outdir, f"mout_model_{feature_label}_{cosmo_label}_{target_type}.joblib")
    joblib.dump(model, model_path)
    print(f"saved {model_path}")

    summary = pd.DataFrame({"cosmology": cosmo_label, "target": target_names, "r2_train": r2_train, "r2_test": r2_test, "n_train": len(X_train), "n_test": len(X_test), "feature_type": feature_label, "target_type": target_type, "value_label": value_label, "include_z": args.include_z, "env_file": os.path.basename(args.env_file), "pca_model": os.path.basename(args.pca_model) if args.pca_model else ""})
    summary_path = os.path.join(outdir, f"mout_summary_{feature_label}_{cosmo_label}_{target_type}.csv")
    summary.to_csv(summary_path, index=False)
    print(f"saved {summary_path}")
    for name, r2 in zip(target_names, r2_test):
        print(f"{name}  test R² = {r2:.3f}")

    fig_predicted_vs_actual(Y_test, Y_pred, target_names, cosmo_label, feature_label, outdir, value_label)
    fig_r2_by_target(r2_train, r2_test, target_names, cosmo_label, feature_label, value_label, outdir)
    fig_importances(importances, feature_names, feature_label, outdir)
    fig_r2_vs_k_line(r2_test, target_names, cosmo_label, feature_label, target_type, outdir)


if __name__ == "__main__":
    main()
