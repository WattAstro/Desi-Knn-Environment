import os
import argparse
from itertools import combinations
import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.spatial import cKDTree
from scipy.interpolate import interp1d

COSMOLOGIES = {"lcdm": (-1.0, 0.0), "cpl_w095": (-0.95, 0.0), "cpl_w105": (-1.05, 0.0), "cpl_wa03": (-1.0, 0.3), "cpl_wa03n": (-1.0, -0.3), "cpl_cmb": (-0.90, 0.4)}

H0 = 70.0
OM = 0.3
C_KMS = 2.998e5

DEFAULT_K = [5, 10, 20, 50]


# E(z) for flat FLRW with CPL dark energy
def E_z(z, w0, wa, Om=OM):
    z1 = 1.0 + z
    log_f = 3.0 * (1.0 + w0 + wa) * np.log(z1) - 3.0 * wa * z / z1
    dark_energy = np.exp(np.clip(log_f, -80, 80))
    return np.sqrt(Om * z1**3 + (1.0 - Om) * dark_energy)


# comoving distance chi(z) as a cubic spline
def build_chi_interpolator(w0, wa, z_max, n_points=4000):
    z_grid = np.linspace(0.0, z_max, n_points)
    chi_grid = np.zeros(n_points)
    hubble_distance = C_KMS / H0
    for i in range(1, n_points):
        dz = z_grid[i] - z_grid[i - 1]
        inv_e_lo = 1.0 / E_z(z_grid[i - 1], w0, wa)
        inv_e_hi = 1.0 / E_z(z_grid[i], w0, wa)
        chi_grid[i] = chi_grid[i - 1] + hubble_distance * dz * 0.5 * (inv_e_lo + inv_e_hi)
    return interp1d(z_grid, chi_grid, kind="cubic", bounds_error=False, fill_value=(0.0, chi_grid[-1]))


# (ra, dec, chi) to cartesian xyz
def to_cartesian(ra_deg, dec_deg, chi_mpc):
    ra = np.radians(ra_deg)
    dec = np.radians(dec_deg)
    x = chi_mpc * np.cos(dec) * np.cos(ra)
    y = chi_mpc * np.cos(dec) * np.sin(ra)
    z = chi_mpc * np.sin(dec)
    return np.column_stack([x, y, z])


# k-nn density per galaxy, self excluded
def compute_densities(cart_xyz, k_values):
    tree = cKDTree(cart_xyz)
    distances, _ = tree.query(cart_xyz, k=max(k_values) + 1)
    densities = {}
    for k in k_values:
        d_k = distances[:, k]
        d_k = np.where(d_k == 0, np.nan, d_k)
        volume = (4.0 / 3.0) * np.pi * d_k**3
        densities[k] = k / volume
    return densities


# pull reference galaxies from the fits zcatalog
def load_from_zcatalog(path, z_min, z_max, ra_min, ra_max, dec_min, dec_max, require_main_dark=True):
    with fits.open(path, memmap=True) as hdul:
        cat = hdul["ZCATALOG"].data
        columns = cat.dtype.names
        spectype = np.array(cat["SPECTYPE"]).astype(str)
        zwarn = np.array(cat["ZWARN"])
        z = np.array(cat["Z"])
        ra = np.array(cat["TARGET_RA"])
        dec = np.array(cat["TARGET_DEC"])
        target_id = np.array(cat["TARGETID"])
        survey = np.array(cat["SURVEY"]).astype(str) if "SURVEY" in columns else None
        program = np.array(cat["PROGRAM"]).astype(str) if "PROGRAM" in columns else None
        primary = np.array(cat["ZCAT_PRIMARY"]).astype(bool) if "ZCAT_PRIMARY" in columns else np.ones(len(z), dtype=bool)

    mask = (spectype == "GALAXY") & (zwarn == 0) & primary
    mask &= (ra >= ra_min) & (ra <= ra_max) & (dec >= dec_min) & (dec <= dec_max)
    mask &= (z >= z_min) & (z <= z_max)
    if require_main_dark and survey is not None and program is not None:
        mask &= (survey == "main") & (program == "dark")

    return pd.DataFrame({"targetid": target_id[mask].astype(np.int64), "ra": ra[mask].astype(np.float64), "dec": dec[mask].astype(np.float64), "z": z[mask].astype(np.float64)})


# pick (w0, wa) from a name or flags
def resolve_cosmology(args):
    if args.cosmology == "custom":
        label = f"custom_w0{args.w0:+.3f}_wa{args.wa:+.3f}".replace("+", "p").replace("-", "m")
        return label, float(args.w0), float(args.wa)
    w0, wa = COSMOLOGIES[args.cosmology]
    if args.w0 is not None:
        w0 = float(args.w0)
    if args.wa is not None:
        wa = float(args.wa)
    return args.cosmology, w0, wa


# read flags from cli
def parse_args():
    p = argparse.ArgumentParser(description="kNN density, density ratios, and z-normalized log overdensity")
    p.add_argument("--zcatalog", required=True, help="desi zcatalog fits")
    p.add_argument("--outdir", required=True, help="folder for env csvs")
    p.add_argument("--cosmology", default="lcdm", help=f"named cosmology {list(COSMOLOGIES)} or custom")
    p.add_argument("--w0", type=float, default=None, help="override w0")
    p.add_argument("--wa", type=float, default=None, help="override wa")
    p.add_argument("--k", nargs="+", type=int, default=DEFAULT_K, help=f"neighbor scales (default {DEFAULT_K})")
    p.add_argument("--z-min", type=float, default=0.05)
    p.add_argument("--z-max", type=float, default=1.6)
    p.add_argument("--ra-min", type=float, default=130.0)
    p.add_argument("--ra-max", type=float, default=170.0)
    p.add_argument("--dec-min", type=float, default=-15.0)
    p.add_argument("--dec-max", type=float, default=15.0)
    p.add_argument("--no-survey-cut", action="store_true", help="skip the main/dark survey cut")
    p.add_argument("--z-bins", type=int, default=30, help="z bins for log delta")
    p.add_argument("--skip-density", action="store_true")
    p.add_argument("--skip-ratios", action="store_true")
    p.add_argument("--skip-logdelta", action="store_true")
    return p.parse_args()


# shared columns for every env csv
def base_frame(meta, chi, cosmo_label, w0, wa):
    df = meta[["targetid", "ra", "dec", "z"]].copy()
    df["chi_Mpc"] = chi
    df["cosmology"] = cosmo_label
    df["w0"] = w0
    df["wa"] = wa
    return df


# raw knn densities
def write_density_csv(meta, chi, densities, k_vals, cosmo_label, w0, wa, outpath):
    df = base_frame(meta, chi, cosmo_label, w0, wa)
    for k in k_vals:
        df[f"density_k{k}"] = densities[k].astype(np.float32)
    df.to_csv(outpath, index=False)
    print(f"saved {outpath}")


# knn density ratios for every pair of scales
def write_ratios_csv(meta, chi, densities, k_vals, cosmo_label, w0, wa, outpath):
    df = base_frame(meta, chi, cosmo_label, w0, wa)
    for k_a, k_b in combinations(k_vals, 2):
        df[f"density_ratio_k{k_a}_over_k{k_b}"] = (densities[k_a] / densities[k_b]).astype(np.float32)
    df.to_csv(outpath, index=False)
    print(f"saved {outpath}")


# log density minus its median in each z bin
def write_logdelta_csv(meta, chi, densities, k_vals, z_bins, z_min, cosmo_label, w0, wa, outpath):
    df = base_frame(meta, chi, cosmo_label, w0, wa)
    z = meta["z"].values
    bin_edges = np.linspace(z_min, z.max() + 1e-6, z_bins + 1)
    bin_index = np.clip(np.digitize(z, bin_edges) - 1, 0, z_bins - 1)

    for k in k_vals:
        log_n = np.log10(densities[k])
        log_delta = np.full(len(log_n), np.nan, dtype=np.float32)
        for b in range(z_bins):
            in_bin = bin_index == b
            if in_bin.sum() < 2:
                continue
            bin_median = np.nanmedian(log_n[in_bin])
            if np.isfinite(bin_median):
                log_delta[in_bin] = (log_n[in_bin] - bin_median).astype(np.float32)
        df[f"log_delta_k{k}"] = log_delta
    df.to_csv(outpath, index=False)
    print(f"saved {outpath}")


# run the env density pipeline end to end
def main():
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    cosmo_label, w0, wa = resolve_cosmology(args)
    k_vals = sorted(set(args.k))

    meta = load_from_zcatalog(args.zcatalog, args.z_min, args.z_max, args.ra_min, args.ra_max, args.dec_min, args.dec_max, require_main_dark=not args.no_survey_cut)
    if len(meta) <= max(k_vals):
        raise RuntimeError(f"only {len(meta)} galaxies passed cuts but k_max={max(k_vals)}")

    chi_of_z = build_chi_interpolator(w0, wa, z_max=max(args.z_max, 2.0))
    chi = chi_of_z(meta["z"].values).astype(np.float32)
    xyz = to_cartesian(meta["ra"].values, meta["dec"].values, chi)
    densities = compute_densities(xyz, k_vals)

    if not args.skip_density:
        write_density_csv(meta, chi, densities, k_vals, cosmo_label, w0, wa, os.path.join(args.outdir, f"environment_{cosmo_label}_density.csv"))
    if not args.skip_ratios and len(k_vals) >= 2:
        write_ratios_csv(meta, chi, densities, k_vals, cosmo_label, w0, wa, os.path.join(args.outdir, f"environment_{cosmo_label}_ratios.csv"))
    if not args.skip_logdelta:
        write_logdelta_csv(meta, chi, densities, k_vals, args.z_bins, args.z_min, cosmo_label, w0, wa, os.path.join(args.outdir, f"environment_{cosmo_label}_logdelta.csv"))
    print("done.")


if __name__ == "__main__":
    main()
