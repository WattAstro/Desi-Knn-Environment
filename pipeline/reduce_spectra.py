import os
import glob
import argparse
import signal
import numpy as np
import pandas as pd
from astropy.io import fits
from tqdm import tqdm

WAVE_MIN = 3600.0
WAVE_MAX = 9824.0
N_PIXELS = 4096
LOG_GRID = np.exp(np.linspace(np.log(WAVE_MIN), np.log(WAVE_MAX), N_PIXELS))

REST_WAVE_MIN = 1500.0
REST_WAVE_MAX = 7000.0
REST_GRID = np.exp(np.linspace(np.log(REST_WAVE_MIN), np.log(REST_WAVE_MAX), N_PIXELS))

SNR_MIN_DEFAULT = 0
Z_MIN_DEFAULT = 0.05
Z_MAX_DEFAULT = 1.60
NEG_FRAC_MAX = 0.40
BATCH_SIZE = 5000


# build targetid to (z, zwarn, spectype) dict for the downloaded pixels
def build_z_lookup(zcatalog_path, fits_files):
    pixel_ids = set()
    for f in fits_files:
        try:
            pixel_ids.add(int(os.path.basename(f).replace("coadd-main-dark-", "").replace(".fits", "")))
        except ValueError:
            pass
    with fits.open(zcatalog_path, memmap=True) as hdul:
        cat = hdul["ZCATALOG"].data
        keep = np.isin(cat["HEALPIX"], list(pixel_ids))
        target_ids = cat["TARGETID"][keep].copy()
        redshifts = cat["Z"][keep].copy()
        zwarn = cat["ZWARN"][keep].copy()
        spectype = cat["SPECTYPE"][keep].copy()
    z_lookup = {}
    for tid, z, warn, stype in zip(target_ids, redshifts, zwarn, spectype):
        z_lookup[int(tid)] = (float(z), int(warn), str(stype).strip())
    return z_lookup


# median per-pixel snr from flux and ivar
def compute_snr(flux, ivar):
    valid = ivar > 0
    if valid.sum() == 0:
        return 0.0
    return float(np.median(flux[valid] * np.sqrt(ivar[valid])))


# resample one arm onto the observed log grid
def resample_arm(wave_in, flux_in, ivar_in, mask_in, wave_out):
    bad = (ivar_in <= 0) | (mask_in != 0)
    flux_clean = flux_in.copy().astype(np.float64)
    ivar_clean = ivar_in.copy().astype(np.float64)
    flux_clean[bad] = 0.0
    ivar_clean[bad] = 0.0

    in_range = (wave_out >= wave_in[0]) & (wave_out <= wave_in[-1])
    flux_out = np.zeros(len(wave_out), dtype=np.float64)
    ivar_out = np.zeros(len(wave_out), dtype=np.float64)
    if in_range.any():
        flux_out[in_range] = np.interp(wave_out[in_range], wave_in, flux_clean)
        ivar_out[in_range] = np.interp(wave_out[in_range], wave_in, ivar_clean)
        ivar_out[ivar_out < 0] = 0.0
    return flux_out, ivar_out


# inverse-variance coadd of the b r z arms
def merge_arms(wave_out, arms):
    weighted_sum = np.zeros(len(wave_out), dtype=np.float64)
    ivar_sum = np.zeros(len(wave_out), dtype=np.float64)
    for flux_arm, ivar_arm in arms:
        weighted_sum += ivar_arm * flux_arm
        ivar_sum += ivar_arm
    covered = ivar_sum > 0
    flux_merged = np.zeros(len(wave_out), dtype=np.float64)
    flux_merged[covered] = weighted_sum[covered] / ivar_sum[covered]
    return flux_merged, ivar_sum


# shift coadd onto the rest-frame log grid
def to_rest_frame(flux_obs, ivar_obs, z):
    rest_wave = LOG_GRID / (1.0 + z)
    in_range = (REST_GRID >= rest_wave[0]) & (REST_GRID <= rest_wave[-1])
    flux_rest = np.zeros(N_PIXELS, dtype=np.float64)
    ivar_rest = np.zeros(N_PIXELS, dtype=np.float64)
    if in_range.any():
        flux_rest[in_range] = np.interp(REST_GRID[in_range], rest_wave, flux_obs)
        ivar_rest[in_range] = np.interp(REST_GRID[in_range], rest_wave, ivar_obs)
        ivar_rest[ivar_rest < 0] = 0.0
    return flux_rest, ivar_rest


# divide spectrum by its median flux
def median_normalize(flux, ivar):
    valid = ivar > 0
    if valid.sum() == 0:
        return np.zeros(len(flux), dtype=np.float32)
    median_flux = np.median(flux[valid])
    if median_flux <= 0:
        return np.zeros(len(flux), dtype=np.float32)
    flux_norm = flux / median_flux
    flux_norm[~valid] = 0.0
    return flux_norm.astype(np.float32)


# timeout if a fits read hangs
def _timeout_handler(signum, frame):
    raise TimeoutError()


# reduce every galaxy in one coadd file
def process_fits_file(filepath, z_lookup, timeout_sec=60, min_snr=SNR_MIN_DEFAULT, z_min=Z_MIN_DEFAULT, z_max=Z_MAX_DEFAULT):
    results = []
    basename = os.path.basename(filepath)
    try:
        pixel_id = int(basename.replace("coadd-main-dark-", "").replace(".fits", ""))
    except ValueError:
        return results

    if os.path.getsize(filepath) / 1e6 < 1.0:
        return results

    use_timeout = hasattr(signal, "SIGALRM")
    if use_timeout:
        signal.signal(signal.SIGALRM, _timeout_handler)
        signal.alarm(timeout_sec)

    try:
        with fits.open(filepath, memmap=False) as hdul:
            wave_b = hdul["B_WAVELENGTH"].data.astype(np.float64)
            wave_r = hdul["R_WAVELENGTH"].data.astype(np.float64)
            wave_z = hdul["Z_WAVELENGTH"].data.astype(np.float64)
            flux_b_all = hdul["B_FLUX"].data.astype(np.float64)
            flux_r_all = hdul["R_FLUX"].data.astype(np.float64)
            flux_z_all = hdul["Z_FLUX"].data.astype(np.float64)
            ivar_b_all = hdul["B_IVAR"].data.astype(np.float64)
            ivar_r_all = hdul["R_IVAR"].data.astype(np.float64)
            ivar_z_all = hdul["Z_IVAR"].data.astype(np.float64)
            mask_b_all = hdul["B_MASK"].data.astype(np.int32)
            mask_r_all = hdul["R_MASK"].data.astype(np.int32)
            mask_z_all = hdul["Z_MASK"].data.astype(np.int32)
            fibermap = hdul["FIBERMAP"].data
            target_ids = fibermap["TARGETID"].astype(np.int64)
            target_ra = fibermap["TARGET_RA"].astype(np.float64)
            target_dec = fibermap["TARGET_DEC"].astype(np.float64)
            columns = fibermap.dtype.names
            if "COADD_FIBERSTATUS" in columns:
                fiberstatus = fibermap["COADD_FIBERSTATUS"].astype(np.int32)
            elif "FIBERSTATUS" in columns:
                fiberstatus = fibermap["FIBERSTATUS"].astype(np.int32)
            else:
                fiberstatus = np.zeros(len(target_ids), dtype=np.int32)
    except TimeoutError:
        print(f"timeout reading {basename}")
        return results
    except Exception as e:
        print(f"read error at {basename}: {e}")
        return results
    finally:
        if use_timeout:
            signal.alarm(0)

    for i in range(len(target_ids)):
        tid = int(target_ids[i])
        if fiberstatus[i] != 0:
            continue
        if tid not in z_lookup:
            continue
        z, zwarn, spectype = z_lookup[tid]
        if spectype != "GALAXY":
            continue
        if zwarn != 0:
            continue
        if not (z_min <= z <= z_max):
            continue

        flux_b, ivar_b = resample_arm(wave_b, flux_b_all[i], ivar_b_all[i], mask_b_all[i], LOG_GRID)
        flux_r, ivar_r = resample_arm(wave_r, flux_r_all[i], ivar_r_all[i], mask_r_all[i], LOG_GRID)
        flux_z, ivar_z = resample_arm(wave_z, flux_z_all[i], ivar_z_all[i], mask_z_all[i], LOG_GRID)
        flux_merged, ivar_merged = merge_arms(LOG_GRID, [(flux_b, ivar_b), (flux_r, ivar_r), (flux_z, ivar_z)])

        snr = compute_snr(flux_merged, ivar_merged)
        if snr < min_snr:
            continue

        flux_rest, ivar_rest = to_rest_frame(flux_merged, ivar_merged, z)
        valid = ivar_rest > 0
        n_valid = int(valid.sum())
        if n_valid == 0:
            continue
        neg_frac = float((flux_rest[valid] < 0).sum()) / n_valid
        if neg_frac > NEG_FRAC_MAX:
            continue

        spectrum = median_normalize(flux_rest, ivar_rest)
        if not np.any(spectrum != 0):
            continue

        results.append({"spectrum": spectrum, "targetid": tid, "ra": float(target_ra[i]), "dec": float(target_dec[i]), "healpix": pixel_id, "z": z, "zwarn": zwarn, "spectype": spectype, "median_snr": round(snr, 3), "n_valid_pix": n_valid})
    return results


# common valid wavelength window across all spectra
def find_clip_range(spectra, clip_lo_wave=None, clip_hi_wave=None):
    n_spec = spectra.shape[0]
    first_valid = np.zeros(n_spec, dtype=np.int32)
    last_valid = np.full(n_spec, N_PIXELS - 1, dtype=np.int32)
    for i in range(n_spec):
        nonzero = np.flatnonzero(spectra[i])
        if len(nonzero) == 0:
            continue
        first_valid[i] = nonzero[0]
        last_valid[i] = nonzero[-1]
    lo = int(first_valid.max())
    hi = int(last_valid.min())
    if clip_lo_wave is not None:
        lo = max(lo, int(np.searchsorted(REST_GRID, clip_lo_wave)))
    if clip_hi_wave is not None:
        hi = min(hi, int(np.searchsorted(REST_GRID, clip_hi_wave)))
    return lo, hi


# scale each wavelength bin to 0-1 across the sample
def apply_bin_minmax_norm(spectra):
    bin_min = spectra.min(axis=0)
    bin_max = spectra.max(axis=0)
    bin_range = bin_max - bin_min
    degenerate = bin_range <= 0
    bin_range[degenerate] = 1.0
    normed = (spectra - bin_min[np.newaxis, :]) / bin_range[np.newaxis, :]
    normed[:, degenerate] = 0.0
    return normed.astype(np.float32), bin_min.astype(np.float32), bin_max.astype(np.float32)


# read flags from cli
def parse_args():
    p = argparse.ArgumentParser(description="reduce DESI coadds to rest-frame, normalized spectra")
    p.add_argument("--fits-dir", required=True)
    p.add_argument("--zcatalog", required=True)
    p.add_argument("--outdir", required=True)
    p.add_argument("--min-snr", type=float, default=SNR_MIN_DEFAULT)
    p.add_argument("--z-min", type=float, default=Z_MIN_DEFAULT)
    p.add_argument("--z-max", type=float, default=Z_MAX_DEFAULT)
    p.add_argument("--clip-lo", type=float, default=None)
    p.add_argument("--clip-hi", type=float, default=None)
    p.add_argument("--output-pixels", type=int, default=None)
    return p.parse_args()


# run it all
def main():
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    fits_files = sorted([f for f in glob.glob(os.path.join(args.fits_dir, "coadd-main-dark-*.fits")) if not f.endswith(".tmp")])
    z_lookup = build_z_lookup(args.zcatalog, fits_files)

    #----------------------------------------------------
    #resumable chunked reduction
    #----------------------------------------------------

    chunk_dir = os.path.join(args.outdir, "_chunks")
    manifest = os.path.join(chunk_dir, "processed_files.txt")
    meta_manifest = os.path.join(chunk_dir, "metadata_partial.csv")
    os.makedirs(chunk_dir, exist_ok=True)

    if os.path.exists(manifest):
        with open(manifest) as fh:
            processed = set(line.strip() for line in fh if line.strip())
        chunk_paths = sorted(glob.glob(os.path.join(chunk_dir, "chunk_*.npy")))
    else:
        processed = set()
        chunk_paths = []
    chunk_idx = len(chunk_paths)

    if os.path.exists(meta_manifest):
        all_metadata = pd.read_csv(meta_manifest).to_dict("records")
    else:
        all_metadata = []

    pending_spectra = []
    pending_meta = []
    pending_files = []

    for filepath in tqdm(fits_files, unit="pixel"):
        if filepath in processed:
            continue
        records = process_fits_file(filepath, z_lookup, min_snr=args.min_snr, z_min=args.z_min, z_max=args.z_max)
        for record in records:
            pending_spectra.append(record.pop("spectrum"))
            pending_meta.append(record)
        pending_files.append(filepath)

        if len(pending_spectra) >= BATCH_SIZE:
            chunk_path = os.path.join(chunk_dir, f"chunk_{chunk_idx:04d}.npy")
            np.save(chunk_path, np.stack(pending_spectra, axis=0))
            chunk_paths.append(chunk_path)
            all_metadata.extend(pending_meta)
            with open(manifest, "a") as mf:
                for f in pending_files:
                    mf.write(f + "\n")
            pd.DataFrame(all_metadata).to_csv(meta_manifest, index=False)
            pending_spectra = []
            pending_meta = []
            pending_files = []
            chunk_idx += 1

    if pending_spectra:
        chunk_path = os.path.join(chunk_dir, f"chunk_{chunk_idx:04d}.npy")
        np.save(chunk_path, np.stack(pending_spectra, axis=0))
        chunk_paths.append(chunk_path)
        all_metadata.extend(pending_meta)
        with open(manifest, "a") as mf:
            for f in pending_files:
                mf.write(f + "\n")
        pd.DataFrame(all_metadata).to_csv(meta_manifest, index=False)

    if not chunk_paths:
        print("no spectra passed the cuts")
        return

    #----------------------------------------------------
    #stack chunks, clip, normalize, save
    #----------------------------------------------------

    n_total = sum(np.load(p, mmap_mode="r").shape[0] for p in chunk_paths)
    raw_path = os.path.join(args.outdir, "_raw_spectra_temp.npy")
    raw_out = np.lib.format.open_memmap(raw_path, mode="w+", dtype=np.float32, shape=(n_total, N_PIXELS))
    offset = 0
    for p in chunk_paths:
        chunk = np.load(p)
        raw_out[offset:offset + len(chunk)] = chunk
        offset += len(chunk)
    del raw_out

    raw_spectra = np.load(raw_path)
    clip_lo, clip_hi = find_clip_range(raw_spectra, args.clip_lo, args.clip_hi)
    spectra_clipped = raw_spectra[:, clip_lo:clip_hi + 1]
    wave_grid = REST_GRID[clip_lo:clip_hi + 1]
    n_bins = spectra_clipped.shape[1]

    if args.output_pixels is not None and args.output_pixels != n_bins:
        new_grid = np.exp(np.linspace(np.log(wave_grid[0]), np.log(wave_grid[-1]), args.output_pixels))
        resampled = np.zeros((n_total, args.output_pixels), dtype=np.float32)
        for i in range(n_total):
            resampled[i] = np.interp(new_grid, wave_grid, spectra_clipped[i]).astype(np.float32)
        spectra_clipped = resampled
        wave_grid = new_grid.astype(np.float32)
        n_bins = args.output_pixels

    spectra_norm, bin_min, bin_max = apply_bin_minmax_norm(spectra_clipped)

    outputs = {"spectra.npy": spectra_norm, "wavelength_grid.npy": wave_grid.astype(np.float32), "bin_min.npy": bin_min, "bin_max.npy": bin_max}
    for fname, array in outputs.items():
        path = os.path.join(args.outdir, fname)
        np.save(path, array)
        print(f"saved {path}")
    meta_path = os.path.join(args.outdir, "metadata.csv")
    pd.DataFrame(all_metadata).to_csv(meta_path, index=False)
    print(f"saved {meta_path}")

    del raw_spectra
    os.remove(raw_path)
    for p in chunk_paths:
        os.remove(p)
    for f in [manifest, meta_manifest]:
        if os.path.exists(f):
            os.remove(f)
    try:
        os.rmdir(chunk_dir)
    except OSError:
        pass

    print(f"done. {spectra_norm.shape[0]} spectra, {n_bins} bins")


if __name__ == "__main__":
    main()
