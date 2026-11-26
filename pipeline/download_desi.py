import os
import time
import argparse
import requests
import numpy as np
from tqdm import tqdm

BASE = "https://data.desi.lbl.gov/public/dr1/spectro/redux/iron/healpix/main/dark/"


# read flags from cli
def parse_args():
    p = argparse.ArgumentParser(description="download DESI DR1 main/dark healpix coadds")
    p.add_argument("--pixel-list", default="data/pixels_ra150_dec0.txt", help="healpix pixel ids, one per line")
    p.add_argument("--outdir", default="desi_spectra_ra150", help="folder for coadd fits")
    p.add_argument("--n", type=int, default=500, help="first n pixels from the list")
    return p.parse_args()


# fetch one coadd with retries, return ok / missing / failed
def download_pixel(session, pix, outpath):
    group = pix // 100
    url = f"{BASE}{group}/{pix}/coadd-main-dark-{pix}.fits"
    for attempt in range(3):
        try:
            r = session.get(url, stream=True, timeout=120)
            if r.status_code == 404:
                return "missing"
            if r.status_code != 200:
                time.sleep(5)
                continue
            tmp = outpath + ".tmp"
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(chunk_size=65536):
                    if chunk:
                        f.write(chunk)
            os.rename(tmp, outpath)
            return "ok"
        except Exception:
            time.sleep(10)
    return "failed"


# run it all
def main():
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    pixels = np.loadtxt(args.pixel_list, dtype=int).tolist()[:args.n]

    counts = {"ok": 0, "skipped": 0, "missing": 0, "failed": 0}
    failed_pixels = []
    session = requests.Session()

    for pix in tqdm(pixels, unit="pixel"):
        outpath = os.path.join(args.outdir, f"coadd-main-dark-{pix}.fits")
        if os.path.exists(outpath) and os.path.getsize(outpath) > 0:
            counts["skipped"] += 1
            continue
        status = download_pixel(session, pix, outpath)
        counts[status] += 1
        if status == "failed":
            failed_pixels.append(pix)

    print(f"done. ok={counts['ok']} skipped={counts['skipped']} missing={counts['missing']} failed={counts['failed']}")

    downloaded = sorted([int(f.replace("coadd-main-dark-", "").replace(".fits", "")) for f in os.listdir(args.outdir) if f.endswith(".fits")])
    np.savetxt(os.path.join(args.outdir, "pixels_downloaded.txt"), downloaded, fmt="%d")

    if failed_pixels:
        np.savetxt(os.path.join(args.outdir, "pixels_failed.txt"), failed_pixels, fmt="%d")
        print(f"failed pixel list saved to {args.outdir}/pixels_failed.txt")


if __name__ == "__main__":
    main()
