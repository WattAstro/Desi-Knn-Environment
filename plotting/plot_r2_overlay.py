import os
import re
import sys
import argparse
import pandas as pd
import matplotlib.pyplot as plt

K_PATTERN = re.compile(r"^\s*k\s*=?\s*(\d+)\s*$", re.IGNORECASE)


# k integer from a target name, none for ratios
def parse_k(target):
    if "/" in str(target):
        return None
    match = K_PATTERN.match(str(target))
    if match:
        return int(match.group(1))
    try:
        return int(target)
    except (TypeError, ValueError):
        return None


# one gbr_multiout summary csv with a k column
def load_run(csv_path):
    df = pd.read_csv(csv_path)
    df["k"] = df["target"].apply(parse_k)
    df = df.dropna(subset=["k"]).sort_values("k")
    df["k"] = df["k"].astype(int)
    return df


# read flags from cli
def parse_args():
    p = argparse.ArgumentParser(description="overlay test R²(k) curves from several gbr_multiout summary csvs")
    p.add_argument("--run", action="append", required=True, metavar="CSV:LABEL", help="summary csv and legend label, repeatable")
    p.add_argument("--outpath", default="r2_overlay.png")
    p.add_argument("--title", default=None)
    p.add_argument("--train", action="store_true", help="also draw train R²")
    p.add_argument("--logx", action="store_true", help="log k axis")
    p.add_argument("--ymin", type=float, default=None)
    p.add_argument("--ymax", type=float, default=None)
    p.add_argument("--dpi", type=int, default=150)
    return p.parse_args()


# draw R² vs k for each run
def main():
    args = parse_args()

    runs = []
    for spec in args.run:
        if ":" not in spec:
            sys.exit(f"--run needs CSV:LABEL, got {spec!r}")
        path, label = spec.rsplit(":", 1)
        if not os.path.exists(path):
            sys.exit(f"csv not found: {path}")
        df = load_run(path)
        if not df.empty:
            runs.append((label, df))
    if not runs:
        sys.exit("no runs to plot")

    fig, ax = plt.subplots(figsize=(7.0, 5.0))
    cmap = plt.get_cmap("tab10")
    for i, (label, df) in enumerate(runs):
        ax.plot(df["k"], df["r2_test"], "o-", color=cmap(i), lw=2.0, ms=7, label=f"{label} (test)")
        if args.train and "r2_train" in df.columns:
            ax.plot(df["k"], df["r2_train"], "s--", color=cmap(i), lw=1.2, ms=5, alpha=0.5, label=f"{label} (train)")

    ax.axhline(0, color="black", lw=0.6, ls="--", alpha=0.7)
    ax.set_xlabel("Neighbor scale $k$")
    ax.set_ylabel(r"$R^{2}$")
    if args.logx:
        ax.set_xscale("log")
    if args.ymin is not None or args.ymax is not None:
        ax.set_ylim(args.ymin, args.ymax)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=9, loc="best", framealpha=0.95)
    if args.title:
        ax.set_title(args.title)

    os.makedirs(os.path.dirname(os.path.abspath(args.outpath)), exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.outpath, dpi=args.dpi, bbox_inches="tight")
    print(f"saved {args.outpath}")


if __name__ == "__main__":
    main()
