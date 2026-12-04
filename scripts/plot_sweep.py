"""Plot band structures and DOS for every point of a sweep written by sweep_params.

Usage:
    python scripts/plot_sweep.py [runs/sweep_<timestamp>] [--xlim EMIN EMAX]

With no folder given, the most recent runs/sweep_* folder is used.
For each <name>_bands.csv / <name>_dos.csv in the folder, <name>_bands.png and
<name>_dos.png are written next to it.
"""
import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt

from plot_bands import plot_bands
from plot_dos import plot_dos

REPO = Path(__file__).resolve().parent.parent

# gs_lam0.100_U2.000_J0.500_N3.000_th1.571_ph0.000 -> parameter dict
NAME_RE = re.compile(r"lam(?P<lam>[-\d.]+)_U(?P<U>[-\d.]+)_J(?P<J>[-\d.]+)"
                     r"_N(?P<N>[-\d.]+)_th(?P<th>[-\d.]+)_ph(?P<ph>[-\d.]+)")


def title_for(name):
    m = NAME_RE.search(name)
    if not m:
        return name
    p = {k: float(v) for k, v in m.groupdict().items()}
    return (rf"$\lambda={p['lam']:g}$, $U={p['U']:g}$, $J={p['J']:g}$, $N={p['N']:g}$, "
            rf"$\theta={p['th']:.3g}$, $\phi={p['ph']:.3g}$")


def latest_sweep():
    sweeps = sorted((REPO / "runs").glob("sweep_*"))
    if not sweeps:
        raise SystemExit("No runs/sweep_* folder found; pass the sweep folder explicitly.")
    return sweeps[-1]


def main():
    parser = argparse.ArgumentParser(description="Plot all bands/DOS in a sweep folder")
    parser.add_argument("sweep_dir", type=Path, nargs="?", default=None)
    parser.add_argument("--xlim", type=float, nargs=2, metavar=("EMIN", "EMAX"),
                        help="DOS energy window relative to mu")
    args = parser.parse_args()

    sweep_dir = args.sweep_dir or latest_sweep()
    bands_files = sorted(sweep_dir.glob("*_bands.csv"))
    dos_files = sorted(sweep_dir.glob("*_dos.csv"))
    if not bands_files and not dos_files:
        raise SystemExit(f"No *_bands.csv or *_dos.csv files in {sweep_dir}")

    for f in bands_files:
        fig, out = plot_bands(f, f.with_suffix(".png"), title=title_for(f.stem))
        plt.close(fig)
        print(f"Saved {out}")
    for f in dos_files:
        fig, out = plot_dos(f, f.with_suffix(".png"), args.xlim, title=title_for(f.stem))
        plt.close(fig)
        print(f"Saved {out}")

    print(f"Done: {len(bands_files)} band plots, {len(dos_files)} DOS plots in {sweep_dir}")


if __name__ == "__main__":
    main()
