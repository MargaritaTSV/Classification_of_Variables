"""Regenerate the two-star paper figure directly from the LINEAR archives.
Run from the repository root: python linear_phase.py INPUT_DIRECTORY
No classifier, predictions or cached pickle files are required.
"""
import argparse
import gzip
import hashlib
from pathlib import Path
import tarfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from extract import fast, ExtractFeatures, load_lightcurve, T

IDS = ("4908383", "5862171")
FILES = {
    "LINEARattributesFinalApr2013.dat.gz":
        "a4f71e2b3f7d3a86f5ecc60852c95e8f783e2e58a57a40b4e9ad6474d4612f47",
    "allLINEARfinal_dat.tar.gz":
        "732c7d861c9b24f11b679f744e80f92940c2e654e9307b0a09ba55a7d7823304",
}


def read_examples(folder):
    for filename, expected in FILES.items():
        if hashlib.sha256((folder / filename).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Wrong LINEAR version: {filename}")
    catalog, archive = (folder / f for f in FILES)
    with gzip.open(catalog, "rt") as stream:
        rows = [line.split() for line in stream if not line.startswith("#")]
    meta = {r[13]: (T[int(r[12])], 10.**float(r[6])) for r in rows if r[13] in IDS}
    curves = {}
    with tarfile.open(archive, "r|gz") as stream:
        for member in stream:
            oid = Path(member.name).stem
            if member.isfile() and oid in IDS:
                curves[oid] = load_lightcurve(stream.extractfile(member).read())
    fast()
    for oid in IDS:
        kind, catalog_period = meta[oid]
        t, m, err = curves[oid]
        extractor = ExtractFeatures(t, m, err, n_threads=1)
        extractor.run()
        period = float(extractor.ls_raw_period)
        if not abs(2 * period / catalog_period - 1) < .01:
            raise ValueError(f"{oid} has no half-period peak")
        print(oid, kind, len(t), "P =", period, "2P =", 2 * period, "catalog =", catalog_period)
        yield oid, kind, t, m, period


def plot(folder, out):
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#758494",
                         "xtick.color": "#294152", "ytick.color": "#294152"})
    fig, axes = plt.subplots(2, 2, figsize=(5.5, 4.3), sharey="row", sharex=True,
                             layout="constrained")
    for row, (oid, kind, t, mag, period) in enumerate(read_examples(folder)):
        for col, color in enumerate(("#285482", "#00766b")):
            ax = axes[row, col]
            p = (col + 1) * period
            ax.scatter((t % p) / p, mag, s=6, alpha=.76, linewidths=0, color=color)
            ax.set_xlim(0, 1)
            ax.set_xticks([0, .25, .5, .75, 1], ["0", ".25", ".50", ".75", "1"])
            ax.tick_params(length=2, pad=2)
            ax.grid(axis="y", alpha=.18)
            ax.set_axisbelow(True)
            label = f"{kind}  {oid}    $P$" if col == 0 else "$2P$"
            ax.set_title(f"{label} = {p:.5f} d", loc="left", color=color, fontsize=9)
            if row == 1:
                ax.set_xlabel("Phase")
        axes[row, 0].invert_yaxis()
        axes[row, 0].set_ylabel("Magnitude")
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / ("linear_phase." + ext), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results/figures"))
    args = parser.parse_args()
    plot(args.folder, args.out)
