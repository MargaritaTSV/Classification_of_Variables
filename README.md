# Half-period errors in eclipsing binaries and variable-star classification with UPSILoN

Code, tables and figures for the paper *Half-Period Errors in Eclipsing Binaries and Variable-Star Classification with UPSILoN* (D. Borodin, D. Dudchenko, M. Rebrikova, L. Golovatsky, M. Tsvetkova).

This repository is a fork of [UPSILoN](https://github.com/dwkim78/upsilon) by Dae-Won Kim. UPSILoN classifies periodic variable stars from light-curve features with a Random Forest. Please cite the original work if you use it: Kim & Bailer-Jones 2016, A&A 587, A18, [doi:10.1051/0004-6361/201527188](https://doi.org/10.1051/0004-6361/201527188), [arXiv:1512.01611](https://arxiv.org/abs/1512.01611). The original README is kept in [README_upsilon.md](README_upsilon.md).

## The problem

UPSILoN takes the period from a Lomb–Scargle (LS) periodogram. For an eclipsing binary (EB) whose two eclipses have similar depth, LS usually returns **half** the true period. This corrupts the period-dependent features, and in the original package 141 of 2,151 LINEAR eclipsing binaries (6.56%) were classified as δ Scuti (all of them EW systems).

## What the paper does

We compare rules for choosing between `P` and `2P`, keeping the Random Forest unchanged. Rules are fitted and tested with five-fold cross-validation grouped by star, on 5,204 LINEAR stars.

- A linear rule on ΔBIC, odd-harmonic fraction at `2P` and shape features raises the share of correct periods from 51.5% to 68.9%, but still leaves 139 EBs classified as δ Scuti.
- A gradient-boosting rule with a weighted Fourier fit raises the share of correct periods to 86.2% and leaves 27 EBs among δ Scuti candidates. The δ Scuti F1 score rises from 0.43 to 0.72.
- Overall accuracy does not change (86.34% vs 86.38%): most of the former "δ Scuti" binaries are reassigned to RR Lyrae instead. A better period alone is not enough. Retraining the classifier on the corrected features is the next step to test.
- A reference that needs no new training, doubling the period of every star that UPSILoN itself classifies as a binary, already gives 82.9% correct periods. It does not change the classes, so it cannot reduce the δ Scuti contamination.

### Results on 5,204 LINEAR stars

The method names are the same as in the paper.

Share of correct periods, %:

| Method | RR ab | RR c | EA | EW | DSCT | All |
|---|---:|---:|---:|---:|---:|---:|
| UPSILoN (original package) | 86.35 | 91.05 | 2.41 | 0.22 | 84.29 | 51.52 |
| Post-hoc doubling (after classification) | 85.18 | 83.58 | 64.95 | 82.80 | 82.86 | 82.94 |
| BIC only | 75.16 | 87.18 | 43.30 | 27.63 | 84.29 | 58.24 |
| Linear-fixed (linear rule, fixed coefficients) | 83.53 | 89.59 | 48.45 | 25.27 | 81.43 | 61.59 |
| Linear-CV (linear rule, cross-validated) | 85.90 | 82.51 | 47.77 | 45.65 | 84.29 | 68.87 |
| Boost-full, Boost-hybrid, Boost-gated (boosting rule) | 86.35 | 90.39 | 62.20 | 88.01 | 84.29 | 86.15 |

False doubling among periods that were already correct, %:

| Method | RR ab | RR c | EA | EW | DSCT | All |
|---|---:|---:|---:|---:|---:|---:|
| Post-hoc doubling (after classification) | 1.35 | 8.21 | 85.71 | 75.00 | 1.69 | 3.43 |
| BIC only | 13.01 | 4.25 | 28.57 | 25.00 | 0.00 | 10.56 |
| Linear-fixed | 3.27 | 1.61 | 14.29 | 0.00 | 3.39 | 2.87 |
| Linear-CV | 0.52 | 9.38 | 42.86 | 25.00 | 0.00 | 2.91 |
| Boost-full, Boost-hybrid, Boost-gated | 0.00 | 0.73 | 42.86 | 75.00 | 0.00 | 0.41 |

The pulsator false-doubling rate of the boosting rule is very low (5 of 2,670 correct pulsator periods). Among eclipsing binaries, however, it also doubled 6 of the 11 periods that were already correct (3 of 7 EA, 3 of 4 EW). That group is small, so the estimate is imprecise.

EA are Algol-type binaries. EW is the combined catalog type of β Lyrae and W UMa binaries. DSCT are δ Scuti and SX Phoenicis stars.

The full tables are in [`results/report.md`](results/report.md) (in Russian, with an English note at the top), `results/latex/` and the CSV files in `results/`.

## What is in the installable package and what is not

The `upsilon/` package in this repository contains **only the linear rule** (`upsilon/extract_features/period_doubling.py`, the Linear-fixed row above) with fixed coefficients. It runs automatically inside `ExtractFeatures`, so the returned `period` may already be doubled, and the public API is unchanged. The uncorrected period is kept in `ls_raw_period`.

**This default rule is not recommended for classification with the original forest.** On LINEAR it raised the share of correct periods from 51.52% to 61.59%, but it lowered classification accuracy from 86.34% to 84.93% and left 143 binaries among the δ Scuti stars instead of 141.

The **boosting rules** (Boost-full, Boost-hybrid, Boost-gated) and all cross-validation experiments exist only as research scripts in this repository. They are not part of the installed package.

## Install this fork

The commands in [README_upsilon.md](README_upsilon.md) (`pip install upsilon`) install the original package, without the fix. To get this fork (it installs under the same package name, `upsilon`, and replaces the original, so use a separate environment):

```bash
git clone https://github.com/MargaritaTSV/Classification_of_Variables
cd Classification_of_Variables
pip install -r requirements-science.txt
pip install .
```

`setup.py` does not list every dependency (for example `matplotlib`, which the demo needs), so install `requirements-science.txt` first. With those versions installed, the demo runs (a synthetic eclipsing binary is doubled, a real Cepheid is not):

```bash
python -m upsilon.test.period_doubling_demo
```

**Known limitation.** Feature extraction and the period correction work. The bundled Random Forest does not load through the package: `upsilon.load_rf_model()` (and therefore `upsilon.test_predict()`) fails on current scikit-learn, with a `TypeError` on 1.10.0 and a `ValueError` (incompatible node array dtype) on the pinned 1.6.1, because the model file was pickled with an older scikit-learn. The study reads the forest through `forest.py` instead (see [`SCIENCE.md`](SCIENCE.md)). Classifying new light curves with the installed package is therefore not supported here.

## Reproduce the study

Step-by-step instructions are in [`SCIENCE.md`](SCIENCE.md) (in English and Russian). In short:

1. Create an environment and install the pinned versions: `pip install -r requirements-science.txt`. The study was run on CPython 3.13.2 on Windows. A second full run on Linux with CPython 3.13.18 and the same package versions reproduced all accuracy, period and error counts.
2. Download the LINEAR data separately (they are not included in this repository): [`allLINEARfinal_dat.tar.gz`](https://github.com/astroML/astroML-data/raw/main/datasets/allLINEARfinal_dat.tar.gz) and [`LINEARattributesFinalApr2013.dat.gz`](https://github.com/astroML/astroML-data/raw/main/datasets/LINEARattributesFinalApr2013.dat.gz). File hashes are checked before the run.
3. Run `python run_science.py <data directory> <number of LS processes>`. The last stage, `followup.py`, writes the reference and sensitivity checks.

The full run takes a long time and a lot of memory. If memory runs out, reduce the number of processes to 2. The period-correction module can be reused on its own light curves for feature extraction, but see the known limitation above for classification.

## Citation

This work is built on UPSILoN. If you use it, please cite the original article:

> Kim, D.-W. & Bailer-Jones, C. A. L. 2016, *A package for the automated classification of periodic variable stars*, Astronomy & Astrophysics, 587, A18. [doi:10.1051/0004-6361/201527188](https://doi.org/10.1051/0004-6361/201527188), [arXiv:1512.01611](https://arxiv.org/abs/1512.01611)

```bibtex
@article{kim2016upsilon,
  author  = {Kim, Dae-Won and Bailer-Jones, Coryn A. L.},
  title   = {A package for the automated classification of periodic variable stars},
  journal = {Astronomy \& Astrophysics},
  volume  = {587},
  pages   = {A18},
  year    = {2016},
  doi     = {10.1051/0004-6361/201527188}
}
```

Please also cite the paper describing this fork (see the top of this README). The original package is at https://github.com/dwkim78/upsilon; contact for it: Dae-Won Kim, dwkim78 at gmail.com.
