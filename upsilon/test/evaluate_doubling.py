"""
Evaluate and tune the P-vs-2P period-doubling decision on real LINEAR data.

Uses ~7010 LINEAR light curves (``allLINEARfinal_dat.tar.gz``) and a
catalog with visual classifications and periods
(``LINEARattributesFinalApr2013.dat``). Neither file is included in the
repository; place both in its root. LCtype legend: 1=RRab, 2=RRc, 4=EA
(Algol EB), 5=EW (contact EB), 6=delta Sct. Types 1, 2, 6 are pulsators whose
period must never be doubled; 4, 5 are eclipsing binaries, the case the
doubling check must catch.

Two decision scenarios are built per star from the catalog period P_true:
  * "atP"    : candidate = P_true        -> correct answer: do NOT double
  * "atHalf" : candidate = P_true / 2    -> correct answer: DO double
               (only for EBs; simulates Lomb-Scargle locking onto half P)

Usage (run from the repo root):
  python -m upsilon.test.evaluate_doubling              # report + tune
  python -m upsilon.test.evaluate_doubling --per-type 150 --seed 0
  python -m upsilon.test.evaluate_doubling --endtoend 40   # real LS pipeline
"""

import argparse
import io
import json
import os
import tarfile
import warnings

import numpy as np

from upsilon.extract_features import period_doubling as pdbl

warnings.filterwarnings('ignore')

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TARBALL = os.path.join(HERE, 'allLINEARfinal_dat.tar.gz')
CATALOG = os.path.join(HERE, 'LINEARattributesFinalApr2013.dat')
DIAG_DIR = os.path.join(HERE, 'diagnostics')

TYPE_LABEL = {1: 'RRab', 2: 'RRc', 4: 'EA', 5: 'EW', 6: 'dSct'}
PULSATORS = (1, 2, 6)
BINARIES = (4, 5)


def check_linear_inputs():
    """Explain which external source data are required for LINEAR evaluation."""
    missing = [p for p in (CATALOG, TARBALL) if not os.path.isfile(p)]
    if missing:
        raise FileNotFoundError(
            'Missing LINEAR files (not bundled with the repository): %s. '
            'Place LINEARattributesFinalApr2013.dat and '
            'allLINEARfinal_dat.tar.gz in the repository root.'
            % ', '.join(missing))


def split_rows_by_star(rows, seed, test_size=0.3):
    """Stratified split by unique star ID, keeping all P/P2 scenarios together.

    Never split scenarios independently: two rows generated from the same
    observed light curve otherwise leak information into the held-out set.
    """
    from sklearn.model_selection import train_test_split

    star_types = {}
    for row in rows:
        oid = row['oid']
        kind = row['lctype']
        if oid in star_types and star_types[oid] != kind:
            raise ValueError('Conflicting classes for star %s' % oid)
        star_types[oid] = kind
    if not star_types:
        raise ValueError('No stars available for a grouped split')

    ids = sorted(star_types)
    kinds = [star_types[oid] for oid in ids]
    train_ids, test_ids = train_test_split(
        ids, test_size=test_size, random_state=seed, stratify=kinds)
    train_ids = set(train_ids)
    train = [row for row in rows if row['oid'] in train_ids]
    test = [row for row in rows if row['oid'] not in train_ids]
    assert not ({row['oid'] for row in train} & {row['oid'] for row in test})
    return train, test


def load_catalog():
    """objID (str) -> (lctype int, P_true float)."""
    cat = {}
    with open(CATALOG) as f:
        for line in f:
            if line.startswith('#'):
                continue
            p = line.split()
            if len(p) < 14:
                continue
            cat[p[13]] = (int(p[12]), 10.0 ** float(p[6]))
    return cat


def load_lightcurve(raw):
    """Parse MJD, mag, err from a LINEAR .dat file; clean bad points."""
    data = np.loadtxt(io.BytesIO(raw))
    if data.ndim != 2 or data.shape[1] < 3:
        return None
    date, mag, err = data[:, 0], data[:, 1], data[:, 2]
    good = (mag < 99.999) & np.isfinite(mag) & np.isfinite(date) & (err > 0)
    return date[good], mag[good], err[good]


def iter_sample(per_type, seed, types=(1, 2, 4, 5, 6), min_points=40):
    """Yield (oid, lctype, P_true, date, mag, err), stratified by type."""
    cat = load_catalog()
    rng = np.random.RandomState(seed)
    tar = tarfile.open(TARBALL)
    members = sorted((m for m in tar.getmembers() if m.isfile()),
                     key=lambda m: m.name)
    # Deterministic shuffle so a given seed always picks the same stars.
    order = rng.permutation(len(members))
    want = {t: per_type for t in types}
    got = {t: 0 for t in types}
    for idx in order:
        if all(got[t] >= want[t] for t in types):
            break
        m = members[idx]
        oid = m.name.replace('.dat', '')
        if oid not in cat:
            continue
        lt, p_true = cat[oid]
        if lt not in want or got[lt] >= want[lt]:
            continue
        lc = load_lightcurve(tar.extractfile(m).read())
        if lc is None or len(lc[0]) < min_points:
            continue
        got[lt] += 1
        yield oid, lt, p_true, lc[0], lc[1], lc[2]


def build_scenarios(per_type, seed):
    """Collect decision features + labels for every scenario in the sample.

    Returns a list of dicts: {oid, lctype, scenario, should_double, feats}.
    """
    rows = []
    for oid, lt, p_true, date, mag, err in iter_sample(per_type, seed):
        # atP: candidate is the true period -> must not double.
        feats = pdbl.decision_features(date, mag, p_true, err=err)
        rows.append(dict(oid=oid, lctype=lt, scenario='atP',
                         should_double=False, feats=feats))
        # atHalf: EB fed half the true period -> must double.
        if lt in BINARIES:
            feats = pdbl.decision_features(date, mag, p_true / 2.0, err=err)
            rows.append(dict(oid=oid, lctype=lt, scenario='atHalf',
                             should_double=True, feats=feats))
    return rows


def _decide(feats, coef, rule):
    if rule == 'bic':
        return feats['bic_2p'] < feats['bic_p']
    return pdbl.tuned_score(feats, coef) > 0.0


def per_type_report(rows, coef, rule, title):
    """Print false-double and EB-recovery rates per type for a decision rule."""
    print('\n== %s ==' % title)
    print('%-6s | n(atP) false-double | n(atHalf) EB-recovery' % 'type')
    print('-' * 56)
    overall_fp = overall_fp_n = overall_rec = overall_rec_n = 0
    for lt in (1, 2, 6, 4, 5):
        atP = [r for r in rows if r['lctype'] == lt and r['scenario'] == 'atP']
        atH = [r for r in rows
               if r['lctype'] == lt and r['scenario'] == 'atHalf']
        fp = sum(_decide(r['feats'], coef, rule) for r in atP)
        rec = sum(_decide(r['feats'], coef, rule) for r in atH)
        fp_s = '%3d/%-3d (%5.1f%%)' % (
            fp, len(atP), 100 * fp / max(len(atP), 1))
        rec_s = '%3d/%-3d (%5.1f%%)' % (
            rec, len(atH), 100 * rec / max(len(atH), 1)) if atH else '   --'
        print('%-6s | %-19s | %s' % (TYPE_LABEL[lt], fp_s, rec_s))
        overall_fp += fp
        overall_fp_n += len(atP)
        overall_rec += rec
        overall_rec_n += len(atH)
    print('-' * 56)
    print('%-6s | %3d/%-3d (%5.1f%%)      | %3d/%-3d (%5.1f%%)' % (
        'ALL', overall_fp, overall_fp_n, 100 * overall_fp / max(overall_fp_n, 1),
        overall_rec, overall_rec_n, 100 * overall_rec / max(overall_rec_n, 1)))
    return dict(false_double=overall_fp, false_double_n=overall_fp_n,
                recovery=overall_rec, recovery_n=overall_rec_n)


def tune(rows, seed, fp_target=0.02):
    """Train a candidate rule on stars disjoint from validation and test.

    The caller supplies ONLY outer training stars. We make an inner, grouped
    train/validation split and calibrate the threshold on validation pulsators
    to cap their false-doubling rate. The outer test set is never used here.

    This returns candidate coefficients; the hard-coded runtime coefficients
    in period_doubling.py are deliberately NOT overwritten.
    """
    from sklearn.linear_model import LogisticRegression

    if not 0 <= fp_target < 1:
        raise ValueError('fp_target must be in [0, 1)')
    inner_train, validation = split_rows_by_star(rows, seed, test_size=0.25)
    names = list(pdbl._TUNED_FEATURES)

    def xy(sample):
        return (np.array([[r['feats'][n] for n in names] for r in sample],
                         dtype=float),
                np.array([int(r['should_double']) for r in sample], dtype=int))

    X_tr, y_tr = xy(inner_train)
    X_val, y_val = xy(validation)
    mu = X_tr.mean(axis=0)
    sd = X_tr.std(axis=0)
    sd[sd == 0] = 1.0

    clf = LogisticRegression(class_weight='balanced', max_iter=5000,
                             C=1.0, random_state=seed)
    clf.fit((X_tr - mu) / sd, y_tr)
    scores_val = clf.decision_function((X_val - mu) / sd)
    pulsator_at_p = np.array([
        r['lctype'] in PULSATORS and r['scenario'] == 'atP'
        for r in validation], dtype=bool)
    neg_scores = np.sort(scores_val[pulsator_at_p])[::-1]
    if not len(neg_scores):
        raise ValueError('No validation pulsators for threshold calibration')
    # The decision is strictly score > threshold; ties remain negative.
    n_allowed = int(np.floor(fp_target * len(neg_scores)))
    threshold = float(neg_scores[n_allowed]) if n_allowed < len(
        neg_scores) else float('-inf')
    fp_val = float(np.mean(scores_val[pulsator_at_p] > threshold))

    # Un-standardize coefficients and absorb threshold into the intercept.
    w_std = clf.coef_[0]
    b_std = float(clf.intercept_[0])
    w = w_std / sd
    b = b_std - float(np.sum(w_std * mu / sd)) - threshold
    coef = {'intercept': b}
    for name, wi in zip(names, w):
        coef[name] = float(wi)

    print('\n== Candidate rule (star-grouped training/validation) ==')
    print('Train: %d stars; validation: %d stars' % (
        len({r['oid'] for r in inner_train}),
        len({r['oid'] for r in validation})))
    print('Validation accuracy: %.3f; pulsator false doubling: %.2f%% '
          '(target <= %.2f%%)' % (
              np.mean((scores_val > threshold) == y_val),
              fp_val * 100, fp_target * 100))
    print('Candidate coefficients (NOT automatically deployed):')
    print('_TUNED_COEF = {')
    print("    'intercept': %.6g," % coef['intercept'])
    for name in names:
        print("    '%s': %.6g," % (name, coef[name]))
    print('}')
    return coef


def run_endtoend(n_per_type, seed, rule='tuned'):
    """Run the full ExtractFeatures pipeline (real Lomb-Scargle) and compare
    the final period to the catalog period, per type."""
    import time
    from upsilon.extract_features.extract_features import ExtractFeatures

    # Force the doubling rule used inside the pipeline (for before/after runs).
    _orig = pdbl.check_period_doubling
    pdbl.check_period_doubling = (
        lambda *a, **k: _orig(*a, **dict(k, rule=rule)))

    print('\n== End-to-end pipeline (real Lomb-Scargle, rule=%s) ==' % rule)
    t0 = time.time()
    stats = {t: dict(n=0, acc=0, raw_acc=0, doubled=0, false_dbl=0)
             for t in (1, 2, 4, 5, 6)}
    for oid, lt, p_true, date, mag, err in iter_sample(n_per_type, seed):
        try:
            ef = ExtractFeatures(date, mag, err, n_threads=1)
            ef.shallow_run()
            ef.get_period_LS(ef.date, ef.mag, ef.n_threads, ef.min_period)
        except Exception as exc:
            print('  skip %s (%s)' % (oid, exc))
            continue
        s = stats[lt]
        s['n'] += 1

        def matches(p):
            return abs(p - p_true) / p_true < 0.01 or \
                   abs(2 * p - p_true) / p_true < 0.01 or \
                   abs(p / 2 - p_true) / p_true < 0.01
        if abs(ef.period - p_true) / p_true < 0.01:
            s['acc'] += 1
        if abs(ef.ls_raw_period - p_true) / p_true < 0.01:
            s['raw_acc'] += 1
        if ef.period_doubled:
            s['doubled'] += 1
            # A double was wrong if the raw LS period already matched P_true.
            if abs(ef.ls_raw_period - p_true) / p_true < 0.01:
                s['false_dbl'] += 1

    print('%-6s | n   | final P == P_true | doubled | bad-double' % 'type')
    print('-' * 60)
    for lt in (1, 2, 6, 4, 5):
        s = stats[lt]
        if s['n'] == 0:
            continue
        print('%-6s | %-3d | %3d (%5.1f%%)      | %3d     | %d'
              % (TYPE_LABEL[lt], s['n'], s['acc'],
                 100 * s['acc'] / s['n'], s['doubled'], s['false_dbl']))
    print('(ran in %.1f s)' % (time.time() - t0))
    pdbl.check_period_doubling = _orig


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--per-type', type=int, default=150)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--endtoend', type=int, default=0,
                    help='run the real LS pipeline on N stars per type')
    ap.add_argument('--e2e-rule', choices=('tuned', 'bic'), default='tuned',
                    help='doubling rule to use in the end-to-end pipeline')
    ap.add_argument('--no-tune', action='store_true')
    ap.add_argument('--compare-classification', action='store_true',
                    help='held-out original vs corrected UPSILoN confusion matrices')
    ap.add_argument('--comparison-csv',
                    default='diagnostics/classification_comparison.csv',
                    help='per-star classification comparison output')

    args = ap.parse_args()

    if args.compare_classification:
        from upsilon.test.compare_classification import run_comparison
        run_comparison(args.per_type, args.seed, args.comparison_csv)
        return
    if args.endtoend:
        check_linear_inputs()
        run_endtoend(args.endtoend, args.seed, rule=args.e2e_rule)
        return

    check_linear_inputs()
    print('Building decision scenarios (%d stars per type, seed %d)...'
          % (args.per_type, args.seed))
    rows = build_scenarios(args.per_type, args.seed)
    print('%d scenarios (%d should-double).'
          % (len(rows), sum(r['should_double'] for r in rows)))
    if args.no_tune:
        per_type_report(rows, pdbl._TUNED_COEF, 'bic', 'Legacy BIC (all scenarios)')
        per_type_report(rows, pdbl._TUNED_COEF, 'tuned',
                        'Shipped coefficients (descriptive; not held out)')
        return

    train_rows, test_rows = split_rows_by_star(rows, seed=args.seed)
    print('Train stars: %d; held-out test stars: %d' % (
        len({r['oid'] for r in train_rows}),
        len({r['oid'] for r in test_rows})))
    coef = tune(train_rows, seed=args.seed + 1)
    base = per_type_report(test_rows, coef, 'bic',
                           'TEST: legacy BIC (unseen stars)')
    tuned = per_type_report(test_rows, coef, 'tuned',
                            'TEST: candidate grouped rule (unseen stars)')
    os.makedirs(DIAG_DIR, exist_ok=True)
    with open(os.path.join(DIAG_DIR, 'doubling_eval.json'), 'w') as f:
        json.dump(dict(per_type=args.per_type, seed=args.seed,
                       split='by_star', train_stars=len({r['oid'] for r in train_rows}),
                       test_stars=len({r['oid'] for r in test_rows}),
                       baseline=base, grouped_tuned=tuned, candidate_coef=coef),
                  f, indent=2)
    print('\nWrote diagnostics/doubling_eval.json')
    print('NOTE: candidate coefficients are not yet deployed to the '
          'default ExtractFeatures runtime.')


if __name__ == '__main__':
    main()
