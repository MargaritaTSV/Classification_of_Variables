"""Held-out LINEAR experiment: original UPSILoN vs period-corrected variants.

Usage from the repository root (requires the original LINEAR catalog and tarball)::

    python -m upsilon.test.evaluate_doubling --compare-classification --per-type 150

The candidate doubling rule is calibrated on TRAIN/VALIDATION stars and tested
on disjoint TEST stars. All variants classify exactly the same TEST stars with
the unchanged, original UPSILoN Random Forest. The 'shipped' score is reported
for reference only: its prior training IDs are not tracked and it is NOT an
independent held-out evaluation of the shipped coefficients.
"""

import csv
import os
import warnings

import numpy as np
from scipy.optimize import leastsq

TRUE_CLASS = {1: 'RRL', 2: 'RRL', 4: 'EB', 5: 'EB', 6: 'DSCT'}
PREDICTED_COLUMNS = ('RRL', 'EB', 'DSCT', 'OTHER')


def _superclass(label):
    """Normalize UPSILoN subclass labels such as 'EB_EC' to 'EB'."""
    value = str(label).split('_')[0]
    return value if value in ('RRL', 'EB', 'DSCT') else 'OTHER'


def _features_for_period(extractor, period, fold_period):
    """Rebuild exactly the original order-3 Fourier and phase features.

    The original package fits Fourier terms at LS P, but folds phase features
    at 2*LS P. The fork uses the chosen P for both. Rebuilding these features
    without rerunning LS isolates that difference on identical observations.
    """
    phase = (extractor.date % period) / period
    pars, _ = leastsq(extractor.residuals, np.ones(7),
                      args=(phase, extractor.mag, 3))
    amplitude = float(np.hypot(pars[1], pars[2]))
    with np.errstate(divide='ignore', invalid='ignore'):
        fphase = np.arctan(-pars[1] / pars[2])
        fourier_features = {
            'amplitude': amplitude,
            'r21': float(np.hypot(pars[3], pars[4]) / amplitude),
            'r31': float(np.hypot(pars[5], pars[6]) / amplitude),
            'phi21': float(np.arctan(-pars[3] / pars[4]) - 2. * fphase),
            'phi31': float(np.arctan(-pars[5] / pars[6]) - 3. * fphase),
        }

    phase_date = extractor.date % fold_period
    index = np.argsort(phase_date)
    folded_date = phase_date[index]
    folded_mag = extractor.mag[index]
    slopes = extractor.slope_percentile(folded_date, folded_mag)
    phase_features = {
        'phase_eta': float(extractor.get_eta(folded_mag, extractor.weighted_std)),
        'phase_cusum': float(extractor.get_cusum(folded_mag)),
        'slope_per10': float(slopes[0]),
        'slope_per90': float(slopes[1]),
    }
    features = extractor.get_features_all().copy()
    features['period'] = float(period)
    features.update(fourier_features)
    features.update(phase_features)
    return features


def _summarize(records, title):
    """Print per-superclass confusion and the main EB -> DSCT error."""
    n = len(records)
    if n == 0:
        print('%s: no evaluated stars' % title)
        return
    print('\n== %s (n=%d) ==' % (title, n))
    print('             predicted: RRL   EB   DSCT   OTHER')
    for true in ('RRL', 'EB', 'DSCT'):
        print('true %-6s     %s' % (true, '  '.join('%4d' % sum(
            r['true_superclass'] == true and r['pred_superclass'] == predicted
            for r in records) for predicted in PREDICTED_COLUMNS)))

    eb = [r for r in records if r['true_superclass'] == 'EB']
    n_error = sum(r['pred_superclass'] == 'DSCT' for r in eb)
    pred_dsct = [r for r in records if r['pred_superclass'] == 'DSCT']
    true_dsct = [r for r in records if r['true_superclass'] == 'DSCT']
    tp = sum(r['true_superclass'] == 'DSCT' for r in pred_dsct)
    precision = tp / float(len(pred_dsct)) if pred_dsct else 0.
    recall = tp / float(len(true_dsct)) if true_dsct else 0.
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.
    period_correct = sum(r['period_correct'] for r in records)
    print('EB -> DSCT: %d / %d; DSCT precision=%.3f recall=%.3f F1=%.3f'
          % (n_error, len(eb), precision, recall, f1))
    print('Catalog periods recovered: %d / %d' % (period_correct, n))
    for kind in ('EA', 'EW'):
        subset = [r for r in eb if r['type'] == kind]
        if subset:
            print('  %s -> DSCT: %d / %d' % (
                kind, sum(r['pred_superclass'] == 'DSCT' for r in subset),
                len(subset)))


def run_comparison(per_type=150, seed=0,
                   output='diagnostics/classification_comparison.csv'):
    """Fit a group-held-out doubling rule, then compare four pipelines.

    Period features are recomputed from one real LS run per test object:
      original: raw LS P, phase features folded on 2*raw P (upstream behavior)
      raw_Pfold: raw LS P, phase features folded on raw P (control)
      bic: BIC candidate (P vs 2P), phase features folded on selected period
      grouped_tuned: new group-held-out tuned rule, folded on selected period
      shipped_tuned: existing fork rule, exploratory only (possible overlap)
    """
    import upsilon
    from upsilon.test import evaluate_doubling as ev
    from upsilon.extract_features import period_doubling as pdbl
    from upsilon.extract_features.extract_features import ExtractFeatures
    from upsilon.predict.predict import predict

    ev.check_linear_inputs()
    print('Building P vs 2P scenarios and splitting by star ID...')
    rows = ev.build_scenarios(per_type, seed)
    train, test = ev.split_rows_by_star(rows, seed)
    coef = ev.tune(train, seed + 1)
    test_ids = {row['oid'] for row in test}
    print('Training stars: %d; held-out test stars: %d' %
          (len({r['oid'] for r in train}), len(test_ids)))
    print('Loading the original, unchanged UPSILoN Random Forest...')
    rf_model = upsilon.load_rf_model()

    modes = ('original', 'raw_Pfold', 'bic', 'grouped_tuned', 'shipped_tuned')
    results = {m: [] for m in modes}
    skipped = 0
    for oid, star_type, p_catalog, date, mag, err in ev.iter_sample(per_type, seed):
        if oid not in test_ids:
            continue
        try:
            extractor = ExtractFeatures(date, mag, err, n_threads=1)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                extractor.run()
            raw = float(extractor.ls_raw_period)
            # Score new coefficients on the actual LS peak, not the simulated
            # catalog P or P/2 scenarios used to train the decision model.
            feats = pdbl.decision_features(date, mag, raw, err=extractor.err)
            p_bic = 2. * raw if feats['bic_2p'] < feats['bic_p'] else raw
            p_grouped = 2. * raw if pdbl.tuned_score(feats, coef) > 0 else raw
            p_shipped = float(extractor.period)
            variants = {
                'original': (raw, 2. * raw),
                'raw_Pfold': (raw, raw),
                'bic': (p_bic, p_bic),
                'grouped_tuned': (p_grouped, p_grouped),
                'shipped_tuned': (p_shipped, p_shipped),
            }
            per_star = {}
            for mode, (period, fold_period) in variants.items():
                features = _features_for_period(extractor, period, fold_period)
                label, probability, flag = predict(rf_model, features)
                per_star[mode] = {
                    'star_id': oid, 'type': ev.TYPE_LABEL[star_type],
                    'true_superclass': TRUE_CLASS[star_type],
                    'mode': mode, 'catalog_period': float(p_catalog),
                    'raw_ls_period': raw, 'final_period': float(period),
                    'period_correct': int(abs(period / p_catalog - 1) < 0.01),
                    'predicted_label': str(label),
                    'pred_superclass': _superclass(label),
                    'probability': float(probability), 'flag': int(flag),
                }
        except Exception as exc:
            skipped += 1
            print('WARNING: skipping %s in ALL modes: %s' % (oid, exc))
            continue
        for mode in modes:
            results[mode].append(per_star[mode])

    n = len(results['original'])
    if not n:
        raise RuntimeError('No LINEAR objects were successfully classified.')
    print('\nCompared %d identical held-out stars; skipped %d.' % (n, skipped))
    for mode in modes:
        _summarize(results[mode], mode)

    out_dir = os.path.dirname(os.path.abspath(output))
    os.makedirs(out_dir, exist_ok=True)
    with open(output, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(results['original'][0]))
        writer.writeheader()
        for mode in modes:
            writer.writerows(results[mode])
    print('\nPer-star results: %s' % output)
    print('NOTE: Only grouped_tuned uses a newly calibrated rule with disjoint '
          'train/test star IDs. shipped_tuned may overlap its historical '
          'tuning sample and must not be presented as an independent test.')
    print('original vs raw_Pfold isolates changed phase features; '
          'raw_Pfold vs corrected modes isolates the period decision.')
    return results
