"""Reproduce the manuscript statistics from the archived per-window records."""

import argparse
from collections import defaultdict
from math import fsum, isclose, isfinite, log10
from pathlib import Path
from statistics import median
import json

import numpy as np
from scipy.stats import linregress

from permeability import Calibration, fit

METHODS = ('base', 'corrected', 'snow', 'ball')
TABLE_HEADER = ('dataset', 'voxel_size_um', 'common_subvolumes', 'voxel_pore_network',
                'proposed_method', 'snow2', 'maximal_ball')


def read_json(path):
    return json.loads(Path(path).read_bytes())


def positive(value):
    return value is not None and isfinite(value) and value > 0


def common(rows, methods=METHODS):
    return [r for r in rows if r['included'] and all(positive(r[k]) for k in ('ref', *methods))]


def correction_rows(rows, dataset):
    group = [r for r in rows if r['dataset'] == dataset]
    return common(group, ('direct', 'scale') if dataset in ('APS', 'SLS') else METHODS)


def metrics(rows, method):
    ratios = [r[method] / r['ref'] for r in rows]
    return fsum(abs(log10(x)) for x in ratios) / len(ratios), sum(0.8 <= x <= 1.25 for x in ratios)


def table1(data):
    lines = ['\t'.join(TABLE_HEADER)]
    for name in data['datasets']:
        group = [r for r in data['rows'] if r['dataset'] == name]
        shared = common(group)
        n = len(shared)
        cells = [f'{error:.4f}, {hits}/{n}' for error, hits in (metrics(shared, k) for k in METHODS)]
        lines.append('\t'.join([name, f"{group[0]['pitch_um']:g}", str(n), *cells]))
    return '\n'.join(lines) + '\n'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit(root):
    """Fit both models, verify saved forecasts and recreate Table 1 and figure statistics."""
    data = root / 'data'
    calibration = read_json(data / 'calibration.json')
    validation = read_json(data / 'validation.json')
    snow2 = read_json(data / 'snow2_calibration.json')
    timing = read_json(data / 'timing.json')
    original, resampled = calibration['original'], calibration['resampled']
    rows = validation['rows']
    ids = {r['id'] for r in original}
    require(len(original) == len(ids) == 94 and len(resampled) == 282 and len(rows) == 633,
            'Unexpected number of archived records.')
    require(len({(r['id'], r['n']) for r in resampled}) == len(resampled) and
            {(r['id'], r['n']) for r in resampled} == {(i, n) for i in ids for n in (21, 28, 32)},
            'The 282 resamples must cover all 94 native subvolumes at all three sizes.')
    require(len({(r['dataset'], r['id']) for r in rows}) == len(rows), 'Duplicate validation record.')
    require(sum(r['included'] for r in rows) == 625, 'Unexpected number of included subvolumes.')
    model = Calibration.load(data / 'calibration.json')
    fitted = fit(calibration)
    for key in ('a', 'b', 'c'):
        require(isclose(getattr(model, key), getattr(fitted, key), rel_tol=1e-11),
                f'NaBr coefficient mismatch: {key}.')

    x, y = np.log10([(r['base'], r['ref']) for r in original]).T
    original_by_id = {r['id']: r for r in original}
    native_snow = {r['id']: r['snow_native'] for r in snow2['rows']}
    require(len(snow2['rows']) == len(native_snow) == 94 and set(native_snow) == ids,
            'SNOW2 training IDs differ from the 94 NaBr calibration IDs.')
    fit_snow = linregress(np.log10([native_snow[r['id']] for r in original]), y)
    require(isclose(fit_snow.intercept, snow2['a'], rel_tol=1e-11) and
            isclose(fit_snow.slope, snow2['b'], rel_tol=1e-11), 'SNOW2 calibration mismatch.')

    for r in rows:
        tag = f"{r['dataset']}/{r['id']}"
        if r['base'] is None:
            require(all(r[k] is None for k in ('direct', 'scale', 'corrected')), f'{tag}: missing base.')
        else:
            for key, expected in model.predict(r['base'], r['pitch_um']).items():
                require(r[key] is not None and isclose(r[key], expected, rel_tol=1e-11), f'{tag}: {key}.')
        raw = r['snow_native']
        expected = 10 ** (snow2['a'] + snow2['b'] * log10(raw)) if positive(raw) else raw
        require((expected is None and r['snow'] is None) or
                (expected is not None and r['snow'] is not None and isclose(r['snow'], expected, rel_tol=1e-11)),
                f'{tag}: SNOW2 value.')

    # Group by the axial start plane, not by individual subvolumes.
    z = np.array([r['origin_zyx'][0] for r in original])
    signed, slopes = [], []
    for start in np.unique(z):
        use = z != start
        fold = linregress(x[use], y[use])
        slopes.append(float(fold.slope))
        signed.extend(fold.intercept + fold.slope * x[~use] - y[~use])
    errors = np.abs(signed)
    held_out = dict(blocks=len(slopes), slope_min=min(slopes), slope_max=max(slopes),
                    mean_absolute_log10_error=float(errors.mean()),
                    hits=int(np.count_nonzero(errors <= np.log10(1.25))), n=len(errors))
    require(held_out['blocks'] == 5 and held_out['hits'] == 93 and
            round(held_out['mean_absolute_log10_error'], 4) == 0.0154, 'Axial hold-out result mismatch.')

    deltas = defaultdict(list)
    for r in resampled:
        d = r['pitch_um']
        before = original_by_id[r['id']]
        coarse = model.predict(r['base'], d)['scale']
        native = model.predict(before['base'], model.pitch_um)['scale']
        deltas[d].append(log10(coarse / r['ref']) - log10(native / before['ref']))
    pairs = []
    for name in validation['datasets']:
        ns = correction_rows(rows, name)
        before, after = ('direct', 'scale') if name in ('APS', 'SLS') else ('scale', 'corrected')
        measures = []
        for key in (before, after):
            err, hits = metrics(ns, key)
            measures.append(dict(method=key, mean_absolute_log10_error=err, hits=hits,
                                 median_ratio=median(r[key] / r['ref'] for r in ns)))
        pairs.append(dict(dataset=name, n=len(ns), before=measures[0], after=measures[1]))
    timings = []
    for row in timing['rows']:
        pred_s, ref_s = median(row['prediction_s']), median(row['reference_s'])
        timings.append(dict(id=row['id'], prediction_median_s=pred_s,
                            reference_median_s=ref_s, ratio=ref_s / pred_s))

    tsv = table1(validation)
    report = dict(n_native=len(original), n_resampled=len(resampled), n_validation=len(rows),
                  n_included=sum(r['included'] for r in rows),
                  calibration=dict(a=fitted.a, b=fitted.b, c=fitted.c, r_squared=float(linregress(x, y).rvalue**2)),
                  snow2_calibration=dict(a=float(fit_snow.intercept), b=float(fit_snow.slope)),
                  axial_holdout=held_out,
                  mean_change_in_signed_log10_error={d: fsum(q) / len(q) for d, q in sorted(deltas.items())},
                  paired_comparisons=pairs, archived_timing=timings)
    return tsv, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('outputs'), help='复算结果输出目录')
    args = parser.parse_args()
    tsv, report = audit(Path(__file__).resolve().parents[1])
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'table1.tsv').write_text(tsv, encoding='utf-8')
    (args.out / 'results.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(f'已复算表 1 和论文统计：{args.out}')


if __name__ == '__main__':
    main()
