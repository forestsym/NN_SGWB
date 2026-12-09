"""Check injected truth against saved 1D posterior credible intervals."""
from pathlib import Path
import csv
import json
import numpy as np

# 直接修改这里；None 自动寻找唯一一个三组后验均已保存的种群。
HERE = Path(__file__).resolve().parent
RUN_ROOT = HERE / 'runs' / 'multi_event_isolated'
POPULATION_DIR = None  # 例如 RUN_ROOT / 'pop00002'
PARAMETERS = ['chirp_mass', 'mass_ratio', 'luminosity_distance',
              'theta_jn', 'ra', 'dec', 'psi', 'phase', 'geocent_time']
CASES = ('original', 'manual', 'model')
PERIODS = {'ra': 2*np.pi, 'psi': np.pi, 'phase': 2*np.pi}


def evaluate(samples, truth):
    """Equal-tail intervals on the saved coordinate, matching 1D quantiles."""
    values = np.asarray(samples, dtype=float)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError('Need at least two finite posterior samples per parameter')
    if not np.isfinite(truth):
        raise ValueError('Injection truth must be finite')
    lo95, lo68, median, hi68, hi95 = map(float, np.quantile(values, [.025, .16, .5, .84, .975]))
    return dict(truth=float(truth), median=median, lower_68=lo68, upper_68=hi68,
                in_68=bool(lo68 <= truth <= hi68), lower_95=lo95, upper_95=hi95,
                in_95=bool(lo95 <= truth <= hi95), sample_count=len(values))


def find_population():
    if POPULATION_DIR is not None:
        path = Path(POPULATION_DIR)
        return path if path.is_absolute() else HERE / path
    folders = [p for p in RUN_ROOT.glob('pop*')
               if (p / 'isolated_event/event_metadata.json').is_file()
               and all((p / 'isolated_event/bilby_pe' / c / 'posterior_samples.csv').is_file()
                       for c in CASES)]
    if len(folders) != 1:
        raise ValueError(f'Found {len(folders)} completed populations; set POPULATION_DIR at the top of this script')
    return folders[0]


def check(folder):
    folder = Path(folder).resolve()
    root = folder / 'isolated_event/bilby_pe'
    meta = json.loads((folder / 'isolated_event/event_metadata.json').read_text(encoding='utf-8'))
    truth = dict(meta['injection_parameters'])
    m1, m2 = float(truth['mass_1']), float(truth['mass_2'])
    truth.update(chirp_mass=(m1*m2)**.6/(m1+m2)**.2, mass_ratio=m2/m1)
    rows, flags = [], {}
    for case in CASES:
        path = root / case / 'posterior_samples.csv'
        with path.open(newline='', encoding='utf-8-sig') as handle:
            reader = csv.DictReader(handle)
            missing = set(PARAMETERS) - set(reader.fieldnames or [])
            if missing:
                raise ValueError(f'{path}: missing posterior columns {sorted(missing)}')
            columns = {p: [] for p in PARAMETERS}
            for sample in reader:
                for p in PARAMETERS:
                    columns[p].append(float(sample[p]))
        for p in PARAMETERS:
            row = dict(case=case, parameter=p, **evaluate(columns[p], float(truth[p])))
            row['periodic_boundary_warning'] = bool(
                p in PERIODS and np.ptp(columns[p]) > .8 * PERIODS[p])
            rows.append(row)
            flags[case, p] = row
    lines = ['Injected truth within 1D equal-tailed credible intervals',
             '68%: [q16, q84]; 95%: [q2.5, q97.5]; inclusive endpoints.',
             f'Population: {folder}', '',
             'parameter                 original 68/95    manual 68/95      model 68/95']
    for p in PARAMETERS:
        cells = []
        for case in CASES:
            row = flags[case, p]
            cells.append(f'{"YES" if row["in_68"] else "NO"}/{"YES" if row["in_95"] else "NO"}')
        lines.append(f'{p:<25} {cells[0]:<17} {cells[1]:<17} {cells[2]}')
    lines += ['', 'Periodic angles use their saved coordinate, as in the corner axes.',
              'Rows marked periodic_boundary_warning in CSV/JSON may straddle the 0/period boundary;',
              'their equal-tail interval is not a shortest circular credible arc.',
              'These are per-parameter 1D checks, not 2D corner contours or a population coverage test.',
              'PSD changes used for SNR do not change these already-sampled PE posteriors.']
    text = '\n'.join(lines) + '\n'
    with (root / 'credible_interval_checks.csv').open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (root / 'credible_interval_checks.json').write_text(json.dumps(dict(
        interval_method='1D equal-tailed, saved parameter coordinate',
        population=str(folder), results=rows), indent=2, allow_nan=False), encoding='utf-8')
    (root / 'credible_interval_checks.txt').write_text(text, encoding='utf-8')
    print(text, end='')
    print(f'Saved: {root / "credible_interval_checks.csv"}')
    return rows


if __name__ == '__main__':
    check(find_population())
