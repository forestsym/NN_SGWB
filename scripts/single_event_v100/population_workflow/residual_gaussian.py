"""Gaussian residual diagnostics for original, manual and denoised full frames."""
from pathlib import Path
import csv
import json
import numpy as np

BINS = 120
DPI = 250
EDGE_EXCLUSION_SECONDS = 16.0
OFFSOURCE_PADDING_SECONDS = 4.0


def residual_statistics(values):
    values = np.asarray(values, dtype=float)
    mean, std = float(np.mean(values)), float(np.std(values))
    if not np.isfinite([mean, std]).all() or std <= 0:
        raise ValueError('Residual has invalid or zero standard deviation')
    z = (values - mean) / std
    return z, dict(mean_strain=mean, std_strain=std,
                   rms_strain=float(np.sqrt(np.mean(values**2))),
                   skewness=float(np.mean(z**3)), excess_kurtosis=float(np.mean(z**4)-3),
                   fraction_abs_z_gt_3=float(np.mean(abs(z)>3)),
                   fraction_abs_z_gt_5=float(np.mean(abs(z)>5)), sample_count=len(values))


def make_plots(folder):
    """Save off-source/event-window Gaussian checks and common-scale residuals."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from waveform_plot_utils import bandpass
    from summarize_population_denoise import noise_regions

    folder = Path(folder).resolve()
    out = folder / 'isolated_event' / 'residual_gaussian'
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((folder / 'isolated_event/event_metadata.json').read_text(encoding='utf-8'))
    cfg = json.loads((folder.parent / 'run_config.json').read_text(encoding='utf-8'))
    records = json.loads((folder / 'event_selection.json').read_text(encoding='utf-8'))
    injected = [r for r in records if r.get('injected')]
    with np.load(folder / 'full_frame.npz', allow_pickle=False) as z:
        total = np.asarray(z['total_signal'], dtype=float)
        noise = np.asarray(z['noise'], dtype=float)
        original = np.asarray(z['original'], dtype=float)
        model = np.asarray(z['denoised'], dtype=float)
        fs = float(z['sampling_frequency'])
    n = total.shape[1]
    start, end = map(int, meta['parent_sample_bounds'])
    factor = float(cfg['settings']['NOISE_AMPLITUDE_FACTOR'])
    selected = next(r for r in injected if r['event_index'] == meta['event_index'])
    signal = np.zeros_like(total)
    a, b = map(int, selected['physical_sample_bounds'])
    signal[:, max(0, a):min(n, b)] = total[:, max(0, a):min(n, b)]
    residuals = {'original': original - signal,
                 'manual': total + factor * noise - signal,
                 'model': model - signal}
    asd = np.loadtxt(folder.parent / 'noise_asd.txt')
    band = (max(float(cfg['settings']['MINIMUM_FREQUENCY']),
                float(cfg['checkpoint_args']['fmin']), float(asd[0, 0])),
            min(fs/2, float(cfg['checkpoint_args']['fmax']), float(asd[-1, 0])))
    if not 0 < band[0] < band[1]:
        raise ValueError('No common frequency band for residual diagnostics')
    regions = noise_regions(n, fs, [r['physical_sample_bounds'] for r in injected],
                            padding=OFFSOURCE_PADDING_SECONDS)
    edge = int(np.ceil(EDGE_EXCLUSION_SECONDS * fs))
    regions = [(max(edge, x), min(n-edge, y)) for x, y in regions
               if min(n-edge, y) > max(edge, x)]
    if not regions:
        raise ValueError('No off-source data remain after edge exclusion')

    cases = list(residuals)
    detectors = ('H1', 'L1')
    colors = {'original': '#4C9AC4', 'manual': '#B75D1D', 'model': '#4A9E68'}
    labels = {'original': 'Original', 'manual': f'Manual noise x {factor:g}', 'model': 'Denoised'}
    statistics = []
    figures = {}
    for scope in ('offsource', 'event_window'):
        fig, axes = plt.subplots(2, 3, figsize=(15, 8), squeeze=False)
        figures[scope] = (fig, axes)
    amplitude_fig, amplitude_axes = plt.subplots(2, 1, figsize=(9, 8), squeeze=False)
    for i, detector in enumerate(detectors):
        filtered = {case: bandpass(residuals[case][i], fs, *band) for case in cases}
        offsource = {case: np.concatenate([filtered[case][x:y] for x, y in regions])
                     for case in cases}
        original_std = float(np.std(offsource['original']))
        if original_std <= 0:
            raise ValueError(f'{detector} original off-source residual has zero variance')
        for scope, samples in (('offsource', offsource),
                               ('event_window', {k: v[start:end] for k, v in filtered.items()})):
            fig, axes = figures[scope]
            for j, case in enumerate(cases):
                z, stats = residual_statistics(samples[case])
                ratio = stats['std_strain'] / original_std
                statistics.append(dict(scope=scope, detector=detector, case=case,
                                       std_ratio_to_original=ratio, **stats))
                limit = max(8., float(np.ceil(np.max(np.abs(z)))))
                ax = axes[i, j]
                ax.hist(z, bins=BINS, range=(-limit, limit), density=True,
                        color=colors[case], alpha=.75, label='standardized residual')
                grid = np.linspace(-limit, limit, 1200)
                ax.plot(grid, np.exp(-grid**2/2)/np.sqrt(2*np.pi), color='#E58A18',
                        lw=1.5, label='standard normal')
                ax.set(yscale='log', ylim=(1e-6, 1), xlim=(-limit, limit),
                       title=f'{detector}: {labels[case]}',
                       xlabel='z = (residual - mean) / std', ylabel='density (log scale)')
                ax.grid(alpha=.3)
                ax.text(.03, .03, f'std={stats["std_strain"]:.3e} strain\nstd/original={ratio:.4f}',
                        transform=ax.transAxes, fontsize=9,
                        bbox=dict(facecolor='white', alpha=.85, edgecolor='none'))
                ax.legend(fontsize=8, loc='upper right')
                if scope == 'offsource':
                    amplitude_axes[i, 0].hist(samples[case]/original_std, bins=BINS, density=True,
                        histtype='step', linewidth=1.4, color=colors[case], label=labels[case])
        ax = amplitude_axes[i, 0]
        ax.set(yscale='log', xlabel='off-source residual / original off-source std',
               ylabel='density (log scale)', title=f'{detector}: residual amplitude comparison')
        ax.grid(alpha=.3)
        ax.legend()
    for scope, (fig, axes) in figures.items():
        meaning = ('off-source residual noise' if scope == 'offsource'
                   else 'event-window data minus selected-event truth (includes reconstruction error)')
        fig.suptitle(f'{meaning}; {band[0]:g}--{band[1]:g} Hz; each panel standardized independently')
        fig.tight_layout(rect=(0, 0, 1, .95))
        fig.savefig(out / f'residual_gaussian_{scope}.png', dpi=DPI)
        fig.savefig(out / f'residual_gaussian_{scope}.pdf')
        plt.close(fig)
    amplitude_fig.tight_layout()
    amplitude_fig.savefig(out / 'residual_amplitude_comparison.png', dpi=DPI)
    amplitude_fig.savefig(out / 'residual_amplitude_comparison.pdf')
    plt.close(amplitude_fig)
    with (out / 'residual_statistics.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(statistics[0]))
        writer.writeheader()
        writer.writerows(statistics)
    report = dict(band_hz=list(map(float, band)), sampling_frequency=fs,
                  noise_amplitude_factor=factor, offsource_sample_regions=regions,
                  event_sample_bounds=[start, end], statistics=statistics,
                  residual_definition='Common-band data minus selected-event truth; event-window residual also includes signal reconstruction error.',
                  note='Independent standardization compares Gaussian shape, not amplitude. Use common-scale amplitude plot and std ratios to assess suppression; Gaussian marginals alone do not establish signal preservation or detection performance.')
    (out / 'residual_statistics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return out
