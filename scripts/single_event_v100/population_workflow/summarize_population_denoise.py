"""Summarize saved multi-event inference; no population generation or model run."""
from pathlib import Path
import csv
import json
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))

# 直接运行时修改这里。None 自动选择 RUN_ROOT 内唯一已完成推理的种群。
RUN_ROOT = Path(__file__).resolve().parent / 'runs' / 'multi_event_isolated'
POPULATION_DIR = None
NOISE_AMPLITUDE_FACTOR = 0.1  # 优先读取本次 run_config.json 的实际配置。
PSD_PADDING_SECONDS = 4.0
PSD_FFT_SECONDS = 8.0
PEAK_SEARCH_SECONDS = 0.1
FULL_FRAME_PLOT_BINS = 4000  # 每箱保留最小/最大值，避免抽点漏掉短事件。
FULL_FRAME_MODEL_PERCENTILE = 99.9  # 模型全段图按绝对幅度分位数缩放；超出峰值用三角标出。
MANUAL_PLOT_NOISE_FACTOR = 0.1  # 仅两张波形图使用；不改变 SNR、残差、PE 或保存数据。


def read_json(path):
    return Path(path).read_text(encoding='utf-8')


def noise_regions(n, fs, intervals, padding=PSD_PADDING_SECONDS):
    """Complement of ALL injected supports plus padding, excluding frame edges."""
    edge = int(np.ceil(16 * fs))
    pad = int(np.ceil(padding * fs))
    left, right = edge, n - edge
    if left >= right:
        raise ValueError('Frame too short for off-source PSD estimation')
    blocked = sorted((max(left, int(a) - pad), min(right, int(b) + pad))
                     for a, b in intervals if b + pad > left and a - pad < right)
    regions, cursor = [], left
    for a, b in blocked:
        if a > cursor:
            regions.append((cursor, a))
        cursor = max(cursor, b)
    if cursor < right:
        regions.append((cursor, right))
    return regions


def waveform_plot_cases(total, noise, cases):
    """Create a display-only manual comparison, preserving all analysis arrays."""
    if not np.isfinite(MANUAL_PLOT_NOISE_FACTOR) or not 0 < MANUAL_PLOT_NOISE_FACTOR <= 1:
        raise ValueError('Require 0 < MANUAL_PLOT_NOISE_FACTOR <= 1')
    return dict(cases, manual=total + MANUAL_PLOT_NOISE_FACTOR * noise)


def plot_waveforms(signal, cases, fs, epoch, start, end, tc, band, out, rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from waveform_plot_utils import bandpass, display_bounds
    row_scores = {r['case']: r['network_snr'] for r in rows}
    groups = [('signal', signal, 'Pure selected signal (no noise)'),
              ('original', cases['original'], 'Original signal + noise'),
              ('manual', cases['manual'], f'Manual noise x {MANUAL_PLOT_NOISE_FACTOR:g}'),
              ('model', cases['model'], 'Model output')]
    fig, axes = plt.subplots(4, 2, figsize=(14, 12), sharex=True, sharey='row')
    pure = [bandpass(signal[i], fs, *band)[start:end] for i in range(2)]
    bounds = [display_bounds(v, fs, (0, len(v))) for v in pure]
    lo, hi = min(a for a, b in bounds), max(b for a, b in bounds)
    times = epoch + (start + np.arange(lo, hi)) / fs - tc
    colors = ['#d62728', '#a35d24', '#8356a8', '#23856b']
    for row, (name, values, title) in enumerate(groups):
        for detector in range(2):
            trace = pure[detector] if name == 'signal' else bandpass(values[detector], fs, *band)[start:end]
            ax = axes[row, detector]
            ax.plot(times, trace[lo:hi], lw=.75, color=colors[row],
                    label='Model output' if name == 'model' else None, zorder=3)
            if name == 'model':
                ax.plot(times, pure[detector][lo:hi], lw=1.6, ls='--',
                        color=colors[0], label='Pure selected signal', zorder=2)
                ax.legend(fontsize=8, loc='upper right')
            ax.axvline(0, color='black', ls=':', lw=.8)
            label = title if name == 'signal' else f'{title}; network SNR={row_scores[name]:.3f}'
            ax.set_title(f'{["H1", "L1"][detector]}: {label}', fontsize=10)
            ax.set_xlabel('Time relative to geocentric coalescence [s]')
            ax.set_ylabel('Strain')
            ax.set_xlim(float(times[0]), float(times[-1]))
            ax.tick_params(axis='x', labelbottom=True)
            ax.tick_params(axis='y', labelleft=True)
            ax.ticklabel_format(axis='x', style='plain', useOffset=False)
            ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
            ax.grid(alpha=.2)
        limit = max(max(abs(v) for v in ax.get_ylim()) for ax in axes[row])
        for ax in axes[row]:
            ax.set_ylim(-limit, limit)
    fig.suptitle(f'Selected isolated event | {band[0]:g}--{band[1]:g} Hz | shared time; matched H1/L1 scale per row')
    fig.tight_layout(rect=(0, 0, 1, .97))
    fig.savefig(out / 'event_timeseries.png', dpi=200)
    plt.close(fig)


def plot_full_frame(cases, fs, epoch, tc, out, factor):
    """Full stored bandwidth; paired y scales and explicit model peak markers."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if FULL_FRAME_PLOT_BINS < 2:
        raise ValueError('FULL_FRAME_PLOT_BINS must be >= 2')
    if not 0 < FULL_FRAME_MODEL_PERCENTILE <= 100:
        raise ValueError('Require 0 < FULL_FRAME_MODEL_PERCENTILE <= 100')
    fig, axes = plt.subplots(3, 2, figsize=(14, 10), sharex=True, sharey='row')
    labels = {'original': 'Original: all injected signals + noise',
              'manual': f'Manual: all injected signals + {factor:g} noise',
              'model': 'Model output: full population'}
    for row, (name, values) in enumerate(cases.items()):
        n = values.shape[1]
        step = max(1, int(np.ceil(n / FULL_FRAME_PLOT_BINS)))
        offsets = np.arange(0, n, step)
        # Two endpoints per bin display its true time extent, including last sample.
        edges = np.minimum(np.ravel(np.column_stack((offsets, offsets + step))), n) / fs
        if name == 'model':
            limit = 1.2 * max(float(np.percentile(np.abs(v), FULL_FRAME_MODEL_PERCENTILE)) for v in values)
        else:
            limit = 1.05 * float(np.max(np.abs(values)))
        limit = max(limit, np.finfo(float).tiny)
        for i, detector in enumerate(['H1', 'L1']):
            lower = np.minimum.reduceat(values[i], offsets)
            upper = np.maximum.reduceat(values[i], offsets)
            ax = axes[row, i]
            ax.fill_between(edges, np.repeat(lower, 2), np.repeat(upper, 2),
                            color=['#a35d24', '#8356a8', '#23856b'][row], alpha=.8, lw=0)
            ax.set_ylim(-limit, limit)
            if name == 'model':
                centers = (offsets + np.minimum(offsets + step, n)) / (2 * fs)
                for mask, sign, marker in [(upper > limit, 1, '^'), (lower < -limit, -1, 'v')]:
                    ax.scatter(centers[mask], np.full(np.count_nonzero(mask), sign * .97 * limit),
                               marker=marker, s=12, color='#c34b42', zorder=4)
                clipped = int(np.count_nonzero(np.abs(values[i]) > limit))
                ax.text(.01, .97, f'Zoomed y; outside view: {clipped}/{n} samples; red markers = peaks',
                        transform=ax.transAxes, va='top', fontsize=8,
                        bbox=dict(facecolor='white', alpha=.8, edgecolor='none'))
            ax.axvline(tc - epoch, color='black', ls='--', lw=.8)
            ax.set_title(f'{detector}: {labels[name]}', fontsize=10)
            ax.set_xlim(0, n / fs)
            ax.set_xlabel('Time since frame start [s]')
            ax.set_ylabel('Strain')
            ax.ticklabel_format(axis='x', style='plain', useOffset=False)
            ax.tick_params(axis='x', labelbottom=True)
            ax.tick_params(axis='y', labelleft=True)
            ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
            ax.grid(alpha=.2)
    fig.suptitle('Full-frame stored time series | matched H1/L1 scale per row | dashed line: selected event')
    fig.text(.5, .012, f'Stored bandwidth; model y zoom: {FULL_FRAME_MODEL_PERCENTILE:g}th percentile x 1.2. Red triangles mark peaks outside view; data unchanged.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .03, 1, .96))
    fig.savefig(out / 'full_frame_timeseries.png', dpi=200)
    plt.close(fig)


def summarize(folder):
    from residual_gaussian import make_plots as make_residual_plots
    import snr_utils as mf
    pycbc_version = mf.require_pycbc()
    folder = Path(folder).resolve()
    out = folder / 'isolated_event'
    meta = json.loads(read_json(out / 'event_metadata.json'))
    config = json.loads(read_json(folder.parent / 'run_config.json'))
    settings = config['settings']
    factor = float(settings.get('NOISE_AMPLITUDE_FACTOR', NOISE_AMPLITUDE_FACTOR))
    with np.load(folder / 'full_frame.npz', allow_pickle=False) as data:
        total = np.asarray(data['total_signal'], dtype=float)
        noise = np.asarray(data['noise'], dtype=float)
        original = np.asarray(data['original'], dtype=float)
        denoised = np.asarray(data['denoised'], dtype=float)
        fs, epoch = float(data['sampling_frequency']), float(data['start_time'])
    if (total.ndim != 2 or total.shape[0] != 2 or
            any(v.shape != total.shape or not np.isfinite(v).all()
                for v in [total, noise, original, denoised])):
        raise ValueError('Invalid or misaligned full-frame arrays')
    n = total.shape[1]
    start, end = map(int, meta['parent_sample_bounds'])
    if not 0 <= start < end <= n or not 0 < factor <= 1:
        raise ValueError('Invalid event bounds or noise factor')
    records = json.loads(read_json(folder / 'event_selection.json'))
    injected = [r for r in records if r.get('injected')]
    if not injected:
        raise ValueError('No recorded injected events')
    chosen = next(r for r in injected if r['event_index'] == meta['event_index'])
    for r in injected:
        a, b = r['physical_sample_bounds']
        if r is not chosen and a < end and b > start:
            raise ValueError('Other injected event overlaps selected crop')
    # Inside this verified isolated crop, total_signal is the selected event alone.
    # Zero outside its physical interval so other population events never enter the template.
    signal = np.zeros_like(total)
    a, b = chosen['physical_sample_bounds']
    a, b = max(0, a), min(n, b)
    signal[:, a:b] = total[:, a:b]
    cases = dict(original=original, manual=total + factor * noise, model=denoised)
    asd = np.loadtxt(folder.parent / 'noise_asd.txt')
    band = [max(float(settings['MINIMUM_FREQUENCY']), float(config['checkpoint_args']['fmin']), float(asd[0, 0])),
            min(fs / 2, float(config['checkpoint_args']['fmax']), float(asd[-1, 0]))]
    if not 0 < band[0] < band[1]:
        raise ValueError('Empty common frequency band')
    # Use the entire realization, including event intervals, for each case PSD.
    regions = [(0, n)]
    segment_n = end - start
    half = int(round(PEAK_SEARCH_SECONDS * fs))
    lags = np.arange(-half, half + 1, dtype=int)
    if segment_n % 2 or half >= segment_n // 2:
        raise ValueError('Peak-search range too long')
    curves = {name: {} for name in cases}
    counts = {}
    # Apply the common taper before PyCBC filtering. Reduce edge taper only if
    # necessary to keep this event's physical waveform out of the taper.
    taper = min(.02, 2 * max(0, min(a - start, end - b) - 1) / segment_n)
    old_taper, old_fft = mf.TAPER_ALPHA, mf.PSD_FFT_SECONDS
    mf.TAPER_ALPHA, mf.PSD_FFT_SECONDS = taper, PSD_FFT_SECONDS
    try:
        for name, values in cases.items():
            counts[name] = {}
            for i, detector in enumerate(['H1', 'L1']):
                pf, psd, count = mf.estimate_psd(values[i], fs, regions)
                rho, _ = mf.matched_filter(signal[i, start:end], values[i, start:end],
                                           fs, pf, psd, *band)
                curves[name][detector] = rho[lags % segment_n]
                counts[name][detector] = count
    finally:
        mf.TAPER_ALPHA, mf.PSD_FFT_SECONDS = old_taper, old_fft
    rows = []
    for name, detector_curves in curves.items():
        network = np.sqrt(sum(np.abs(v) ** 2 for v in detector_curves.values()))
        peak = int(np.argmax(network))
        rows.append(dict(case=name, network_snr=float(network[peak]),
                         snr_H1=float(abs(detector_curves['H1'][peak])),
                         snr_L1=float(abs(detector_curves['L1'][peak])),
                         peak_lag_seconds=float(lags[peak] / fs),
                         network_snr_at_injection=float(network[half])))
    reference = rows[0]['network_snr']
    for row in rows:
        row['ratio_to_original'] = row['network_snr'] / reference if reference > 0 else None
    report = dict(population=meta['population'], event_index=meta['event_index'],
                  population_directory=str(folder), injection_parameters=meta['injection_parameters'],
                  selection_snr_gwfast=meta['selection_snr_gwfast'], results=rows,
                  injected_event_count=len(injected), band_hz=band, sampling_frequency=fs,
                  parent_sample_bounds=[start, end], noise_amplitude_factor=factor,
                  matched_filter_scope='selected_event_crop',
                  matched_filter_duration_seconds=segment_n / fs,
                  psd_estimation='full frame including event intervals',
                  psd_sample_regions=regions, psd_fft_seconds=PSD_FFT_SECONDS,
                  welch_segments=counts,
                  peak_search_seconds=PEAK_SEARCH_SECONDS, taper_alpha=taper,
                  matched_filter_backend='pycbc.filter.matched_filter', pycbc_version=pycbc_version,
                  cutoff_convention='PyCBC native [kmin, kmax) bins',
                  method='Identical selected-event crop for template and three data cases; PyCBC complex matched filter normalized by pycbc.filter.sigmasq; H1/L1 magnitude combined at one common lag; separate Welch PSD per case using the entire frame including event intervals.',
                  caveat='GWFAST selection SNR differs from measured matched-filter SNR. Model-output SNR is an empirical statistic, not calibrated detection significance.')
    np.savez_compressed(out / 'event_waveforms.npz', signal=signal[:, start:end],
                        **{k: v[:, start:end] for k, v in cases.items()},
                        sampling_frequency=fs, start_time=epoch + start / fs)
    plot_cases = waveform_plot_cases(total, noise, cases)
    plot_waveforms(signal, plot_cases, fs, epoch, start, end,
                   meta['injection_parameters']['geocent_time'], band, out, rows)
    plot_full_frame(plot_cases, fs, epoch, meta['injection_parameters']['geocent_time'],
                    out, MANUAL_PLOT_NOISE_FACTOR)
    del plot_cases
    report['manual_waveform_plot_noise_factor'] = MANUAL_PLOT_NOISE_FACTOR
    residual_dir = make_residual_plots(folder)
    report['gaussian_residual_directory'] = str(residual_dir)
    report['full_frame_figure'] = str(out / 'full_frame_timeseries.png')
    report['full_frame_plot'] = dict(band='stored bandwidth; no additional filter',
                                    representation='per-bin min/max envelope', bins=FULL_FRAME_PLOT_BINS,
                                    paired_detector_y_limits=True,
                                    model_y_abs_percentile=FULL_FRAME_MODEL_PERCENTILE,
                                    model_y_margin_factor=1.2, out_of_view_peaks='red triangles')
    summary = (f'Population: {meta["population"]}; event: {meta["event_index"]}; injected events: {len(injected)}\n'
               f'GWFAST selection network SNR: {meta["selection_snr_gwfast"]:.6f}\n'
               f'Matched-filter backend: PyCBC {pycbc_version} (pycbc.filter.matched_filter)\n'
               f'Matched-filter data: selected-event crop, {segment_n/fs:g} s; parent samples [{start}, {end})\n'
               f'PSD estimation: entire {n/fs:g} s frame, including event intervals\n'
               f'Matched-filter common band: {band[0]:g}--{band[1]:g} Hz\n')
    for row in rows:
        summary += (f'{row["case"]}: network SNR={row["network_snr"]:.6f}; '
                    f'lag={row["peak_lag_seconds"]:+.6f} s\n')
    summary += f'Waveform figure: {out / "event_timeseries.png"}\n'
    summary += f'Full-frame figure: {out / "full_frame_timeseries.png"}\n'
    summary += f'Gaussian residual figures: {residual_dir}\n'
    for target in [out, folder.parent]:
        (target / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
        (target / 'summary.txt').write_text(summary, encoding='utf-8')
        with (target / 'summary.csv').open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(summary, flush=True)
    return report


def main():
    if POPULATION_DIR is not None:
        folder = Path(POPULATION_DIR)
    else:
        folders = [p.parent for p in RUN_ROOT.glob('pop*/full_frame.npz')
                   if (p.parent / 'isolated_event/event_metadata.json').is_file()]
        if len(folders) != 1:
            raise ValueError(f'Found {len(folders)} completed populations in {RUN_ROOT}; set POPULATION_DIR explicitly')
        folder = folders[0]
    summarize(folder)


if __name__ == '__main__':
    main()
