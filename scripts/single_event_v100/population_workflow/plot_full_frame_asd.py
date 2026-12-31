"""Compare full-frame original/model ASD; no model inference or PE."""
from pathlib import Path
import json
import numpy as np

# 修改这里后直接运行 python plot_full_frame_asd.py。
HERE = Path(__file__).resolve().parent
RUN_ROOT = HERE / 'runs' / 'multi_event_isolated_model_band'
POPULATION_DIR = None  # 多组时设为 RUN_ROOT / 'pop00002'。
# 批量结果也可指定 HERE / 'runs/multiple_isolated_events/attempt00001/pop00000'。
FFT_SECONDS = 8.0
OVERLAP_FRACTION = 0.5
PLOT_FMIN = 10.0
PLOT_FMAX = 500.0  # 仅控制横轴，不过滤输入数据；None 显示到 Nyquist。
# 评估滤波频带从所选数据的run_config.json读取，不覆盖模型配置。
FILTER_ORDER = 4
REFERENCE_RATIO = 0.7


def bandpass_np(values, fs, fmin, fmax):
    """Match the reference evaluation script's zero-phase Butterworth filter."""
    from scipy.signal import butter, sosfiltfilt
    lo = max(fmin / (fs / 2), 1e-6)
    hi = min(fmax / (fs / 2), .999999)
    if not 0 < lo < hi < 1:
        raise ValueError('Invalid evaluation bandpass')
    return sosfiltfilt(butter(FILTER_ORDER, [lo, hi], btype='bandpass', output='sos'),
                       values, axis=-1)


def estimate_asd(values, fs):
    from scipy.signal import welch
    values = np.asarray(values)
    nperseg = int(round(FFT_SECONDS * fs))
    if (values.ndim != 2 or values.shape[0] != 2
            or not np.isfinite(values).all() or not np.isfinite(fs) or fs <= 0
            or nperseg < 4 or nperseg > values.shape[1]
            or not 0 <= OVERLAP_FRACTION < 1):
        raise ValueError('Require finite aligned H1/L1 arrays and valid Welch settings')
    frequency, psd = welch(values, fs=fs, window='hann', nperseg=nperseg,
                          noverlap=int(nperseg * OVERLAP_FRACTION),
                          detrend='constant', scaling='density', average='mean', axis=-1)
    return frequency, np.sqrt(psd)


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if POPULATION_DIR is None:
        folders = [p.parent for p in RUN_ROOT.glob('pop*/full_frame.npz')]
        if len(folders) != 1:
            raise ValueError(f'Found {len(folders)} populations; set POPULATION_DIR at top of script')
        folder = folders[0]
    else:
        folder = Path(POPULATION_DIR)
        if not folder.is_absolute():
            folder = HERE / folder
    folder = folder.resolve()
    config = json.loads((folder.parent / 'run_config.json').read_text(encoding='utf-8'))
    filter_fmin = float(config['checkpoint_args']['fmin'])
    filter_fmax = float(config['checkpoint_args']['fmax'])
    spectra = {}
    with np.load(folder / 'full_frame.npz', allow_pickle=False) as archive:
        fs = float(archive['sampling_frequency'])
        epoch = float(archive['start_time'])
        shape = None
        for name, key in [('original', 'original'), ('model', 'denoised'), ('noise', 'noise'),
                          ('residual', 'denoised')]:
            values = archive[key]
            if values.ndim != 2 or values.shape[0] != 2 or not np.isfinite(values).all():
                raise ValueError('Invalid full-frame input array')
            if name == 'residual':
                total = archive['total_signal']
                if total.shape != values.shape or not np.isfinite(total).all():
                    raise ValueError('Invalid total injected signal for residual subtraction')
                values = bandpass_np(values, fs, filter_fmin, filter_fmax) - bandpass_np(total, fs, filter_fmin, filter_fmax)
                del total
            else:
                values = bandpass_np(values, fs, filter_fmin, filter_fmax)
            if shape is not None and values.shape != shape:
                raise ValueError('Original/model arrays have different shapes')
            shape = values.shape
            frequency, spectra[name] = estimate_asd(values, fs)
            del values
    duration = shape[1] / fs
    upper = fs/2 if PLOT_FMAX is None else float(PLOT_FMAX)
    if not np.isfinite([PLOT_FMIN, upper]).all() or not 0 < PLOT_FMIN < upper <= fs/2:
        raise ValueError('Require 0 < PLOT_FMIN < PLOT_FMAX <= fs/2')
    mask = (frequency >= PLOT_FMIN) & (frequency <= upper) & (frequency > 0)
    if np.count_nonzero(mask) < 2:
        raise ValueError('Plot range contains fewer than two Welch frequency bins')
    out = folder / 'isolated_event' / 'asd_comparison'
    out.mkdir(parents=True, exist_ok=True)
    ratio = np.full_like(spectra['residual'], np.nan)
    np.divide(spectra['residual'], spectra['noise'], out=ratio, where=spectra['noise'] > 0)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharex=True, sharey=True,
                             constrained_layout=True)
    ratio_axes = []
    for i, detector in enumerate(('H1', 'L1')):
        ax = axes[i]
        for name, color, label in [('noise', '#a35d24', 'Original pure noise ASD'),
                                   ('residual', '#23856b', 'Residual ASD (model - all signals)')]:
            y = spectra[name][i]
            valid = mask & (y > 0)  # Zero ASD cannot be displayed on a log axis.
            ax.loglog(frequency[valid], y[valid], color=color, lw=1., label=label)
        ax.set(title=detector, xlabel='Frequency [Hz]', ylabel='ASD [strain / sqrt(Hz)]',
               xlim=(PLOT_FMIN, upper))
        ax.grid(True, which='both', alpha=.2)
        ratio_ax = ax.twinx()
        ratio_axes.append(ratio_ax)
        valid = mask & np.isfinite(ratio[i])
        ratio_ax.semilogx(frequency[valid], ratio[i, valid], color='#245b91', lw=1.,
                    label='ASD(model - all signals) / ASD(original noise)')
        ratio_ax.axhline(REFERENCE_RATIO, color='green', ls='--', lw=1.,
                         label=f'Reference ratio ({REFERENCE_RATIO:g})')
        ratio_ax.set(ylabel='Residual / noise ASD (right axis)', ylim=(0, None))
        ratio_ax.tick_params(axis='y', colors='#245b91')
        ratio_ax.yaxis.label.set_color('#245b91')
        lines, labels = ax.get_legend_handles_labels()
        extra, extra_labels = ratio_ax.get_legend_handles_labels()
        ax.legend(lines + extra, labels + extra_labels, fontsize=7, loc='upper right')
    ratio_limit = max(ax.get_ylim()[1] for ax in ratio_axes)
    for ax in ratio_axes:
        ax.set_ylim(0, ratio_limit)
    fig.suptitle(f'Full {duration:g} s including all injected events | Welch {FFT_SECONDS:g} s, '
                 f'{100*OVERLAP_FRACTION:g}% overlap | Butterworth {filter_fmin:g}--{filter_fmax:g} Hz')
    for suffix in ('png', 'pdf'):
        fig.savefig(out / f'full_frame_asd.{suffix}', dpi=220)
    plt.close(fig)
    table = np.column_stack((frequency, spectra['original'].T, spectra['model'].T,
                             spectra['noise'].T, spectra['residual'].T, ratio.T))
    np.savetxt(out / 'full_frame_asd.csv', table, delimiter=',', comments='',
               header='frequency_hz,original_H1,original_L1,model_H1,model_L1,noise_H1,noise_L1,residual_H1,residual_L1,residual_to_noise_H1,residual_to_noise_L1')
    metadata = dict(input_file=str(folder / 'full_frame.npz'), start_time=epoch,
                    duration_seconds=duration, sampling_frequency=fs,
                    samples_per_detector=shape[1], scope='entire frame including all events',
                    excluded_intervals=[], extra_bandpass=True,
                    evaluation_filter=dict(kind='Butterworth SOS forward/backward', order=FILTER_ORDER,
                                           band_hz=[filter_fmin, filter_fmax]),
                    reference_ratio=REFERENCE_RATIO,
                    method='sqrt(scipy.signal.welch PSD); Hann; constant detrend per Welch window; mean averaging',
                    fft_seconds=FFT_SECONDS, overlap_fraction=OVERLAP_FRACTION,
                    frequency_resolution_hz=float(frequency[1]-frequency[0]),
                    plotted_band_hz=[PLOT_FMIN, upper],
                    residual_definition='bandpass(denoised) - bandpass(total_signal); all injected events',
                    ratio_definition='ASD(filtered model - filtered signals) / ASD(filtered pure noise)',
                    plot_layout='one panel per detector; ASD on left log axis, residual/noise ratio on right linear axis',
                    zero_noise_asd_bins='ratio stored as NaN where denominator is zero',
                    csv_scope='all Welch bins including DC and Nyquist',
                    note='ASD includes signal power; a lower model ASD alone does not establish signal preservation or detection improvement.')
    (out / 'asd_settings.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(f'ASD computed from full {duration:g} s per detector, including all events. Output: {out}', flush=True)
    return out


if __name__ == '__main__':
    main()
