"""Redraw saved waveform figures only; no model, matched filtering or PE."""
from pathlib import Path
import json
import numpy as np
from summarize_population_denoise import (plot_waveforms, plot_full_frame,
                                         waveform_plot_cases, MANUAL_PLOT_NOISE_FACTOR)

HERE = Path(__file__).resolve().parent
RUN_ROOT = HERE / 'runs' / 'multi_event_isolated_model_band'
POPULATION_DIR = None  # 多个种群时填 RUN_ROOT / 'pop00002'；只读已有完整数组和汇总结果。


def main():
    if POPULATION_DIR is None:
        folders = [p.parent for p in RUN_ROOT.glob('pop*/full_frame.npz')
                   if (p.parent / 'isolated_event/summary.json').is_file()]
        if len(folders) != 1:
            raise ValueError(f'Found {len(folders)} populations; set POPULATION_DIR at top of script')
        folder = folders[0]
    else:
        folder = Path(POPULATION_DIR)
        if not folder.is_absolute():
            folder = HERE / folder
    out = folder / 'isolated_event'
    report = json.loads((out / 'summary.json').read_text(encoding='utf-8'))
    meta = json.loads((out / 'event_metadata.json').read_text(encoding='utf-8'))
    records = json.loads((folder / 'event_selection.json').read_text(encoding='utf-8'))
    chosen = next(r for r in records if r['event_index'] == meta['event_index'])
    start, end = map(int, meta['parent_sample_bounds'])
    with np.load(folder / 'full_frame.npz', allow_pickle=False) as z:
        total = z['total_signal']
        fs, epoch = float(z['sampling_frequency']), float(z['start_time'])
        factor = float(report['noise_amplitude_factor'])
        cases = waveform_plot_cases(total, z['noise'],
                                    dict(original=z['original'], model=z['denoised']))
        full_cases = waveform_plot_cases(total, z['noise'], cases, factor=factor)
        signal = np.zeros_like(total)
        a, b = map(int, chosen['physical_sample_bounds'])
        signal[:, max(0, a):min(total.shape[1], b)] = total[:, max(0, a):min(total.shape[1], b)]
    tc = meta['injection_parameters']['geocent_time']
    plot_waveforms(signal, cases, fs, epoch, start, end, tc, report['band_hz'], out, report['results'])
    plot_full_frame(full_cases, fs, epoch, tc, out, factor)
    print(f'Redrawn event_timeseries.png and full_frame_timeseries.png: {out}')
    print(f'Event rows 3/4 compare signal + {MANUAL_PLOT_NOISE_FACTOR:g} noise with model output; full-frame factor={factor:g}.')
    print('Original/model SNR labels use the existing summary; manual SNR label omitted because the plot factor is independent of analysis. No SNR, residuals or PE were recomputed.')


if __name__ == '__main__':
    main()
