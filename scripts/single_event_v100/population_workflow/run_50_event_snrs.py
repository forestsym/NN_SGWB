"""Fresh populations -> 50 events with 9 < GWFAST SNR < 12 -> three PyCBC SNRs."""
from pathlib import Path
import csv
import json
from datetime import datetime
import numpy as np

# 修改这里后直接运行。原来的单次流程及结果不变。
HERE = Path(__file__).resolve().parent
OUTPUT_ROOT = HERE / 'runs' / 'batch_50_event_snrs_gt9_lt12_short_event_model_band'
TARGET_EVENTS = 50
MAX_ATTEMPTS = 1000  # 每次尝试重新采样一组种群超参数；无合格事件则继续。
HYPER_SEED = 904200
CBC_SEED = 913300
NOISE_SEED = 924200
MAX_INJECTION_SNR = 12.0
MIN_SELECTION_SNR = 9.0  # 目标事件严格大于此值。
MAX_SELECTION_SNR = 12.0  # 目标事件严格小于此值；不增加孤立条件。
NOISE_AMPLITUDE_FACTOR = 0.1
PEAK_SEARCH_SECONDS = 0.1
PSD_FFT_SECONDS = 8.0
KEEP_FULL_FRAMES = False  # 默认成功记录 SNR 后删除本批生成的大型 full_frame.npz。
# 各事件参数、种群超参数、噪声种子及 SNR 均保留；True 可保留完整序列供重分析。


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def measure(folder):
    """Filter the selected event crop; estimate each PSD from its full frame."""
    import snr_utils as mf
    folder = Path(folder)
    meta = json.loads((folder / 'isolated_event/event_metadata.json').read_text(encoding='utf-8'))
    cfg = json.loads((folder.parent / 'run_config.json').read_text(encoding='utf-8'))
    records = json.loads((folder / 'event_selection.json').read_text(encoding='utf-8'))
    injected = [r for r in records if r.get('injected')]
    selected = next(r for r in injected if r['event_index'] == meta['event_index'])
    start, end = map(int, meta['parent_sample_bounds'])
    with np.load(folder / 'full_frame.npz', allow_pickle=False) as z:
        total, noise = z['total_signal'], z['noise']
        original, model = z['original'], z['denoised']
        if 'selected_signal' not in z.files:
            raise ValueError('Selected-event template missing; do not reuse old isolated-only batch data')
        template = z['selected_signal']
        fs = float(z['sampling_frequency'])
    if total.ndim != 2 or total.shape[0] != 2 or any(
            x.shape != total.shape or not np.isfinite(x).all() for x in (total, noise, original, model, template)):
        raise ValueError('Invalid full-frame arrays')
    n = total.shape[1]
    if not 0 <= start < end <= n:
        raise ValueError('Invalid selected event crop')
    lo, hi = map(int, selected['physical_sample_bounds'])
    # Other events may overlap; always use the separately saved selected waveform.
    factor = float(cfg['settings']['NOISE_AMPLITUDE_FACTOR'])
    cases = dict(original=original, manual=total + factor*noise, model=model)
    asd = np.loadtxt(folder.parent / 'noise_asd.txt')
    band = [max(float(cfg['settings']['MINIMUM_FREQUENCY']),
                float(cfg['checkpoint_args']['fmin']), float(asd[0, 0])),
            min(fs/2, float(cfg['checkpoint_args']['fmax']), float(asd[-1, 0]))]
    half = int(round(PEAK_SEARCH_SECONDS * fs))
    segment_n = end - start
    if segment_n % 2 or not 0 <= half < segment_n//2:
        raise ValueError('Invalid time-lag search range')
    lags = np.arange(-half, half+1)
    previous = mf.TAPER_ALPHA, mf.PSD_FFT_SECONDS
    mf.TAPER_ALPHA = min(.02, 2*max(0, min(lo-start, end-hi)-1)/segment_n)
    mf.PSD_FFT_SECONDS = PSD_FFT_SECONDS
    scores = {}
    try:
        for name, data in cases.items():
            curves = []
            for i in range(2):
                pf, psd, _ = mf.estimate_psd(data[i], fs, [(0, n)])
                rho, _ = mf.matched_filter(template[i, start:end], data[i, start:end],
                                           fs, pf, psd, *band)
                curves.append(rho[lags % segment_n])
            net = np.sqrt(np.abs(curves[0])**2 + np.abs(curves[1])**2)
            peak = int(np.argmax(net))
            scores[name] = dict(network_snr=float(net[peak]),
                snr_H1=float(abs(curves[0][peak])), snr_L1=float(abs(curves[1][peak])),
                lag_seconds=float(lags[peak]/fs))
    finally:
        mf.TAPER_ALPHA, mf.PSD_FFT_SECONDS = previous
    reference = scores['original']['network_snr']
    if not reference > 0:
        raise ValueError('Original SNR must be positive to compute ratios')
    with np.load(folder.parent / 'hyperparameters.npz', allow_pickle=False) as z:
        hyperparameters = {k: float(np.asarray(z[k]).reshape(-1)[0]) for k in z.files}
    result = dict(folder=str(folder.resolve()), injection_parameters=meta['injection_parameters'],
        hyperparameters=hyperparameters, selection_snr_gwfast=meta['selection_snr_gwfast'],
        population_event_index=meta['event_index'], injected_event_count=len(injected),
        selected_event_isolated=meta.get('selected_event_isolated'),
        noise_seed=meta['noise_seed'], band_hz=band, sampling_frequency=fs,
        matched_filter_scope='selected_event_crop', parent_sample_bounds=[start, end],
        matched_filter_duration_seconds=segment_n/fs,
        psd_method='separate full-frame Welch PSD per case and detector, including events',
        pycbc_version=mf.require_pycbc(), results=scores,
        manual_ratio=scores['manual']['network_snr']/reference,
        model_ratio=scores['model']['network_snr']/reference)
    # Saved atomically before deleting anything or advancing to the next attempt.
    write_json(folder.parent / 'event_snr.json', result)
    return result


def export_results(results):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = []
    for i, result in enumerate(results, 1):
        row = dict(event_id=i, attempt=result['attempt'],
                   selection_snr_gwfast=result['selection_snr_gwfast'])
        for case in ('original', 'manual', 'model'):
            row[case+'_network_snr'] = result['results'][case]['network_snr']
        row.update(manual_ratio=result['manual_ratio'], model_ratio=result['model_ratio'],
                   noise_seed=result['noise_seed'], population_event_index=result['population_event_index'],
                   selected_event_isolated=result.get('selected_event_isolated'),
                   **result['injection_parameters'])
        rows.append(row)
    path = OUTPUT_ROOT / 'snr_results.csv'
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)
    write_json(OUTPUT_ROOT/'snr_results.json', results)
    fig, ax = plt.subplots(figsize=(13, 5.5), constrained_layout=True)
    x = np.arange(1, len(results)+1)
    ax.plot(x, [r['manual_ratio'] for r in results], 'o-', ms=4, lw=1.2,
            color='#4375bd', label='Manual noise x0.1 / original')
    ax.plot(x, [r['model_ratio'] for r in results], 'o-', ms=4, lw=1.2,
            color='#278c76', label='Model denoising / original')
    ax.axhline(1, ls='--', lw=1, color='#707070', label='No SNR change (ratio = 1)')
    ax.set(xlabel='Event ID (independently sampled populations)', ylabel='Network SNR ratio',
           title=f'Three-case SNR comparison: {len(results)}/{TARGET_EVENTS} events',
           xlim=(.5, max(1.5, len(results)+.5)))
    ax.set_ylim(bottom=0)
    ax.set_xticks(x[::max(1, len(x)//15)])
    ax.grid(alpha=.25)
    ax.legend()
    for suffix in ('png', 'pdf'):
        fig.savefig(OUTPUT_ROOT/f'snr_ratios.{suffix}', dpi=220)
    plt.close(fig)
    write_json(OUTPUT_ROOT/'progress.json', dict(completed=len(results), target=TARGET_EVENTS,
        complete=len(results)>=TARGET_EVENTS, mean_manual_ratio=float(np.mean([r['manual_ratio'] for r in results])),
        mean_model_ratio=float(np.mean([r['model_ratio'] for r in results]))))


def main():
    import run_population_denoise as generate
    import snr_utils
    snr_utils.require_pycbc()
    if not 1 <= TARGET_EVENTS <= MAX_ATTEMPTS:
        raise ValueError('Require 1 <= TARGET_EVENTS <= MAX_ATTEMPTS')
    if (not np.isfinite([MIN_SELECTION_SNR, MAX_SELECTION_SNR, MAX_INJECTION_SNR]).all()
            or not 0 <= MIN_SELECTION_SNR < MAX_SELECTION_SNR <= MAX_INJECTION_SNR):
        raise ValueError('Require 0 <= MIN_SELECTION_SNR < MAX_SELECTION_SNR <= MAX_INJECTION_SNR')
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    manifest = dict(hyper_seed=HYPER_SEED, cbc_seed=CBC_SEED, noise_seed=NOISE_SEED,
        selection_policy='random event, strict selection SNR range, no isolation requirement',
        selection_min_exclusive=MIN_SELECTION_SNR, selection_max_exclusive=MAX_SELECTION_SNR,
        injection_max_inclusive=MAX_INJECTION_SNR,
        manual_noise_factor=NOISE_AMPLITUDE_FACTOR, peak_search_seconds=PEAK_SEARCH_SECONDS,
        psd_fft_seconds=PSD_FFT_SECONDS, psd_scope='full_frame',
        matched_filter_scope='selected_event_crop',
        generator={k: str(getattr(generate,k)) for k in ('FS','DURATION','START_TIME','R0',
            'MINIMUM_FREQUENCY','MAXIMUM_FREQUENCY','REFERENCE_FREQUENCY','WAVEFORM_APPROXIMANT','PADDING_SECONDS',
            'ASD_FILE','CHECKPOINT')})
    config = OUTPUT_ROOT / 'batch_config.json'
    if config.exists() and json.loads(config.read_text(encoding='utf-8')) != manifest:
        raise ValueError('Batch settings changed: use a new OUTPUT_ROOT to avoid mixing results')
    write_json(config, manifest)
    results = []
    changes = dict(MAX_POPULATIONS=1,
                   MAX_INJECTION_SNR=MAX_INJECTION_SNR, NOISE_AMPLITUDE_FACTOR=NOISE_AMPLITUDE_FACTOR)
    originals = {k: getattr(generate,k) for k in (*changes, 'RUN_ROOT','HYPER_SEED','CBC_SEED','NOISE_SEED')}
    try:
        for k, v in changes.items():
            setattr(generate,k,v)
        for attempt in range(MAX_ATTEMPTS):
            root = OUTPUT_ROOT / f'attempt{attempt:05d}'
            saved = root / 'event_snr.json'
            if saved.exists():
                result = json.loads(saved.read_text(encoding='utf-8'))
                if result.get('matched_filter_scope') != 'selected_event_crop':
                    folder = root / 'pop00000'
                    if not (folder / 'full_frame.npz').is_file():
                        raise ValueError(f'Old full-frame SNR at {saved}; arrays were removed. Use a new OUTPUT_ROOT for short-event SNRs.')
                    result = measure(folder)
            elif (root/'no_candidate.json').exists():
                continue
            else:
                generate.RUN_ROOT = root
                generate.HYPER_SEED = HYPER_SEED + attempt
                generate.CBC_SEED = CBC_SEED + attempt
                generate.NOISE_SEED = NOISE_SEED + attempt
                folder = root / 'pop00000'
                if (folder/'full_frame.npz').is_file() and (folder/'isolated_event/event_metadata.json').is_file():
                    result = measure(folder)
                else:
                    if root.exists():
                        # Preserve partial files rather than overwriting a failed/interrupted run.
                        root.rename(root.with_name(root.name+'_incomplete_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')))
                    print(f'Attempt {attempt+1}/{MAX_ATTEMPTS}; completed {len(results)}/{TARGET_EVENTS}', flush=True)
                    folder = generate.main(summarize_callback=measure, save_short_frames=False,
                                           batch_snr_ceiling_only=True,
                                           batch_selection_snr_range=(MIN_SELECTION_SNR, MAX_SELECTION_SNR))
                    if folder is None:
                        continue
                    result = json.loads(saved.read_text(encoding='utf-8'))
            if not MIN_SELECTION_SNR < result['selection_snr_gwfast'] < MAX_SELECTION_SNR:
                raise ValueError(f'Saved event outside strict selection range: {saved}; use a new OUTPUT_ROOT')
            result['attempt'] = attempt
            results.append(result)
            export_results(results)
            if not KEEP_FULL_FRAMES:
                # Exact file created by this batch only. Metrics/parameters are already saved.
                (root/'pop00000/full_frame.npz').unlink(missing_ok=True)
            print(f'Event {len(results)}: original={result["results"]["original"]["network_snr"]:.4f}, '
                  f'manual/original={result["manual_ratio"]:.4f}, model/original={result["model_ratio"]:.4f}', flush=True)
            if len(results) >= TARGET_EVENTS:
                break
    finally:
        for k, v in originals.items():
            setattr(generate,k,v)
    if len(results) < TARGET_EVENTS:
        raise RuntimeError(f'Only {len(results)}/{TARGET_EVENTS} events found; increase MAX_ATTEMPTS and rerun to continue')
    print(f'Finished {len(results)} events. CSV and ratio plot: {OUTPUT_ROOT}', flush=True)


if __name__ == '__main__':
    main()
