"""Full CBC population + noise -> model -> isolated loud-event comparison."""
from pathlib import Path
import sys
import json
import numpy as np

# ==================== 参数均在此修改，直接运行 ====================
HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
SCRIPTS = PARENT.parent
RUN_ROOT = HERE / 'runs' / 'multi_event_isolated_model_band'
MAX_POPULATIONS = 20
HYPER_SEED = 42
CBC_SEED = 3333
NOISE_SEED = 42
R0 = 320.0
FS = 2048.0
DURATION = 2048.0
START_TIME = 0.0
MINIMUM_FREQUENCY = 20.0  # 运行时以checkpoint的fmin覆盖；也是批次配置的默认值。
MAXIMUM_FREQUENCY = 512.0  # 运行时以checkpoint的fmax覆盖。
REFERENCE_FREQUENCY = 25.0
MIN_NETWORK_SNR = 9.0  # 被选中事件的 GWFAST 网络 SNR 严格大于此值。
MAX_INJECTION_SNR = 12.0  # 仅注入 GWFAST 网络 SNR 严格小于此值的事件。
PADDING_SECONDS = 2.0
NOISE_AMPLITUDE_FACTOR = 0.1
WAVEFORM_APPROXIMANT = 'IMRPhenomXAS'
DEVICE = 'auto'
ASD_FILE = SCRIPTS / 'O4_mock.txt'
CHECKPOINT = next((p for p in [SCRIPTS / 'best.pt', SCRIPTS.parent / 'best.pt']
                   if p.is_file()), SCRIPTS / 'best.pt')
# 输出完整数组、短GWF、四组波形PNG及三种匹配滤波网络SNR汇总。
# ================================================================
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(HERE))  # 优先使用搬家后的文件，避开服务器父目录遗留副本。


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def isolated(bounds, all_bounds, index):
    """Half-open intervals; all other events are tested, including weak ones."""
    a, b = bounds
    return all(i == index or b <= lo or a >= hi for i, (lo, hi) in enumerate(all_bounds))


def evaluate_population_snrs(network, parameters, snr_function):
    """Keep numerical/waveform failures explicit; never interpret them as zero SNR."""
    scores, errors = [], {}
    for i, p in enumerate(parameters):
        try:
            score = float(snr_function(network, p)['snr_network'])
            if not np.isfinite(score) or score < 0:
                raise ValueError('Invalid GWFAST SNR')
        except (ValueError, RuntimeError, FloatingPointError) as exc:
            scores.append(None)
            errors[i] = f'{type(exc).__name__}: {exc}'
            print(f'Event {i}: excluded from injection; SNR evaluation failed: {errors[i]}', flush=True)
        else:
            scores.append(score)
    return scores, errors


def physical_interval(p):
    import lal
    import lalsimulation as ls
    m1, m2 = p['mass_1'] * lal.MSUN_SI, p['mass_2'] * lal.MSUN_SI
    inspiral = float(ls.SimInspiralChirpTimeBound(MINIMUM_FREQUENCY, m1, m2, 0., 0.))
    spin = ls.SimInspiralFinalBlackHoleSpinBound(0., 0.)
    post = float(ls.SimInspiralMergeTimeBound(m1, m2) + ls.SimInspiralRingdownTimeBound(m1 + m2, spin))
    if not np.isfinite([inspiral, post]).all() or min(inspiral, post) < 0:
        raise ValueError('Invalid physical duration bounds')
    tc = p['geocent_time'] - START_TIME
    return (int(np.floor((tc - 1.1 * inspiral - .05) * FS)),
            int(np.ceil((tc + post + .05) * FS)))


def even_crop(start, end, physical_end):
    """Trim at most one padding sample; never trim physical waveform support."""
    if (end - start) % 2:
        if end - 1 < physical_end:
            raise ValueError('Cannot make crop even without trimming physical signal')
        end -= 1
    return start, end


def repair_saved_crop(folder):
    """Repair legacy odd crops using saved arrays, without generation/inference."""
    folder = Path(folder)
    out = folder / 'isolated_event'
    path = out / 'event_metadata.json'
    meta = json.loads(path.read_text(encoding='utf-8'))
    start, end = map(int, meta['parent_sample_bounds'])
    if (end - start) % 2 == 0:
        return
    if (out / 'summary.json').exists() or (out / 'bilby_pe').exists():
        raise ValueError('Odd crop already has analysis results; preserve them before repairing')
    records = json.loads((folder / 'event_selection.json').read_text(encoding='utf-8'))
    chosen = next(r for r in records if r['event_index'] == meta['event_index'])
    start, new_end = even_crop(start, end, int(chosen['physical_sample_bounds'][1]))
    from gwpy.timeseries import TimeSeries
    cfg = json.loads((folder.parent / 'run_config.json').read_text(encoding='utf-8'))
    factor = float(cfg['settings']['NOISE_AMPLITUDE_FACTOR'])
    with np.load(folder / 'full_frame.npz', allow_pickle=False) as z:
        fs, epoch = float(z['sampling_frequency']), float(z['start_time'])
        for name in ('original', 'manual', 'model'):
            if name == 'manual':
                values = z['total_signal'][:, start:new_end] + factor * z['noise'][:, start:new_end]
            else:
                values = z['original' if name == 'original' else 'denoised'][:, start:new_end]
            for i, detector in enumerate(('H1', 'L1')):
                gwf = out / f'{detector}-{name}.gwf'
                if gwf.exists():
                    TimeSeries(values[i], sample_rate=fs, t0=epoch + start/fs,
                               channel=f'{detector}:TEST_INJ', unit='strain').write(
                                   str(gwf), format='gwf', overwrite=True)
    meta.update(parent_sample_bounds=[start, new_end], duration=(new_end-start)/fs,
                crop_alignment_note='Removed one trailing padding sample for even-length FFT')
    write_json(path, meta)
    print(f'Repaired saved crop: {end-start} -> {new_end-start} samples; full frame/model unchanged.', flush=True)


def main(summarize_callback=None, save_short_frames=True, batch_snr_ceiling_only=False,
         batch_selection_snr_range=None):
    global MINIMUM_FREQUENCY, MAXIMUM_FREQUENCY
    from snr_utils import require_pycbc
    require_pycbc()
    import os
    os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
    import bilby
    import torch
    from gwpy.timeseries import TimeSeries
    import draw_hyperparameters_LHS_v7 as lhs
    import draw_CBC_params_diff_seconds_no_snr_cut as cbc
    import gwfast_snr as select
    from inference import infer_full_frame
    from denoiser_model import WaveUNetDenoiser, FixedASDWhitening, PreprocessConfig
    if (MAX_POPULATIONS < 1 or MAX_INJECTION_SNR <= 0
            or (not batch_snr_ceiling_only and not 0 < MIN_NETWORK_SNR < MAX_INJECTION_SNR) or PADDING_SECONDS < 0
            or not 0 < NOISE_AMPLITUDE_FACTOR <= 1):
        raise ValueError('Invalid search settings')
    if RUN_ROOT.exists():
        raise FileExistsError(f'Use a new RUN_ROOT: {RUN_ROOT}')
    if batch_selection_snr_range is not None:
        lower, upper = batch_selection_snr_range
        if not batch_snr_ceiling_only or not np.isfinite([lower, upper]).all() or not 0 <= lower < upper <= MAX_INJECTION_SNR:
            raise ValueError('Invalid strict batch selection SNR range')
    ckpt = torch.load(str(CHECKPOINT), map_location='cpu', weights_only=True)
    training_args = dict(ckpt['args'])
    args = dict(training_args)
    MINIMUM_FREQUENCY = float(args['fmin'])
    MAXIMUM_FREQUENCY = float(args['fmax'])
    print(f'Runtime band: {MINIMUM_FREQUENCY:g}--{MAXIMUM_FREQUENCY:g} Hz; '
          f'checkpoint training band: {training_args["fmin"]}--{training_args["fmax"]} Hz. '
          'Checkpoint weights are unchanged.', flush=True)
    if args['fs'] != FS or args['segment_sec'] != DURATION:
        raise ValueError('Checkpoint sampling frequency/duration mismatch')
    asd = np.loadtxt(ASD_FILE)
    if (asd.ndim != 2 or asd.shape[1] != 2 or not np.isfinite(asd).all()
            or np.any(np.diff(asd[:, 0]) <= 0) or np.any(asd[:, 1] <= 0)):
        raise ValueError('Invalid ASD')
    if not 0 < MINIMUM_FREQUENCY < MAXIMUM_FREQUENCY <= FS/2:
        raise ValueError('Invalid runtime frequency band')
    snr_fmin = max(MINIMUM_FREQUENCY, float(asd[0, 0]))
    snr_fmax = min(MAXIMUM_FREQUENCY, float(asd[-1, 0]))
    if snr_fmin >= snr_fmax:
        raise ValueError('ASD does not overlap runtime frequency band')
    print(f'ASD-supported SNR/PE band: {snr_fmin:g}--{snr_fmax:g} Hz; no ASD extrapolation.', flush=True)
    RUN_ROOT.mkdir(parents=True)
    np.savetxt(RUN_ROOT / 'noise_asd.txt', asd)
    ceiling_operator = '<=' if batch_snr_ceiling_only else '<'
    write_json(RUN_ROOT / 'run_config.json', dict(
        settings={k: v for k, v in globals().items() if k.isupper() and isinstance(v, (str, int, float))},
        checkpoint=str(CHECKPOINT.resolve()), checkpoint_args=args,
        checkpoint_training_args=training_args,
        asd_supported_band_hz=[snr_fmin, snr_fmax],
        isolation=('Not required; selected-event template is stored separately' if batch_snr_ceiling_only
                   else 'LAL duration bounds, 10% inspiral margin, 50ms delay margin; padded crop disjoint from all other bounds'),
        selection_policy=(f'Random event with strict GWFAST SNR range {batch_selection_snr_range}; no isolation condition'
                          if batch_selection_snr_range is not None else
                          'Random event with GWFAST SNR <= ceiling, no lower bound or isolation condition'
                          if batch_snr_ceiling_only else 'Strongest isolated event above minimum and below ceiling'),
        batch_selection_snr_range_exclusive=batch_selection_snr_range,
        note=f'Finite physical support removes circular FFT wrap/tails; injected events satisfy GWFAST SNR {ceiling_operator} MAX_INJECTION_SNR.'))
    hyper_path = RUN_ROOT / 'hyperparameters.npz'
    lhs.save_joint_hyperparameters(hyper_path, n_samples=MAX_POPULATIONS, seed=HYPER_SEED)
    select.ASD_FILE = RUN_ROOT / 'noise_asd.txt'
    select.MINIMUM_FREQUENCY = MINIMUM_FREQUENCY
    select.REFERENCE_FREQUENCY = REFERENCE_FREQUENCY
    select.WAVEFORM_APPROXIMANT = WAVEFORM_APPROXIMANT
    network = select.build_snr_network(snr_fmin, snr_fmax)
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if DEVICE == 'auto' else DEVICE)
    n, pad = round(FS * DURATION), int(np.ceil(PADDING_SECONDS * FS))
    with np.load(hyper_path, allow_pickle=False) as data:
        hypers = [{k: float(data[k][i]) for k in lhs.PARAMETER_NAMES} for i in range(MAX_POPULATIONS)]
    for population, hyper in enumerate(hypers):
        folder = RUN_ROOT / f'pop{population:05d}'
        folder.mkdir()
        cbc.run_parameter_sampling_seconds_no_snr_cut(output_dir=str(folder), sample_id=0,
            total_duration_seconds=DURATION, R0=R0, seed=CBC_SEED + population,
            max_attempts=200, **hyper)
        with np.load(folder / 'CBC_params_example00000.npz', allow_pickle=False) as data:
            events = [{k: float(data[k][i]) for k in select.FIELDS} for i in range(len(data['tc']))]
        parameters = [dict(mass_1=e['m1'] * (1 + e['z']), mass_2=e['m2'] * (1 + e['z']),
            luminosity_distance=e['dL'], ra=e['ra'], dec=e['dec'], psi=e['psi'],
            phase=e['phi_c'], theta_jn=e['iota'], geocent_time=START_TIME + e['tc'],
            a_1=0., a_2=0., tilt_1=0., tilt_2=0., phi_12=0., phi_jl=0.) for e in events]
        scores, snr_errors = evaluate_population_snrs(network, parameters, select.frequency_domain_snrs)
        injected_indices = [i for i, score in enumerate(scores) if score is not None
                            and (score <= MAX_INJECTION_SNR if batch_snr_ceiling_only else score < MAX_INJECTION_SNR)]
        intervals = {i: physical_interval(parameters[i]) for i in injected_indices}
        injected_intervals = [intervals[i] for i in injected_indices]
        injected_positions = {i: j for j, i in enumerate(injected_indices)}
        candidates, records = [], []
        for i, score in enumerate(scores):
            if score is None:
                records.append(dict(event_index=i, injected=False, selection_snr_gwfast=None,
                                    reason='SNR evaluation failed; excluded, not assigned zero SNR',
                                    error=snr_errors[i]))
                continue
            if i not in intervals:
                records.append(dict(event_index=i, injected=False, selection_snr_gwfast=score,
                                    reason=f'GWFAST network SNR does not satisfy {ceiling_operator} injection ceiling'))
                continue
            lo, hi = intervals[i]
            crop = (lo - pad, hi + pad)
            if not batch_snr_ceiling_only:
                crop = even_crop(*crop, hi)
            within_frame = 0 <= crop[0] < crop[1] <= n
            no_overlap = isolated(crop, injected_intervals, injected_positions[i])
            eligible = within_frame and no_overlap
            records.append(dict(event_index=i, injected=True, physical_sample_bounds=[lo, hi],
                                crop_within_frame=within_frame, isolated=no_overlap,
                                selection_snr_gwfast=score))
            if batch_snr_ceiling_only:
                clipped_crop = (max(0, crop[0]), min(n, crop[1]))
                if batch_selection_snr_range is not None:
                    lower, upper = batch_selection_snr_range
                    if not lower < score < upper:
                        continue
                    # New strict-range batch uses even FFT crops, retaining physical support.
                    if (clipped_crop[1] - clipped_crop[0]) % 2:
                        if clipped_crop[1] - 1 >= hi:
                            clipped_crop = (clipped_crop[0], clipped_crop[1] - 1)
                        elif clipped_crop[0] + 1 <= lo:
                            clipped_crop = (clipped_crop[0] + 1, clipped_crop[1])
                        else:
                            continue
                if clipped_crop[0] < clipped_crop[1]:
                    candidates.append((score, i, clipped_crop))
            elif eligible and score > MIN_NETWORK_SNR:
                candidates.append((score, i, crop))
        write_json(folder / 'event_selection.json', records)
        print(f'Population {population}: sampled={len(events)}, valid SNR={len(events)-len(snr_errors)}, '
              f'SNR failures={len(snr_errors)}, injection-eligible={len(injected_indices)}, '
              f'eligible candidates={len(candidates)}', flush=True)
        if not candidates:
            print(f'Population {population}: no eligible event; trying next.', flush=True)
            continue
        if batch_snr_ceiling_only:
            score, chosen, (start, end) = candidates[int(np.random.default_rng(CBC_SEED + population).integers(len(candidates)))]
        else:
            score, chosen, (start, end) = max(candidates, key=lambda x: x[0])
        print(f'Population {population}: selected {chosen}, GWFAST network SNR={score:.4f}; injecting {len(injected_indices)}/{len(events)} events with SNR {ceiling_operator} {MAX_INJECTION_SNR}.', flush=True)
        ifos = bilby.gw.detector.InterferometerList(['H1', 'L1'])
        for ifo in ifos:
            ifo.minimum_frequency = MINIMUM_FREQUENCY
            ifo.power_spectral_density = bilby.gw.detector.PowerSpectralDensity(asd_file=str(ASD_FILE))
        seed = NOISE_SEED + population
        np.random.seed(seed)
        bilby.core.utils.random.seed(seed)
        ifos.set_strain_data_from_power_spectral_densities(sampling_frequency=FS, duration=DURATION, start_time=START_TIME)
        noise = np.asarray([ifo.time_domain_strain.copy() for ifo in ifos])
        for ifo in ifos:
            ifo.minimum_frequency = MINIMUM_FREQUENCY
            ifo.maximum_frequency = MAXIMUM_FREQUENCY
        generator = bilby.gw.WaveformGenerator(duration=DURATION, sampling_frequency=FS, start_time=START_TIME,
            frequency_domain_source_model=bilby.gw.source.lal_binary_black_hole,
            parameter_conversion=bilby.gw.conversion.convert_to_lal_binary_black_hole_parameters,
            waveform_arguments=dict(waveform_approximant=WAVEFORM_APPROXIMANT,
                minimum_frequency=MINIMUM_FREQUENCY, maximum_frequency=MAXIMUM_FREQUENCY,
                reference_frequency=REFERENCE_FREQUENCY))
        total = np.zeros((2, n))
        selected_signal = np.zeros_like(total) if batch_snr_ceiling_only else None
        for generated, i in enumerate(injected_indices, 1):
            p = parameters[i]
            pol = generator.frequency_domain_strain(p)
            waveform = np.asarray([np.fft.irfft(ifo.get_detector_response(pol, p), n=n) * FS for ifo in ifos])
            if not np.isfinite(waveform).all():
                raise ValueError(f'Nonfinite waveform {i}; population cannot omit events')
            lo, hi = intervals[i]
            # Circular Fourier shifts create wrapped support at frame boundaries.
            # Explicit physical support clips boundary events to this frame.
            lo, hi = max(0, lo), min(n, hi)
            if lo < hi:
                total[:, lo:hi] += waveform[:, lo:hi]
                if batch_snr_ceiling_only and i == chosen:
                    selected_signal[:, lo:hi] = waveform[:, lo:hi]
            print(f'Generated {generated}/{len(injected_indices)}', flush=True)
        model = WaveUNetDenoiser(in_ch=2, out_ch=2, base=args['base_channels'], depth=args['depth'],
            kernel=args['kernel_size'], use_lstm=args['use_lstm'])
        model.load_state_dict(ckpt['model'], strict=True)
        model.to(device).eval()
        whitening = FixedASDWhitening(str(ASD_FILE), PreprocessConfig(fs=int(FS),
            fmin=args['fmin'], fmax=args['fmax'], use_whitening=args['use_whitening']))
        mixture = total + noise
        print(f'Model input: {len(injected_indices)} events with SNR {ceiling_operator} {MAX_INJECTION_SNR} + original noise, shape=(1, 2, {n}), device={device}', flush=True)
        denoised = infer_full_frame(model, mixture, whitening, args, device)
        template_data = {'selected_signal': selected_signal} if batch_snr_ceiling_only else {}
        np.savez_compressed(folder / 'full_frame.npz', total_signal=total, noise=noise,
            original=mixture, denoised=denoised, sampling_frequency=FS, start_time=START_TIME, **template_data)
        out = folder / 'isolated_event'
        out.mkdir()
        cases = {'original': mixture[:, start:end],
                 'manual': (total[:, start:end] + NOISE_AMPLITUDE_FACTOR * noise[:, start:end]),
                 'model': denoised[:, start:end]}
        if save_short_frames:
            for name, values in cases.items():
                for i, d in enumerate(['H1', 'L1']):
                    TimeSeries(values[i], sample_rate=FS, t0=START_TIME + start / FS,
                        channel=f'{d}:TEST_INJ', unit='strain').write(str(out / f'{d}-{name}.gwf'), format='gwf')
        fmin, fmax = max(MINIMUM_FREQUENCY, float(args['fmin'])), min(FS / 2, float(args['fmax']))
        write_json(out / 'event_metadata.json', dict(event_index=chosen, population=population,
            injection_parameters=parameters[chosen],
            all_injection_parameters=[parameters[i] for i in injected_indices],
            injected_event_indices=injected_indices, sampled_event_count=len(events),
            snr_evaluation_errors=snr_errors,
            maximum_injection_snr=MAX_INJECTION_SNR, injection_ceiling_inclusive=batch_snr_ceiling_only,
            selected_event_isolated=records[chosen].get('isolated'),
            selection_snr_gwfast=score, noise_seed=seed, parent_sample_bounds=[start, end],
            start_time=START_TIME + start / FS, duration=(end - start) / FS,
            sampling_frequency=FS, model_input_event_count=len(injected_indices),
            plot_band_hz=[fmin, fmax],
            note=('Batch selection requires only SNR <= ceiling; other events may overlap. Template is stored separately.'
                  if batch_snr_ceiling_only else 'Isolation enforced for explicit LAL-bounded waveforms, not by removing neighbours from model input.')))
        # Read the saved arrays so this identical analysis can also be rerun alone.
        from summarize_population_denoise import summarize
        del total, noise, mixture, denoised, cases, waveform, model, whitening, selected_signal, template_data
        (summarize_callback or summarize)(folder)
        print(f'Finished: {out}', flush=True)
        return folder
    write_json(RUN_ROOT / 'no_candidate.json', dict(max_populations=MAX_POPULATIONS,
        batch_selection_snr_range_exclusive=batch_selection_snr_range,
        minimum_network_snr_exclusive=None if batch_snr_ceiling_only else MIN_NETWORK_SNR,
        maximum_injection_snr_exclusive=None if batch_snr_ceiling_only else MAX_INJECTION_SNR,
        maximum_injection_snr_inclusive=MAX_INJECTION_SNR if batch_snr_ceiling_only else None,
        note='No eligible event found; no model inference run.'))
    print('No qualifying isolated event; adjust seeds or MAX_POPULATIONS and use a new RUN_ROOT.')


if __name__ == '__main__':
    main()
