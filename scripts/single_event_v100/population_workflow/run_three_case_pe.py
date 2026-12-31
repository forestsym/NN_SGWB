"""Run the same Bilby recovery on original/manual/model isolated-event data."""
from pathlib import Path
import sys
import json
import hashlib
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
RUN_ROOT = HERE / 'runs' / 'multi_event_isolated_model_band'
POPULATION_DIR = None  # 已有结果可直接指定 popXXXXX 路径。
NLIVE = 500
DLOGZ = 0.5
NPOOL = 4
WALKS = 25
SEED = 20261122
RESUME = True
RUN_MANUAL_PE = False  # True 才运行手动降噪 PE；不影响手动数据的 SNR 和画图。


def find_population(root=RUN_ROOT):
    folders = [p.parent for p in Path(root).glob('pop*/full_frame.npz')
               if (p.parent / 'isolated_event/event_metadata.json').is_file()]
    if len(folders) != 1:
        raise ValueError(f'Found {len(folders)} completed populations; set POPULATION_DIR explicitly')
    return folders[0]


def selected_pure_signal(archive, meta, records):
    """Recover the saved selected waveform without regenerating an injection."""
    total = archive['total_signal']
    start, end = map(int, meta['parent_sample_bounds'])
    if total.ndim != 2 or total.shape[0] != 2 or not 0 <= start < end <= total.shape[1]:
        raise ValueError('Invalid saved signal shape or event bounds')
    if (end-start) % 2:
        raise ValueError('Saved event crop has odd length; repair it before PE')
    if 'selected_signal' in archive:
        signal = np.asarray(archive['selected_signal'], dtype=float)
    else:
        chosen = next(r for r in records if r['event_index'] == meta['event_index'])
        lo, hi = map(int, chosen['physical_sample_bounds'])
        if not start <= lo < hi <= end:
            raise ValueError('Selected physical waveform is not contained in the event crop')
        for record in records:
            if record.get('injected') and record['event_index'] != meta['event_index']:
                a, b = record['physical_sample_bounds']
                if a < end and b > start:
                    raise ValueError('Other event overlaps crop; cannot recover pure selected signal from total_signal')
        signal = np.zeros_like(total, dtype=float)
        signal[:, lo:hi] = total[:, lo:hi]
    if signal.shape != total.shape or not np.isfinite(signal).all():
        raise ValueError('Invalid saved selected waveform')
    if not np.any(signal[:, start:end]):
        raise ValueError('Selected pure signal is zero')
    return signal


def run(folder, pure_signal=False, run_manual_pe=None):
    import matplotlib
    matplotlib.use('Agg')
    import bilby
    import pe_utils as recovery
    import snr_utils as mf
    from summarize_population_denoise import noise_regions
    if run_manual_pe is None:
        run_manual_pe = RUN_MANUAL_PE
    folder = Path(folder).resolve()
    if NPOOL < 1 or NLIVE < 100 or DLOGZ <= 0:
        raise ValueError('Require NPOOL>=1, NLIVE>=100 and DLOGZ>0')
    meta = json.loads((folder / 'isolated_event/event_metadata.json').read_text(encoding='utf-8'))
    cfg = json.loads((folder.parent / 'run_config.json').read_text(encoding='utf-8'))
    records = json.loads((folder / 'event_selection.json').read_text(encoding='utf-8'))
    bounds = [r['physical_sample_bounds'] for r in records if r.get('injected')]
    with np.load(folder / 'full_frame.npz', allow_pickle=False) as archive:
        fs, epoch = float(archive['sampling_frequency']), float(archive['start_time'])
        total = archive['total_signal']
        if pure_signal:
            cases = {'pure_signal': selected_pure_signal(archive, meta, records)}
            original_for_psd = archive['original']
            if original_for_psd.shape != total.shape or not np.isfinite(original_for_psd).all():
                raise ValueError('Invalid saved original data for PSD estimation')
        else:
            factor = float(cfg['settings']['NOISE_AMPLITUDE_FACTOR'])
            cases = {'original': archive['original']}
            if run_manual_pe:
                cases['manual'] = total + factor * archive['noise']
            cases['model'] = archive['denoised']
    start, end = map(int, meta['parent_sample_bounds'])
    n = total.shape[1]
    if not 0 <= start < end <= n:
        raise ValueError('Invalid common PE segment')
    regions = noise_regions(n, fs, bounds)
    settings = cfg['settings']
    asd = np.loadtxt(folder.parent / 'noise_asd.txt')
    fmin = max(float(settings['MINIMUM_FREQUENCY']), float(cfg['checkpoint_args']['fmin']), float(asd[0, 0]))
    fmax = min(fs / 2, float(cfg['checkpoint_args']['fmax']), float(asd[-1, 0]))
    truth = recovery.mass_truth(meta['injection_parameters'])
    config = dict(duration=(end-start)/fs, sampling_frequency=fs, start_time=epoch+start/fs,
                  minimum_frequency=fmin, maximum_frequency=fmax,
                  waveform_approximant=settings['WAVEFORM_APPROXIMANT'],
                  reference_frequency=settings['REFERENCE_FREQUENCY'])
    # Check the SAME prior against the SAME segment before starting any sampler.
    recovery.check_duration(recovery.build_priors(bilby, truth), config)
    statuses = {}
    if not pure_signal and not run_manual_pe:
        statuses['manual'] = dict(skipped=True, reason='RUN_MANUAL_PE=False; existing manual results preserved')
        print('Skipping manual-noise PE (RUN_MANUAL_PE=False); existing manual results preserved.', flush=True)
    root = folder / 'isolated_event' / 'bilby_pe'
    root.mkdir(exist_ok=True)
    for name, values in cases.items():
        out = root / name
        out.mkdir(exist_ok=True)
        priors = recovery.build_priors(bilby, truth)
        ifos = bilby.gw.detector.InterferometerList(['H1', 'L1'])
        psds = {}
        for i, ifo in enumerate(ifos):
            psd_data = original_for_psd[i] if pure_signal else values[i]
            pf, psd, count = mf.estimate_psd(psd_data, fs, regions)
            ifo.minimum_frequency, ifo.maximum_frequency = fmin, fmax
            ifo.power_spectral_density = bilby.gw.detector.PowerSpectralDensity(
                frequency_array=pf, psd_array=psd)
            ifo.strain_data.set_from_time_domain_strain(values[i, start:end],
                sampling_frequency=fs, duration=config['duration'], start_time=config['start_time'])
            psds[ifo.name] = np.column_stack((pf, psd))
        waveform = bilby.gw.WaveformGenerator(duration=config['duration'], sampling_frequency=fs,
            start_time=config['start_time'], frequency_domain_source_model=bilby.gw.source.lal_binary_black_hole,
            parameter_conversion=bilby.gw.conversion.convert_to_lal_binary_black_hole_parameters,
            waveform_arguments={k:config[k] for k in ['minimum_frequency','maximum_frequency','reference_frequency','waveform_approximant']})
        fingerprint = hashlib.sha256()
        for i in range(2):
            fingerprint.update(np.ascontiguousarray(values[i,start:end]).tobytes())
            fingerprint.update(psds[['H1','L1'][i]].tobytes())
        run_settings = dict(case=name, data_sha256=fingerprint.hexdigest(), config=config,
            truth=truth, priors={k:str(v) for k,v in priors.items()}, nlive=NLIVE,dlogz=DLOGZ,
            npool=NPOOL, walks=WALKS,seed=SEED, bilby_version=bilby.__version__,
            note=('Zero-noise recovery of saved pure selected signal, weighted by original-data off-source PSD. '
                  'Same local truth-informed priors as three-case recovery; no new injection or noise added.'
                  if pure_signal else
                  'Truth-informed local recovery. Model-output Gaussian likelihood uses empirical off-source PSD; posterior coverage is not calibrated.'))
        if pure_signal:
            run_settings.update(parent_sample_bounds=[start, end],
                                psd_source='original full-frame data, excluding all injected events and margins',
                                psd_sample_regions=regions)
        saved = out / 'pe_settings.json'
        if saved.exists() and json.loads(saved.read_text(encoding='utf-8')) != run_settings:
            raise ValueError(f'PE settings/data changed: choose a new PE output directory: {out}')
        if not RESUME and saved.exists():
            raise FileExistsError(f'Existing PE output: {out}')
        saved.write_text(json.dumps(run_settings,indent=2),encoding='utf-8')
        for detector, spectrum in psds.items():
            np.savetxt(out / f'{detector}_psd.txt', spectrum)
        likelihood = bilby.gw.likelihood.GravitationalWaveTransient(interferometers=ifos,
            waveform_generator=waveform,priors=priors,time_marginalization=False,
            distance_marginalization=False,phase_marginalization=False)
        likelihood.parameters.update(truth)
        if not np.isfinite(likelihood.log_likelihood_ratio()):
            raise ValueError(f'Nonfinite injection likelihood for {name}')
        np.random.seed(SEED)
        bilby.core.utils.random.seed(SEED)
        print(f'Bilby PE: {name}; duration={config["duration"]:g}s, band={fmin:g}--{fmax:g} Hz',flush=True)
        result = bilby.run_sampler(likelihood=likelihood,priors=priors,sampler='dynesty',
            nlive=NLIVE,dlogz=DLOGZ,npool=NPOOL,sample='rwalk',walks=WALKS,
            outdir=str(out),label=name,resume=RESUME,injection_parameters=truth,plot=False)
        result.posterior.to_csv(out/'posterior_samples.csv',index=False)
        recovery.plot_posterior_corner(result, truth, out)
        posterior_summary = {k:dict(zip(['lower_90','median','upper_90'],
                             map(float,np.quantile(result.posterior[k],[.05,.5,.95]))))
                             for k in recovery.CORNER_PARAMETERS}
        (out/'posterior_summary.json').write_text(json.dumps(posterior_summary,indent=2),encoding='utf-8')
        statuses[name] = dict(output=str(out), complete=True)
        summary_name = 'pure_signal_summary.json' if pure_signal else 'three_case_summary.json'
        (root/summary_name).write_text(json.dumps(statuses,indent=2),encoding='utf-8')
    print(f'PE complete ({", ".join(cases)}): {root}',flush=True)
    return root


if __name__ == '__main__':
    run(POPULATION_DIR if POPULATION_DIR is not None else find_population())
