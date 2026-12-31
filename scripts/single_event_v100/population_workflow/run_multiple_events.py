"""Repeat the normal isolated-event workflow with fresh physical populations."""
from pathlib import Path
from datetime import datetime
import csv
import json

# 修改这里后直接运行，不需要命令行参数。
HERE = Path(__file__).resolve().parent
OUTPUT_ROOT = HERE / 'runs' / 'multiple_isolated_events_model_band'
TARGET_EVENTS = 3
MAX_ATTEMPTS = 200  # 每次尝试独立采样一组超参数和 CBC 种群。
HYPER_SEED = 42
CBC_SEED = 3333
NOISE_SEED = 42
RUN_PARAMETER_ESTIMATION = True  # 每个事件做参数估计；手动组由下方开关控制。
RUN_MANUAL_PE = False  # 默认只跑 original/model；SNR、画图仍包含 manual。
NLIVE = 500
DLOGZ = 0.5
NPOOL = 4


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def export_results(results):
    rows = []
    for number, entry in enumerate(results, 1):
        folder = Path(entry['folder'])
        report = json.loads((folder / 'isolated_event/summary.json').read_text(encoding='utf-8'))
        scores = {r['case']: r['network_snr'] for r in report['results']}
        rows.append(dict(event_id=number, attempt=entry['attempt'], folder=str(folder),
                         selection_snr_gwfast=report['selection_snr_gwfast'],
                         **{name + '_network_snr': scores[name] for name in ('original', 'manual', 'model')},
                         **report['injection_parameters']))
    if rows:
        path = OUTPUT_ROOT / 'events_summary.csv'
        temporary = path.with_suffix('.csv.tmp')
        with temporary.open('w', newline='', encoding='utf-8-sig') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)
    write_json(OUTPUT_ROOT / 'progress.json', dict(completed=len(results), target=TARGET_EVENTS,
               complete=len(results) >= TARGET_EVENTS, events=results))


def main():
    if not isinstance(TARGET_EVENTS, int) or not 1 <= TARGET_EVENTS <= MAX_ATTEMPTS:
        raise ValueError('Require integer 1 <= TARGET_EVENTS <= MAX_ATTEMPTS')
    import run_population_denoise as generate
    import summarize_population_denoise as summary
    import run_three_case_pe as pe
    from snr_utils import require_pycbc
    require_pycbc()
    if RUN_PARAMETER_ESTIMATION:
        import bilby
        import dynesty
        import corner
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    manifest = dict(hyper_seed=HYPER_SEED, cbc_seed=CBC_SEED, noise_seed=NOISE_SEED,
                    selection='one strongest isolated event with 9 < SNR < 12 per fresh population',
                    generator={key: str(getattr(generate, key)) for key in
                               ('FS', 'DURATION', 'START_TIME', 'R0', 'MINIMUM_FREQUENCY',
                                'REFERENCE_FREQUENCY', 'MAXIMUM_FREQUENCY', 'MIN_NETWORK_SNR', 'MAX_INJECTION_SNR',
                                'PADDING_SECONDS', 'NOISE_AMPLITUDE_FACTOR',
                                'WAVEFORM_APPROXIMANT', 'ASD_FILE', 'CHECKPOINT')})
    config_path = OUTPUT_ROOT / 'batch_config.json'
    if config_path.exists() and json.loads(config_path.read_text(encoding='utf-8')) != manifest:
        raise ValueError('Generation settings changed; choose a new OUTPUT_ROOT')
    write_json(config_path, manifest)
    changes = ('RUN_ROOT', 'MAX_POPULATIONS', 'HYPER_SEED', 'CBC_SEED', 'NOISE_SEED')
    originals = {key: getattr(generate, key) for key in changes}
    pe_originals = {key: getattr(pe, key) for key in ('NLIVE', 'DLOGZ', 'NPOOL')}
    results, seen = [], set()
    try:
        generate.MAX_POPULATIONS = 1
        pe.NLIVE, pe.DLOGZ, pe.NPOOL = NLIVE, DLOGZ, NPOOL
        for attempt in range(MAX_ATTEMPTS):
            root = OUTPUT_ROOT / f'attempt{attempt:05d}'
            folder = root / 'pop00000'
            meta_path = folder / 'isolated_event/event_metadata.json'
            if (root / 'no_candidate.json').exists() or (root / 'duplicate_event.json').exists():
                continue
            generate.RUN_ROOT = root
            generate.HYPER_SEED = HYPER_SEED + attempt
            generate.CBC_SEED = CBC_SEED + attempt
            generate.NOISE_SEED = NOISE_SEED + attempt
            print(f'Attempt {attempt+1}/{MAX_ATTEMPTS}; completed {len(results)}/{TARGET_EVENTS}', flush=True)
            if (folder / 'full_frame.npz').is_file() and meta_path.is_file():
                if not (folder / 'isolated_event/summary.json').is_file():
                    generate.repair_saved_crop(folder)
                    summary.summarize(folder)
            else:
                if root.exists():
                    # 保留中断产生的不完整结果，避免覆盖。
                    root.rename(root.with_name(root.name + '_incomplete_' +
                                              datetime.now().strftime('%Y%m%d_%H%M%S_%f')))
                folder = generate.main()
                if folder is None:
                    continue
            meta = json.loads(meta_path.read_text(encoding='utf-8'))
            parameters = meta['injection_parameters']
            # 排除仅发生时刻不同、其余物理参数完全相同的重复事件。
            identity = json.dumps({k: v for k, v in parameters.items() if k != 'geocent_time'},
                                  sort_keys=True, allow_nan=False)
            if identity in seen:
                write_json(root / 'duplicate_event.json', dict(reason='Duplicate physical parameters'))
                continue
            seen.add(identity)
            if RUN_PARAMETER_ESTIMATION:
                # 复用原 PE 的结果检查和 Dynesty checkpoint 续跑逻辑。
                pe.run(folder, run_manual_pe=RUN_MANUAL_PE)
            results.append(dict(attempt=attempt, folder=str(folder.resolve()),
                                hyper_seed=HYPER_SEED+attempt, cbc_seed=CBC_SEED+attempt,
                                noise_seed=NOISE_SEED+attempt,
                                parameter_estimation_requested=RUN_PARAMETER_ESTIMATION,
                                manual_parameter_estimation_requested=RUN_PARAMETER_ESTIMATION and RUN_MANUAL_PE))
            export_results(results)
            print(f'Completed event {len(results)}/{TARGET_EVENTS}: {folder}', flush=True)
            if len(results) >= TARGET_EVENTS:
                break
    finally:
        for key, value in originals.items():
            setattr(generate, key, value)
        for key, value in pe_originals.items():
            setattr(pe, key, value)
    if len(results) < TARGET_EVENTS:
        export_results(results)
        raise RuntimeError(f'Found only {len(results)}/{TARGET_EVENTS} events; increase MAX_ATTEMPTS and rerun')
    print(f'Finished {len(results)} distinct events: {OUTPUT_ROOT}', flush=True)


if __name__ == '__main__':
    main()
