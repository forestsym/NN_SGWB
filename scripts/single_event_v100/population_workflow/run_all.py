"""One entry: population -> denoising -> figures/SNR -> three Bilby runs."""
from pathlib import Path

# 总入口配置在这里修改；生成/模型细节见 run_population_denoise.py 顶部。
HERE = Path(__file__).resolve().parent
RUN_ROOT = HERE / 'runs' / 'multi_event_isolated_model_band'
EXISTING_POPULATION_DIR = None  # 复用已有结果时设为 RUN_ROOT / 'pop00002' 等。
RUN_PARAMETER_ESTIMATION = True
RUN_MANUAL_PE = False  # 是否做手动降噪参数估计；SNR、画图不受影响。
MAX_POPULATIONS = 20
NLIVE = 500
DLOGZ = .5
NPOOL = 4


def main():
    from snr_utils import require_pycbc
    require_pycbc()
    # Fail early on missing PE dependencies, before expensive model inference.
    if RUN_PARAMETER_ESTIMATION:
        import bilby
        import dynesty
        import corner
    import run_population_denoise as generate
    import summarize_population_denoise as summary
    import run_three_case_pe as pe
    if EXISTING_POPULATION_DIR is None:
        generate.RUN_ROOT = RUN_ROOT
        generate.MAX_POPULATIONS = MAX_POPULATIONS
        folder = generate.main()  # Includes summary and both figures.
        if folder is None:
            print('No qualifying event; PE was not started.',flush=True)
            return
    else:
        folder = Path(EXISTING_POPULATION_DIR)
        if not folder.is_absolute():
            folder = HERE / folder
        summary.summarize(folder)
    if RUN_PARAMETER_ESTIMATION:
        pe.NLIVE,pe.DLOGZ,pe.NPOOL = NLIVE,DLOGZ,NPOOL
        pe.run(folder, run_manual_pe=RUN_MANUAL_PE)
    print(f'Workflow finished: {folder}',flush=True)


if __name__ == '__main__':
    main()
