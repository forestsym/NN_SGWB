"""Bilby recovery of an existing selected pure signal; no generation or model run."""
from pathlib import Path

# 所有设置在这里修改；直接 python run_pure_signal_pe.py。
HERE = Path(__file__).resolve().parent
RUN_ROOT = HERE / 'runs' / 'multi_event_isolated_model_band'
POPULATION_DIR = None  # 自动找唯一已有种群；多组时填写 RUN_ROOT / 'pop00002'。
# 批量结果也可填写 HERE / 'runs/multiple_isolated_events/attempt00001/pop00000'。
NLIVE = 500
DLOGZ = 0.5
NPOOL = 4
WALKS = 25
SEED = 20261122
RESUME = True


def main():
    import run_three_case_pe as pe
    folder = pe.find_population(RUN_ROOT) if POPULATION_DIR is None else Path(POPULATION_DIR)
    if not folder.is_absolute():
        folder = HERE / folder
    pe.NLIVE, pe.DLOGZ, pe.NPOOL = NLIVE, DLOGZ, NPOOL
    pe.WALKS, pe.SEED, pe.RESUME = WALKS, SEED, RESUME
    return pe.run(folder, pure_signal=True)


if __name__ == '__main__':
    main()
