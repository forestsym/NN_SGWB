# 种群注入、降噪与三组参数估计

所有参数在代码顶部修改，无需命令行参数。

**当前频带以模型配置为准：** 不再强制10 Hz。`run_population_denoise.py` 读取checkpoint的 `args.fmin/fmax`，用于波形生成、物理时长/孤立判断、GWFAST筛选、模型预处理和输出还原；后续SNR、PE、残差和事件图读取保存的运行配置。当前best.pt和best2.pt均为20–512 Hz。权重文件不修改。新运行目录为原目录名加 `_model_band` 后缀，避免与旧GWFAST积分范围或临时10 Hz实验混用；下文无后缀路径均为历史示例。单事件从头运行用 `python run_all.py`，多事件用 `python run_multiple_events.py`，50事件SNR用 `python run_50_event_snrs.py`，只选所需入口。

**ASD图：** `python plot_full_frame_asd.py` 使用所选种群的 `run_config.json` 内 `checkpoint_args.fmin/fmax` 做评估带通，不再固定5或10 Hz；完整2048秒参与Welch估计。左轴画原始纯噪声ASD和残差ASD，右轴画残差/原始纯噪声ASD，参考线0.7；H1/L1各一列。显示范围仍为10–500 Hz，仅模型分析频带内适合评价降噪。文件在 `isolated_event/asd_comparison/`。指定旧结果时设 `POPULATION_DIR` 为实际路径；只能按该结果的原配置分析，不能补回旧输出缺失频率。

此次服务器需覆盖10个文件：`run_population_denoise.py`、`denoiser_model.py`、`run_all.py`、`run_multiple_events.py`、`run_50_event_snrs.py`、`run_three_case_pe.py`、`run_pure_signal_pe.py`、`summarize_population_denoise.py`、`replot_waveforms.py`、`plot_full_frame_asd.py`。以前20–512 Hz的模型输出可以保留，不必因恢复模型配置重跑；若做新统一频带的端到端实验，GWFAST筛选/注入列表相对最早版本也改变了，需在新目录跑完整入口。临时强制10 Hz的输出不能作为20 Hz模型配置的结果继续使用。`docs/10-512Hz运行与重算说明.md` 仅记录已撤回方案。

**事件波形图最新设置：** `summarize_population_denoise.py` 顶部的 `MANUAL_PLOT_NOISE_FACTOR = 0.7` 仅控制事件图第三行及第四行的参考曲线。第三行显示信号＋0.7×原始噪声；第四行显示模型输出，并在底层叠加红色虚线的第三行数据，便于直接比较。第三行不标原先0.1噪声对应的SNR，避免误导。纯事件仍在第一行，四行共用时间范围，每行H1/L1纵轴统一。完整2048秒图仍使用原分析噪声比例（通常0.1），SNR、残差、PE和保存的分析数据不变。上传更新的 `summarize_population_denoise.py` 与 `replot_waveforms.py` 后，运行 `python replot_waveforms.py` 可复用已有数据重画。

**要控制是否运行手动降噪参数估计：** `run_all.py`、`run_multiple_events.py`、`run_three_case_pe.py` 顶部均提供 `RUN_MANUAL_PE = False`，修改实际运行入口的开关即可。默认按原始 → 模型输出顺序做 PE；设为 True 后按原始 → 手动降噪 → 模型输出顺序做 PE。仅影响参数估计，手动降噪的数据、SNR、波形图及残差诊断照常保留。跳过时不删除已有 manual 参数估计结果，`three_case_summary.json` 会标记本次 manual 已跳过。纯信号 PE 不受影响。服务器请同步上传这三个更新的 Python 文件。

**要对已生成的单事件纯信号做 Bilby 参数估计：** 运行 `python run_pure_signal_pe.py`。默认从 `runs/multi_event_isolated/` 自动找唯一的已有种群，多组时在顶部设置 `POPULATION_DIR`（例如 `RUN_ROOT / 'pop00002'`）；也支持指定批量结果的 `attemptXXXXX/pop00000`。需要已有 `full_frame.npz`、事件元数据、事件列表，以及种群父目录的 `run_config.json` 和 `noise_asd.txt`。从已有信号数组取出选中事件，使用原来的短片段边界，不加入噪声、不运行模型、不重新生成波形数据。若无单独保存的选中波形，必须通过孤立检查才能从总信号中提取。似然的 PSD 沿用原始数据非事件区间的估计方式（排除所有注入事件及余量），不能从纯信号估计 PSD；这是以原噪声灵敏度加权的零噪声参数恢复，后验宽度仍依赖 PSD。先验、频带和波形模型与三组 PE 一致。输出单独保存到所选种群的 `isolated_event/bilby_pe/pure_signal/`，含 `posterior_samples.csv`、Bilby 结果、`corner.png/pdf`（68% 和 95% 二维等高线）、PSD 和运行设置，原三组结果不覆盖。服务器需上传新增的 `run_pure_signal_pe.py` 和更新的 `run_three_case_pe.py`。

若批量运行曾在模型输出后报 `Peak-search range too long`，可能是旧事件片段的采样点数为奇数。更新 `run_population_denoise.py` 和 `run_multiple_events.py`，直接重跑 `python run_multiple_events.py`：会复用已有完整数组，将旧片段末尾余量缩短一个采样点并同步已有短 GWF/元数据，再继续分析，不重新运行已保存的模型推理。新生成的片段会自动保证偶数长度。

**要按正常流程测试指定数量的不同事件：** 运行 `python run_multiple_events.py`。顶部 `TARGET_EVENTS = 3` 为默认目标数量，可自行修改。每次使用不同的超参数、CBC 和噪声种子独立采样一个种群，选择其中孤立且满足 `9 < GWFAST 网络 SNR < 12` 的最高 SNR 事件；无候选则继续下一次采样，直到找够数量或达到 `MAX_ATTEMPTS`。检查所选事件的物理参数不重复（不仅仅是发生时刻不同）。全部 SNR<12 的事件仍注入完整 2048 秒序列送入模型，每个目标事件都执行原来的截取、两张波形图、三组 SNR、高斯残差和三组 Bilby 参数估计。默认 `RUN_PARAMETER_ESTIMATION=True`，只需数据和诊断时可设为 False。

输出在本目录 `runs/multiple_isolated_events/attemptXXXXX/pop00000/`，每个事件的图和分析在其 `isolated_event/` 中；批次根目录的 `events_summary.csv` 汇总参数与三组网络 SNR，`progress.json` 记录完成数量和各事件路径。保留完整数组，不影响原先单事件结果。中断后运行同一命令，复用已保存数据及原 PE 续跑机制；生成配置改变时请换 `OUTPUT_ROOT`。顶部三个种子不变时重复运行仍可复现；改种子并换输出目录可找新一批事件。此入口每次以一组新超参数尝试，与 `run_all.py` 一次 LHS 采样多组的顺序不同，不保证第一例与原单事件相同。

事件图的手动对照使用顶部绘图系数（当前0.7），完整帧图使用原分析系数（通常0.1）。SNR 计算、残差诊断、GWF/NPZ 数据和 Bilby 参数估计不变。复用已有数据运行 `python replot_waveforms.py` 即可更新两图。

**要只重画事件波形和完整 2048 秒波形图：** 运行 `python replot_waveforms.py`；多个种群时先设置顶部 `POPULATION_DIR`。需已有 `full_frame.npz` 和 `isolated_event/summary.json`；不重新运行模型、SNR 或 Bilby。四行事件图使用纯事件决定的共同横轴，模型行叠加红色虚线手动对照（与第三行相同）；每行 H1/L1 纵轴统一。完整帧的模型行采用两探测器共同的绝对幅度 99.9 分位数乘 1.2 作为显示限值，超范围峰值用红三角标记，标注超范围样本数；原数组不改动。可在 `summarize_population_denoise.py` 顶部将 `FULL_FRAME_MODEL_PERCENTILE` 设为 100 恢复全部峰值范围。

**要独立测试 50 个事件的三组 SNR：** 运行 `python run_50_event_snrs.py`。每次用新的超参数、CBC 和噪声种子采样一个种群，只注入 GWFAST 网络 SNR≤12 的事件，从中随机选一个严格满足 `9 < GWFAST 网络 SNR < 12` 的事件，不要求孤立；无候选则继续新种群。累计 50 个来自不同种群的事件。顶部 `MIN_SELECTION_SNR` 和 `MAX_SELECTION_SNR` 控制目标的严格开区间，模型输入仍保留全部 SNR≤12 的注入事件。匹配滤波使用单独保存的选中事件波形，避免模板混入重叠的其他事件；待测数据仍保留整个种群，重叠会影响实际 SNR。三组通过 PyCBC 和各组完整 2048 秒 PSD 计算网络 SNR，不做 Bilby 参数估计。中断后运行同一命令即可续跑，已完成事件不再生成。

输出在本文件夹 `runs/batch_50_event_snrs_gt9_lt12_short_event/`（与旧的整段匹配滤波结果分开）：`snr_results.csv` 保存三组 SNR、比值和每个事件参数；`snr_results.json` 另含种群超参数与详细记录；`snr_ratios.png/pdf` 横轴为事件编号，纵轴为手动/原始及模型/原始的 SNR 比值，虚线为 1。`progress.json` 记录完成数量。最大尝试次数、目标事件数量与种子在脚本顶部修改。默认 `KEEP_FULL_FRAMES=False`，每个事件成功记录后仅删除本批次的完整数组，以免 50 个长序列占用大量磁盘；改为 True 可保留。原先 `runs/multi_event_isolated/` 的数据不受影响。

**要跑完整流程：** 在本文件夹执行：

```bash
python run_all.py
```

流程：超参数采样 → CBC 事件采样 → GWFAST 计算网络 SNR → 只注入 SNR<12 的事件 → 选取 9<SNR<12 且与其他注入事件不重叠的最高 SNR 事件 → 将全部合格事件叠加原始强度噪声，整段 2048 秒输入模型 → 截取同一事件片段 → 输出波形图和三组匹配滤波 SNR → 对原始、手动噪声乘 0.1、模型降噪三组事件片段分别运行 Bilby/Dynesty。

截取窗口包含物理波形时长和边缘余量，并检查其不与任何其他注入事件的物理区间重叠。参数估计使用短片段，模型输入仍为整个种群的 2048 秒序列。

**要改运行设置：** 修改 `run_all.py` 顶部的输出目录、种群数量、是否运行 PE 和采样器参数。生成、事件筛选和模型设置在 `run_population_denoise.py` 顶部。

**要复用已有结果继续画图和参数估计：** 将 `run_all.py` 中 `EXISTING_POPULATION_DIR` 设为实际 `popXXXXX` 路径，再运行 `python run_all.py`。相对路径以本文件夹为基准。

**要只画图和计算 SNR：** 修改汇总脚本顶部的 `RUN_ROOT`/`POPULATION_DIR` 后运行：

```bash
python summarize_population_denoise.py
```

三组匹配滤波均使用 `event_metadata.json` 中 `parent_sample_bounds` 指定的同一事件短片段，与参数估计窗口相同；模板也截取相同窗口。PSD 仍由各组完整 2048 秒数据分别估计，不是用短片段估计。原始为全部信号加原始噪声，手动为全部信号加 0.1 倍噪声，模型为完整序列经过模型后再截取。50 事件批次也按此方式计算，但它不要求孤立，窗口内可能包含其他事件。H1/L1 在同一偏移处合成网络 SNR，在 ±0.1 秒范围内取峰值。

已有单次结果只运行上述汇总命令即可更新 SNR 和图，不用重新生成或运行模型、PE。批量新版默认使用新目录，避免与旧的整段匹配滤波结果混用；若旧批次已删除完整数组，不能直接重算旧事件。

**要只运行三组参数估计：** 修改 PE 脚本顶部的 `RUN_ROOT`/`POPULATION_DIR` 后运行：

```bash
python run_three_case_pe.py
```

**要把已有后验重新画成 68%/95% 两条轮廓线，并补画高斯残差图：** 修改 `replot_corner.py` 顶部的目录后运行 `python replot_corner.py`，无需重新采样。原始、手动降噪和模型降噪三组都会更新 `corner.png` / `corner.pdf`，并在 `isolated_event/residual_gaussian/` 生成离事件区残差、事件窗口残差及共同尺度幅度对比图。完整流程运行时也会自动生成这些高斯残差诊断图。

默认输出均位于本文件夹的 `runs/multi_event_isolated/`：

**要检查三组后验是否包含注入真值：** 运行 `python check_posterior_intervals.py`。脚本直接读取已有的 `posterior_samples.csv`，无需 Bilby 或重新采样；多个种群时在顶部设置 `POPULATION_DIR`。终端打印每个参数是否落在 68%/95% 一维等尾可信区间，详细上下界保存到该种群 `isolated_event/bilby_pe/credible_interval_checks.csv`，同时输出 TXT/JSON。68% 使用 16%/84% 分位数，95% 使用 2.5%/97.5% 分位数；它们不是 corner 图的二维联合轮廓。周期角按已保存坐标计算，跨零边界风险在表中标记。

```text
runs/multi_event_isolated/
  summary.txt/json/csv
  popXXXXX/
    full_frame.npz
    isolated_event/
      event_timeseries.png        纯信号、原始、手动和模型的事件波形
      full_frame_timeseries.png   整段 2048 秒三组序列
      summary.txt/json/csv        事件与三组 SNR 汇总
      bilby_pe/
        original/
        manual/
        model/
          corner.png / corner.pdf
          posterior_samples.csv
          posterior_summary.json
          H1_psd.txt / L1_psd.txt
          pe_settings.json
        three_case_summary.json
```

从头生成时若 `RUN_ROOT` 已存在会拒绝覆盖；请修改输出目录，或使用复用设置。恢复 PE 时使用原有数据和相同配置。

事件筛选使用 GWFAST 理论 SNR；最终比较由 `snr_utils.py` 调用 `pycbc.filter.matched_filter` 计算复数匹配滤波 SNR，模板归一化使用 `pycbc.filter.sigmasq`，匹配滤波用的 PSD 由各组完整 2048 秒序列分别估计，包含事件区间。此次调整不改变 Bilby PE 的 PSD 或高斯残差的非事件区间诊断。H1/L1 在同一时间偏移处合成网络 SNR，并在允许的偏移范围内取最大值。GWFAST 筛选方法保持不变，与最终匹配滤波的定义不同。频带边界使用 PyCBC 原生的左闭右开频率索引，结果可能与旧手写实现略有差别。三组 PE 使用相同先验、模板、短片段和共同频带，各组 PSD 单独估计。先验依据注入真值设定，属于已知事件的局部恢复测试。模型输出的高斯似然为探索性分析，后验覆盖率尚未校准。corner 二维轮廓为 68%/95%。

**要上传服务器：** 上传整个 `population_workflow` 文件夹，工具模块现已全部放在本文件夹内，不再依赖父目录的旧流程代码。仍需保留 `scripts` 层的外部资源：

- `draw_hyperparameters_LHS_v7.py`、`draw_CBC_params_diff_seconds_no_snr_cut.py` 及它们依赖的 `utils` 等模块。
- 本地 `gwfast` 包和 `O4_mock.txt`。
- `scripts/best.pt` 或项目根目录的 `best.pt`。

Python 环境需 PyCBC，以及原有 Bilby、Dynesty、GWPy/GWF、LALSuite、PyTorch、NumPy、SciPy、Matplotlib、corner 及 GWFAST 依赖。在服务器运行流程的同一个 Python 环境安装：

```bash
python -m pip install pycbc
```

**要检查匹配滤波：** 运行 `python test_snr_utils.py`。未安装 PyCBC 时相关数值测试会跳过；正式流程会在生成数据之前明确报错，不会回退到手写算法。已有数据只需重新运行汇总脚本即可更新 SNR，无需重新生成数据或运行 PE。

`gwfast_snr.py`、`inference.py`、`snr_utils.py`、`waveform_plot_utils.py`、`pe_utils.py` 和 `denoiser_model.py` 是流程内部工具，无需单独运行。`test_snr_utils.py` 是轻量数值检查，不是生成入口。

此次严格 9–12 的 50 事件批次更新，服务器需同时上传 `run_50_event_snrs.py` 和 `run_population_denoise.py`，然后运行 `python run_50_event_snrs.py`。新输出目录与原来的 SNR≤12 目标筛选结果分开，不混用旧结果。
