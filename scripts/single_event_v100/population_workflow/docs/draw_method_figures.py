"""Render two method diagrams without running scientific calculations."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).resolve().parent
INK, MUTED, BLUE, GREEN = '#183149', '#54697c', '#326cc1', '#198878'


def label(ax, x, y, s, size=13, color=INK, bold=False, ha='left'):
    ax.text(x, y, s, ha=ha, va='center', fontsize=size, color=color,
            weight='bold' if bold else 'normal', linespacing=1.65)


def canvas(title, subtitle):
    names = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ['Microsoft YaHei', 'Noto Sans CJK SC', 'SimHei'] if f in names), None)
    if font is None:
        raise RuntimeError('Chinese font required')
    plt.rcParams.update({'font.family': font, 'axes.unicode_minus': False})
    fig = plt.figure(figsize=(16, 9), facecolor='white')
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 16), ylim=(0, 9))
    ax.axis('off')
    label(ax, .65, 8.48, title, 27, bold=True)
    label(ax, .67, 7.96, subtitle, 12.5, MUTED)
    return fig, ax


def card(ax, x, y, w, h, title, body, color=BLUE, face='#f1f6fd', size=11.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.12',
                              fc=face, ec='#d7e2ed', lw=1.1))
    label(ax, x+.2, y+h-.30, title, 15, color, True)
    label(ax, x+.2, y+(h-.48)/2, body, size)


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>',
                                mutation_scale=17, color='#8298ad', lw=1.5))


def save(fig, name):
    fig.savefig(OUT/name, dpi=240, facecolor='white')
    plt.close(fig)
    print(OUT/name)


def matched_filter_figure():
    fig, ax = canvas('匹配滤波怎样计算 SNR', '单个探测器的内部计算  /  同一事件窗口的数据与真值模板  /  PyCBC')
    label(ax, .68, 7.44, '输入：事件数据 d(t) + 纯事件模板 h(t) + 本组 PSD Sn(f) + 采样率 fs + 分析频带', 13.5)
    xs, w, h = [.67, 5.75, 10.83], 4.5, 1.44
    card(ax, xs[0], 5.54, w, h, '01  加窗，减弱边缘突变', '数据与模板乘相同的 Tukey 窗\nscipy.signal.windows.tukey')
    card(ax, xs[1], 5.54, w, h, '02  FFT：时间域 → 频率域', '得到频域数据 d_fft(f) 和模板 h_fft(f)\npycbc.types.TimeSeries\n.to_frequencyseries()')
    card(ax, xs[2], 5.54, w, h, '03  模板相关与 PSD 加权', '指定频带内计算 h_fft*(f) d_fft(f) / Sn(f)\npycbc.filter.matchedfilter.correlate')
    card(ax, xs[2], 3.54, w, h, '04  逆 FFT：得到相关曲线', '加权频域相关 → 各时间偏移的 z(τ)\npycbc.fft.ifft（含归一化系数）')
    card(ax, xs[1], 3.54, w, h, '05  除以模板范数', 'ρ(τ) = z(τ) / σh；输出复数 SNR\nσh² 由 pycbc.filter.sigmasq 计算')
    card(ax, xs[0], 3.54, w, h, '06  在事件附近读取 SNR', '时间偏移 τ 在 ±0.1 s 范围内取值\n|ρ(τ)| 表示该偏移处的 SNR 幅值', GREEN, '#eff8f5')
    arrow(ax, 5.23, 6.25, 5.69, 6.25)
    arrow(ax, 10.31, 6.25, 10.77, 6.25)
    arrow(ax, 13.08, 5.49, 13.08, 5.03)
    arrow(ax, 10.77, 4.25, 10.3, 4.25)
    arrow(ax, 5.69, 4.25, 5.23, 4.25)
    label(ax, .68, 3.12, '调用入口：pycbc.filter.matched_filter → matched_filter_core → 频域相关、PSD 加权、逆 FFT、归一化', 11.5, MUTED)
    formula = lambda s: s.replace('@', chr(92))
    label(ax, .68, 2.49, formula(r'$z(@tau)=4@int_{f_{@min}}^{f_{@max}}@frac{@tilde h^*(f)@tilde d(f)}{S_n(f)}e^{2@pi if@tau}@,df$'), 20)
    label(ax, 9.35, 2.49, formula(r'$@sigma_h^2=4@int_{f_{@min}}^{f_{@max}}@frac{|@tilde h(f)|^2}{S_n(f)}@,df$'), 20)
    label(ax, .68, 1.73, '参数怎么理解', 14, bold=True)
    label(ax, .68, 1.08, 'd：含噪事件数据；h：已知纯事件模板；*：复共轭\nSn：功率谱密度；噪声大的频率权重更低', 12, MUTED)
    label(ax, 8.18, 1.08, 'fs：采样率（当前 2048 Hz）；fmin/fmax：共同分析频带\nτ：相对注入时刻的偏移；σh：模板归一化因子', 12, MUTED)
    label(ax, .68, .31, '本项目：PSD 由各组完整 2048 s 数据经 Welch 估计；H1/L1 分别得到复数 ρ，再在同一 τ 合成网络 SNR。', 10.8, MUTED)
    save(fig, '匹配滤波SNR内部原理.png')


def whole_workflow_figure():
    fig, ax = canvas('从种群数据到降噪评估与参数估计', '标准 run_all.py 流程  /  模型看完整序列，事件分析看相同短片段')
    xs, w = [.67, 5.75, 10.83], 4.5
    card(ax, xs[0], 6.24, w, 1.34, '01  采样种群与筛选目标', '超参数 → CBC 参数 → GWFAST SNR\n注入 SNR < 12；目标 9 < SNR < 12 且孤立', size=11.2)
    card(ax, xs[1], 6.24, w, 1.34, '02  合成完整原始数据', '全部合格事件 S + 原始强度噪声 n\nO4_mock.txt ASD；H1/L1；2048 s')
    card(ax, xs[2], 6.24, w, 1.34, '03  模型处理完整序列', '预处理 → best.pt → 恢复 strain 单位\n两通道输入形状：(1, 2, 4194304)')
    arrow(ax, 5.23, 6.91, 5.69, 6.91)
    arrow(ax, 10.31, 6.91, 10.77, 6.91)
    label(ax, .68, 5.87, '构建三组完整数据：保留所有合格事件，仅噪声处理方式不同', 12.3, MUTED)
    for i, (title, body, color, face) in enumerate([
        ('原始序列', 'S + n；保留原始噪声强度', '#ad662f', '#fff6ee'),
        ('手动降噪序列', 'S + 0.1 n；事件信号不缩小', BLUE, '#f1f6fd'),
        ('模型降噪序列', '模型对完整 S + n 的输出', GREEN, '#eff8f5')]):
        card(ax, xs[i], 4.56, w, 1.03, title, body, color, face)
        arrow(ax, xs[i]+w/2, 4.5, xs[i]+w/2, 4.12)
    ax.add_patch(FancyBboxPatch((.67, 3.31), 14.66, .76,
        boxstyle='round,pad=0.02,rounding_size=0.12', fc='#eef2f8', ec='#d7e2ed'))
    label(ax, 8, 3.79, '04  按物理波形时长与余量，截取同一孤立事件短片段', 16, bold=True, ha='center')
    label(ax, 8, 3.49, '共同 parent_sample_bounds；标准流程窗口不与其他注入事件重叠；纯事件模板另作参照', 11.5, MUTED, ha='center')
    for x in xs:
        arrow(ax, x+w/2, 3.26, x+w/2, 2.88)
    card(ax, xs[0], .99, w, 1.84, '05A  三组匹配滤波 SNR', '同一短片段 + 同一纯事件模板\nPSD：各组全段 2048 s（含事件）\nPyCBC → H1/L1 同偏移合成网络 SNR\n输出：summary 与三组 SNR 比值', size=11.4)
    card(ax, xs[1], .99, w, 1.84, '05B  波形图与残差诊断', '事件波形图 + 整段 2048 s 波形图\n残差 = 数据 − 选中事件真值模板\n事件窗口分布 + 排除全部事件的背景分布\n输出：波形图、高斯残差图与统计', size=11.2)
    card(ax, xs[2], .99, w, 1.84, '05C  三组 Bilby 参数估计', '似然数据：相同事件短片段\nPSD：全段剔除全部事件及余量后估计\n共同先验和波形 → Dynesty 后验采样\n输出：后验样本、corner（68% / 95%）', GREEN, '#eff8f5', size=11.2)
    label(ax, .68, .55, 'SNR、绘图与 PE 是并行的分析分支：PE 直接使用事件数据和 PSD，不把匹配滤波 SNR 当作输入。', 11.2, MUTED)
    label(ax, .68, .22, '“孤立”仅约束目标窗口；完整序列仍含其他合格事件。此图不代表不要求孤立的 50 事件批量测试流程。', 10.5, MUTED)
    save(fig, '种群降噪与事件分析完整流程.png')


if __name__ == '__main__':
    matched_filter_figure()
    whole_workflow_figure()
