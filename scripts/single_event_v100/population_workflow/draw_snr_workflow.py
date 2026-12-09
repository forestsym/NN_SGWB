"""Create a 16:9 presentation figure describing the current SNR workflow."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = Path(__file__).resolve().parent
OUTPUT_DIR = HERE / 'figures'
DPI = 240


def main():
    fonts = ['Microsoft YaHei', 'Noto Sans CJK SC', 'SimHei', 'WenQuanYi Micro Hei']
    available = {f.name for f in font_manager.fontManager.ttflist}
    selected = next((f for f in fonts if f in available), None)
    if selected is None:
        raise RuntimeError('Install a Chinese font such as Noto Sans CJK SC first')
    plt.rcParams.update({'font.family': selected, 'axes.unicode_minus': False,
                         'svg.fonttype': 'path', 'pdf.fonttype': 42})
    fig = plt.figure(figsize=(16, 9), facecolor='#f7f9fc')
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 16), ylim=(0, 9))
    ax.axis('off')
    ink, muted = '#172c45', '#5d6d7f'

    def text(x, y, s, size=14, color=ink, weight='normal', ha='left'):
        return ax.text(x, y, s, fontsize=size, color=color, weight=weight,
                       ha=ha, va='center', linespacing=1.65)

    def box(x, y, w, h, face='white', edge='#dce4ef'):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.015,rounding_size=0.16',
                                   fc=face, ec=edge, lw=1.2))

    def arrow(x1, y1, x2, y2, color='#91a0b3'):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>',
                                     mutation_scale=17, lw=1.6, color=color))

    text(.65, 8.35, '三组数据的匹配滤波与网络 SNR', size=27, weight='bold')
    text(.67, 7.84, '已知事件模板的恢复测试  /  H1 + L1  /  2048 秒完整序列', size=13, color=muted)
    # Shared template: the same injected event is used in every comparison.
    box(8.05, 7.05, 7.25, .47, '#eaf0fa', '#d4dff0')
    text(11.68, 7.29, '共同模板：选中事件的注入波形（H1、L1 各自投影）', 11.5, ha='center')

    xs, ws = [.65, 4.62, 8.57, 12.55], [3.35, 3.35, 3.35, 2.75]
    titles = ['01  输入数据', '02  估计 PSD', '03  匹配滤波', '04  网络合成']
    for x, title in zip(xs, titles):
        text(x, 6.72, title, 15, weight='bold')
    rows = [
        (5.04, '#b9672e', '#fff6ee', '原始数据', '全部注入信号 + 原始噪声'),
        (3.47, '#436fc0', '#f0f5ff', '手动降噪', '全部注入信号 + 0.1 × 噪声'),
        (1.90, '#258772', '#edf8f4', '模型降噪', '完整原始数据的模型输出'),
    ]
    for y, color, pale, name, desc in rows:
        cy = y + .61
        for x, w in zip(xs, ws):
            box(x, y, w, 1.22, pale, color+'70')
        text(xs[0]+.20, y+.85, name, 16, color, 'bold')
        text(xs[0]+.20, y+.40, desc, 11.5)
        text(xs[1]+.20, y+.86, '整段 2048 s，包含事件', 13, weight='bold')
        text(xs[1]+.20, y+.39, 'Welch：8 s 分段 · 50% 重叠', 11.2, muted)
        text(xs[2]+.20, y+.86, '同一模板 + 本组 PSD', 13, weight='bold')
        text(xs[2]+.20, y+.39, '得到 H1、L1 复数 SNR 曲线', 11.2, muted)
        text(xs[3]+.18, y+.86, '合成网络 SNR', 13, weight='bold')
        text(xs[3]+.18, y+.39, '±0.1 s 内取最大值', 11.5, muted)
        for i in range(3):
            arrow(xs[i]+ws[i]+.06, cy, xs[i+1]-.08, cy, color)
    # Methods and definition below the three independent paths.
    text(.67, 1.35, '核心库与函数', 12.5, weight='bold')
    text(.67, .96, 'scipy.signal.welch  →  pycbc.filter.sigmasq  →  pycbc.filter.matched_filter', 11.6, muted)
    formula = '$@rho_{@mathrm{net}}(@tau)=@sqrt{|@rho_{@mathrm{H1}}(@tau)|^2+|@rho_{@mathrm{L1}}(@tau)|^2}$'.replace('@', chr(92))
    text(10.77, 1.31, formula, 18, ha='center')
    text(10.77, .83, '两个探测器使用同一时间偏移 τ', 11.5, muted, ha='center')
    ax.plot([.65, 15.3], [.59, .59], color='#dce4ef', lw=1)
    text(.67, .29, '三组、两台探测器分别估计 PSD；共同分析频带由配置确定。前期 GWFAST 理论 SNR 筛选属于独立步骤。', 10.6, muted)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for suffix in ('png', 'svg', 'pdf'):
        path = OUTPUT_DIR / f'matched_filter_snr_workflow.{suffix}'
        fig.savefig(path, dpi=DPI, facecolor=fig.get_facecolor())
        print(path)
    plt.close(fig)


if __name__ == '__main__':
    main()
