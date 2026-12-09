"""Redraw all three saved Bilby posteriors without rerunning sampling."""
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
RUN_ROOT = HERE / 'runs' / 'multi_event_isolated'
POPULATION_DIR = None  # Set to a popXXXXX folder if there are multiple populations.
CORNER_PARAMETERS = ['chirp_mass', 'mass_ratio', 'luminosity_distance',
                     'theta_jn', 'ra', 'dec', 'psi', 'phase', 'geocent_time']


def mass_truth(injection):
    m1, m2 = injection['mass_1'], injection['mass_2']
    return dict(injection, chirp_mass=(m1*m2)**.6/(m1+m2)**.2, mass_ratio=m2/m1)


def plot_corner(result, truth, out):
    import matplotlib.pyplot as plt
    fig = result.plot_corner(
        parameters=CORNER_PARAMETERS, truths=[truth[k] for k in CORNER_PARAMETERS],
        save=False, levels=(.68, .95), plot_contours=True,
        fill_contours=False, no_fill_contours=True, plot_density=False,
        plot_datapoints=False, contour_kwargs={'linewidths': 1.3},
        quantiles=[.16, .5, .84], title_quantiles=[.16, .5, .84],
        show_titles=True, color='#245b91', truth_color='#c43c39')
    if fig is None:
        raise RuntimeError('Bilby did not return a corner figure')
    fig.suptitle('2D credible contours: 68% and 95% | 1D titles: median and 68% interval',
                 fontsize=14, y=1.01)
    for extension in ('png', 'pdf'):
        fig.savefig(out / f'corner.{extension}', bbox_inches='tight', dpi=180)
    plt.close(fig)


def main():
    import matplotlib
    matplotlib.use('Agg')
    import bilby
    from residual_gaussian import make_plots
    from run_three_case_pe import find_population
    folder = Path(POPULATION_DIR) if POPULATION_DIR is not None else find_population(RUN_ROOT)
    if not folder.is_absolute():
        folder = HERE / folder
    meta = json.loads((folder / 'isolated_event/event_metadata.json').read_text(encoding='utf-8'))
    truth = mass_truth(meta['injection_parameters'])
    residual_dir = make_plots(folder)
    print(f'Gaussian residual diagnostics: {residual_dir}', flush=True)
    for name in ('original', 'manual', 'model'):
        out = folder / 'isolated_event' / 'bilby_pe' / name
        candidates = [out / f'{name}_result{suffix}'
                      for suffix in ('.json', '.json.gz', '.hdf5', '.h5')]
        filename = next((p for p in candidates if p.is_file()), None)
        if filename is None:
            raise FileNotFoundError(f'No completed Bilby result for {name}: {out}')
        result = bilby.core.result.read_in_result(filename=str(filename))
        plot_corner(result, truth, out)
        print(f'{name}: {out / "corner.png"}', flush=True)


if __name__ == '__main__':
    main()
