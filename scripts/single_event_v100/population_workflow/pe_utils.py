"""Shared utilities for the population workflow."""
import numpy as np


CHIRP_MASS_FACTORS = (0.9, 1.1)


MASS_RATIO_FACTORS = (0.5, 1.5)


DISTANCE_FACTORS = (0.25, 4.0)


TIME_HALF_WIDTH = 0.1


CORNER_PARAMETERS = ['chirp_mass', 'mass_ratio', 'luminosity_distance',
                     'theta_jn', 'ra', 'dec', 'psi', 'phase', 'geocent_time']


def plot_posterior_corner(result, truth, out):
    """Draw exactly the 68% and 95% two-dimensional credible contours."""
    from pathlib import Path
    import matplotlib.pyplot as plt
    out = Path(out)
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


def mass_truth(injection):
    m1, m2 = injection['mass_1'], injection['mass_2']
    return dict(injection, chirp_mass=(m1*m2)**.6/(m1+m2)**.2, mass_ratio=m2/m1)


def build_priors(bilby, truth):
    U = bilby.core.prior.Uniform
    priors = bilby.core.prior.PriorDict()
    priors['chirp_mass'] = U(truth['chirp_mass']*CHIRP_MASS_FACTORS[0],
                             truth['chirp_mass']*CHIRP_MASS_FACTORS[1], name='chirp_mass', unit='solar_mass')
    priors['mass_ratio'] = U(max(.001, truth['mass_ratio']*MASS_RATIO_FACTORS[0]),
                            min(1., truth['mass_ratio']*MASS_RATIO_FACTORS[1]), name='mass_ratio')
    priors['luminosity_distance'] = U(truth['luminosity_distance']*DISTANCE_FACTORS[0],
                                     truth['luminosity_distance']*DISTANCE_FACTORS[1],
                                     name='luminosity_distance', unit='Mpc')
    priors['geocent_time'] = U(truth['geocent_time']-TIME_HALF_WIDTH,
                              truth['geocent_time']+TIME_HALF_WIDTH, name='geocent_time', unit='s')
    priors['theta_jn'] = bilby.core.prior.Sine(name='theta_jn')
    priors['ra'] = U(0, 2*np.pi, name='ra', boundary='periodic')
    priors['dec'] = bilby.core.prior.Cosine(name='dec')
    priors['psi'] = U(0, np.pi, name='psi', boundary='periodic')
    priors['phase'] = U(0, 2*np.pi, name='phase', boundary='periodic')
    for key in ['a_1', 'a_2', 'tilt_1', 'tilt_2', 'phi_12', 'phi_jl']:
        priors[key] = 0.0
    return priors


def check_duration(priors, config):
    # Do not silently wrap long low-mass templates around a 16s FFT segment.
    import lal
    import lalsimulation as ls
    mc = priors['chirp_mass'].minimum
    max_before, max_after = 0., 0.
    for q in np.linspace(priors['mass_ratio'].minimum, priors['mass_ratio'].maximum, 32):
        m1 = mc*(1+q)**.2/q**.6 * lal.MSUN_SI
        m2 = m1*q
        before = ls.SimInspiralChirpTimeBound(config['minimum_frequency'], m1, m2, 0., 0.)
        # Ringdown duration grows with mass; include upper mass end as well.
        for factor in [1., priors['chirp_mass'].maximum/mc]:
            after = ls.SimInspiralMergeTimeBound(m1*factor, m2*factor) + ls.SimInspiralRingdownTimeBound(
                (m1+m2)*factor, ls.SimInspiralFinalBlackHoleSpinBound(0., 0.))
            max_after = max(max_after, float(after))
        max_before = max(max_before, float(before))
    pre_available = priors['geocent_time'].minimum-config['start_time']
    post_available = config['start_time']+config['duration']-priors['geocent_time'].maximum
    if max_before+.25 > pre_available or max_after+.25 > post_available:
        raise ValueError(f'Template prior may exceed this short segment: need before/after '
                         f'{max_before+.25:.3f}/{max_after+.25:.3f}s, available '
                         f'{pre_available:.3f}/{post_available:.3f}s. Re-extract with more '
                         'PADDING_SECONDS, or narrow the mass/time prior explicitly.')
