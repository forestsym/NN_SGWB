"""Shared utilities for the population workflow."""
import numpy as np


PSD_FFT_SECONDS = 8.0


TAPER_ALPHA = 0.02


def require_pycbc():
    """Fail before generation/inference when the matched-filter backend is missing."""
    try:
        import pycbc
        from pycbc.filter import matched_filter, sigmasq
        from pycbc.filter.matchedfilter import get_cutoff_indices
        from pycbc.types import FrequencySeries, TimeSeries
    except ImportError as exc:
        raise ImportError(
            'PyCBC matched filtering is required. In the same Python environment run: '
            'python -m pip install pycbc. Original import error: ' + str(exc)
        ) from exc
    return pycbc.__version__


def estimate_psd(values, fs, regions):
    from scipy.signal import welch
    nperseg = int(round(PSD_FFT_SECONDS*fs))
    if nperseg < 4:
        raise ValueError('PSD FFT length is too short')
    noverlap = nperseg//2
    total, weight = None, 0
    for a, b in regions:
        if b-a < nperseg:
            continue
        f, psd = welch(values[a:b], fs=fs, window='hann', nperseg=nperseg,
                       noverlap=noverlap, detrend='constant', scaling='density')
        segments = 1+(b-a-nperseg)//(nperseg-noverlap)
        total = psd*segments if total is None else total+psd*segments
        weight += segments
    if weight < 8:
        raise ValueError('Need at least 8 off-source Welch segments to estimate noise PSD')
    return f, total/weight, weight


def matched_filter(template, data, fs, psd_f, psd, fmin, fmax):
    """Return PyCBC's complex SNR array and the template's optimal SNR.

    Both inputs share the same time window and the template's physical event time.
    Therefore index zero is zero relative lag; negative lags wrap at the end.
    Cutoff bins follow PyCBC's native [kmin, kmax) convention.
    """
    require_pycbc()
    from pycbc.filter import matched_filter as pycbc_matched_filter, sigmasq
    from pycbc.filter.matchedfilter import get_cutoff_indices
    from pycbc.types import FrequencySeries, TimeSeries
    from scipy.signal.windows import tukey
    template = np.asarray(template, dtype=np.float64)
    data = np.asarray(data, dtype=np.float64)
    psd_f, psd = np.asarray(psd_f, dtype=np.float64), np.asarray(psd, dtype=np.float64)
    if (data.ndim != 1 or template.shape != data.shape or len(data) < 4
            or len(data) % 2 or not np.isfinite(data).all() or not np.isfinite(template).all()):
        raise ValueError('Template/data must be aligned, finite, even-length 1D arrays')
    if not np.isfinite([fs, fmin, fmax]).all() or not 0 < fmin < fmax <= fs / 2:
        raise ValueError('Require finite 0 < fmin < fmax <= fs/2')
    if (psd_f.ndim != 1 or psd.shape != psd_f.shape or len(psd_f) < 2
            or not np.isfinite(psd_f).all() or np.any(np.diff(psd_f) <= 0)):
        raise ValueError('PSD frequencies must be finite, increasing and aligned with PSD values')
    if not np.isfinite(TAPER_ALPHA) or not 0 <= TAPER_ALPHA <= 1:
        raise ValueError('Require 0 <= TAPER_ALPHA <= 1')
    n = len(data)
    df = fs / n
    kmin, kmax = get_cutoff_indices(fmin, fmax, df, n)
    # Only the integration band must have PSD support. Do not extrapolate it.
    if kmin * df < psd_f[0] or (kmax - 1) * df > psd_f[-1]:
        raise ValueError('PSD does not cover the matched-filter frequency bins')
    frequencies = np.arange(n // 2 + 1) * df
    noise = np.interp(frequencies, psd_f, psd)
    if not np.isfinite(noise[kmin:kmax]).all() or np.any(noise[kmin:kmax] <= 0):
        raise ValueError('Nonpositive residual PSD; cannot assign a finite SNR')
    # PyCBC reads only the integration band. Use harmless finite values outside it.
    noise[:kmin], noise[kmax:] = 1., 1.
    noise_series = FrequencySeries(noise, delta_f=df)
    window = tukey(n, alpha=TAPER_ALPHA)
    h = TimeSeries(template * window, delta_t=1. / fs, epoch=0).to_frequencyseries()
    d = TimeSeries(data * window, delta_t=1. / fs, epoch=0).to_frequencyseries()
    cutoffs = dict(low_frequency_cutoff=fmin, high_frequency_cutoff=fmax)
    norm2 = float(sigmasq(h, psd=noise_series, **cutoffs))
    if not np.isfinite(norm2) or norm2 <= 0:
        raise ValueError('Invalid template norm')
    rho = pycbc_matched_filter(h, d, psd=noise_series, sigmasq=norm2, **cutoffs).numpy()
    if len(rho) != n or not np.isfinite(rho).all():
        raise ValueError('Invalid PyCBC matched-filter output')
    return rho, float(np.sqrt(norm2))
