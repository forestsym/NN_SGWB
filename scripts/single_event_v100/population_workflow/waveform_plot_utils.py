"""Shared utilities for the population workflow."""
import numpy as np


AXIS_TAIL_ENERGY_FRACTION = 0.001


AXIS_PADDING_SECONDS = 0.1


MIN_AXIS_DURATION_SECONDS = 0.5


def bandpass(values, fs, fmin, fmax):
    """Filter the complete frame before cropping, matching existing diagnostics."""
    freq = np.fft.rfftfreq(len(values), 1 / fs)
    spectrum = np.fft.rfft(values)
    spectrum[(freq < fmin) | (freq > fmax)] = 0
    return np.fft.irfft(spectrum, n=len(values))


def display_bounds(values, fs, bounds):
    """Find each trace's own display window inside the requested view."""
    start, end = bounds
    local = values[start:end]
    scale = float(np.max(np.abs(local)))
    if scale == 0:
        return start, end
    cumulative = np.cumsum((local / scale) ** 2)
    tail = AXIS_TAIL_ENERGY_FRACTION * cumulative[-1]
    lo = start + int(np.searchsorted(cumulative, tail))
    hi = start + int(np.searchsorted(cumulative, cumulative[-1] - tail)) + 1
    padding = int(np.ceil(AXIS_PADDING_SECONDS * fs))
    lo, hi = max(start, lo - padding), min(end, hi + padding)
    length = min(end - start, max(hi - lo, int(np.ceil(MIN_AXIS_DURATION_SECONDS * fs))))
    lo = min(max(start, lo - (length - (hi - lo)) // 2), end - length)
    return lo, lo + length
