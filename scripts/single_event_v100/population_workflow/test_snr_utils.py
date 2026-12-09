"""Numerical checks without GWpy, model weights or scientific data files."""
import unittest
import importlib.util
import numpy as np
import snr_utils as snr


class MatchedFilterChecks(unittest.TestCase):
    def setUp(self):
        self.fs = 256.
        self.n = 65536
        self.t = np.arange(self.n)/self.fs
        center = self.n/(2*self.fs)
        self.h = np.exp(-((self.t-center)/.3)**2)*np.cos(2*np.pi*50*(self.t-center))
        self.f = np.fft.rfftfreq(self.n, 1/self.fs)
        self.psd = np.full(len(self.f), 2/self.fs)

    @unittest.skipUnless(importlib.util.find_spec('pycbc'), 'PyCBC is not installed')
    def test_exact_injection_and_time_shift(self):
        rho, norm = snr.matched_filter(self.h, self.h, self.fs, self.f, self.psd, 20., 100.)
        self.assertAlmostEqual(rho[0].real, norm, places=10)
        self.assertAlmostEqual(rho[0].imag, 0., places=10)
        shifted, _ = snr.matched_filter(self.h, np.roll(self.h, 7), self.fs,
                                         self.f, self.psd, 20., 100.)
        self.assertEqual(int(np.argmax(abs(shifted))), 7)

    @unittest.skipUnless(importlib.util.find_spec('pycbc'), 'PyCBC is not installed')
    def test_noise_scaling_and_template_normalization(self):
        noise = np.random.default_rng(12).normal(size=self.n)
        rho, norm = snr.matched_filter(self.h, self.h+noise, self.fs,
                                      self.f, self.psd, 20., 100.)
        reduced, reduced_norm = snr.matched_filter(self.h, self.h+.1*noise, self.fs,
                                                   self.f, .01*self.psd, 20., 100.)
        self.assertAlmostEqual(reduced_norm/norm, 10., places=10)
        self.assertAlmostEqual(abs((reduced[0]-rho[0])-9*norm), 0., places=9)
        scaled_template, _ = snr.matched_filter(3*self.h, self.h+noise, self.fs,
                                               self.f, self.psd, 20., 100.)
        np.testing.assert_allclose(scaled_template, rho, atol=1e-12)

    @unittest.skipUnless(importlib.util.find_spec('pycbc'), 'PyCBC is not installed')
    def test_direct_pycbc_agreement(self):
        from pycbc.filter import matched_filter, sigmasq
        from pycbc.types import TimeSeries, FrequencySeries
        from scipy.signal.windows import tukey
        data = self.h + np.random.default_rng(3).normal(size=self.n)
        window = tukey(self.n, alpha=snr.TAPER_ALPHA)
        h = TimeSeries(self.h * window, delta_t=1/self.fs).to_frequencyseries()
        d = TimeSeries(data * window, delta_t=1/self.fs).to_frequencyseries()
        psd = FrequencySeries(self.psd, delta_f=self.fs/self.n)
        cutoffs = dict(low_frequency_cutoff=20.123, high_frequency_cutoff=99.789)
        norm2 = sigmasq(h, psd=psd, **cutoffs)
        expected = matched_filter(h, d, psd=psd, sigmasq=norm2, **cutoffs).numpy()
        actual, norm = snr.matched_filter(self.h, data, self.fs, self.f, self.psd,
                                          20.123, 99.789)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
        self.assertAlmostEqual(norm, np.sqrt(norm2), places=10)

    def test_offsource_psd(self):
        noise = np.random.default_rng(42).normal(size=self.n)
        a, b = int(120*self.fs), int(136*self.fs)
        regions = [(0, a), (b, self.n)]
        self.assertTrue(all(end <= a or start >= b for start, end in regions))
        f, psd, count = snr.estimate_psd(noise, self.fs, regions)
        _, reduced, count2 = snr.estimate_psd(.1*noise, self.fs, regions)
        self.assertGreaterEqual(count, 8)
        self.assertEqual(count, count2)
        np.testing.assert_allclose(reduced, .01*psd, rtol=1e-12)
        self.assertLess(abs(np.trapz(psd, f)-1.), .05)


if __name__ == '__main__':
    unittest.main()
