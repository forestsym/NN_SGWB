"""Shared utilities for the population workflow."""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ASD_FILE = ROOT / "O4_mock.txt"


REFERENCE_FREQUENCY = 25.0


WAVEFORM_APPROXIMANT = 'IMRPhenomXAS'


SNR_FREQUENCY_POINTS = 1000


FIELDS = 'tc m1 m2 z dL ra dec psi phi_c iota'.split()


def build_snr_network(fmin, fmax):
    # Use the repository-local GWFAST, as calculate_frame_event_snrs_gwfast.py does.
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from gwfast import gwfastGlobals as glob
    from gwfast.network import DetNet
    from gwfast.signal import GWSignal
    from gwfast.waveforms import LAL_WF
    waveform = LAL_WF(WAVEFORM_APPROXIMANT, fRef=REFERENCE_FREQUENCY)
    signals = {}
    for name in ('H1', 'L1'):
        d = glob.detectors[name]
        signals[name] = GWSignal(
            waveform, psd_path=str(ASD_FILE), detector_shape=d['shape'],
            det_lat=d['lat'], det_long=d['long'], det_xax=d['xax'],
            verbose=False, is_ASD=True, useEarthMotion=False,
            fmin=fmin, fmax=fmax, IntTablePath=None)
    return DetNet(signals, verbose=False)


def frequency_domain_snrs(network, parameters):
    from gwfast import gwfastUtils as utils
    p = parameters
    m1, m2 = p['mass_1'], p['mass_2']
    values = dict(Mc=(m1*m2)**.6/(m1+m2)**.2, eta=m1*m2/(m1+m2)**2,
                  dL=p['luminosity_distance']/1000., theta=np.pi/2-p['dec'],
                  phi=p['ra'], iota=p['theta_jn'], psi=p['psi'],
                  tcoal=float(np.asarray(utils.GPSt_to_GMST_alt(p['geocent_time']))),
                  Phicoal=p['phase'], chi1z=0., chi2z=0.)
    result = network.SNR({k: np.atleast_1d(v) for k, v in values.items()},
                         res=SNR_FREQUENCY_POINTS, return_all=True)
    snrs = {name: float(np.asarray(result[key]).reshape(-1)[0])
            for name, key in [('snr_H1', 'H1'), ('snr_L1', 'L1'), ('snr_network', 'net')]}
    if not all(np.isfinite(v) and v >= 0 for v in snrs.values()):
        raise ValueError('Invalid GWFAST SNR')
    return snrs
