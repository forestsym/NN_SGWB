from dataclasses import dataclass
from typing import Optional
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

@dataclass
class PreprocessConfig:
    fs: int = 2048
    fmin: float = 20.0
    fmax: float = 512.0
    use_whitening: bool = True
    eps: float = 1e-12


class FixedASDWhitening:
    """Fixed linear FFT-domain bandpass + ASD whitening.

    The transform is intentionally simple and exactly invertible inside the
    selected band. It operates on time-domain waveforms, not on frequency-domain
    features. The neural network still receives and outputs 1-D time series.
    """
    def __init__(self, asd_file: Optional[str], cfg: PreprocessConfig):
        self.cfg = cfg
        self.asd_file = asd_file
        self.freq_asd = None
        self.asd = None
        if cfg.use_whitening:
            if asd_file is None:
                raise ValueError("--asd-file is required when --use-whitening true")
            arr = np.loadtxt(asd_file, comments="#")
            if arr.ndim != 2 or arr.shape[1] < 2:
                raise ValueError(f"Bad ASD file: {asd_file}")
            self.freq_asd = arr[:, 0].astype(np.float64)
            self.asd = arr[:, 1].astype(np.float64)

    def _gain(self, n: int) -> np.ndarray:
        freqs = np.fft.rfftfreq(n, d=1.0 / self.cfg.fs)
        band = (freqs >= self.cfg.fmin) & (freqs <= self.cfg.fmax)
        gain = np.zeros_like(freqs, dtype=np.float64)
        if self.cfg.use_whitening:
            asd_i = np.interp(freqs, self.freq_asd, self.asd, left=np.inf, right=np.inf)
            valid = np.isfinite(asd_i) & (asd_i > 0) & band
            gain[valid] = 1.0 / (asd_i[valid] + self.cfg.eps * np.nanmedian(self.asd))
        else:
            gain[band] = 1.0
        # Avoid DC/Nyquist surprises
        gain[0] = 0.0
        return gain.astype(np.float64)

    def transform_np(self, x: np.ndarray) -> np.ndarray:
        """x shape [C,T] or [T]. Return transformed time-domain array."""
        x = np.asarray(x, dtype=np.float64)
        orig_shape = x.shape
        if x.ndim == 1:
            x2 = x[None, :]
        else:
            x2 = x
        n = x2.shape[-1]
        gain = self._gain(n)
        X = np.fft.rfft(x2, axis=-1)
        y = np.fft.irfft(X * gain[None, :], n=n, axis=-1)
        y = y.astype(np.float32)
        return y[0] if len(orig_shape) == 1 else y

    def inverse_np(self, y: np.ndarray) -> np.ndarray:
        """Approximate inverse transform inside the passband; outside band is zero."""
        y = np.asarray(y, dtype=np.float64)
        orig_shape = y.shape
        if y.ndim == 1:
            y2 = y[None, :]
        else:
            y2 = y
        n = y2.shape[-1]
        gain = self._gain(n)
        inv = np.zeros_like(gain)
        mask = gain > 0
        inv[mask] = 1.0 / gain[mask]
        Y = np.fft.rfft(y2, axis=-1)
        x = np.fft.irfft(Y * inv[None, :], n=n, axis=-1)
        x = x.astype(np.float32)
        return x[0] if len(orig_shape) == 1 else x


def robust_rms(x: np.ndarray, axis=-1, keepdims=True, eps=1e-8) -> np.ndarray:
    # For whitened data RMS is numerically well-behaved; percentile clipping
    # prevents a rare segment from setting a pathological scale.
    rms = np.sqrt(np.mean(x.astype(np.float64) ** 2, axis=axis, keepdims=keepdims))
    return np.maximum(rms, eps).astype(np.float32)


# -----------------------------
class ConvBlock(nn.Module):
    def __init__(self, cin, cout, kernel=15, stride=1, groups=8):
        super().__init__()
        pad = kernel // 2
        g = min(groups, cout)
        while cout % g != 0 and g > 1:
            g -= 1
        self.net = nn.Sequential(
            nn.Conv1d(cin, cout, kernel, stride=stride, padding=pad),
            nn.GroupNorm(g, cout),
            nn.GELU(),
            nn.Conv1d(cout, cout, kernel, stride=1, padding=pad),
            nn.GroupNorm(g, cout),
            nn.GELU(),
        )
        self.skip = nn.Conv1d(cin, cout, 1, stride=stride) if (cin != cout or stride != 1) else nn.Identity()

    def forward(self, x):
        return self.net(x) + self.skip(x)


class WaveUNetDenoiser(nn.Module):
    def __init__(self, in_ch=2, out_ch=2, base=32, depth=6, kernel=15, use_lstm=True):
        super().__init__()
        self.depth = depth
        self.stem = ConvBlock(in_ch, base, kernel=kernel)
        enc = []
        ch = base
        skips = [base]
        for i in range(depth):
            out = base * (2 ** min(i + 1, 4))
            enc.append(ConvBlock(ch, out, kernel=kernel, stride=2))
            ch = out
            skips.append(ch)
        self.enc = nn.ModuleList(enc)
        self.use_lstm = use_lstm
        if use_lstm:
            self.lstm = nn.LSTM(input_size=ch, hidden_size=ch // 2, num_layers=2,
                                batch_first=True, bidirectional=True, dropout=0.1)
            self.lstm_proj = nn.Conv1d(ch, ch, 1)
        dec = []
        for i in range(depth):
            skip_ch = skips[-(i + 2)]  # skip from previous resolution
            dec_in = ch + skip_ch
            out = skip_ch
            dec.append(nn.ModuleDict({
                "up": nn.ConvTranspose1d(ch, ch, kernel_size=4, stride=2, padding=1),
                "block": ConvBlock(dec_in, out, kernel=kernel),
            }))
            ch = out
        self.dec = nn.ModuleList(dec)
        self.head = nn.Sequential(
            nn.Conv1d(base, base, kernel_size=kernel, padding=kernel//2),
            nn.GELU(),
            nn.Conv1d(base, out_ch, kernel_size=1),
        )

    def forward(self, x):
        # Pad to divisible by 2^depth, then crop back.
        T0 = x.shape[-1]
        div = 2 ** self.depth
        pad = (div - T0 % div) % div
        if pad:
            x = F.pad(x, (0, pad))
        skips = []
        x = self.stem(x)
        skips.append(x)
        for layer in self.enc:
            x = layer(x)
            skips.append(x)
        if self.use_lstm:
            z = x.transpose(1, 2)
            z, _ = self.lstm(z)
            z = z.transpose(1, 2)
            x = x + self.lstm_proj(z)
        for i, d in enumerate(self.dec):
            x = d["up"](x)
            skip = skips[-(i + 2)]
            if x.shape[-1] != skip.shape[-1]:
                # center crop/pad for odd lengths
                minT = min(x.shape[-1], skip.shape[-1])
                x = x[..., :minT]
                skip = skip[..., :minT]
            x = torch.cat([x, skip], dim=1)
            x = d["block"](x)
        y = self.head(x)
        return y[..., :T0]


# -----------------------------
