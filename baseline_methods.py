import numpy as np
from scipy.fft import fft, fft2, fftshift, ifftshift, ifft
from scipy.signal import resample
from scipy.ndimage import zoom
from scipy.interpolate import splrep, splev
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

from functools import lru_cache

# ============================================================================
# 1. Ozaktas FRFT Implementation
# ============================================================================
def frft_ozaktas(x, p):
    x = x.flatten()
    N = len(x)
    p = float(np.mod(p, 4.0))
    if p == 0.0: return x
    if p == 2.0: return np.flipud(x)
    if p == 1.0: return fftshift(fft(ifftshift(x))) / np.sqrt(N)
    if p == 3.0: return fftshift(ifft(ifftshift(x))) * np.sqrt(N)
    
    if p > 2.0: p -= 4.0
    if p > 1.5: x = np.flipud(x); p -= 2.0
    if p < -1.5: x = np.flipud(x); p += 2.0
    
    if abs(p) < 0.5:
        return fftshift(ifft(ifftshift(frft_ozaktas(x, p + 1.0)))) * np.sqrt(N)
    
    alpha = p * np.pi / 2.0
    tan_a = np.tan(alpha / 2.0)
    sin_a = np.sin(alpha)
    
    x_up = np.zeros(2 * N, dtype=complex)
    x_up[N // 2 : N // 2 + N] = x
    n = np.arange(-N, N).astype(float)
    x_up = x_up * np.exp(-1j * np.pi * tan_a * n**2 / N)
    h = np.exp(1j * np.pi * n**2 / (sin_a * N))
    x_up = ifft(fft(x_up) * fft(ifftshift(h)))
    x_up = x_up * np.exp(-1j * np.pi * tan_a * n**2 / N)
    A = np.exp(-1j * (np.pi * np.sign(sin_a) / 4.0 - alpha / 2.0)) / np.sqrt(np.abs(sin_a))
    return A * x_up[N // 2 : N // 2 + N]

def compute_frft_spectrum(signal, p_min, p_max, n_orders):
    p_grid = np.linspace(p_min, p_max, n_orders)
    spectrum = np.zeros((n_orders, len(signal)), dtype=complex)
    for i, p in enumerate(p_grid):
        spectrum[i, :] = frft_ozaktas(signal, p)
    return spectrum, p_grid

# ============================================================================
# 2. Candan DFrFT Implementation
# ============================================================================
@lru_cache(maxsize=16)
def get_candan_eigenvectors(N):
    S = np.zeros((N, N))
    vals = 2 * np.cos(2 * np.pi * np.arange(N) / N)
    np.fill_diagonal(S, vals)
    idx = np.arange(N)
    S[idx, (idx+1)%N] = 1; S[idx, (idx-1)%N] = 1
    evals, evecs = np.linalg.eigh(S)
    return evecs[:, np.argsort(evals)[::-1]]

def compute_frft_candan(signal: np.ndarray, p: float, n_pad: Optional[int] = None) -> np.ndarray:
    N = len(signal)
    U = get_candan_eigenvectors(N)
    x_c = ifftshift(signal)
    D = np.exp(-1j * (np.pi / 2) * p * np.arange(N))
    y_c = ( (x_c @ U) * D ) @ U.T
    if n_pad is not None and n_pad > N:
        Y = fft(y_c)
        half = N // 2
        Yp = np.zeros(n_pad, dtype=complex)
        Yp[:half] = Y[:half]
        Yp[n_pad - (N-half):] = Y[half:]
        return fftshift(ifft(Yp) * (n_pad / N))
    return fftshift(y_c)

# ============================================================================
# 3. Traditional Methods (LVD, RFT)
# ============================================================================
class LVDMethod:
    def __init__(self, N=128, Fs=128, fft_pad: Optional[int] = None):
        self.N, self.Fs, self.fft_pad = N, Fs, fft_pad
        self.Ts = 1.0 / Fs
        self.t = (np.arange(N) - N/2) / Fs

    @staticmethod
    def _linear_shift(s, shift):
        """Shift signal by `shift` samples (non-circular, zero-fill)."""
        N = len(s)
        out = np.zeros(N, dtype=s.dtype)
        sh = int(shift)
        if sh > 0:
            if sh < N: out[:N-sh] = s[sh:]
        elif sh < 0:
            if -sh < N: out[-sh:] = s[:N+sh]
        else:
            out[:] = s
        return out

    def __call__(self, s: np.ndarray) -> np.ndarray:
        N, Fs, Ts, t = self.N, self.Fs, self.Ts, self.t
        tau = np.arange(-N // 2, N // 2, dtype=int)
        psiaf = np.zeros((len(tau), len(t)), dtype=complex)
        half_a = Fs / 2.0
        for ii, m in enumerate(tau):
            phi = int(np.round(m + half_a))
            x_left  = self._linear_shift(s, phi)
            x_right = self._linear_shift(s, -phi)
            psiaf[ii, :] = x_left * np.conj(x_right)
        S_psiaf = np.zeros_like(psiaf, dtype=complex)
        for ii, m in enumerate(tau):
            denom = 2 * m * Ts + 1
            if abs(denom) < 1e-10:
                continue
            tn = t / denom
            tck_r = splrep(t, psiaf[ii, :].real, s=0, k=3)
            tck_i = splrep(t, psiaf[ii, :].imag, s=0, k=3)
            r_interp = splev(tn, tck_r, ext=1)
            i_interp = splev(tn, tck_i, ext=1)
            mask = (tn < t[0]) | (tn > t[-1])
            r_interp[mask] = 0; i_interp[mask] = 0
            S_psiaf[ii, :] = r_interp + 1j * i_interp
        pad = (self.fft_pad, self.fft_pad) if self.fft_pad else None
        fft_result = np.fft.fft2(S_psiaf, s=pad) if pad else np.fft.fft2(S_psiaf)
        lvd = np.abs(np.fft.fftshift(fft_result))
        return lvd / (np.max(lvd) + 1e-8)

class RFTMethod:
    def __init__(self, mu_samples=512, mu_max=128.0, fft_pad: Optional[int] = None):
        self.mu_samples, self.mu_max, self.fft_pad = mu_samples, mu_max, fft_pad
    def __call__(self, s_1d: np.ndarray) -> np.ndarray:
        N, Fs = len(s_1d), 128.0
        t = (np.arange(N) - N/2) / Fs
        mu_grid = np.linspace(-self.mu_max, self.mu_max, self.mu_samples)
        P = self.fft_pad if self.fft_pad else N
        R = np.zeros((self.mu_samples, P), dtype=np.float32)
        for i, mu in enumerate(mu_grid):
            # Apply dechirp
            dechirped = s_1d * np.exp(-1j * np.pi * mu * (t**2))
            # Use centered FFT logic similar to LVD
            R[i, :] = np.abs(np.fft.fftshift(np.fft.fft(dechirped, n=P)))**2
        return R

# ============================================================================
# 4. FRFT-Net Architecture
# ============================================================================
class ChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1); self.max_pool = nn.AdaptiveMaxPool2d(1)
        mid = max(in_channels // reduction, 1)
        self.mlp = nn.Sequential(nn.Linear(in_channels, mid, bias=False), nn.ReLU(inplace=True), nn.Linear(mid, in_channels, bias=False))
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        b, c, _, _ = x.size()
        avg_out = self.mlp(self.avg_pool(x).view(b, c)).view(b, c, 1, 1)
        max_out = self.mlp(self.max_pool(x).view(b, c)).view(b, c, 1, 1)
        return x * self.sigmoid(avg_out + max_out)

class SpatialAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, 7, padding=3, bias=False); self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        y = torch.cat([avg_out, max_out], dim=1)
        return x * self.sigmoid(self.conv(y))

class CBAM(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.channel_attention = ChannelAttention(in_channels); self.spatial_attention = SpatialAttention()
    def forward(self, x): return self.spatial_attention(self.channel_attention(x))

class ComplexConv2d(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv_rr = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.conv_ri = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.conv_ir = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.conv_ii = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
    def forward(self, x):
        xr, xi = x[:, 0:1], x[:, 1:2]
        return torch.cat([self.conv_rr(xr)-self.conv_ii(xi), self.conv_ri(xr)+self.conv_ir(xi)], dim=1)

class FRFTResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False); self.bn1 = nn.BatchNorm2d(channels); self.relu1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False); self.bn2 = nn.BatchNorm2d(channels); self.cbam = CBAM(channels); self.relu2 = nn.ReLU(inplace=True)
    def forward(self, x):
        return self.relu2(x + self.cbam(self.bn2(self.conv2(self.relu1(self.bn1(self.conv1(x)))))))

class FRFTNetwork(nn.Module):
    def __init__(self, n_channels=32, n_blocks=28):
        super().__init__()
        self.complex_conv = ComplexConv2d(1, n_channels // 2); self.input_bn = nn.BatchNorm2d(n_channels); self.input_relu = nn.ReLU(inplace=True)
        self.res_blocks = nn.ModuleList([FRFTResidualBlock(n_channels) for _ in range(n_blocks)])
        self.output_conv = nn.ConvTranspose2d(n_channels, 1, 3, padding=1)
    def forward(self, x):
        x = self.input_relu(self.input_bn(self.complex_conv(x)))
        for block in self.res_blocks: x = block(x)
        return torch.sigmoid(self.output_conv(x))
