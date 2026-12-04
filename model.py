import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from math import ceil

# ============================================================================
# DFrFT Eigenvector Computation (Koç et al., IEEE SPL 2024)
# Ported from torch-frft (https://github.com/tunakasif/torch-frft)
# ============================================================================

def _circulant(vector):
    vector = vector.flatten()
    size = vector.size(-1)
    idx = torch.arange(size, device=vector.device)
    indices = torch.remainder(idx[:, None] - idx, size)
    return vector[indices]

def _conv1d_full(vector, kernel1d):
    padding_size = kernel1d.size(0) - 1
    padded_input = F.pad(vector, (padding_size, padding_size), mode="constant", value=0)
    conv_output = torch.conv1d(padded_input.view(1, 1, -1), kernel1d.view(1, 1, -1).flip(-1))
    return conv_output.reshape(-1)

def _create_hamiltonian(N, approx_order=2):
    order = approx_order // 2
    dum0 = torch.tensor([1.0, -2.0, 1.0])
    dum = dum0.clone()
    s = torch.zeros(1)
    for k in range(1, order + 1):
        coefficient = (
            2 * (-1) ** (k - 1)
            * torch.prod(torch.arange(1, k, dtype=torch.float32)) ** 2
            / torch.prod(torch.arange(1, 2 * k + 1, dtype=torch.float32))
        )
        s = (
            coefficient
            * torch.cat((torch.zeros(1), dum[k + 1 : 2 * k + 1], torch.zeros(N - 1 - 2 * k), dum[:k]))
            + s
        )
        dum = _conv1d_full(dum, dum0)
    return _circulant(s) + torch.diag(torch.real(torch.fft.fft(s)))

def _create_odd_even_decomp_matrix(N):
    x1 = torch.ones(1 + N // 2, dtype=torch.float32)
    x2 = -torch.ones(N - N // 2 - 1, dtype=torch.float32)
    diagonal = torch.diag(torch.cat((x1, x2)))
    anti = torch.diag(torch.ones(N - 1), -1).rot90()
    P = (diagonal + anti) / math.sqrt(2.0)
    P[0, 0] = 1
    if N % 2 == 0:
        P[N // 2, N // 2] = 1
    return P

def _get_dfrft_evecs(N, approx_order=2):
    S = _create_hamiltonian(N, approx_order=approx_order)
    P = _create_odd_even_decomp_matrix(N)
    CS = torch.einsum("ij,jk,lk->il", P, S, P)
    C2 = CS[: N // 2 + 1, : N // 2 + 1]
    S2 = CS[N // 2 + 1 :, N // 2 + 1 :]
    _, VC = torch.linalg.eigh(C2)
    _, VS = torch.linalg.eigh(S2)
    N0, N1 = ceil(N / 2 - 1), N // 2 + 1
    qvc = torch.cat((VC, torch.zeros((N0, N1))))
    qvs = torch.cat((torch.zeros((N1, N0)), VS))
    SC2 = torch.matmul(P, qvc).flip(-1)
    SS2 = torch.matmul(P, qvs).flip(-1)
    if N % 2 == 0:
        evecs = torch.zeros(N, N + 1)
        SS2_new = torch.hstack((SS2, torch.zeros((SS2.size(0), 1), dtype=SS2.dtype)))
        evecs[:, : N + 1 : 2] = SC2
        evecs[:, 1:N:2] = SS2_new
        evecs = torch.hstack((evecs[:, : N - 1], evecs[:, -1].unsqueeze(-1)))
    else:
        evecs = torch.zeros(N, N)
        evecs[:, : N + 1 : 2] = SC2
        evecs[:, 1:N:2] = SS2
    return evecs

def _dfrft_index(N):
    shift = 1 - (N % 2)
    last_entry = torch.tensor(N - 1 + shift, dtype=torch.float32)
    return torch.cat((torch.arange(0, N - 1, dtype=torch.float32), last_entry.unsqueeze(-1)))

# ============================================================================
# Network Components
# ============================================================================

class CBAM(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1); self.max_pool = nn.AdaptiveMaxPool2d(1)
        mid = max(channels // reduction, 4)
        self.fc = nn.Sequential(nn.Linear(channels, mid, bias=False), nn.ReLU(inplace=True), nn.Linear(mid, channels, bias=False))
        self.sigmoid_channel = nn.Sigmoid()
        self.conv_spatial = nn.Conv2d(2, 1, 7, padding=3, bias=False); self.sigmoid_spatial = nn.Sigmoid()
    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.fc(self.avg_pool(x).view(b, c)).view(b, c, 1, 1) + self.fc(self.max_pool(x).view(b, c)).view(b, c, 1, 1)
        x = x * self.sigmoid_channel(y)
        y_s = torch.cat([torch.mean(x, 1, True), torch.max(x, 1, True)[0]], 1)
        return x * self.sigmoid_spatial(self.conv_spatial(y_s))

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False), nn.BatchNorm2d(channels), nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False), nn.BatchNorm2d(channels), CBAM(channels)
        )
    def forward(self, x): return F.relu(x + self.net(x))

class FRFTScanningLayer(nn.Module):
    """
    Learnable FrFT scanning layer using high-quality DFrFT eigenvectors
    (Koç et al., IEEE SPL 2024).

    Key improvements over simple Candan tridiagonal decomposition:
    - Higher-order Hamiltonian approximation
    - Parity-aware (odd/even) eigenvector separation
    - Corrected Nyquist index for even-length signals
    """
    def __init__(self, N=128, dim_a=128, approx_order=2):
        super().__init__()
        self.N, self.dim_a = N, dim_a
        evecs = _get_dfrft_evecs(N, approx_order=approx_order).float()
        self.register_buffer('U_real', evecs)
        idx = _dfrft_index(N).float()
        self.register_buffer('k_vec', idx.view(1, N))
        self.a_scan = nn.Parameter(torch.linspace(0.5, 1.5, dim_a).view(dim_a, 1))

    def forward(self, x_complex):
        with torch.amp.autocast('cuda', enabled=False):
            U = self.U_real.to(torch.complex64)
            x_c = torch.fft.ifftshift(x_complex, dim=-1).to(torch.complex64)
            x_rot = torch.matmul(x_c, U)
            a_sorted = torch.sort(self.a_scan.squeeze())[0].unsqueeze(1)
            phi = -math.pi / 2.0 * a_sorted * self.k_vec
            D_all = torch.exp(1j * phi.to(x_c.device).to(torch.complex64))
            x_scan = x_rot.unsqueeze(1) * D_all.unsqueeze(0)
            y_c = torch.matmul(x_scan, U.transpose(-1, -2))
            y = torch.fft.fftshift(y_c, dim=-1)
            mag = torch.abs(y).to(torch.float32)
            norm = mag.amax(dim=(1, 2), keepdim=True) + 1e-6
            mag_norm = mag / norm
            ang = torch.angle(y).to(torch.float32)
            cos_ph = mag_norm * torch.cos(ang)
            sin_ph = mag_norm * torch.sin(ang)
        return torch.stack([mag_norm, cos_ph, sin_ph], dim=1)

    def order_regularization(self):
        a = torch.sort(self.a_scan.squeeze())[0]
        diffs = a[1:] - a[:-1]
        min_spacing = (1.5 - 0.5) / self.dim_a * 0.3
        return F.relu(min_spacing - diffs).mean()

class SRDecoder8x(nn.Module):
    def __init__(self, out_channels=1, base=64):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(1, base, 5, padding=2), nn.BatchNorm2d(base), nn.ReLU(inplace=True), CBAM(base))
        self.denoiser = nn.Sequential(*[ResidualBlock(base) for _ in range(24)])
        self.use_checkpoint = False

        self.feat_gate = nn.Sequential(
            nn.Conv2d(base + 2, base // 4, 1), nn.ReLU(inplace=True),
            nn.Conv2d(base // 4, 1, 1), nn.Sigmoid()
        )

        self.up1 = nn.Sequential(nn.Conv2d(base, base * 2, 3, padding=1), nn.PixelShuffle(2), nn.BatchNorm2d(base // 2), nn.ReLU(inplace=True))
        self.refine1 = ResidualBlock(base // 2)
        self.up2 = nn.Sequential(nn.Conv2d(base // 2, base, 3, padding=1), nn.PixelShuffle(2), nn.BatchNorm2d(base // 4), nn.ReLU(inplace=True))
        self.refine2 = ResidualBlock(base // 4)
        self.up3 = nn.Sequential(nn.Conv2d(base // 4, base // 2, 3, padding=1), nn.PixelShuffle(2), nn.BatchNorm2d(base // 8), nn.ReLU(inplace=True))

        self.final_head = nn.Sequential(
            nn.Conv2d(base // 8, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(inplace=True),
            nn.Conv2d(16, out_channels, 3, padding=1), nn.Hardtanh(min_val=0.0, max_val=1.0)
        )

    def forward(self, x):
        from torch.utils.checkpoint import checkpoint_sequential
        mag = x[:, 0:1, :, :]
        phase_info = x[:, 1:3, :, :]
        stem_out = self.stem(mag)
        if self.use_checkpoint and self.training:
            feat = checkpoint_sequential(self.denoiser, 6, stem_out, use_reentrant=False)
        else:
            feat = self.denoiser(stem_out)
        gate_in = torch.cat([feat, phase_info], dim=1)
        feat = feat * self.feat_gate(gate_in)
        feat = self.refine1(self.up1(feat))
        feat = self.refine2(self.up2(feat))
        feat = self.up3(feat)
        return self.final_head(feat)

class L_FRFT_Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.frft_layer = FRFTScanningLayer(N=128, dim_a=128)
        self.decoder = SRDecoder8x(out_channels=1, base=64)

    def forward(self, x_raw):
        if x_raw.shape[-1] == 2: real, imag = x_raw[..., 0], x_raw[..., 1]
        elif x_raw.shape[-2] == 2: real, imag = x_raw.select(-2, 0), x_raw.select(-2, 1)
        else: raise ValueError(f"Shape error")
        return self.decoder(self.frft_layer(torch.complex(real, imag)))
