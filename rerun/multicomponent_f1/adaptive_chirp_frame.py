"""Full-band dechirp/Fourier frame with per-record differentiable chirp rates.

For N=128, FFT length 256 and G rate slices, synthesis(adjoint(x))=2G*x
for arbitrary real rates, including repeated rates. This established frame
identity is a numerical foundation, not a new method or performance claim.
Rates correspond to LFM matched templates; no unqualified DFrFT equivalence.
"""
import torch
import torch.nn.functional as F


def modulation(rates):
    t = (torch.arange(128, device=rates.device, dtype=rates.dtype)-64)/128
    return torch.exp(1j*torch.pi*rates[..., None]*t.square())


def adjoint(signal, rates):
    dechirped = signal[..., None, :]*modulation(rates).conj()
    padded = F.pad(dechirped, (64, 64))
    return torch.fft.fftshift(torch.fft.fft(torch.fft.ifftshift(padded, dim=-1), dim=-1), dim=-1)/128**.5


def synthesis(coefficients, rates):
    centered = torch.fft.fftshift(torch.fft.ifft(torch.fft.ifftshift(coefficients, dim=-1), dim=-1), dim=-1)
    return (centered[..., 64:192]*modulation(rates)).sum(-2)*(256/128**.5)


def lipschitz(rates):
    return 2*rates.shape[-1]
