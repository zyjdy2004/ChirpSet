# -*- coding: utf-8 -*-
"""
Unified Training Data Generator for LFM-Net and FRFT-Net
=========================================================

Generates training data for BOTH networks from IDENTICAL signal parameters,
ensuring a strictly fair comparison. Signal parameters (f0, gamma, amplitude,
SNR, close-pair configuration) are generated ONCE, then converted to each
network's required input/output format.

Usage:
    # Generate data for both networks (recommended for fair comparison)
    python gen_data_unified.py --type both --num_samples 5000

    # Generate only LFM-Net data
    python gen_data_unified.py --type lfm --num_samples 5000

    # Generate only FRFT-Net data
    python gen_data_unified.py --type frft --num_samples 5000

Output files:
    training_data/{N}samples_snr_random_lfmnet.npz   (--type lfm or both)
    training_data/{N}samples_snr_random_frft.npz      (--type frft or both)

Key features:
    - Shared signal generation: identical parameters for both networks
    - Close-pair targets (30%): tests super-resolution capability
    - Cross-term suppression masks: for LFM-Net training
    - Consistent parameter ranges and normalization
"""

import numpy as np
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ============================================================================
# Shared Signal Parameter Generator
# ============================================================================

class SharedSignalGenerator:
    """
    Generates LFM signal parameters and raw signals.
    
    This is the SINGLE SOURCE OF TRUTH for signal parameters used by both
    LFM-Net and FRFT-Net data generators. By sharing this generator, we
    guarantee that both networks are trained/tested on identical signals.
    """
    
    def __init__(self, Fs=128, N=128, p_min=0.5, p_max=1.5):
        self.Fs = Fs
        self.N = N
        self.p_min = p_min
        self.p_max = p_max
        self.Ts = 1 / Fs
        self.T = N / Fs
        # Center time zero at the middle of the FFT window.
        self.t = (np.arange(N) - N / 2) / Fs
        
        # Physical parameter ranges (consistent across both generators)
        self.f_range_physical = (-32.0, 32.0)
        self.gamma_range_physical = (-128.0, 128.0)
        
        # FFT support ranges (from MATLAB scaling)
        self.f_support_physical = (-self.Fs / 4, self.Fs / 4)   # [-32, 32]
        self.gamma_support_physical = (-self.Fs / 2, self.Fs / 2)  # [-64, 64]
    
    def _gamma_from_p(self, p_target):
        """Calculate physical gamma from FrFT order p."""
        alpha = p_target * np.pi / 2
        gamma = np.tan(alpha - np.pi / 2) * (self.Fs ** 2) / self.N
        return float(gamma)
    
    def gamma_to_p(self, gamma_physical):
        """Calculate FrFT order p from physical gamma."""
        normalized_gamma = gamma_physical / (self.Fs ** 2 / self.N)
        alpha = np.arctan(normalized_gamma) + np.pi / 2
        p = 2 * alpha / np.pi
        return p
    
    def physical_to_normalized(self, f_physical, gamma_physical):
        """Convert physical parameters to normalized [-0.5, 0.5] range."""
        f_min, f_max = self.f_range_physical
        gamma_min, gamma_max = self.gamma_range_physical
        f_norm = (f_physical - f_min) / (f_max - f_min) - 0.5
        gamma_norm = (gamma_physical - gamma_min) / (gamma_max - gamma_min) - 0.5
        return f_norm, gamma_norm
    
    def normalized_to_physical(self, f_norm, gamma_norm):
        """Convert normalized to physical parameters."""
        f_min, f_max = self.f_range_physical
        gamma_min, gamma_max = self.gamma_range_physical
        f_physical = (f_norm + 0.5) * (f_max - f_min) + f_min
        gamma_physical = (gamma_norm + 0.5) * (gamma_max - gamma_min) + gamma_min
        return f_physical, gamma_physical
    
    def _sample_one_component(self):
        """Sample a single LFM component's parameters."""
        # f0: sample within FFT support range (mapped to normalized)
        f_support_min, f_support_max = self.f_support_physical
        f_norm_min, _ = self.physical_to_normalized(f_support_min, 0.0)
        f_norm_max, _ = self.physical_to_normalized(f_support_max, 0.0)
        f_norm = np.random.uniform(f_norm_min, f_norm_max)
        
        # gamma: sample via p to ensure uniform coverage of FrFT domain
        gamma_min, gamma_max = self.gamma_support_physical
        gamma_phys = None
        for _ in range(50):
            p = np.random.uniform(self.p_min, self.p_max)
            if abs(p - 1.0) < 1e-4:
                p = 1.0001
            candidate_gamma = self._gamma_from_p(p)
            if gamma_min <= candidate_gamma <= gamma_max:
                gamma_phys = candidate_gamma
                break
        if gamma_phys is None:
            gamma_phys = np.clip(self._gamma_from_p(p), gamma_min, gamma_max)
        
        _, gamma_norm = self.physical_to_normalized(0, gamma_phys)
        amplitude = np.random.uniform(0.7, 1.0)
        
        return {
            'f_normalized': f_norm,
            'gamma_normalized': gamma_norm,
            'amplitude': amplitude
        }
    
    def _generate_close_pair_components(self, num_components, rayleigh_factor_range=(2.0, 3.0)):
        """
        Generate components with at least one close pair along the f0 axis.
        
        Close pairs are separated by rayleigh_factor_range x Rayleigh in f0,
        which is resolvable by LFM-Net (1024x1024) but NOT by lower-resolution methods.
        This tests the super-resolution capability of LFM-Net.
        """
        delta_f0 = 1.0 / self.N  # Rayleigh limit in f0_norm
        
        f_support_min, f_support_max = self.f_support_physical
        f_norm_min, _ = self.physical_to_normalized(f_support_min, 0.0)
        f_norm_max, _ = self.physical_to_normalized(f_support_max, 0.0)
        
        components = []
        
        if num_components >= 2:
            margin = rayleigh_factor_range[1] * delta_f0 + delta_f0
            base = self._sample_one_component()
            base['f_normalized'] = np.clip(
                base['f_normalized'], f_norm_min + margin, f_norm_max - margin
            )
            components.append(base)
            
            # Close neighbor: offset primarily along f0
            dist_f0 = np.random.uniform(*rayleigh_factor_range) * delta_f0
            sign = 1 if np.random.random() > 0.5 else -1
            close = self._sample_one_component()
            close['f_normalized'] = np.clip(
                base['f_normalized'] + sign * dist_f0, f_norm_min, f_norm_max
            )
            delta_gamma = 0.5 / self.N
            close['gamma_normalized'] = (
                base['gamma_normalized'] + np.random.uniform(-0.5, 0.5) * delta_gamma
            )
            components.append(close)
        
        # Fill remaining (well-separated)
        for _ in range(num_components - len(components)):
            components.append(self._sample_one_component())
        
        return components
    
    def generate_sample_params(self, num_components=None, close_pair_ratio=0.3):
        """
        Generate signal parameters for a single sample.
        
        Args:
            num_components: If provided, use this fixed number of components.
                           Otherwise, random 1-10.
            close_pair_ratio: Probability of including a close pair.
        
        Returns:
            dict with:
                - f_params: physical f0 values
                - gamma_params: physical gamma values
                - A_params: amplitudes
                - f_params_norm: normalized f0 values [-0.5, 0.5]
                - gamma_params_norm: normalized gamma values [-0.5, 0.5]
                - num_components: int
                - snr_db: float
                - has_close_pair: bool
        """
        if num_components is None:
            num_components = np.random.randint(1, 11)
        
        snr_db = np.random.uniform(-15, 30)
        
        use_close_pair = (np.random.random() < close_pair_ratio) and (num_components >= 2)
        
        if use_close_pair:
            components = self._generate_close_pair_components(num_components)
        else:
            components = [self._sample_one_component() for _ in range(num_components)]
        
        # Convert to physical
        f_params, gamma_params, A_params = [], [], []
        f_params_norm, gamma_params_norm = [], []
        
        for comp in components:
            f_phys, gamma_phys = self.normalized_to_physical(
                comp['f_normalized'], comp['gamma_normalized']
            )
            f_params.append(f_phys)
            gamma_params.append(gamma_phys)
            A_params.append(comp['amplitude'])
            f_params_norm.append(comp['f_normalized'])
            gamma_params_norm.append(comp['gamma_normalized'])
        
        return {
            'f_params': f_params,
            'gamma_params': gamma_params,
            'A_params': A_params,
            'f_params_norm': f_params_norm,
            'gamma_params_norm': gamma_params_norm,
            'num_components': num_components,
            'snr_db': snr_db,
            'has_close_pair': use_close_pair
        }
    
    def generate_signal(self, f_params, gamma_params, A_params, snr_db):
        """Generate the raw 1D complex LFM signal with random phases."""
        x = np.zeros(len(self.t), dtype=complex)
        for f0, gamma, A in zip(f_params, gamma_params, A_params):
            phi = np.random.uniform(-np.pi, np.pi)
            x += A * np.exp(1j * (2 * np.pi * (f0 * self.t + 0.5 * gamma * self.t ** 2) + phi))
        
        signal_power = np.mean(np.abs(x) ** 2)
        if signal_power > 1e-10:
            noise_power = signal_power / (10 ** (snr_db / 10))
            noise = np.sqrt(noise_power / 2) * (
                np.random.randn(len(x)) + 1j * np.random.randn(len(x))
            )
            x = x + noise
        return x


# ============================================================================
# LFM-Net Data Formatter
# ============================================================================

class LFMNetFormatter:
    """
    Converts raw signals to LFM-Net training format.
    
    Input format:  [2, 128, 128] - 2D-FFT spectrum (real + imag)
    Target format: [1, 1024, 1024] - Gaussian peak heatmap
    Extra:         [1, 1024, 1024] - Cross-term suppression mask
    """
    
    def __init__(self, gen: SharedSignalGenerator, output_size=1024, sigma_factor=0.3):
        self.gen = gen
        self.output_size = output_size
        self.sigma_factor = sigma_factor
        
        # Peak sigma (same as SharpPeakLFMDataGenerator)
        base_sigma = 0.010
        self.sigma_f = base_sigma * sigma_factor
        self.sigma_gamma = self.sigma_f / 2.0  # gamma range is half of f0 range
        
        # Cross-term sigma (wider to cover full cross-term region)
        self.ct_sigma_f = self.sigma_f * 3.0
        self.ct_sigma_gamma = self.sigma_gamma * 3.0
        
        # Pre-build coordinate grids
        self._build_grids()
    
    def _build_grids(self):
        """Build normalized coordinate grids in natural FFT order."""
        indices = np.arange(self.output_size)
        freq_bins = indices / self.output_size
        freq_bins = np.where(freq_bins < 0.5, freq_bins, freq_bins - 1)
        
        f_bins_physical = freq_bins * (self.gen.Fs / 2)
        gamma_bins_physical = freq_bins * self.gen.Fs
        f_bins_norm, gamma_bins_norm = self.gen.physical_to_normalized(
            f_bins_physical, gamma_bins_physical
        )
        self.F_grid, self.Gamma_grid = np.meshgrid(
            f_bins_norm, gamma_bins_norm, indexing='xy'
        )
    
    def compute_input(self, signal):
        """Compute 2D-FFT input from raw signal (PSIAF + interpolation + FFT)."""
        from scipy.interpolate import splrep, splev, CubicSpline
        
        N = self.gen.N
        Fs = self.gen.Fs
        Ts = self.gen.Ts
        t = self.gen.t
        T = self.gen.T
        h = 1
        a = 1 / Ts
        tau = np.round(np.arange(-N / 2, N / 2)).astype(int)
        
        # Compute PSIAF
        psiaf = np.zeros((len(tau), len(t)), dtype=complex)
        for ii in range(len(tau)):
            phi = int(np.round(tau[ii] + a / 2))
            R_left = np.roll(signal, -phi)
            if phi >= 0:
                x_left = np.concatenate([R_left[:-abs(phi)] if abs(phi) > 0 else R_left,
                                         np.zeros(abs(phi))])
            else:
                x_left = np.concatenate([R_left[:-abs(phi)] if abs(phi) > 0 else R_left,
                                         np.zeros(abs(phi))])
            R_right = np.roll(signal, phi)
            if phi >= 0:
                x_right = np.concatenate([np.zeros(abs(phi)), R_right[abs(phi):]])
            else:
                x_right = np.concatenate([np.zeros(abs(phi)), R_right[abs(phi):]])
            psiaf[ii, :] = x_left * np.conj(x_right)
        
        # Interpolation
        S_psiaf = np.zeros_like(psiaf, dtype=complex)
        for tt in range(len(tau)):
            denominator = h * (2 * tau[tt] * Ts + 1)
            if abs(denominator) < 1e-10:
                S_psiaf[tt, :] = 0
            else:
                tn = t / denominator
                try:
                    single_row = psiaf[tt:tt + 1, :]
                    interp = np.zeros((1, len(tn)), dtype=complex)
                    tck_r = splrep(t, np.real(single_row[0]), s=0, k=3, quiet=True)
                    tck_i = splrep(t, np.imag(single_row[0]), s=0, k=3, quiet=True)
                    r_interp = splev(tn, tck_r, ext=1)
                    i_interp = splev(tn, tck_i, ext=1)
                    mask = (tn < t[0]) | (tn > t[-1])
                    r_interp[mask] = 0
                    i_interp[mask] = 0
                    S_psiaf[tt, :] = r_interp + 1j * i_interp
                except Exception:
                    S_psiaf[tt, :] = psiaf[tt, :]
        
        S_psiaf = np.nan_to_num(S_psiaf, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Normalize
        mag = np.abs(S_psiaf)
        max_mag = np.max(mag)
        if max_mag > 1e-10:
            signal_real = np.real(S_psiaf) / max_mag
            signal_imag = np.imag(S_psiaf) / max_mag
        else:
            signal_real = np.real(S_psiaf)
            signal_imag = np.imag(S_psiaf)
        
        input_data = np.stack([signal_real, signal_imag], axis=0)
        
        # Apply 2D FFT
        complex_signal = input_data[0] + 1j * input_data[1]
        fft_result = np.fft.fft2(complex_signal)
        fft_real = np.real(fft_result)
        fft_imag = np.imag(fft_result)
        max_val = max(np.abs(fft_real).max(), np.abs(fft_imag).max())
        if max_val > 1e-10:
            fft_real = fft_real / max_val
            fft_imag = fft_imag / max_val
        
        return np.stack([fft_real, fft_imag], axis=0)
    
    def compute_target(self, f_params, gamma_params, A_params):
        """Generate GT heatmap with sharp Gaussian peaks in natural FFT order."""
        target = np.zeros((self.output_size, self.output_size))
        
        for f0, gamma0, A in zip(f_params, gamma_params, A_params):
            f0_norm, gamma0_norm = self.gen.physical_to_normalized(f0, gamma0)
            if -0.5 <= f0_norm <= 0.5 and -0.5 <= gamma0_norm <= 0.5:
                gaussian = A * np.exp(
                    -((self.F_grid - f0_norm) ** 2 / (2 * self.sigma_f ** 2) +
                      (self.Gamma_grid - gamma0_norm) ** 2 / (2 * self.sigma_gamma ** 2))
                )
                target += gaussian
        
        target = target.T
        if np.max(target) > 1e-10:
            target = target / np.max(target)
        
        return np.expand_dims(target, axis=0)
    
    def compute_crossterm_mask(self, f_params, gamma_params):
        """Generate cross-term suppression mask at midpoints of all component pairs."""
        K = len(f_params)
        if K < 2:
            return np.zeros((1, self.output_size, self.output_size))
        
        mask = np.zeros((self.output_size, self.output_size))
        
        for i in range(K):
            for j in range(i + 1, K):
                f0_mid = (f_params[i] + f_params[j]) / 2.0
                gamma_mid = (gamma_params[i] + gamma_params[j]) / 2.0
                f0_mid_norm, gamma_mid_norm = self.gen.physical_to_normalized(f0_mid, gamma_mid)
                
                if -0.5 <= f0_mid_norm <= 0.5 and -0.5 <= gamma_mid_norm <= 0.5:
                    gaussian = np.exp(
                        -((self.F_grid - f0_mid_norm) ** 2 / (2 * self.ct_sigma_f ** 2) +
                          (self.Gamma_grid - gamma_mid_norm) ** 2 / (2 * self.ct_sigma_gamma ** 2))
                    )
                    mask += gaussian
        
        mask = mask.T
        if np.max(mask) > 1e-10:
            mask = np.clip(mask / np.max(mask), 0.0, 1.0)
        
        return np.expand_dims(mask, axis=0)


# ============================================================================
# FRFT-Net Data Formatter
# ============================================================================

class FRFTNetFormatter:
    """
    Converts raw signals to FRFT-Net training format.
    
    Input format:  [2, n_orders, N] - FrFT spectrum (real + imag)
    Target format: [1, n_orders, N] - Gaussian peak heatmap in FrFT domain
    """
    
    def __init__(self, gen: SharedSignalGenerator, n_orders=201,
                 sigma_p=2.0, sigma_u=2.0):
        self.gen = gen
        self.n_orders = n_orders
        self.sigma_p = sigma_p
        self.sigma_u = sigma_u
    
    def compute_input(self, signal):
        """Compute FrFT spectrum input."""
        from baseline_methods import compute_frft_spectrum
        spectrum, _ = compute_frft_spectrum(
            signal, self.gen.p_min, self.gen.p_max, self.n_orders
        )
        frft_input = np.stack([np.real(spectrum), np.imag(spectrum)], axis=0).astype(np.float32)
        max_val = max(np.abs(frft_input[0]).max(), np.abs(frft_input[1]).max())
        if max_val > 1e-10:
            frft_input = frft_input / max_val
        return frft_input
    
    def compute_target(self, f_params, gamma_params, A_params):
        """Generate FrFT-domain GT heatmap with Gaussian peaks."""
        gt = np.zeros((self.n_orders, self.gen.N), dtype=np.float32)
        
        for f0, gamma, A in zip(f_params, gamma_params, A_params):
            # Convert to FrFT domain coordinates
            p_peak = self.gen.gamma_to_p(gamma)
            u_peak = f0 / self.gen.Fs
            p_idx = ((p_peak - self.gen.p_min) / (self.gen.p_max - self.gen.p_min)
                     * (self.n_orders - 1))
            u_idx = (u_peak + 0.5) * (self.gen.N - 1)
            
            r_l = np.log(1.0 + A)
            search_radius = int(max(4 * self.sigma_p, 4 * self.sigma_u))
            
            p_start = max(0, int(p_idx - search_radius))
            p_end = min(self.n_orders, int(p_idx + search_radius) + 1)
            u_start = max(0, int(u_idx - search_radius))
            u_end = min(self.gen.N, int(u_idx + search_radius) + 1)
            
            for i in range(p_start, p_end):
                for j in range(u_start, u_end):
                    dist_p_sq = (i - p_idx) ** 2 / (2 * self.sigma_p ** 2)
                    dist_u_sq = (j - u_idx) ** 2 / (2 * self.sigma_u ** 2)
                    gt[i, j] += r_l * np.exp(-(dist_p_sq + dist_u_sq))
        
        if gt.max() > 0:
            gt = gt / gt.max()
        
        return gt


# ============================================================================
# Unified Dataset Generation
# ============================================================================

def generate_unified_dataset(num_samples, gen_type='both', output_dir='training_data',
                             sigma_factor=0.3, n_orders=201, close_pair_ratio=0.3,
                             snr_db=None, p_min=0.5, p_max=1.5):
    """
    Generate training data with shared signal parameters.
    
    Args:
        num_samples: Number of samples
        gen_type: 'lfm', 'frft', or 'both'
        output_dir: Output directory
        sigma_factor: GT peak sharpness for LFM-Net
        n_orders: Number of FrFT orders for FRFT-Net
        close_pair_ratio: Fraction of samples with close-pair targets
        snr_db: Fixed SNR (None = random [-15, 30])
        p_min, p_max: FrFT order range
    """
    print("=" * 80)
    print(f"UNIFIED DATA GENERATOR")
    print(f"  Type: {gen_type.upper()}")
    print(f"  Samples: {num_samples}")
    print(f"  Close-pair ratio: {close_pair_ratio:.0%}")
    print(f"  SNR: {'random [-15, 30] dB' if snr_db is None else f'{snr_db} dB'}")
    print("=" * 80)
    
    # Shared signal generator
    sig_gen = SharedSignalGenerator(Fs=128, N=128, p_min=p_min, p_max=p_max)
    
    # Formatters
    lfm_fmt = None
    frft_fmt = None
    if gen_type in ('lfm', 'both'):
        lfm_fmt = LFMNetFormatter(sig_gen, output_size=1024, sigma_factor=sigma_factor)
        print(f"  LFM-Net: sigma_factor={sigma_factor}, output=1024x1024")
    if gen_type in ('frft', 'both'):
        frft_fmt = FRFTNetFormatter(sig_gen, n_orders=n_orders)
        print(f"  FRFT-Net: n_orders={n_orders}, output={n_orders}x128")
    
    # Storage
    all_signals = []
    all_f0_norm = []
    all_gamma_norm = []
    all_amplitude = []
    all_snr = []
    
    # LFM-Net storage
    lfm_inputs = [] if lfm_fmt else None
    lfm_targets = [] if lfm_fmt else None
    lfm_ct_masks = [] if lfm_fmt else None
    
    # FRFT-Net storage
    frft_inputs = [] if frft_fmt else None
    frft_targets = [] if frft_fmt else None
    
    num_close = 0
    start_time = time.time()
    
    for i in range(num_samples):
        # --- Step 1: Generate shared parameters ---
        params = sig_gen.generate_sample_params(close_pair_ratio=close_pair_ratio)
        if snr_db is not None:
            params['snr_db'] = snr_db
        
        if params['has_close_pair']:
            num_close += 1
        
        # --- Step 2: Generate raw signal (shared) ---
        signal = sig_gen.generate_signal(
            params['f_params'], params['gamma_params'],
            params['A_params'], params['snr_db']
        )
        
        # Store shared data
        all_signals.append(signal)
        all_f0_norm.append(params['f_params_norm'])
        all_gamma_norm.append(params['gamma_params_norm'])
        all_amplitude.append(params['A_params'])
        all_snr.append(params['snr_db'])
        
        # --- Step 3: Format for each network ---
        if lfm_fmt:
            lfm_inputs.append(lfm_fmt.compute_input(signal))
            lfm_targets.append(lfm_fmt.compute_target(
                params['f_params'], params['gamma_params'], params['A_params']
            ))
            lfm_ct_masks.append(lfm_fmt.compute_crossterm_mask(
                params['f_params'], params['gamma_params']
            ))
        
        if frft_fmt:
            frft_inputs.append(frft_fmt.compute_input(signal))
            frft_targets.append(frft_fmt.compute_target(
                params['f_params'], params['gamma_params'], params['A_params']
            ))
        
        if (i + 1) % 10 == 0 or i == 0:
            elapsed = time.time() - start_time
            eta = elapsed / (i + 1) * (num_samples - i - 1)
            print(f"  [{i+1}/{num_samples}] elapsed={elapsed:.1f}s, ETA={eta:.1f}s")
    
    print(f"\nClose-pair samples: {num_close}/{num_samples} ({100 * num_close / num_samples:.1f}%)")
    
    # --- Save ---
    os.makedirs(output_dir, exist_ok=True)
    snr_str = f"snr{int(snr_db)}db" if snr_db is not None else "snr_random"
    
    # Shared arrays
    signals_array = np.array(all_signals)
    f0_params_array = np.array(all_f0_norm, dtype=object)
    gamma_params_array = np.array(all_gamma_norm, dtype=object)
    amplitude_array = np.array(all_amplitude, dtype=object)
    snr_array = np.array(all_snr)
    
    saved_files = []
    
    if lfm_fmt:
        lfm_path = os.path.join(output_dir, f'{num_samples}samples_{snr_str}_lfmnet.npz')
        np.savez_compressed(
            lfm_path,
            inputs=np.array(lfm_inputs),
            targets=np.array(lfm_targets),
            crossterm_masks=np.array(lfm_ct_masks),
            original_signals=signals_array,
            f0_params=f0_params_array,
            gamma_params=gamma_params_array,
            amplitude_params=amplitude_array,
            snr_values=snr_array
        )
        print(f"\n  LFM-Net data saved: {lfm_path}")
        print(f"    inputs:          {np.array(lfm_inputs).shape}")
        print(f"    targets:         {np.array(lfm_targets).shape}")
        print(f"    crossterm_masks: {np.array(lfm_ct_masks).shape}")
        saved_files.append(lfm_path)
    
    if frft_fmt:
        frft_path = os.path.join(output_dir, f'{num_samples}samples_{snr_str}_frft.npz')
        np.savez_compressed(
            frft_path,
            frft_inputs=np.array(frft_inputs),
            targets=np.expand_dims(np.array(frft_targets), axis=1),  # [N,1,n_orders,N]
            original_signals=signals_array,
            f0_params=f0_params_array,
            gamma_params=gamma_params_array,
            amplitude_params=amplitude_array,
            snr_values=snr_array,
            n_orders=n_orders,
            p_range=(p_min, p_max),
            signal_length=sig_gen.N,
            output_size=1024,
            gt_domain='frft',
            sample_mode='p_uniform'
        )
        print(f"\n  FRFT-Net data saved: {frft_path}")
        print(f"    frft_inputs: {np.array(frft_inputs).shape}")
        print(f"    targets:     {np.expand_dims(np.array(frft_targets), axis=1).shape}")
        saved_files.append(frft_path)
    
    print(f"\n{'=' * 80}")
    print(f"Generation complete!")
    print(f"{'=' * 80}")
    
    return saved_files


# ============================================================================
# Main
# ============================================================================

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Unified training data generator for LFM-Net and FRFT-Net'
    )
    parser.add_argument('--type', type=str, default='both',
                        choices=['lfm', 'frft', 'both'],
                        help='Data type to generate (default: both)')
    parser.add_argument('--num_samples', type=int, default=5000)
    parser.add_argument('--output_dir', type=str, default='training_data')
    parser.add_argument('--sigma_factor', type=float, default=0.3,
                        help='LFM-Net GT peak sharpness (default: 0.3 = 3x sharper)')
    parser.add_argument('--n_orders', type=int, default=201,
                        help='Number of FrFT orders (default: 201)')
    parser.add_argument('--close_pair_ratio', type=float, default=0.3,
                        help='Fraction of samples with close-pair targets (default: 0.3)')
    parser.add_argument('--snr', type=float, default=None,
                        help='Fixed SNR in dB (default: random [-15, 30])')
    parser.add_argument('--p_min', type=float, default=0.5)
    parser.add_argument('--p_max', type=float, default=1.5)
    
    args = parser.parse_args()
    
    generate_unified_dataset(
        num_samples=args.num_samples,
        gen_type=args.type,
        output_dir=args.output_dir,
        sigma_factor=args.sigma_factor,
        n_orders=args.n_orders,
        close_pair_ratio=args.close_pair_ratio,
        snr_db=args.snr,
        p_min=args.p_min,
        p_max=args.p_max
    )
