"""Build a fixed single-pulse and controlled-overlap benchmark from RadarML IQ."""

import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent
FILES = ('10us_fmcw_10Mhz_235Mhz-245Mhz.npy', '10us_fmcw_10Mhz_245Mhz-235Mhz.npy',
         '10us_fmcw_20Mhz_230Mhz-250Mhz.npy', '10us_fmcw_20Mhz_250Mhz-230Mhz.npy')
SIGNED_SWEEP_HZ = np.array([-10e6, 10e6, -20e6, 20e6])
FS = 120e6
DECIMATION = 3
N = 128
DURATION = 10e-6
APERTURE = N * DECIMATION / FS
T = (np.arange(N) - N / 2) / N
RATES = SIGNED_SWEEP_HZ / DURATION * APERTURE ** 2
# Keep the first three acquisition groups fixed when adding SNR settings.
SNR_DB = (0, 10, 20, -15, -10, -5, 5, 15)


def window(raw, row, center):
    half = 3 * N * DECIMATION // 2
    data = raw[0, row, 2 * (center - half):2 * (center + half)].astype(np.float64)
    iq = data[::2] + 1j * data[1::2]
    return resample_poly(iq, 1, DECIMATION)[N:2 * N]


def power(y):
    return np.mean(np.abs(y) ** 2, axis=-1)


def normalized(y):
    return y / np.sqrt(power(y))


def calibration(captures):
    """Check nominal labels on separate source pulses against phase curvature."""
    centers = []
    for raw in captures:
        iq = raw[0, :32].astype(np.float64)
        envelope = power((iq[:, ::2] + 1j * iq[:, 1::2]).T)
        start, stop = np.flatnonzero(envelope > envelope.max() / 2)[[0, -1]]
        centers.append(int(round((start + stop) / 2)))
    if len(set(centers)) != 1:
        raise ValueError('The four acquisition settings have different timing origins')
    center = centers[0]
    fit = np.column_stack((np.ones(N), T, .5 * T ** 2))
    result = []
    pulse_power = []
    for raw, rate in zip(captures, RATES):
        y = np.stack([window(raw, row, center) for row in range(32)])
        noise = np.stack([window(raw, row, center - 3600) for row in range(32)])
        pulse_power.extend(power(y))
        phase = np.unwrap(np.angle(y), axis=-1) / (2 * np.pi)
        a = np.linalg.lstsq(fit, phase.T, rcond=None)[0]
        ref = np.exp(1j * np.pi * rate * T ** 2)
        mismatch = 1 - np.abs(y @ ref.conj()) ** 2 / (N ** 2 * power(y))
        summary = dict(n=len(y), nominal_rate=float(rate),
                       frequency_error_max=float(abs(a[1]).max()),
                       rate_error_max=float(abs(a[2] - rate).max()),
                       label_residual_fraction_median=float(np.median(mismatch)),
                       carrier_to_noise_db_median=float(np.median(10 * np.log10(power(y) / power(noise)))))
        print(summary, flush=True)
        if summary['frequency_error_max'] >= .25 or summary['rate_error_max'] >= 1:
            raise ValueError('Source labels and recorded phases require alignment or convention verification')
        result.append(summary)
    return center, float(np.sqrt(np.median(pulse_power))), result


def main():
    captures = [np.load(ROOT / 'raw' / name, mmap_mode='r') for name in FILES]
    assert all(y.shape == (3, 1000, 33600) and y.dtype == np.int16 for y in captures)
    source = json.loads((ROOT / 'source_receipt.json').read_text(encoding='utf-8'))
    assert [Path(m['member']).name for m in source['members']] == list(FILES)
    for raw, row in zip(captures, source['members']):
        digest = hashlib.sha256()
        with Path(raw.filename).open('rb') as file:
            for chunk in iter(lambda: file.read(8 * 1024 * 1024), b''):
                digest.update(chunk)
        assert digest.hexdigest() == row['sha256']
    center, adc_unit, calibration_rows = calibration(captures)
    rng = np.random.default_rng(2026120409)
    block, iq_folder = ROOT / 'inputs', ROOT / 'iq'
    block.mkdir(exist_ok=True)
    iq_folder.mkdir(exist_ok=True)
    receipt = dict(source_files=FILES, adc='ADC0', sample_rate_hz=FS, decimation=DECIMATION,
                   frame_center_sample=center, adc_unit=adc_unit, aperture_s=APERTURE,
                   calibration=calibration_rows,
                   nominal_sweep_hz=SIGNED_SWEEP_HZ.tolist(), seed=2026120409, groups={})

    def save(tag, signals, labels, source_rows, target_snr_db=None):
        n, k = len(signals), len(labels[0])
        truth = np.zeros((n, 10, 2))
        truth[:, :k] = np.asarray(labels).reshape(n, k, 2)
        path = block / f'{tag}.npz'
        iq_path = iq_folder / path.name
        samples = np.asarray(signals)
        np.savez_compressed(path, signals=samples, truth=truth, k=np.full(n, k))
        np.savez_compressed(iq_path, signals=samples)
        receipt['groups'][tag] = dict(count=n, order=k, target_snr_db=target_snr_db,
                                      lineage=source_rows, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                      iq_sha256=hashlib.sha256(iq_path.read_bytes()).hexdigest())

    singles = [(i, j) for i in range(4) for j in range(64, 88)]
    save('single', [window(captures[i], j, center) / adc_unit for i, j in singles],
         [[[0., RATES[i]]] for i, _ in singles], singles)
    background = [(i, j) for i in range(4) for j in range(88, 112)]
    save('background', [window(captures[i], j, center - 3600) / adc_unit for i, j in background],
         [[] for _ in background], background)
    next_row = [128] * 4
    for index, snr in enumerate(SNR_DB):
        signals, labels, lineage = [], [], []
        for left, right in combinations(range(4), 2):
            for _ in range(16):
                centers = rng.uniform(-14, 14, 2)
                db_ratio = rng.uniform(-6, 6)
                gains = 10 ** (np.array([db_ratio, -db_ratio]) / 40)
                waves, positions, provenance = [], [], []
                for source_id, f0, gain in zip((left, right), centers, gains):
                    row = next_row[source_id]
                    next_row[source_id] += 1
                    y = window(captures[source_id], row, center)
                    wave = gain * normalized(y) * np.exp(2j * np.pi * f0 * T)
                    waves.append(wave)
                    positions.append([f0, RATES[source_id]])
                    provenance.append([source_id, row, float(f0), float(gain)])
                # Noise comes from a disjoint pulse-ID region and an off-pulse window.
                noise_id, noise_row = len(signals) % 4, 512 + 24 * index + len(signals) // 4
                noise = window(captures[noise_id], noise_row, center - 3600)
                amplitude = np.sqrt(sum(power(y) for y in waves) * 10 ** (-snr / 10))
                signals.append(sum(waves) + amplitude * normalized(noise))
                labels.append(positions)
                lineage.append(dict(pulses=provenance, background=[noise_id, noise_row],
                                    background_gain=float(amplitude / np.sqrt(power(noise)))))
        save(f'pair_{snr}db', signals, labels, lineage, snr)
    (ROOT / 'input_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
