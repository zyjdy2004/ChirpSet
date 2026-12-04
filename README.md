# ChirpSet

ChirpSet detects multiple overlapping linear frequency-modulated components directly from short complex baseband observations. The estimator combines coherent residual proposals, continuous joint fitting, and learned selection of a fitted set with an unknown component count.

This repository accompanies **ChirpSet: Learning to Detect and Estimate Overlapping Chirps**. It includes the frozen model and proposal, refinement, and readout implementations used in the manuscript, a small inference example, and the archived six-method outputs for the mixed-order detection and noise tests.

## Installation

Use Python 3.10 or newer. Install the dependencies in a virtual environment:

~~~sh
python -m pip install -r requirements.txt
~~~

The reference entry point runs on the CPU by default. To use the accelerated path with `--device cuda`, install the PyTorch CUDA build matching your NVIDIA driver.

## Run inference

~~~sh
python chirpset.py --input examples/iq.npz --out work/demo.npz
~~~

Inputs are NumPy arrays of complex samples with shape `(128,)` or `(records, 128)`. A `.npz` input uses the key `signals`. The output contains `count`, the estimated number of components in each record, and `position`, the padded array of `(frequency, chirp rate)` pairs. The first `count[i]` pairs are valid for record `i`.

The canonical coordinate system assumes 128 samples in a one-second aperture. Frequency is referenced to sample index 64. For an aperture of duration $T$ seconds, express the returned frequency and chirp rate in physical units by dividing by $T$ and $T^2$, respectively.

## Check the six-method comparison

~~~sh
python benchmarks/evaluate.py
~~~

This recomputes component detection and record-level false alarms from the saved estimates on 1,000 mixed-order signals and 4,096 noise-only records. The output includes micro-F1, matched detections, and false detections for FRFT-Net, RFT, LVD, classical FrFT, iterative least squares, and ChirpSet.

To run ChirpSet on the released mixed-test IQ and score the new estimates:

~~~sh
python chirpset.py --input benchmarks/mixed_test.npz --out work/mixed.npz --device cuda
python benchmarks/evaluate.py --mixed-predictions work/mixed.npz
~~~

See [benchmark details](docs/benchmarks.md) for the matching rule, fixture scope, and model identity.

## Supplemental checks

The [benchmark guide](docs/benchmarks.md#supplemental-checks) gives commands for matching-tolerance sensitivity, fixed-parameter bias and variance, accelerator memory, and RadarML pulse preparation.
