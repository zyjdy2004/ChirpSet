# Benchmarks

## Archive and scoring

| File | Contents |
| --- | --- |
| `examples/iq.npz` | Twelve observed waveforms selected in archive order from the mixed-order and noise tests |
| `examples/expected.npz` | Frozen archival coordinates and estimated counts for the twelve observations |
| `benchmarks/mixed_test.npz` | Complex IQ, references, SNRs, and six sets of estimates on 1,000 common observations |
| `benchmarks/noise_test.npz` | Counts and coordinates from the six methods on 4,096 common noise-only observations |
| `benchmarks/reference_metrics.json` | Summary values for the synthetic and measured studies, including RadarML pulse mixtures |

Ordinary matching minimizes total assignment cost before applying the 0.05 distance threshold. The cost is Euclidean distance on frequency and chirp-rate errors divided by 64 and 256, respectively. Micro-F1 pools matches, false detections, and misses across observations. A noise-only observation counts as a record-level false alarm when the method returns a nonempty set.

`benchmarks/evaluate.py` recomputes the two archived benchmarks listed in the README. The additional summaries describe the rest of the evaluation. The measured pulse experiments use controlled overlaps of separately captured over-the-air recordings from the [RadarML Dataset](https://doi.org/10.5522/04/30752767.v1).

## Frozen inference

The release contains the five weight files for the residual proposer, path reader, reference subset reader, predictive reader, and final transition reader. The identity manifest at `results/axis_consistency_fix_20261203/model.json` records their SHA-256 values and source bindings. The shared-coordinate refinement is identified in `results/paired_spacing_check_20261204/model.json`.

The CPU entry point uses the same weights and inference decisions through the PyTorch reference operations. The CUDA entry point also enables the captured accelerator kernels. The RTX 4090 latency values in the manuscript are hardware-specific.

## Supplemental checks

Run the following commands from the repository root.

~~~sh
python benchmarks/reviewer_metrics.py
python benchmarks/fixed_chirp.py
python benchmarks/memory_cuda.py
~~~

- The tolerance analysis uses the mixed-order test, 6,400 saved outputs from the count-stratified SNR sweeps, and 18,000 controlled pairs. The grouped fixture stores all six methods. The controlled-pair fixture stores ChirpSet and iterative LS. Micro-F1 uses assignment before thresholding, while set error caps localization cost at 0.05 and charges 0.025 for each missed or extra component. The pair analysis retains the one-third-gap cap on the swept coordinate at every tolerance scale.
- The fixed-chirp diagnostic generates 1,000 independent noisy draws at each of −10, 0, and 10 dB using a 3.27 Hz center frequency and a 13.4 Hz/s chirp rate. The known-count paths return one estimate per observation. Bias, variance, and mean squared error include all observations.
- The memory check requires CUDA and uses the first 48 mixed-test observations at batch size one. The script records peak allocated and reserved PyTorch memory and compares counts with the saved predictions.

Reference JSON files are in [supplement_results](../benchmarks/supplement_results).

## Measured radar pulse preparation

The [RadarML dataset](https://doi.org/10.5522/04/30752767.v1) supplies the four 10-microsecond captures listed in [source_receipt.json](../benchmarks/radarml/source_receipt.json). Place the extracted capture arrays in `benchmarks/radarml/raw/`. The preprocessing script checks the source hashes, recovers the calibration time origin and expected slopes, and builds the isolated-pulse, off-pulse, and controlled two-pulse inputs with source lineage.

~~~sh
python benchmarks/radarml/prepare_radarml.py
python chirpset.py --input benchmarks/radarml/iq/pair_0db.npz --out work/radarml-0db.npz --device cuda
~~~

The [four-pulse example record](../benchmarks/radarml/figure7_example.json) provides the source setting, pulse and noise record indices, applied shifts and gains, physical references, and the saved estimates of all six methods for the example shown in the manuscript.
