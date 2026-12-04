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
