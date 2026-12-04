"""Attempt 2: reallocate head capacity toward the readout that drives decisions.

The count head holds 19,979 parameters but feeds a single 11-way marginal, while
the quality head that produces mu has only 1,067. This variant narrows the count
head (192->32->11) and gives the per-slot quality head one hidden layer
(96->48->11). Net parameter count falls; the extra arithmetic runs on 100 slots
and is small next to the feed-forward branch.
"""
from pathlib import Path
import sys

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rerun.core_combo_deletions_20261201.model import ComboDeletionCore  # noqa: E402

MODULES = frozenset({'value_out', 'wave', 'base', 'context'})
COUNT_HIDDEN, QUALITY_HIDDEN = 32, 48
SEED = 20261201


class Reallocated(ComboDeletionCore):
    """Compact arm with the two output heads rebuilt at new widths."""

    def __init__(self, original=None, seed=SEED):
        super().__init__(MODULES, original)
        generator = torch.Generator().manual_seed(seed)
        count = nn.Sequential(
            nn.LayerNorm(192),
            nn.Linear(192, COUNT_HIDDEN),
            nn.GELU(),
            nn.Linear(COUNT_HIDDEN, 11))
        quality = nn.Sequential(
            nn.Linear(96, QUALITY_HIDDEN),
            nn.GELU(),
            nn.Linear(QUALITY_HIDDEN, 11))
        for layer in (count[1], count[3], quality[0], quality[2]):
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(layer.weight)
            bound = 1/fan_in**0.5
            with torch.no_grad():
                layer.weight.uniform_(-bound, bound, generator=generator)
                layer.bias.uniform_(-bound, bound, generator=generator)
        self.cardinality = nn.ModuleList([count])
        self.quality = nn.ModuleList([quality])
        self.parameter_count = sum(p.numel() for p in self.parameters())

    def forward(self, signal, initial, base, valid):
        return super().forward(signal, initial, base, valid)


def build(original=None, seed=SEED):
    return Reallocated(original, seed)
