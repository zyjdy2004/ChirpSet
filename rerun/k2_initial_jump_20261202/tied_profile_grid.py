"""Joint two-chirp profile search on each axis-equality manifold."""

import math

import torch


class TiedProfileGrid:
    """Enumerate unordered pairs of distinct chirps with one shared coordinate."""

    def __init__(self, solver, axis, *, grid=None):
        if axis not in (0, 1):
            raise ValueError("Shared axis must be frequency or rate")
        self.axis = axis
        if grid is None:
            f = torch.arange(-64, 65, device=solver.device, dtype=torch.float64) * .5
            g = torch.arange(-32, 33, device=solver.device, dtype=torch.float64) * 2.
            grid = (f, g) if axis == 0 else (g, f)
        self.shared, self.separate = grid
        dual = self.separate.unsqueeze(0).expand(len(self.shared), -1)
        common = self.shared.unsqueeze(1).expand_as(dual)
        grid = torch.stack((common, dual) if axis == 0 else (dual, common), -1)
        atoms = solver.atoms(grid.reshape(1, -1, 2))[0].T / math.sqrt(len(solver.t))
        self.dictionary = atoms.conj().T.contiguous()
        self.left, self.right = torch.triu_indices(len(self.separate), len(self.separate), 1,
                                                  device=solver.device)
        # Multiplication by the shared unit-modulus chirp cancels in A^H A.
        separate = atoms.reshape(len(self.shared), len(self.separate), -1)[len(self.shared) // 2]
        gram = separate.conj() @ separate.T
        self.cross = gram[self.left, self.right].contiguous()
        self.determinant = 1. - self.cross.abs().square()
        if bool((self.determinant <= 1e-10).any()):
            raise ValueError("Grid has an effectively repeated atom pair")

    @torch.inference_mode()
    def search(self, waveforms):
        matched = (waveforms @ self.dictionary).reshape(len(waveforms), len(self.shared), -1)
        best_energy = waveforms.real.new_full((len(waveforms),), -torch.inf)
        best_common = torch.zeros(len(waveforms), dtype=torch.long, device=waveforms.device)
        best_pair = best_common.clone()
        # Chunk the common-coordinate axis without changing its enumeration or tie order.
        for offset, slab in enumerate(matched.split(16, dim=1)):
            left, right = slab[..., self.left], slab[..., self.right]
            numerator = left.abs().square() + right.abs().square()
            numerator -= 2. * (left.conj() * self.cross * right).real
            energy = numerator / self.determinant
            value, index = energy.flatten(1).max(dim=1)
            prefer = value > best_energy
            best_energy = torch.where(prefer, value, best_energy)
            best_common = torch.where(prefer, offset * 16 + index // len(self.left), best_common)
            best_pair = torch.where(prefer, index % len(self.left), best_pair)
        common = self.shared[best_common, None].expand(-1, 2)
        separate = self.separate[torch.stack((self.left[best_pair], self.right[best_pair]), dim=1)]
        p = torch.stack((common, separate) if self.axis == 0 else (separate, common), -1)
        return p, best_energy
