"""
L-FRFT-2048: High-resolution variant of L-FRFT with 2048x2048 output.

Identical to L-FRFT (model.py) except the decoder has one additional
PixelShuffle upsampling stage (16x total instead of 8x).
Combined with sigma=3 Gaussian GT peaks on the 2048 grid, the physical
peak width is halved compared to the 1024 model, yielding finer MSE.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import CBAM, ResidualBlock, FRFTScanningLayer


class SRDecoder16x(nn.Module):
    """16x super-resolution decoder: 128x128 -> 2048x2048."""
    def __init__(self, out_channels=1, base=64):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, base, 5, padding=2),
            nn.BatchNorm2d(base), nn.ReLU(inplace=True), CBAM(base)
        )
        self.denoiser = nn.Sequential(*[ResidualBlock(base) for _ in range(24)])
        self.use_checkpoint = False

        self.feat_gate = nn.Sequential(
            nn.Conv2d(base + 2, base // 4, 1), nn.ReLU(inplace=True),
            nn.Conv2d(base // 4, 1, 1), nn.Sigmoid()
        )

        # 4 upsampling stages: 128 -> 256 -> 512 -> 1024 -> 2048
        self.up1 = nn.Sequential(
            nn.Conv2d(base, base * 2, 3, padding=1), nn.PixelShuffle(2),
            nn.BatchNorm2d(base // 2), nn.ReLU(inplace=True)
        )
        self.refine1 = ResidualBlock(base // 2)       # 32ch @ 256

        self.up2 = nn.Sequential(
            nn.Conv2d(base // 2, base, 3, padding=1), nn.PixelShuffle(2),
            nn.BatchNorm2d(base // 4), nn.ReLU(inplace=True)
        )
        self.refine2 = ResidualBlock(base // 4)        # 16ch @ 512

        self.up3 = nn.Sequential(
            nn.Conv2d(base // 4, base // 2, 3, padding=1), nn.PixelShuffle(2),
            nn.BatchNorm2d(base // 8), nn.ReLU(inplace=True)
        )
        self.refine3 = ResidualBlock(base // 8)         # 8ch @ 1024

        self.up4 = nn.Sequential(
            nn.Conv2d(base // 8, base // 4, 3, padding=1), nn.PixelShuffle(2),
            nn.BatchNorm2d(base // 16), nn.ReLU(inplace=True)
        )                                               # 4ch @ 2048

        self.final_head = nn.Sequential(
            nn.Conv2d(base // 16, 16, 3, padding=1),
            nn.BatchNorm2d(16), nn.ReLU(inplace=True),
            nn.Conv2d(16, out_channels, 3, padding=1),
            nn.Sigmoid()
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
        feat = self.refine1(self.up1(feat))     # 256x256
        feat = self.refine2(self.up2(feat))     # 512x512
        feat = self.refine3(self.up3(feat))     # 1024x1024
        feat = self.up4(feat)                   # 2048x2048
        return self.final_head(feat)


class L_FRFT_Net_2048(nn.Module):
    """L-FRFT with 2048x2048 output resolution."""
    def __init__(self):
        super().__init__()
        self.frft_layer = FRFTScanningLayer(N=128, dim_a=128)
        self.decoder = SRDecoder16x(out_channels=1, base=64)

    def forward(self, x_raw):
        if x_raw.shape[-1] == 2:
            real, imag = x_raw[..., 0], x_raw[..., 1]
        elif x_raw.shape[-2] == 2:
            real, imag = x_raw.select(-2, 0), x_raw.select(-2, 1)
        else:
            raise ValueError(f"Shape error")
        return self.decoder(self.frft_layer(torch.complex(real, imag)))

    def load_pretrained_1024(self, ckpt_path, device='cpu'):
        """Load weights from the 1024 model, skipping new / incompatible layers.

        Explicitly skips ALL final_head params because the 2048 model's
        final_head has different input channels (4 vs 8). Loading shape-
        compatible params (bias, BN, last Conv2d) from the 1024 model
        causes dead gradients: the pretrained negative bias combined with
        random features makes all pre-Hardtanh outputs <= 0.
        """
        skip_prefixes = ('decoder.final_head',)

        ckpt = torch.load(ckpt_path, map_location=device)
        if 'model_state_dict' in ckpt:
            state = ckpt['model_state_dict']
        elif 'model' in ckpt:
            state = ckpt['model']
        else:
            state = ckpt

        own = self.state_dict()
        loaded, skipped = [], []
        for k, v in state.items():
            if any(k.startswith(p) for p in skip_prefixes):
                skipped.append(k)
            elif k in own and own[k].shape == v.shape:
                own[k] = v
                loaded.append(k)
            else:
                skipped.append(k)

        self.load_state_dict(own)
        print(f"Loaded {len(loaded)} params from 1024 model, skipped {len(skipped)}")
        if skipped:
            print(f"  Skipped: {skipped[:10]}{'...' if len(skipped) > 10 else ''}")
        return loaded, skipped
