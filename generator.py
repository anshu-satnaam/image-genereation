import torch
import torch.nn as nn


class Generator(nn.Module):
    def __init__(self, z_dim=100, img_channels=3, features_g=64):
        super(Generator, self).__init__()

        self.net = nn.Sequential(
            self._block(z_dim, features_g * 4, 4, 1, 0),     # 4x4
            self._block(features_g * 4, features_g * 2, 4, 2, 1),  # 8x8
            self._block(features_g * 2, features_g, 4, 2, 1),      # 16x16
            self._block(features_g, features_g // 2, 4, 2, 1),     # 32x32
            nn.ConvTranspose2d(features_g // 2, img_channels, 4, 2, 1),  # 64x64
            nn.Tanh()
        )

    def _block(self, in_channels, out_channels, kernel, stride, padding):
        return nn.Sequential(
            nn.ConvTranspose2d(in_channels, out_channels, kernel, stride, padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(True)
        )

    def forward(self, x):
        return self.net(x)
