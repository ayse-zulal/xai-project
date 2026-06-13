import torch
import torch.nn as nn
import torch.nn.functional as F

from mmseg.models.backbones.mscan import MSCAN


class SegNeXtHuBMAP(nn.Module):

    def __init__(self):
        super().__init__()

        self.backbone = MSCAN(
            embed_dims=[32, 64, 160, 256],
            depths=[3, 3, 5, 2],
            mlp_ratios=[8, 8, 4, 4],
            norm_cfg=dict(type='BN', requires_grad=True)
        )

        self.decoder = nn.Sequential(
            nn.Conv2d(256, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            nn.Conv2d(128, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 1, 1)
        )

    def forward(self, x):

        feats = self.backbone(x)

        x = feats[-1]

        x = self.decoder(x)

        x = F.interpolate(
            x,
            size=(512, 512),
            mode="bilinear",
            align_corners=False
        )

        return x


model = SegNeXtHuBMAP()

x = torch.randn(2, 3, 512, 512)

y = model(x)

print(y.shape)