import torch.nn as nn
import torch.nn.functional as F

from mmseg.models.backbones.mscan import MSCAN
from mmseg.models.decode_heads.ham_head import LightHamHead


class SegNeXtHuBMAP(nn.Module):

    def __init__(self):
        super().__init__()

        self.backbone = MSCAN(
            embed_dims=[32,64,160,256],
            depths=[3,3,5,2],
            mlp_ratios=[8,8,4,4],
            norm_cfg=dict(type='BN', requires_grad=True)
        )

        self.decode_head = LightHamHead(
            in_channels=[64,160,256],
            in_index=[1,2,3],
            channels=256,
            ham_channels=256,
            num_classes=1,
            norm_cfg=dict(type='BN', requires_grad=True),
            align_corners=False
        )

    def forward(self, x):

        H, W = x.shape[2:]

        feats = self.backbone(x)

        x = self.decode_head(feats)

        x = F.interpolate(
            x,
            size=(H, W),
            mode="bilinear",
            align_corners=False
        )

        return x