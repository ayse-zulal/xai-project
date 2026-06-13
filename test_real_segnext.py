import torch

from mmseg.models.backbones.mscan import MSCAN
from mmseg.models.decode_heads.ham_head import LightHamHead

import torch

device = "cuda"

backbone = MSCAN(
    embed_dims=[32,64,160,256],
    depths=[3,3,5,2],
    mlp_ratios=[8,8,4,4],
    norm_cfg=dict(type='BN', requires_grad=True)
).to(device)

head = LightHamHead(
    in_channels=[64,160,256],
    in_index=[1,2,3],
    channels=256,
    ham_channels=256,
    num_classes=1,
    norm_cfg=dict(type='BN', requires_grad=True),
    align_corners=False
).to(device)

x = torch.randn(1,3,512,512).to(device)

feats = backbone(x)

y = head(feats)

print(y.shape)