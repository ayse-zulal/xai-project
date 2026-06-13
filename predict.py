import torch

from hubmap_dataset import HuBMAPDataset
from model import SegNeXtHuBMAP

device = "cuda"

dataset = HuBMAPDataset(
    "data/hubmap_512",
    "data/hubmap_512/train.txt"
)

image, mask = dataset[0]

model = SegNeXtHuBMAP().to(device)

model.load_state_dict(
    torch.load(
        "segnext_hubmap_overfitting_test_lighthamhead.pth"
    )
)

model.eval()

with torch.no_grad():

    pred = model(
        image.unsqueeze(0).to(device)
    )

    prob = torch.sigmoid(pred)

    print("prob mean =", prob.mean().item())
    print("prob min =", prob.min().item())
    print("prob max =", prob.max().item())

    pred_bin = (prob > 0.5).float()

    print("pred pixels =", pred_bin.sum().item())
    print("mask pixels =", mask.sum().item())