import torch

from torch.utils.data import DataLoader

from hubmap_dataset import HuBMAPDataset
from model import SegNeXtHuBMAP

device = "cuda"

val_dataset = HuBMAPDataset(
    "data/hubmap_512",
    "data/hubmap_512/val.txt"
)

val_loader = DataLoader(
    val_dataset,
    batch_size=1,
    shuffle=False,
    num_workers=0
)

model = SegNeXtHuBMAP().to(device)

model.load_state_dict(
    torch.load(
        "segnext_hubmap.pth",
        map_location=device
    )
)

model.eval()


def dice_score(pred, target, threshold):

    pred = (pred > threshold).float()

    intersection = (pred * target).sum()

    dice = (
        2 * intersection + 1e-6
    ) / (
        pred.sum() + target.sum() + 1e-6
    )

    return dice.item()


for threshold in [0.5, 0.4, 0.3, 0.25, 0.2]:

    dices = []

    with torch.no_grad():

        for images, masks in val_loader:

            images = images.to(device)
            masks = masks.to(device)

            logits = model(images)

            probs = torch.sigmoid(logits)

            dices.append(
                dice_score(
                    probs,
                    masks,
                    threshold
                )
            )

    print(
        f"Threshold={threshold} "
        f"Dice={sum(dices)/len(dices):.4f}"
    )