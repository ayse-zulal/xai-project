import torch

from tqdm import tqdm
from torch.utils.data import DataLoader
from torch.utils.data import Subset
from hubmap_dataset import HuBMAPDataset
from model import SegNeXtHuBMAP
from losses import BCEDiceLoss
from metrics import dice_score, iou_score


device = "cuda"


train_dataset = HuBMAPDataset(
    "data/hubmap_1024",
    "data/hubmap_1024/train.txt"
)

train_dataset = Subset(
    train_dataset,
    list(range(20))
)

val_dataset = HuBMAPDataset(
    "data/hubmap_1024",
    "data/hubmap_1024/val.txt"
)

val_dataset = train_dataset


train_loader = DataLoader(
    train_dataset,
    batch_size=1,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=1,
    shuffle=False,
    num_workers=0
)


model = SegNeXtHuBMAP().to(device)

criterion = BCEDiceLoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-5,
    weight_decay=1e-4
)

epochs = 30


for epoch in range(epochs):

    model.train()

    train_loss = 0

    for images, masks in tqdm(train_loader):

        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()

        preds = model(images)

        loss = criterion(
            preds,
            masks
        )

        loss.backward()

        optimizer.step()

        train_loss += loss.item()

    model.eval()

    dices = []
    ious = []

    with torch.no_grad():

        for images, masks in val_loader:

            images = images.to(device)
            masks = masks.to(device)

            preds = model(images)

            probs = torch.sigmoid(preds)

            print(
                "mean=",
                probs.mean().item(),
                "min=",
                probs.min().item(),
                "max=",
                probs.max().item()
            )

            dices.append(
                dice_score(
                    preds,
                    masks
                )
            )

            ious.append(
                iou_score(
                    preds,
                    masks
                )
            )

    print(
        f"Epoch {epoch+1}/{epochs} "
        f"Loss={train_loss/len(train_loader):.4f} "
        f"Dice={sum(dices)/len(dices):.4f} "
        f"IoU={sum(ious)/len(ious):.4f}"
    )


torch.save(
    model.state_dict(),
    "segnext_hubmap_overfitting_test_lighthamhead.pth"
)