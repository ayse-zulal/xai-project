import torch
import matplotlib.pyplot as plt

from hubmap_dataset import HuBMAPDataset
from model import SegNeXtHuBMAP

device = "cuda"

dataset = HuBMAPDataset(
    "data/hubmap_512",
    "data/hubmap_512/train.txt"
)

image, mask = dataset[0]

image = image.unsqueeze(0).to(device)
image.requires_grad = True

model = SegNeXtHuBMAP().to(device)

model.load_state_dict(
    torch.load(
        "segnext_hubmap_overfitting_test_lighthamhead.pth"
    )
)

model.eval()

pred = model(image)

score = pred.mean()

score.backward()

saliency = image.grad.abs().max(dim=1)[0]

saliency = saliency.squeeze().cpu().numpy()

img = image.detach().cpu().squeeze().permute(1,2,0).numpy()

plt.figure(figsize=(12,5))

plt.subplot(1,2,1)
plt.imshow(img)
plt.title("Input Image")
plt.axis("off")

plt.subplot(1,2,2)
plt.imshow(saliency, cmap="hot")
plt.title("Saliency Map")
plt.axis("off")

plt.savefig("saliency_result.png")
plt.show()