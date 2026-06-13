import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt

from model import SegNeXtHuBMAP
from hubmap_dataset import HuBMAPDataset

device = "cuda"

dataset = HuBMAPDataset(
    "data/hubmap_512",
    "data/hubmap_512/train.txt"
)

image, mask = dataset[0]

image_batch = image.unsqueeze(0).to(device)

model = SegNeXtHuBMAP().to(device)

model.load_state_dict(
    torch.load(
        "segnext_hubmap_overfitting_test_lighthamhead.pth"
    )
)

model.eval()

with torch.no_grad():

    feats = model.backbone(image_batch)

feature_map = feats[-1]

cam = feature_map.mean(dim=1)

cam = cam.squeeze().cpu().numpy()

cam = np.maximum(cam,0)

cam = (cam-cam.min())/(cam.max()-cam.min()+1e-8)

cam = cv2.resize(
    cam,
    (512,512)
)

image_np = image.permute(1,2,0).numpy()

plt.figure(figsize=(15,5))

plt.subplot(1,3,1)
plt.imshow(image_np)
plt.title("Image")

plt.subplot(1,3,2)
plt.imshow(cam,cmap="jet")
plt.title("Feature Activation")

plt.subplot(1,3,3)
plt.imshow(image_np)
plt.imshow(cam,cmap="jet",alpha=0.5)
plt.title("Overlay")

plt.show()