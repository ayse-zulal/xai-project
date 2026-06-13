# check_masks.py

import cv2
import matplotlib.pyplot as plt

img = cv2.imread("data/hubmap_512/images/10044.png")
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

mask = cv2.imread(
    "data/hubmap_512/masks/10044.png",
    cv2.IMREAD_GRAYSCALE
)

print(mask.min())
print(mask.max())
print(mask.shape)

plt.figure(figsize=(10,5))

plt.subplot(1,2,1)
plt.imshow(img)
plt.title("Image")

plt.subplot(1,2,2)
plt.imshow(mask, cmap="gray")
plt.title("Mask")

plt.show()