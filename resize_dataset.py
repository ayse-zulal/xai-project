import os
import cv2

IMG_DIR = "data/hubmap/images"
MASK_DIR = "data/hubmap/masks"

OUT_IMG = "data/hubmap_1024/images"
OUT_MASK = "data/hubmap_1024/masks"

os.makedirs(OUT_IMG, exist_ok=True)
os.makedirs(OUT_MASK, exist_ok=True)

for fname in os.listdir(IMG_DIR):

    img = cv2.imread(
        os.path.join(IMG_DIR, fname)
    )

    mask = cv2.imread(
        os.path.join(MASK_DIR, fname),
        cv2.IMREAD_GRAYSCALE
    )

    img = cv2.resize(
        img,
        (1024,1024),
        interpolation=cv2.INTER_LINEAR
    )

    mask = cv2.resize(
        mask,
        (1024,1024),
        interpolation=cv2.INTER_NEAREST
    )

    cv2.imwrite(
        os.path.join(OUT_IMG, fname),
        img
    )

    cv2.imwrite(
        os.path.join(OUT_MASK, fname),
        mask
    )

print("DONE")