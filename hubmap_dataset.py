import os
import cv2
import torch
import numpy as np

from torch.utils.data import Dataset


class HuBMAPDataset(Dataset):

    def __init__(self, root_dir, split_file):

        self.root_dir = root_dir

        with open(split_file) as f:
            self.ids = [x.strip() for x in f.readlines()]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):

        img_id = self.ids[idx]

        image_path = os.path.join(
            self.root_dir,
            "images",
            f"{img_id}.png"
        )

        mask_path = os.path.join(
            self.root_dir,
            "masks",
            f"{img_id}.png"
        )

        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mask = cv2.imread(
            mask_path,
            cv2.IMREAD_GRAYSCALE
        )

        image = image.astype(np.float32) / 255.0
        mask = (mask > 127).astype(np.float32)

        image = torch.tensor(
            image.transpose(2, 0, 1),
            dtype=torch.float32
        )

        mask = torch.tensor(
            mask[None],
            dtype=torch.float32
        )

        return image, mask