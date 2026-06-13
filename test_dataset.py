from hubmap_dataset import HuBMAPDataset

dataset = HuBMAPDataset(
    "data/hubmap_512",
    "data/hubmap_512/train.txt"
)

img, mask = dataset[0]

print(img.shape)
print(mask.shape)