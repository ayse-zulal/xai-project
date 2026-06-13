import torch


def dice_score(pred, target):

    pred = torch.sigmoid(pred)
    pred = (pred > 0.5).float()

    intersection = (pred * target).sum()

    score = (
        2 * intersection + 1e-6
    ) / (
        pred.sum() + target.sum() + 1e-6
    )

    return score.item()


def iou_score(pred, target):

    pred = torch.sigmoid(pred)
    pred = (pred > 0.3).float()

    intersection = (pred * target).sum()

    union = (
        pred.sum()
        + target.sum()
        - intersection
    )

    score = (
        intersection + 1e-6
    ) / (
        union + 1e-6
    )

    return score.item()