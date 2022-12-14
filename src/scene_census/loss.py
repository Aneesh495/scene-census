"""One-to-one supervision, dense center assignment and shared mask losses."""

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch.nn import functional as F

from .network import mask_logits


def assign(output, index, target_boxes, target_classes):
    if output["centers"] is not None:
        center = (target_boxes[:, :2] + target_boxes[:, 2:]) * .5
        cost = torch.cdist(output["centers"], center, p=1)
    else:
        prob = output["class"][index].softmax(-1)
        cost = (torch.cdist(output["boxes"][index], target_boxes, p=1) * 5
                - prob[:, target_classes] - output["objectness"][index].sigmoid()[:, None])
    rows, columns = linear_sum_assignment(cost.detach().cpu().numpy())
    return torch.as_tensor(rows, device=target_boxes.device), torch.as_tensor(columns, device=target_boxes.device)


def dice_loss(logits, targets):
    probs = logits.sigmoid().flatten(1)
    targets = targets.flatten(1)
    return (1 - (2 * (probs * targets).sum(1) + 1) /
            (probs.sum(1) + targets.sum(1) + 1)).mean()


def losses(output, semantic, objects):
    full_logits = F.interpolate(output["stuff"], semantic.shape[-2:], mode="bilinear", align_corners=False)
    valid = (semantic != -100).sum().clamp_min(1)
    stuff = F.cross_entropy(full_logits, semantic, ignore_index=-100, reduction="sum") / valid
    objectness = output["objectness"]
    foreground = torch.zeros_like(objectness)
    terms = {"class": [], "box": [], "mask": []}
    for index, annotations in enumerate(objects):
        if not annotations:
            continue
        device = objectness.device
        labels, boxes, masks = zip(*annotations)
        labels = torch.tensor(labels, device=device)
        boxes = torch.tensor(np.asarray(boxes), device=device, dtype=torch.float32)
        rows, columns = assign(output, index, boxes, labels)
        foreground[index, rows] = 1
        terms["class"].append(F.cross_entropy(output["class"][index, rows], labels[columns]))
        terms["box"].append(F.smooth_l1_loss(output["boxes"][index, rows], boxes[columns], beta=.06))
        logits = mask_logits(output, index, rows)
        targets = torch.from_numpy(np.stack(masks)).float().to(device)[columns]
        targets = F.interpolate(targets[:, None], logits.shape[-2:], mode="area").squeeze(1)
        weights = 1 + targets * 7
        terms["mask"].append(F.binary_cross_entropy_with_logits(logits, targets, weight=weights)
                             + dice_loss(logits, targets))
    prob = objectness.sigmoid()
    bce = F.binary_cross_entropy_with_logits(objectness, foreground, reduction="none")
    focal = torch.where(foreground.bool(), (1 - prob).square(), prob.square())
    bce = (bce * focal * torch.where(foreground.bool(), 1., .35)).sum() / foreground.sum().clamp_min(1)
    result = {key: torch.stack(values).mean() if values else objectness.sum() * 0
              for key, values in terms.items()}
    result.update(stuff=stuff, object=bce)
    result["total"] = 2 * stuff + 2 * bce + result["class"] + 8 * result["box"] + 2 * result["mask"]
    return result
