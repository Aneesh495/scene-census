"""Feature pyramid, budget-matched detectors and learned mask prototypes."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .taxonomy import STUFF, THINGS

PROTOTYPES = 8
SLOTS = 24
SPECS = {"tiny": (16, 128), "small": (24, 160)}


class Conv(nn.Sequential):
    def __init__(self, incoming, outgoing, stride=1):
        super().__init__(nn.Conv2d(incoming, outgoing, 3, stride, 1, bias=False),
                         nn.GroupNorm(4, outgoing), nn.SiLU())


class Pyramid(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.stem = nn.Sequential(Conv(3, width, 2), Conv(width, width, 2))
        self.stage2 = nn.Sequential(Conv(width, width * 2, 2), Conv(width * 2, width * 2))
        self.stage3 = nn.Sequential(Conv(width * 2, width * 2, 2), Conv(width * 2, width * 2))
        self.lateral2 = nn.Conv2d(width * 2, width, 1)
        self.lateral3 = nn.Conv2d(width * 2, width, 1)
        self.refine = Conv(width, width)

    def forward(self, images):
        fine = self.stem(images)
        middle = self.stage2(fine)
        coarse = self.lateral3(self.stage3(middle))
        middle = self.lateral2(middle) + F.interpolate(coarse, middle.shape[-2:], mode="nearest")
        fine = self.refine(fine + F.interpolate(middle, fine.shape[-2:], mode="nearest"))
        return fine, middle, coarse


def grid(height, width, device):
    yy, xx = torch.meshgrid(torch.arange(height, device=device), torch.arange(width, device=device),
                            indexing="ij")
    return torch.stack(((xx + .5) / width, (yy + .5) / height), -1).reshape(-1, 2)


def parameter_boxes(raw, centers=None):
    if centers is None:
        position = raw[..., :2].sigmoid()
    else:
        position = centers + raw[..., :2].tanh() * .12
    half_extent = raw[..., 2:].sigmoid() * .23 + .004
    return torch.cat((position - half_extent, position + half_extent), dim=-1).clamp(0, 1)


class CensusNet(nn.Module):
    def __init__(self, detector="dense", profile="tiny"):
        super().__init__()
        if profile not in SPECS or detector not in ("dense", "query"):
            raise ValueError("Unknown network profile or detector")
        width, self.size = SPECS[profile]
        self.detector, self.profile = detector, profile
        self.pyramid = Pyramid(width)
        self.background = nn.Sequential(Conv(width, width), nn.Conv2d(width, len(STUFF), 1))
        self.prototypes = nn.Sequential(Conv(width, width), nn.Conv2d(width, PROTOTYPES, 1))
        features = 1 + len(THINGS) + 4 + PROTOTYPES + 1
        if detector == "dense":
            self.head = nn.Sequential(Conv(width, width), nn.Conv2d(width, features, 1))
        else:
            self.slots = nn.Parameter(torch.randn(SLOTS, width) * .2)
            self.positions = nn.Linear(2, width)
            self.level = nn.Parameter(torch.randn(2, width) * .02)
            self.cross = nn.MultiheadAttention(width, 4, batch_first=True)
            self.norm = nn.LayerNorm(width)
            self.head = nn.Sequential(nn.Linear(width, width * 2), nn.GELU(), nn.Linear(width * 2, features))

    def forward(self, images):
        fine, middle, coarse = self.pyramid(images)
        centers = None
        if self.detector == "dense":
            # At stride four, separate small objects retain distinct candidate centers.
            height, width = fine.shape[-2:]
            rows = self.head(fine).flatten(2).transpose(1, 2)
            centers = grid(height, width, fine.device)
        else:
            sources = []
            for level, plane in enumerate((middle, coarse)):
                xy = grid(*plane.shape[-2:], plane.device)
                sources.append(plane.flatten(2).transpose(1, 2) + self.positions(xy) + self.level[level])
            context = torch.cat(sources, dim=1)
            queries = self.slots.expand(images.shape[0], -1, -1)
            attention, _ = self.cross(queries, context, context, need_weights=False)
            rows = self.head(self.norm(queries + attention))
        objectness, logits, raw, kernels, bias = rows.split((1, len(THINGS), 4, PROTOTYPES, 1), dim=-1)
        return {"objectness": objectness.squeeze(-1), "class": logits,
                "boxes": parameter_boxes(raw, centers), "centers": centers,
                "kernels": kernels, "bias": bias.squeeze(-1),
                "prototypes": self.prototypes(fine), "stuff": self.background(fine)}


def mask_logits(output, index, candidates):
    weights = output["kernels"][index, candidates]
    return (torch.einsum("kc,chw->khw", weights, output["prototypes"][index]) / math.sqrt(PROTOTYPES)
            + output["bias"][index, candidates, None, None])
