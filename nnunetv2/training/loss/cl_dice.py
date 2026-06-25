import torch
import torch.nn as nn
from typing import Callable
from .soft_skeleton import SoftSkeletonize

class SoftClDice(nn.Module):
    def __init__(self, smooth=1., exclude_background=False, batch_dice=True):
        super(SoftClDice, self).__init__()
        self.soft_skeletonize = SoftSkeletonize(num_iter=7)
        self.smooth = smooth
        self.exclude_background = exclude_background
        self.batch_dice = batch_dice

    def forward(self, y_pred, y_true):
        if self.exclude_background:
            y_pred = y_pred[:, 1:]
            y_true = y_true[:, 1:]

        skel_pred = self.soft_skeletonize(y_pred)
        skel_true = self.soft_skeletonize(y_true)

        # intersection over the batch or individual samples
        axes = tuple(range(2, y_pred.ndim))  # (H, W, D) or (H, W) for 2D
        tp = (skel_pred * y_true).sum(dim=axes)
        pred_sum = skel_pred.sum(dim=axes)
        tprec = (tp + self.smooth) / (pred_sum + self.smooth)

        tp2 = (skel_true * y_pred).sum(dim=axes)
        gt_sum = skel_true.sum(dim=axes)
        tsens = (tp2 + self.smooth) / (gt_sum + self.smooth)

        cl_dice = 1. - 2. * (tprec * tsens) / (tprec + tsens + 1e-8)

        if self.batch_dice:
            cl_dice = cl_dice.mean()

        return cl_dice


class SoftDice(nn.Module):
    def __init__(self, smooth=1., exclude_background=False, batch_dice=True):
        super(SoftDice, self).__init__()
        self.smooth = smooth
        self.exclude_background = exclude_background
        self.batch_dice = batch_dice

    def forward(self, y_pred, y_true):
        if self.exclude_background:
            y_pred = y_pred[:, 1:]
            y_true = y_true[:, 1:]

        axes = tuple(range(2, y_pred.ndim))  # dims over which to sum

        intersect = (y_pred * y_true).sum(dim=axes)
        pred_sum = y_pred.sum(dim=axes)
        gt_sum = y_true.sum(dim=axes)

        dice = (2. * intersect + self.smooth) / (pred_sum + gt_sum + self.smooth)

        if self.batch_dice:
            dice = dice.mean()

        return 1. - dice


class SoftDiceClDice(nn.Module):
    def __init__(self, alpha=0.5, smooth=1., exclude_background=False, batch_dice=True):
        super(SoftDiceClDice, self).__init__()
        self.alpha = alpha
        self.dice = SoftDice(smooth, exclude_background, batch_dice)
        self.cldice = SoftClDice(smooth, exclude_background, batch_dice)

    def forward(self, y_pred, y_true):
        return (1.0 - self.alpha) * self.dice(y_pred, y_true) + self.alpha * self.cldice(y_pred, y_true)
