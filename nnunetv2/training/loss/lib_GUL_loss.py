from typing import Callable

import torch
from nnunetv2.utilities.ddp_allgather import AllGatherGrad
from torch import nn


class LIB_GUL(nn.Module):
    def __init__(self, apply_nonlin: Callable = None, batch_dice: bool = False, do_bg: bool = True, smooth: float = 1.,
                 ddp: bool = True):
        """
        saves 1.6 GB on Dataset017 3d_lowres
        """
        super(LIB_GUL, self).__init__()

        self.do_bg = do_bg
        self.batch_dice = batch_dice
        self.apply_nonlin = apply_nonlin
        self.smooth = smooth
        self.ddp = ddp
        self.alpha = 0.2
        self.beta = 0.8
        self.sigma1 = 0.0001
        self.sigma2 = 0.0001

    # def forward(self, pred, target, weight):
    #     # smooth = 1.0
    #     # alpha = 0.2  # alpha=0.1 in stage1 and 0.2 in stage2
    #     # beta = 1 - alpha
    #     # sigma1 = 0.0001
    #     # sigma2 = 0.0001
    #     weight_i = target * sigma1 + (1 - target) * sigma2
    #     intersection = (weight * ((pred + weight_i) ** 0.7) * target).sum()
    #     intersection2 = (weight * (alpha * pred + beta * target)).sum()
    #     return 1 - (intersection + smooth) / (intersection2 + smooth)
        
    def forward(self, x, y, weight):
        if self.apply_nonlin is not None:
            x = self.apply_nonlin(x)

        # make everything shape (b, c)
        axes = tuple(range(2, x.ndim))

        with torch.no_grad():
            if x.ndim != y.ndim:
                y = y.view((y.shape[0], 1, *y.shape[1:]))

            if x.shape == y.shape:
                # if this is the case then gt is probably already a one hot encoding
                y_onehot = y
            else:
                y_onehot = torch.zeros(x.shape, device=x.device, dtype=torch.bool)
                y_onehot.scatter_(1, y.long(), 1)

            if not self.do_bg:
                y_onehot = y_onehot[:, 1:]

        # this one MUST be outside the with torch.no_grad(): context. Otherwise no gradients for you
        if not self.do_bg:
            x = x[:, 1:]

        weight_i = y_onehot * self.sigma1 + ~y_onehot * self.sigma2
        intersection = (weight * ((x + weight_i) ** 0.7) * y_onehot).sum(axes)
        intersection2 = (weight * (self.alpha * x + self.beta * y_onehot)).sum(axes)

        if self.batch_dice:
            if self.ddp:
                intersection = AllGatherGrad.apply(intersection).sum(0)
                intersection2 = AllGatherGrad.apply(intersection2).sum(0)

            intersection = intersection.sum(0)
            intersection2 = intersection2.sum(0)

        lib_gul = 1 - (intersection + self.smooth) / (intersection2 + self.smooth)
        lib_gul = lib_gul.mean()
        return lib_gul
