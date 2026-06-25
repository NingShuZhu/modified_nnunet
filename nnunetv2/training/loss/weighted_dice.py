from typing import Callable

import torch
from nnunetv2.utilities.ddp_allgather import AllGatherGrad
from torch import nn

# intra_class_balanced_loss
class icbDiceLoss(nn.Module):
    def __init__(self, apply_nonlin: Callable = None, batch_dice: bool = False, do_bg: bool = True, smooth: float = 1.,
                 ddp: bool = True, clip_tp: float = None):
        """
        """
        super(icbDiceLoss, self).__init__()

        self.do_bg = do_bg
        self.batch_dice = batch_dice
        self.apply_nonlin = apply_nonlin
        self.smooth = smooth
        self.clip_tp = clip_tp
        self.ddp = ddp

    def forward(self, x, y, weights=None, loss_mask=None):
        shp_x = x.shape

        if self.batch_dice:
            axes = [0] + list(range(2, len(shp_x)))
        else:
            axes = list(range(2, len(shp_x)))

        if self.apply_nonlin is not None:
            x = self.apply_nonlin(x)

        nominator = None
        denominator = None

        if weights is not None:
            mask1 = (weights == 1)
            mask2 = (weights > 1)
            # if the ((number of voxels whose weight>1) > 0) & ((number of voxels whose weight=1) > 0) => icbDice
            nominator, denominator = try_weighted_tp(x, y, axes, mask1, mask2)
            
        # else => Dice
        if nominator is None:
            tp, fp, fn, _ = get_tp_fp_fn_tn(x, y, axes, loss_mask, False)

            if self.ddp and self.batch_dice:
                tp = AllGatherGrad.apply(tp).sum(0)
                fp = AllGatherGrad.apply(fp).sum(0)
                fn = AllGatherGrad.apply(fn).sum(0)

            if self.clip_tp is not None:
                tp = torch.clip(tp, min=self.clip_tp , max=None)

            nominator = 2 * tp
            denominator = 2 * tp + fp + fn
        

        dc = (nominator + self.smooth) / (torch.clip(denominator + self.smooth, 1e-8))

        if not self.do_bg:
            if self.batch_dice:
                dc = dc[1:]
            else:
                dc = dc[:, 1:]
        dc = dc.mean()

        return -dc

# icb + Tversky
class icbTverskyLoss(nn.Module):
    def __init__(self, apply_nonlin: Callable = None, batch_dice: bool = False, do_bg: bool = True, smooth: float = 1.,
                 ddp: bool = True, clip_tp: float = None, alpha: float = 0.7):
        """
        """
        super(icbTverskyLoss, self).__init__()

        self.do_bg = do_bg
        self.batch_dice = batch_dice
        self.apply_nonlin = apply_nonlin
        self.smooth = smooth
        self.clip_tp = clip_tp
        self.ddp = ddp
        self.alpha = alpha

    def forward(self, x, y, weights=None, loss_mask=None):
        shp_x = x.shape

        if self.batch_dice:
            axes = [0] + list(range(2, len(shp_x)))
        else:
            axes = list(range(2, len(shp_x)))

        if self.apply_nonlin is not None:
            x = self.apply_nonlin(x)

        nominator = None
        denominator = None

        if weights is not None:
            mask1 = (weights == 1)
            mask2 = (weights > 1)
            # if the ((number of voxels whose weight>1) > 0) & ((number of voxels whose weight=1) > 0) => icbTversky
            nominator, denominator = try_weighted_tp_Tversky(x, y, axes, mask1, mask2, self.alpha)
            
        # else => Dice
        if nominator is None:
            tp, fp, fn, _ = get_tp_fp_fn_tn(x, y, axes, loss_mask, False)

            if self.ddp and self.batch_dice:
                tp = AllGatherGrad.apply(tp).sum(0)
                fp = AllGatherGrad.apply(fp).sum(0)
                fn = AllGatherGrad.apply(fn).sum(0)

            if self.clip_tp is not None:
                tp = torch.clip(tp, min=self.clip_tp , max=None)

            nominator = 2 * tp
            denominator = 2 * tp + fp + fn
        

        dc = (nominator + self.smooth) / (torch.clip(denominator + self.smooth, 1e-8))

        if not self.do_bg:
            if self.batch_dice:
                dc = dc[1:]
            else:
                dc = dc[:, 1:]
        dc = dc.mean()

        return -dc

class WeightedDiceLoss(nn.Module):
    def __init__(self, apply_nonlin: Callable = None, batch_dice: bool = False, do_bg: bool = True, smooth: float = 1.,
                 ddp: bool = True, clip_tp: float = None):
        """
        """
        super(WeightedDiceLoss, self).__init__()

        self.do_bg = do_bg
        self.batch_dice = batch_dice
        self.apply_nonlin = apply_nonlin
        self.smooth = smooth
        self.clip_tp = clip_tp
        self.ddp = ddp

    def forward(self, x, y, weights=None, loss_mask=None):
        shp_x = x.shape

        if self.batch_dice:
            axes = [0] + list(range(2, len(shp_x)))
        else:
            axes = list(range(2, len(shp_x)))

        if self.apply_nonlin is not None:
            x = self.apply_nonlin(x)

        if weights is not None:
            mask1 = (weights == 1)
            mask2 = (weights > 1)
            tp1, tp2, tp, fp, fn, _ = get_tp_fp_fn_tn_with_mask(x, y, axes, mask1, mask2, False)
            
            # if the ((number of voxels whose weight>1) > 0) & ((number of voxels whose weight=1) > 0)
            # & (number of voxels whose weight=1)/(number of voxels whose weight>1) in (1, 20)
            # apply weight
            w1_num = torch.sum(weights == 1)
            w2_num = torch.sum(weights > 1)
            # print(f"w1_num = {w1_num}; w2_num = {w2_num}")
            nominator, denominator = compute_weighted_nominator_denominator(tp, tp1, tp2, fp, fn, w1_num, w2_num)
            if nominator is None:
                nominator = 2 * tp
                denominator = 2 * tp + fp + fn

            # if self.ddp and self.batch_dice:
            #     print("ddp and batch_dice is true!")
            #     tp1 = AllGatherGrad.apply(tp1).sum(0)
            #     tp2 = AllGatherGrad.apply(tp2).sum(0)
            #     tp = AllGatherGrad.apply(tp).sum(0)
            #     fp = AllGatherGrad.apply(fp).sum(0)
            #     fn = AllGatherGrad.apply(fn).sum(0)

            # if self.clip_tp is not None:
            #     print("clip_tp is not None! value: ", self.clip_tp)
            #     tp = torch.clip(tp, min=self.clip_tp , max=None)

        else:
            # print("weights is None!")
            tp, fp, fn, _ = get_tp_fp_fn_tn(x, y, axes, loss_mask, False)

            if self.ddp and self.batch_dice:
                tp = AllGatherGrad.apply(tp).sum(0)
                fp = AllGatherGrad.apply(fp).sum(0)
                fn = AllGatherGrad.apply(fn).sum(0)

            if self.clip_tp is not None:
                tp = torch.clip(tp, min=self.clip_tp , max=None)

            nominator = 2 * tp
            denominator = 2 * tp + fp + fn
        

        dc = (nominator + self.smooth) / (torch.clip(denominator + self.smooth, 1e-8))

        if not self.do_bg:
            if self.batch_dice:
                dc = dc[1:]
            else:
                dc = dc[:, 1:]
        dc = dc.mean()

        return -dc


def try_weighted_tp(x, y, axes, mask1, mask2):
    w1_num = torch.sum(mask1)
    w2_num = torch.sum(mask2)
    # if thick branch and thin branch parts both exist, use icbDice as loss
    if (w2_num > 0) & (w1_num > 0):
        w = w1_num / w2_num
        tp1, tp2, tp, fp, fn, _ = get_tp_fp_fn_tn_with_mask(x, y, axes, mask1, mask2, False)
        nominator = tp + (1/w) * tp1 + w * tp2
        denominator = 2 * tp + fp + fn
        return nominator, denominator
    return None, None
    
def try_weighted_tp_Tversky(x, y, axes, mask1, mask2, alpha):
    w1_num = torch.sum(mask1)
    w2_num = torch.sum(mask2)
    # if thick branch and thin branch parts both exist, use icbDice as loss
    if (w2_num > 0) & (w1_num > 0):
        w = w1_num / w2_num
        tp1, tp2, tp, fp, fn, _ = get_tp_fp_fn_tn_with_mask(x, y, axes, mask1, mask2, False)
        nominator = 0.5 * (tp + (1/w) * tp1 + w * tp2)
        denominator = tp + alpha * fp + (1-alpha) * fn
        return nominator, denominator
    return None, None

def compute_weighted_nominator_denominator(tp, tp1, tp2, fp, fn, w1_num, w2_num):
    if (w2_num > 0) & (w1_num > 0):
        w = w1_num / w2_num
        if (w > 1) & (w < 30):
            nominator = 2 * tp + (1/w) * tp1 + w * tp2
            denominator = 3 * tp + fp + 2 * fn
            print("weight applied! w = ", w)
            return nominator, denominator
    return None, None

def get_tp_fp_fn_tn(net_output, gt, axes=None, mask=None, square=False):
    """
    net_output must be (b, c, x, y(, z)))
    gt must be a label map (shape (b, 1, x, y(, z)) OR shape (b, x, y(, z))) or one hot encoding (b, c, x, y(, z))
    if mask is provided it must have shape (b, 1, x, y(, z)))
    :param net_output:
    :param gt:
    :param axes: can be (, ) = no summation
    :param mask: mask must be 1 for valid pixels and 0 for invalid pixels
    :param square: if True then fp, tp and fn will be squared before summation
    :return:
    """
    if axes is None:
        axes = tuple(range(2, net_output.ndim))

    with torch.no_grad():
        if net_output.ndim != gt.ndim:
            gt = gt.view((gt.shape[0], 1, *gt.shape[1:]))

        if net_output.shape == gt.shape:
            # if this is the case then gt is probably already a one hot encoding
            y_onehot = gt
        else:
            y_onehot = torch.zeros(net_output.shape, device=net_output.device, dtype=torch.bool)
            y_onehot.scatter_(1, gt.long(), 1)

    tp = net_output * y_onehot
    fp = net_output * (~y_onehot)
    fn = (1 - net_output) * y_onehot
    tn = (1 - net_output) * (~y_onehot)

    if mask is not None:
        with torch.no_grad():
            mask_here = torch.tile(mask, (1, tp.shape[1], *[1 for _ in range(2, tp.ndim)]))
        tp *= mask_here
        fp *= mask_here
        fn *= mask_here
        tn *= mask_here
        # benchmark whether tiling the mask would be faster (torch.tile). It probably is for large batch sizes
        # OK it barely makes a difference but the implementation above is a tiny bit faster + uses less vram
        # (using nnUNetv2_train 998 3d_fullres 0)
        # tp = torch.stack(tuple(x_i * mask[:, 0] for x_i in torch.unbind(tp, dim=1)), dim=1)
        # fp = torch.stack(tuple(x_i * mask[:, 0] for x_i in torch.unbind(fp, dim=1)), dim=1)
        # fn = torch.stack(tuple(x_i * mask[:, 0] for x_i in torch.unbind(fn, dim=1)), dim=1)
        # tn = torch.stack(tuple(x_i * mask[:, 0] for x_i in torch.unbind(tn, dim=1)), dim=1)

    if square:
        tp = tp ** 2
        fp = fp ** 2
        fn = fn ** 2
        tn = tn ** 2

    if len(axes) > 0:
        tp = tp.sum(dim=axes, keepdim=False)
        fp = fp.sum(dim=axes, keepdim=False)
        fn = fn.sum(dim=axes, keepdim=False)
        tn = tn.sum(dim=axes, keepdim=False)

    return tp, fp, fn, tn

def get_tp_fp_fn_tn_with_mask(net_output, gt, axes, mask1, mask2, square=False):
    """
    net_output must be (b, c, x, y(, z)))
    gt must be a label map (shape (b, 1, x, y(, z)) OR shape (b, x, y(, z))) or one hot encoding (b, c, x, y(, z))
    if mask is provided it must have shape (b, 1, x, y(, z)))
    :param net_output:
    :param gt:
    :param axes: can be (, ) = no summation
    :param mask: mask must be 1 for valid pixels and 0 for invalid pixels
    :param square: if True then fp, tp and fn will be squared before summation
    :return:
    """
    if axes is None:
        axes = tuple(range(2, net_output.ndim))

    with torch.no_grad():
        if net_output.ndim != gt.ndim:
            # print("gt's dim is not same as net_output! shape changed!")
            gt = gt.view((gt.shape[0], 1, *gt.shape[1:]))

        if net_output.shape == gt.shape:
            # if this is the case then gt is probably already a one hot encoding
            # print("gt's shape is ok")
            y_onehot = gt
        else:
            # print("gt is not one-hot, shape changed!")
            y_onehot = torch.zeros(net_output.shape, device=net_output.device, dtype=torch.bool)
            y_onehot.scatter_(1, gt.long(), 1)

        # if net_output.ndim != mask1.ndim:
        #     mask1 = mask1.view((gt.shape[0], 1, *gt.shape[1:]))

        # if net_output.shape == mask1.shape:
        #     # if this is the case then gt is probably already a one hot encoding
        #     mask1_onehot = mask1
        # else:
        #     mask1_onehot = torch.zeros(net_output.shape, device=net_output.device, dtype=torch.bool)
        #     mask1_onehot.scatter_(1, mask1.long(), 1)

    tp = net_output * y_onehot
    fp = net_output * (~y_onehot)
    fn = (1 - net_output) * y_onehot
    tn = (1 - net_output) * (~y_onehot)

    with torch.no_grad():
        mask1_here = torch.tile(mask1, (1, tp.shape[1], *[1 for _ in range(2, tp.ndim)]))
    tp1 = tp * mask1_here
    # benchmark whether tiling the mask would be faster (torch.tile). It probably is for large batch sizes
    # OK it barely makes a difference but the implementation above is a tiny bit faster + uses less vram
    # (using nnUNetv2_train 998 3d_fullres 0)
    # tp = torch.stack(tuple(x_i * mask[:, 0] for x_i in torch.unbind(tp, dim=1)), dim=1)
    # fp = torch.stack(tuple(x_i * mask[:, 0] for x_i in torch.unbind(fp, dim=1)), dim=1)
    # fn = torch.stack(tuple(x_i * mask[:, 0] for x_i in torch.unbind(fn, dim=1)), dim=1)
    # tn = torch.stack(tuple(x_i * mask[:, 0] for x_i in torch.unbind(tn, dim=1)), dim=1)

    with torch.no_grad():
        mask2_here = torch.tile(mask2, (1, tp.shape[1], *[1 for _ in range(2, tp.ndim)]))
    tp2 = tp * mask2_here

    if square:
        tp = tp ** 2
        fp = fp ** 2
        fn = fn ** 2
        tn = tn ** 2

    if len(axes) > 0:
        tp = tp.sum(dim=axes, keepdim=False)
        fp = fp.sum(dim=axes, keepdim=False)
        fn = fn.sum(dim=axes, keepdim=False)
        tn = tn.sum(dim=axes, keepdim=False)
        tp1 = tp1.sum(dim=axes, keepdim=False)
        tp2 = tp2.sum(dim=axes, keepdim=False)

    return tp1, tp2, tp, fp, fn, tn
