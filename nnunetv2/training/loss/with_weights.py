import torch
from torch import nn, Tensor
import numpy as np
import torch.nn.functional as F

class WeightedCrossEntropyLoss(nn.CrossEntropyLoss):
    """
    this is just a compatibility layer because my target tensor is float and has an extra dimension

    input must be logits, not probabilities!
    """
    # def forward(self, input: Tensor, target: Tensor) -> Tensor:
    #     if target.ndim == input.ndim:
    #         assert target.shape[1] == 1
    #         target = target[:, 0]
    #     return super().forward(input, target.long())

    def forward(self, input: torch.Tensor, target: torch.Tensor, weights: torch.Tensor = None) -> torch.Tensor:
        if target.ndim == input.ndim:
            assert target.shape[1] == 1
            target = target[:, 0]

        # calculate loss without reduction
        loss = F.cross_entropy(input, target.long(), reduction='none')

        if weights is not None:
            # TODO: need to be done before training
            weights[weights != 2] = 1
            weights[weights == 2] = 5 # 5 times larger loss for terminal parts
            loss = loss * weights  # combine weights
            return loss.mean() 
        else:
            return loss.mean()

class WeightedCrossEntropyLoss_10(nn.CrossEntropyLoss):
    """
    this is just a compatibility layer because my target tensor is float and has an extra dimension

    input must be logits, not probabilities!
    """
    # def forward(self, input: Tensor, target: Tensor) -> Tensor:
    #     if target.ndim == input.ndim:
    #         assert target.shape[1] == 1
    #         target = target[:, 0]
    #     return super().forward(input, target.long())

    def forward(self, input: torch.Tensor, target: torch.Tensor, weights: torch.Tensor = None) -> torch.Tensor:
        if target.ndim == input.ndim:
            assert target.shape[1] == 1
            target = target[:, 0]

        # calculate loss without reduction
        loss = F.cross_entropy(input, target.long(), reduction='none')

        if weights is not None:
            # TODO: need to be done before training
            weights[weights != 2] = 1
            weights[weights == 2] = 10 # 5 times larger loss for terminal parts
            loss = loss * weights  # combine weights
            return loss.mean() 
        else:
            return loss.mean()

class WeightedCrossEntropyLoss_2(nn.CrossEntropyLoss):
    """
    this is just a compatibility layer because my target tensor is float and has an extra dimension

    input must be logits, not probabilities!
    """
    # def forward(self, input: Tensor, target: Tensor) -> Tensor:
    #     if target.ndim == input.ndim:
    #         assert target.shape[1] == 1
    #         target = target[:, 0]
    #     return super().forward(input, target.long())

    def forward(self, input: torch.Tensor, target: torch.Tensor, weights: torch.Tensor = None) -> torch.Tensor:
        if target.ndim == input.ndim:
            assert target.shape[1] == 1
            target = target[:, 0]

        # calculate loss without reduction
        loss = F.cross_entropy(input, target.long(), reduction='none')

        if weights is not None:
            # TODO: need to be done before training
            weights[weights != 2] = 1
            weights[weights == 2] = 2 # 5 times larger loss for terminal parts
            loss = loss * weights  # combine weights
            return loss.mean() 
        else:
            return loss.mean()

class WeightedCrossEntropyLoss_sqrt(nn.CrossEntropyLoss):

    def forward(self, input: torch.Tensor, target: torch.Tensor, weights: torch.Tensor = None) -> torch.Tensor:
        if target.ndim == input.ndim:
            assert target.shape[1] == 1
            target = target[:, 0]

        # calculate loss without reduction
        loss = F.cross_entropy(input, target.long(), reduction='none')

        # loss = loss.unsqeeze(1)

        # print("loss shape: ", loss.shape)
        # for idx, size in enumerate(loss.shape):
        #     print(f"length of d {idx} : {size}")

        if weights is not None:
            # TODO: need to be done before training
            # print("weights shape: ", weights.shape)
            # for idx, size in enumerate(weights.shape):
            #     print(f"length of d {idx} : {size}")

            if weights.ndim == 5:
                weights = weights.squeeze(1)
            # for idx in loss.:
            #     if :
            #         pass

            # print("weights==2 shape: ", (weights==2).shape)
            # for idx, size in enumerate((weights==2).shape):
            #     print(f"length of d {idx} : {size}")

            mask = (weights == 2) 
            # loss_sqrt = loss.clone()
            # loss_sqrt = torch.sqrt(loss_sqrt + 1e-6)
            loss[mask] = torch.sqrt(loss[mask] + 1e-6)
            return loss.mean() 
        else:
            return loss.mean()

# weight is the ratio of radius
class ContinuousWeightedCrossEntropyLoss_r(nn.CrossEntropyLoss):
    """
    this is just a compatibility layer because my target tensor is float and has an extra dimension

    input must be logits, not probabilities!
    """
    # def forward(self, input: Tensor, target: Tensor) -> Tensor:
    #     if target.ndim == input.ndim:
    #         assert target.shape[1] == 1
    #         target = target[:, 0]
    #     return super().forward(input, target.long())

    def forward(self, input: torch.Tensor, target: torch.Tensor, weights: torch.Tensor = None) -> torch.Tensor:
        if target.ndim == input.ndim:
            assert target.shape[1] == 1
            target = target[:, 0]

        # calculate loss without reduction
        loss = F.cross_entropy(input, target.long(), reduction='none')

        if weights is not None:
            # check the data type of weights
            print("weights' dtype: ", weights.dtype)
            if weights.ndim == 5:
                weights = weights.squeeze(1)
            mask = (weights > 0)

            # apply weights to the foreground loss values and do normalization
            if mask.sum() > 0:
                for b in range(loss.shape[0]):
                    mask_b = mask[b]
                    w_b = weights[b][mask_b]
                    # weights = 1 / weights
                    w_b = 1 / w_b
                    l_b = loss[b][mask_b]

                    n_b = mask_b.sum() / w_b.sum()
                    if n_b > 0:
                        # print(f"weight applied! n of patch {b}: {n_b}")
                        loss[b][mask_b] = l_b * w_b * n_b

            # weights[mask] = 1 / weights[mask]

            # n = weights.sum(dim=(1, 2, 3))
            # print('n: ', n)

            # loss[mask] = loss[mask] * weights[mask] / n

            return loss.mean() 
        else:
            return loss.mean()

# weight is the ratio of area (i.e. r^2)
class ContinuousWeightedCrossEntropyLoss_a(nn.CrossEntropyLoss):
    """
    this is just a compatibility layer because my target tensor is float and has an extra dimension

    input must be logits, not probabilities!
    """
    # def forward(self, input: Tensor, target: Tensor) -> Tensor:
    #     if target.ndim == input.ndim:
    #         assert target.shape[1] == 1
    #         target = target[:, 0]
    #     return super().forward(input, target.long())

    def forward(self, input: torch.Tensor, target: torch.Tensor, weights: torch.Tensor = None) -> torch.Tensor:
        if target.ndim == input.ndim:
            assert target.shape[1] == 1
            target = target[:, 0]

        # calculate loss without reduction
        loss = F.cross_entropy(input, target.long(), reduction='none')

        if weights is not None:
            # TODO: need to be done before training
            mask = (weights != 0) & (weights != -1)
            weights[mask] = (13.0 / weights[mask]) ** 2
            weights[~mask] = 1
            loss = loss * weights  # combine weights
            return loss.mean() 
        else:
            return loss.mean()