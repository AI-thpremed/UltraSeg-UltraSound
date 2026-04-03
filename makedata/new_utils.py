import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
import torchvision.transforms.functional as TF
import numpy as np
import os
import math
import random
import logging
import logging.handlers
from matplotlib import pyplot as plt
import matplotlib
matplotlib.use('Agg') 
from sklearn.metrics import confusion_matrix

import torch
import torch.nn as nn
import torch.nn.functional as F

def dice_loss(pred, target):
    
    smooth = 1.0
    size = pred.size(0)
    pred_ = pred.view(size, -1)
    target_ = target.view(size, -1)
    intersection = (pred_ * target_).sum(1)
    dice = (2. * intersection + smooth) / (pred_.sum(1) + target_.sum(1) + smooth)
    return 1 - dice.mean()

def multi_class_dice_loss(output, target):
    
    fg_prob = F.softmax(output, dim=1)[:, 1]  # [B, H, W]
    return dice_loss(fg_prob, target.float())

def _single_loss(output, target, dice_weight: float = 2.0):
    
    ce = F.cross_entropy(output, target.long())
    dice = multi_class_dice_loss(output, target)
    return ce + dice_weight * dice

class TotalLoss(nn.Module):
    
    def __init__(self, ds_weights=None, dice_weight: float = 2.0):
        super().__init__()
        self.ds_weights = ds_weights or [0.2, 0.3, 0.4, 0.5]
        self.dice_weight = dice_weight
        assert len(self.ds_weights) == 4, "需要4个深度监督权重"

    def forward(self, ds_outputs, main_output, target):
        
        main_loss = _single_loss(main_output, target, self.dice_weight)

        ds_loss = 0.0
        for out, w in zip(ds_outputs, self.ds_weights):
            ds_loss += w * _single_loss(out, target, self.dice_weight)

        return main_loss + ds_loss


