import torch
import torch.nn as nn
import torchvision.models as models

from pytorch.common.losses import *


class CNNNet(nn.Module):
    def __init__(self, num_classes, depth, data_size, emb_name=[], pretrain_weight=None):
        super().__init__()
        self.depth = depth

        backbone = models.resnet18(pretrained=False)
        in_features = backbone.fc.in_features
        backbone.fc = nn.Linear(in_features, num_classes)
        self.backbone = backbone

    def forward(self, data):
        # data: [B, H, D, W, C] = [B, 224, 5, 224, 3]，uint8
        # 1) 先转 float32，再做时间平均
        data = data.float()

        # 2) 沿时间维 D (dim=2) 求平均 -> [B, H, W, C]
        if data.dim() == 5:
            data = data.mean(dim=2)

        # 3) HWC -> CHW
        if data.dim() == 4 and data.shape[-1] == 3 and data.shape[1] != 3:
            data = data.permute(0, 3, 1, 2).contiguous()

        # 4) 归一化
        data = (data - 127.5) * 0.007843

        output = self.backbone(data)
        return output