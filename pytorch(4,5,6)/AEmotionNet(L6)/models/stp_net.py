import torch
import torch.nn as nn
import torch.nn.functional as F

from pytorch.common.losses import *


class FeatureExtractor(nn.Module):
    def __init__(self, submodule, extracted_layers):
        super().__init__()
        self.submodule = submodule
        self.extracted_layers = extracted_layers

    def forward(self, data):
        x = data
        for name, module in self.submodule._modules.items():
            if len(module._modules.items()) != 0:
                for name2, module2 in module._modules.items():
                    x = module2(x)
            else:
                x = module(x)
        return x


class STPNet(nn.Module):
    def __init__(self, num_classes, depth):
        super().__init__()

        # TODO: Реализуйте архитектуру нейронной сети
        # так спектрограммы в батчах имеют разную длину, то необходимо использовать статистический пулинг

        # 自定义轻量级卷积骨干
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(2)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(2)

        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)

        # 统计池化后拼接 mean + std，得到 256 维
        self.fc = nn.Linear(128 * 2, num_classes)

    def forward(self, data):
        # data: [B, C, H, W] 或 [B, 1, H, W]
        if data.dim() == 3:
            data = data.unsqueeze(1)

        if data.shape[1] != 1:
            if data.shape[1] > 1:
                data = data.mean(dim=1, keepdim=True)

        x = F.relu(self.bn1(self.conv1(data)))
        x = self.pool1(x)

        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool2(x)

        x = F.relu(self.bn3(self.conv3(x)))

        # 统计池化：沿时间和频率维度求均值与标准差
        mean = torch.mean(x, dim=(2, 3))
        std = torch.std(x, dim=(2, 3), unbiased=False)
        out = torch.cat([mean, std], dim=1)

        output = self.fc(out)
        return output