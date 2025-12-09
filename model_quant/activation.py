import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvPReLU(nn.Module):
    def __init__(self, channels, slope=0.25):
        super(ConvPReLU, self).__init__()

        self.conv_linear = nn.Conv2d(
            channels,
            channels,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=False,
            groups=channels,
        )

        self.conv_relu = nn.Conv2d(
            channels,
            channels,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=False,
            groups=channels,
        )

        with torch.no_grad():
            self.conv_linear.weight.fill_(slope)
            self.conv_relu.weight.fill_(1.0 - slope)

    def forward(self, x):
        path_linear = self.conv_linear(x)
        path_relu = self.conv_relu(F.relu(x))
        return path_linear + path_relu
