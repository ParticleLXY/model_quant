import torch
import torch.nn as nn
import torch.nn.functional as F


class IdentityConv2d(nn.Module):
    def __init__(self, channels):
        super(IdentityConv2d, self).__init__()

        self.conv = nn.Conv2d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=False
        )
        nn.init.dirac_(self.conv.weight)
        self.conv.weight.requires_grad = False

    def forward(self, x):
        return self.conv(x)


class ConvTranspose2dViaConv(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        padding=0,
        output_padding=0,
        bias=True
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = (kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size
        self.stride = (stride, stride) if isinstance(stride, int) else stride
        self.padding = (padding, padding) if isinstance(padding, int) else padding
        self.output_padding = (output_padding, output_padding) if isinstance(output_padding, int) else output_padding
        self.weight = nn.Parameter(torch.Tensor(
            in_channels, out_channels, self.kernel_size[0], self.kernel_size[1]
        ))
        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=5**0.5)
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / (fan_in**0.5)
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        n, c, h, w = x.shape
        k_h, k_w = self.kernel_size
        s_h, s_w = self.stride
        p_h, p_w = self.padding
        op_h, op_w = self.output_padding

        if s_h > 1 or s_w > 1:
            h_dilated = h + (h - 1) * (s_h - 1)
            w_dilated = w + (w - 1) * (s_w - 1)
            x_dilated = torch.zeros(
                (n, c, h_dilated, w_dilated),
                device=x.device,
                dtype=x.dtype
            )

            x_dilated[:, :, ::s_h, ::s_w] = x
        else:
            x_dilated = x

        pad_top = k_h - 1 - p_h
        pad_bottom = k_h - 1 - p_h + op_h
        pad_left = k_w - 1 - p_w
        pad_right = k_w - 1 - p_w + op_w

        x_padded = F.pad(x_dilated, (pad_left, pad_right, pad_top, pad_bottom))

        weight_conv = self.weight.permute(1, 0, 2, 3)
        weight_conv = torch.flip(weight_conv, [2, 3])
        out = F.conv2d(x_padded, weight_conv, self.bias, stride=1)
        return out
