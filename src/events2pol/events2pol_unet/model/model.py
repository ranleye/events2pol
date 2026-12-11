import torch
import torch.nn as nn
import torch.nn.functional as F

"""
Input: (1, num_bins, H, W)
"""


class EncoderBlock(nn.Module):
    def __init__(self, input_dim, output_dim, conv_kernel_size=3, conv_padding=1):
        super().__init__()

        self.conv_1 = nn.Conv2d(
            input_dim, output_dim, kernel_size=conv_kernel_size, padding=conv_padding
        )
        self.conv_2 = nn.Conv2d(
            output_dim, output_dim, kernel_size=conv_kernel_size, padding=conv_padding
        )
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):

        x = F.relu(self.conv_1(x))
        skip = F.relu(self.conv_2(x))
        pooled = self.pool(skip)

        return skip, pooled


class EncoderBlockRes(nn.Module):
    def __init__(
        self, input_dim, output_dim, conv_kernel_size=3, conv_padding=1, num_groups=0
    ):
        super().__init__()

        if num_groups > 0:
            self.norm_1 = nn.GroupNorm(num_groups, output_dim)
            self.norm_2 = nn.GroupNorm(num_groups, output_dim)
        else:
            self.norm_1 = nn.Identity()
            self.norm_2 = nn.Identity()

        self.res = nn.Conv2d(input_dim, output_dim, kernel_size=1)
        self.conv_1 = nn.Conv2d(
            input_dim, output_dim, kernel_size=conv_kernel_size, padding=conv_padding
        )
        self.conv_2 = nn.Conv2d(
            output_dim, output_dim, kernel_size=conv_kernel_size, padding=conv_padding
        )
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):

        res = self.res(x)
        x = self.norm_1(self.conv_1(x))
        x = F.relu(x)
        x = self.norm_2(self.conv_2(x))
        skip = F.relu(res + x)
        pooled = self.pool(skip)

        return skip, pooled


class DecoderBlock(nn.Module):
    def __init__(
        self, input_dim, output_dim, skip_dim=None, conv_kernel_size=3, conv_padding=1
    ):
        super().__init__()

        skip_dim = (
            output_dim if skip_dim is None else skip_dim
        )  # assume 2*output_dim channels after concatenation
        self.conv_1 = nn.Conv2d(
            input_dim, output_dim, kernel_size=conv_kernel_size, padding=conv_padding
        )
        self.conv_2 = nn.Conv2d(
            output_dim + skip_dim,
            output_dim,
            kernel_size=conv_kernel_size,
            padding=conv_padding,
        )
        self.conv_3 = nn.Conv2d(
            output_dim, output_dim, kernel_size=conv_kernel_size, padding=conv_padding
        )

    def forward(self, skip, x):

        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = F.relu(self.conv_1(x))
        x = torch.cat([x, skip], dim=1)
        x = F.relu(self.conv_2(x))
        out = F.relu(self.conv_3(x))

        return out


class DecoderBlockRes(nn.Module):
    def __init__(
        self,
        input_dim,
        output_dim,
        skip_dim=None,
        conv_kernel_size=3,
        conv_padding=1,
        num_groups=0,
    ):
        super().__init__()

        if num_groups > 0:
            self.norm_1 = nn.GroupNorm(num_groups, output_dim)
            self.norm_2 = nn.GroupNorm(num_groups, output_dim)
            self.norm_3 = nn.GroupNorm(num_groups, output_dim)
        else:
            self.norm_1 = nn.Identity()
            self.norm_2 = nn.Identity()
            self.norm_3 = nn.Identity()

        skip_dim = (
            output_dim if skip_dim is None else skip_dim
        )  # assume 2*output_dim channels after concatenation
        self.res = nn.Conv2d(input_dim, output_dim, kernel_size=1)
        self.conv_1 = nn.Conv2d(
            input_dim, output_dim, kernel_size=conv_kernel_size, padding=conv_padding
        )
        self.conv_2 = nn.Conv2d(
            output_dim + skip_dim,
            output_dim,
            kernel_size=conv_kernel_size,
            padding=conv_padding,
        )
        self.conv_3 = nn.Conv2d(
            output_dim, output_dim, kernel_size=conv_kernel_size, padding=conv_padding
        )

    def forward(self, skip, x):

        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        res = self.res(x)
        x = self.norm_1(self.conv_1(x))
        x = F.relu(x)
        x = torch.cat([x, skip], dim=1)
        x = self.norm_2(self.conv_2(x))
        x = F.relu(x)
        x = self.norm_3(self.conv_3(x))
        out = F.relu(x + res)

        return out


class UNet_v1(nn.Module):
    def __init__(self, num_bins):
        super().__init__()
        # - Encoder -

        # (1) input: full resolution, 600 channels
        self.enc_1 = EncoderBlockRes(num_bins, 96, num_groups=8)

        # (2) input: downsampled by 2, 96 channels
        self.enc_2 = EncoderBlockRes(96, 192, num_groups=16)

        # (3) input: downsampled by 4, 192 channels
        self.enc_3 = EncoderBlockRes(192, 384, num_groups=32)

        # (4) input: downsampled by 8, 384 channels
        self.enc_4 = EncoderBlockRes(384, 768, num_groups=32)

        # (5) input: downsampled by 16, 768 channels
        self.enc_51 = nn.Conv2d(768, 1536, kernel_size=3, padding=1)
        self.norm_51 = nn.GroupNorm(32, 1536)
        self.enc_52 = nn.Conv2d(1536, 1536, kernel_size=3, padding=1)
        self.norm_52 = nn.GroupNorm(32, 1536)

        # - Decoder -

        self.dec_4 = DecoderBlockRes(1536, 768, num_groups=32)
        self.dec_3 = DecoderBlockRes(768, 384, num_groups=32)
        self.dec_2 = DecoderBlockRes(384, 192, num_groups=16)
        self.dec_1 = DecoderBlockRes(192, 96, num_groups=8)

        self.outconv = nn.Conv2d(96, 3, kernel_size=1)

    def forward(self, x):

        # Encoder

        skip_1, x = self.enc_1(x)
        skip_2, x = self.enc_2(x)
        skip_3, x = self.enc_3(x)
        skip_4, x = self.enc_4(x)

        x = self.norm_51(self.enc_51(x))
        x = F.relu(x)
        x = self.norm_52(self.enc_52(x))
        x = F.relu(x)

        # Decoder

        x = self.dec_4(skip_4, x)
        x = self.dec_3(skip_3, x)
        x = self.dec_2(skip_2, x)
        x = self.dec_1(skip_1, x)

        out = self.outconv(x)

        return out


class UNet_v2(nn.Module):
    def __init__(self, num_bins):
        super().__init__()
        # - Encoder -

        # (1) input: full resolution, num_bins channels
        self.enc_1 = EncoderBlockRes(num_bins, 64, num_groups=8)

        # (2) input: downsampled by 2, 64 channels
        self.enc_2 = EncoderBlockRes(64, 128, num_groups=16)

        # (3) input: downsampled by 4, 128 channels
        self.enc_3 = EncoderBlockRes(128, 256, num_groups=32)

        # (4) input: downsampled by 8, 256 channels
        self.enc_41 = nn.Conv2d(256, 512, kernel_size=3, padding=1)
        self.norm_41 = nn.GroupNorm(32, 512)
        self.enc_42 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.norm_42 = nn.GroupNorm(32, 512)

        # - Decoder -

        self.dec_3 = DecoderBlockRes(512, 256, num_groups=32)
        self.dec_2 = DecoderBlockRes(256, 128, num_groups=16)
        self.dec_1 = DecoderBlockRes(128, 64, num_groups=8)

        self.outconv = nn.Conv2d(64, 3, kernel_size=1)

    def forward(self, x):

        # Encoder

        skip_1, x = self.enc_1(x)
        skip_2, x = self.enc_2(x)
        skip_3, x = self.enc_3(x)

        x = self.norm_41(self.enc_41(x))
        x = F.relu(x)
        x = self.norm_42(self.enc_42(x))
        x = F.relu(x)

        # Decoder

        x = self.dec_3(skip_3, x)
        x = self.dec_2(skip_2, x)
        x = self.dec_1(skip_1, x)

        out = self.outconv(x)

        return out


class UNet_v3(nn.Module):
    """UNet_v2 with a fourth encoder/decoder level: same widths, bottleneck at 1/16 resolution."""

    def __init__(self, num_bins):
        super().__init__()
        # - Encoder -

        # (1) input: full resolution, num_bins channels
        self.enc_1 = EncoderBlockRes(num_bins, 64, num_groups=8)

        # (2) input: downsampled by 2, 64 channels
        self.enc_2 = EncoderBlockRes(64, 128, num_groups=16)

        # (3) input: downsampled by 4, 128 channels
        self.enc_3 = EncoderBlockRes(128, 256, num_groups=32)

        # (4) input: downsampled by 8, 256 channels
        self.enc_4 = EncoderBlockRes(256, 512, num_groups=32)

        # (5) input: downsampled by 16, 512 channels
        self.enc_51 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.norm_51 = nn.GroupNorm(32, 512)
        self.enc_52 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.norm_52 = nn.GroupNorm(32, 512)

        # - Decoder -

        self.dec_4 = DecoderBlockRes(512, 512, num_groups=32)
        self.dec_3 = DecoderBlockRes(512, 256, num_groups=32)
        self.dec_2 = DecoderBlockRes(256, 128, num_groups=16)
        self.dec_1 = DecoderBlockRes(128, 64, num_groups=8)

        self.outconv = nn.Conv2d(64, 3, kernel_size=1)

    def forward(self, x):

        # Encoder

        skip_1, x = self.enc_1(x)
        skip_2, x = self.enc_2(x)
        skip_3, x = self.enc_3(x)
        skip_4, x = self.enc_4(x)

        x = self.norm_51(self.enc_51(x))
        x = F.relu(x)
        x = self.norm_52(self.enc_52(x))
        x = F.relu(x)

        # Decoder

        x = self.dec_4(skip_4, x)
        x = self.dec_3(skip_3, x)
        x = self.dec_2(skip_2, x)
        x = self.dec_1(skip_1, x)

        out = self.outconv(x)

        return out


# Architectures selectable by name (train.py --model; stored in checkpoints as 'model').
MODEL_ARCHS = {'UNet_v2': UNet_v2, 'UNet_v3': UNet_v3}
