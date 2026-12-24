"""Multi-scale U-Net with attention across height slices."""

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class SelfAttention(nn.Module):
    """Attend over spatial positions."""

    def __init__(self, channels: int, num_heads: int = 1):
        super().__init__()
        self.num_heads = min(num_heads, channels)

        self.group_norm = nn.GroupNorm(min(32, channels), channels)
        self.mha = nn.MultiheadAttention(
            embed_dim=channels,
            num_heads=self.num_heads,
            batch_first=True,
        )

    def forward(self, x: Tensor) -> Tensor:
        B, H, W, C = x.shape
        x_norm = x.permute(0, 3, 1, 2)
        z = self.group_norm(x_norm).permute(0, 2, 3, 1)
        z = z.reshape(B, -1, C)
        z_out, _ = self.mha(z, z, z, need_weights=False)
        z_out = z_out.reshape(B, H, W, C)
        return z_out + x


class ResBlock(nn.Module):
    """Modulate a residual block with the room and time embedding."""

    def __init__(self, channels, out_channels, dropout_rate, cond_dim):
        super().__init__()
        self.group_norm1 = nn.GroupNorm(min(32, channels), channels)
        self.conv1 = nn.Conv2d(channels, out_channels, 3, padding=1)
        self.adaln_proj = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, 3 * out_channels))
        nn.init.zeros_(self.adaln_proj[-1].weight)
        nn.init.zeros_(self.adaln_proj[-1].bias)
        self.group_norm2 = nn.GroupNorm(min(32, out_channels), out_channels)
        self.dropout = nn.Dropout(dropout_rate)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        nn.init.zeros_(self.conv2.bias)
        self.skip_projection = nn.Conv2d(channels, out_channels, 1) if channels != out_channels else None

    def forward(self, x, cond):
        image = x.permute(0, 3, 1, 2)
        h = self.conv1(F.silu(self.group_norm1(image)))
        scale, shift, gate = self.adaln_proj(cond)[:, :, None, None].chunk(3, dim=1)
        h = self.group_norm2(h) * (1.0 + scale) + shift
        h = self.dropout(F.silu(h).permute(0, 2, 3, 1))
        h = gate * self.conv2(h.permute(0, 3, 1, 2))
        if self.skip_projection is not None:
            x = self.skip_projection(image).permute(0, 2, 3, 1)
        return x + h.permute(0, 2, 3, 1)


class Downsample(nn.Module):
    """Spatial downsampling (stride-2 convolution)."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, stride=2, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)


class Upsample(nn.Module):
    """Spatial upsampling (nearest interpolation + convolution)."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        h = x.permute(0, 3, 1, 2)
        h = F.interpolate(h, scale_factor=2, mode="nearest")
        h = self.conv(h)
        return h.permute(0, 2, 3, 1)


class CrossSliceAttention(nn.Module):
    """Attend to the height slices at each grid cell."""

    def __init__(
        self,
        channels: int,
        num_slices: int = 8,
        num_heads: int = 4,
        dropout: float = 0.0,
    ):
        super().__init__()
        assert channels % num_slices == 0, (
            f"channels ({channels}) must be divisible by num_slices ({num_slices})"
        )
        self.num_slices = num_slices
        self.d = channels // num_slices

        self.num_heads = min(num_heads, self.d)
        assert self.d % self.num_heads == 0, (
            f"per-slice dim ({self.d}) must be divisible by num_heads ({self.num_heads})"
        )
        self.head_dim = self.d // self.num_heads
        self.scale = self.head_dim**-0.5

        self.norm = nn.LayerNorm(self.d)
        self.qkv = nn.Linear(self.d, 3 * self.d)
        self.out_proj = nn.Linear(self.d, self.d)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        B, H, W, C = x.shape

        x_flat = x.reshape(B * H * W, self.num_slices, self.d)
        residual = x_flat

        x_norm = self.norm(x_flat)

        qkv = self.qkv(x_norm).reshape(B * H * W, self.num_slices, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        if isinstance(self.dropout, nn.Dropout):
            attn = self.dropout(attn)

        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).reshape(B * H * W, self.num_slices, self.d)
        out = self.out_proj(out)

        return (residual + out).reshape(B, H, W, C)


class MultiScaleUNet(nn.Module):
    """Encode and decode the floor plan at multiple resolutions."""

    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        base_channels: int = 256,
        ch_mult: Sequence[int] = (1, 1, 2, 2),
        n_res_blocks: int = 2,
        attn_resolutions: Sequence[int] = (32, 16),
        num_heads: int = 8,
        dropout_rate: float = 0.1,
        cond_dim: int = 0,
        input_resolution: int = 128,
        num_slices: int = 1,
        use_cross_slice_attn: bool = False,
        cross_slice_heads: int = 4,
    ):
        super().__init__()
        self.ch_mult = list(ch_mult)
        self.n_res_blocks = n_res_blocks
        self.attn_resolutions = set(attn_resolutions)
        self.level_channels = [base_channels * m for m in ch_mult]
        self.level_resolutions = [input_resolution // (2**i) for i in range(len(ch_mult))]

        self.input_conv = nn.Conv2d(input_channels, self.level_channels[0], 3, padding=1)

        self.encoder_blocks = nn.ModuleList()
        self.encoder_attns = nn.ModuleList()
        self.encoder_cross_attns = nn.ModuleList()
        self.downsamplers = nn.ModuleList()

        for lvl in range(len(ch_mult)):
            ch_in = self.level_channels[lvl - 1] if lvl > 0 else self.level_channels[0]
            ch_out = self.level_channels[lvl]
            res = self.level_resolutions[lvl]

            blocks = nn.ModuleList()
            attns = nn.ModuleList()
            cross_attns = nn.ModuleList()
            for blk_idx in range(n_res_blocks):
                block_in = ch_in if blk_idx == 0 else ch_out
                blocks.append(ResBlock(block_in, ch_out, dropout_rate, cond_dim=cond_dim))
                if res in self.attn_resolutions:
                    attns.append(SelfAttention(ch_out, num_heads))
                    if use_cross_slice_attn and ch_out % num_slices == 0:
                        cross_attns.append(
                            CrossSliceAttention(ch_out, num_slices, cross_slice_heads, dropout_rate)
                        )
                    else:
                        cross_attns.append(nn.Identity())
                else:
                    attns.append(nn.Identity())
                    cross_attns.append(nn.Identity())

            self.encoder_blocks.append(blocks)
            self.encoder_attns.append(attns)
            self.encoder_cross_attns.append(cross_attns)

            if lvl < len(ch_mult) - 1:
                self.downsamplers.append(Downsample(ch_out))
            else:
                self.downsamplers.append(nn.Identity())

        bot_ch = self.level_channels[-1]
        bot_res = self.level_resolutions[-1]
        self.mid_block1 = ResBlock(bot_ch, bot_ch, dropout_rate, cond_dim=cond_dim)
        if bot_res in self.attn_resolutions or bot_res <= 32:
            self.mid_attn = SelfAttention(bot_ch, num_heads)
        else:
            self.mid_attn = nn.Identity()
        if use_cross_slice_attn and bot_ch % num_slices == 0:
            self.mid_cross_attn = CrossSliceAttention(bot_ch, num_slices, cross_slice_heads, dropout_rate)
        else:
            self.mid_cross_attn = nn.Identity()
        self.mid_block2 = ResBlock(bot_ch, bot_ch, dropout_rate, cond_dim=cond_dim)

        self.decoder_blocks = nn.ModuleList()
        self.decoder_attns = nn.ModuleList()
        self.decoder_cross_attns = nn.ModuleList()
        self.upsamplers = nn.ModuleList()

        h_ch = self.level_channels[-1]
        for lvl in reversed(range(len(ch_mult))):
            ch_skip = self.level_channels[lvl]
            ch_out = self.level_channels[lvl]
            res = self.level_resolutions[lvl]

            blocks = nn.ModuleList()
            attns = nn.ModuleList()
            cross_attns = nn.ModuleList()

            for _ in range(n_res_blocks):
                ch_in = h_ch + ch_skip
                blocks.append(ResBlock(ch_in, ch_out, dropout_rate, cond_dim=cond_dim))
                if res in self.attn_resolutions:
                    attns.append(SelfAttention(ch_out, num_heads))
                    if use_cross_slice_attn and ch_out % num_slices == 0:
                        cross_attns.append(
                            CrossSliceAttention(ch_out, num_slices, cross_slice_heads, dropout_rate)
                        )
                    else:
                        cross_attns.append(nn.Identity())
                else:
                    attns.append(nn.Identity())
                    cross_attns.append(nn.Identity())
                h_ch = ch_out

            self.decoder_blocks.append(blocks)
            self.decoder_attns.append(attns)
            self.decoder_cross_attns.append(cross_attns)

            if lvl > 0:
                self.upsamplers.append(Upsample(ch_out))
            else:
                self.upsamplers.append(nn.Identity())

        out_ch = self.level_channels[0]
        self.output_norm = nn.GroupNorm(min(32, out_ch), out_ch)
        self.output_conv = nn.Conv2d(out_ch, output_channels, 3, padding=1)
        nn.init.zeros_(self.output_conv.weight)
        nn.init.zeros_(self.output_conv.bias)

    def forward(self, x, cond):
        h = self.input_conv(x.permute(0, 3, 1, 2))
        h = h.permute(0, 2, 3, 1)

        encoder_skips = []
        for lvl in range(len(self.ch_mult)):
            for blk_idx in range(self.n_res_blocks):
                h = self.encoder_blocks[lvl][blk_idx](h, cond=cond)
                h = self.encoder_attns[lvl][blk_idx](h)
                h = self.encoder_cross_attns[lvl][blk_idx](h)
                encoder_skips.append(h)
            if lvl < len(self.ch_mult) - 1:
                h = self.downsamplers[lvl](h)

        h = self.mid_block1(h, cond=cond)
        h = self.mid_attn(h)
        h = self.mid_cross_attn(h)
        h = self.mid_block2(h, cond=cond)

        for dec_idx, lvl in enumerate(reversed(range(len(self.ch_mult)))):
            for blk_idx in range(self.n_res_blocks):
                skip = encoder_skips.pop()
                h = torch.cat([h, skip], dim=-1)
                h = self.decoder_blocks[dec_idx][blk_idx](h, cond=cond)
                h = self.decoder_attns[dec_idx][blk_idx](h)
                h = self.decoder_cross_attns[dec_idx][blk_idx](h)
            if lvl > 0:
                h = self.upsamplers[dec_idx](h)

        features_bhwc = h

        h = h.permute(0, 3, 1, 2)
        h = self.output_norm(h)
        h = F.silu(h)
        h = self.output_conv(h)
        output = h.permute(0, 2, 3, 1)

        return output, features_bhwc


class SliceUNet(nn.Module):
    """Flatten the slice embeddings and restore per-slice logits."""

    def __init__(self, cfg):
        super().__init__()
        size, _, slices = cfg["data_shape"]
        width = cfg["feature_dim"]
        self.vocab_size = cfg["vocab_size"]
        self.unet = MultiScaleUNet(
            input_channels=width * slices,
            output_channels=self.vocab_size * slices,
            base_channels=width,
            ch_mult=cfg["ch_mult"],
            n_res_blocks=cfg["n_res_blocks"],
            attn_resolutions=cfg["attn_resolutions"],
            num_heads=cfg["num_heads"],
            dropout_rate=cfg["dropout_rate"],
            cond_dim=width,
            input_resolution=size,
            num_slices=slices,
            use_cross_slice_attn=True,
        )

    def forward(self, embedded, condition):
        logits, features = self.unet(embedded.flatten(-2), condition)
        return logits.reshape(*embedded.shape[:-1], self.vocab_size), features
