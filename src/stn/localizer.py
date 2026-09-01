
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
from einops import rearrange
from MedViT.model import MedViT, ConvBNReLU, ECB, LTB
from src.config import config


class Localizer(nn.Module):

    def __init__(self, base: Optional[nn.Module] = None, localization: str = 'token'):
        super().__init__()
        self.shared = SharedLocalizer(base, localization)

        if localization == 'token':
            self.encoder = TokenLocalizerEncoder(embed_dim=self.shared.embed_dim)
        elif localization == 'conv':
            self.encoder = ConvLocalizerEncoder(input_channels=3)#self.shared.base.input_channels)
        else:
            self.encoder = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.shared(x)
        x = self.encoder(x)
        return x


class SharedLocalizer(nn.Module):
    # Class names of timm Swin variants we support
    _SWIN_TYPES = ('SwinTransformer', 'SwinTransformerV2', 'SwinTransformerV2Cr')

    def __init__(self, base: nn.Module, localization: str = 'token'):
        super().__init__()
        self.base = base
        self.localization = localization

        # if isinstance(self.base, MedViT):
        #     embed_dims = [96, 192, 384, 384, 384, 384, 768]
        #     self.embed_dim = embed_dims[config.module.layer_idx]
        # elif self._is_swin(self.base):
        #     stage_dims = self._swin_stage_dims(self.base)
        #     idx = config.module.layer_idx
        #     # layer_idx < 0 -> patch_embed output, which has the same channel
        #     # count as stage 0's working dim in standard Swin.
        #     self.embed_dim = stage_dims[0] if idx < 0 else stage_dims[idx]
        # else:
        #     # Best-effort fallback: probe patch_embed output channels.
        #     self.embed_dim = self._infer_patch_embed_dim(self.base)
        self.embed_dim = config.module.emded_dim

    @classmethod
    def _is_swin(cls, module: nn.Module) -> bool:
        return type(module).__name__ in cls._SWIN_TYPES

    @staticmethod
    def _swin_stage_dims(swin: nn.Module) -> list:
        """Working channel dim at the output of each Swin stage."""
        dims = []
        stages = getattr(swin, 'layers', None) or getattr(swin, 'stages', None)
        for stage in stages:
            # timm exposes per-stage dims under several attribute names
            # depending on version; try them in order, then fall back.
            for attr in ('out_dim', 'dim'):
                if hasattr(stage, attr):
                    dims.append(getattr(stage, attr))
                    break
            else:
                block = stage.blocks[0] if hasattr(stage, 'blocks') and len(stage.blocks) else None
                if block is not None and hasattr(block, 'dim'):
                    dims.append(block.dim)
                else:
                    base_dim = getattr(swin, 'embed_dim', 128)
                    dims.append(base_dim * (2 ** len(dims)))
        return dims

    @staticmethod
    def _infer_patch_embed_dim(base: nn.Module) -> int:
        pe = getattr(base, 'patch_embed', None)
        if pe is None:
            raise AttributeError('Backbone has no `patch_embed` to infer dim from.')
        # timm patch_embed exposes `embed_dim`; convs expose `out_channels`.
        for attr in ('embed_dim', 'out_channels'):
            if hasattr(pe, attr):
                return getattr(pe, attr)
        raise AttributeError('Could not infer patch_embed output dim.')

    def img2token(self, x: torch.Tensor) -> torch.Tensor:
        if isinstance(self.base, MedViT):
            tokens = self.base.stem(x)
        else:
            tokens = self.base.patch_embed(x)
        if tokens.ndim == 4:
            tokens = rearrange(tokens, 'b h w c -> b (h w) c')
        return tokens

    def slice_medvit(self, target_idx):
        modules = []
        patch_embed_idx = -1
        for m in self.base.modules():
            if isinstance(m, ECB) or isinstance(m, LTB):
                if not (isinstance(m.patch_embed.avgpool, nn.Identity)
                        and isinstance(m.patch_embed.conv, nn.Identity)
                        and isinstance(m.patch_embed.norm, nn.Identity)):
                    patch_embed_idx += 1
                if patch_embed_idx == target_idx:
                    modules.append(m.patch_embed)
                    break
            if isinstance(m, ConvBNReLU) or isinstance(m, ECB) or isinstance(m, LTB):
                modules.append(m)
        return nn.Sequential(*modules)

    def run_swin(self, x: torch.Tensor, target_idx: int) -> torch.Tensor:
        """patch_embed + first `target_idx + 1` Swin stages. Returns (B, H, W, C)."""
        swin = self.base
        x = swin.patch_embed(x)
        stages = getattr(swin, 'layers', None) or getattr(swin, 'stages', None)
        for stage in list(stages)[:target_idx + 1]:
            x = stage(x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        layer_idx = config.module.layer_idx
        if layer_idx < 0:  # patch embedding only
            return self.img2token(x) if self.localization == 'token' else x

        if isinstance(self.base, MedViT):
            x = self.slice_medvit(layer_idx)(x)
            return rearrange(x, 'b c h w -> b (h w) c', h=x.shape[-2], w=x.shape[-1])

        if self._is_swin(self.base):
            x = self.run_swin(x, layer_idx)
            # timm Swin keeps channels-last throughout the stages.
            if x.ndim == 4:
                x = rearrange(x, 'b h w c -> b (h w) c')
            return x

        raise NotImplementedError(
            f'SharedLocalizer does not support backbone of type {type(self.base).__name__}.'
        )

class ConvLocalizerEncoder(nn.Module):
 
    def __init__(
        self,
        input_channels: int = 3,
        embed_dim: Tuple[int, ...] = (128, 128),
        dropout_rate: float = 0.1,
        adaptive_pool_size: int = 4,
        **kwargs,
    ):
        super().__init__()
        self.input_channels = input_channels
        self.embed_dims = embed_dim
        self.embed_dim = (adaptive_pool_size ** 2) * embed_dim[-1]
        self.dropout_rate = dropout_rate
        self.adaptive_pool_size = adaptive_pool_size
        self.backbone = self._build_backbone()
 
    def _build_backbone(self) -> nn.Sequential:
        layers, c_in = [], self.input_channels
        for c_out in self.embed_dims:
            layers.append(self._make_conv_block(c_in, c_out))
            c_in = c_out
        layers.append(nn.AdaptiveAvgPool2d(self.adaptive_pool_size))
        return nn.Sequential(*layers)
 
    def _make_conv_block(self, c_in: int, c_out: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.GELU(),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(self.dropout_rate),
        )
 
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)
 
 
class TokenLocalizerEncoder(nn.Module):
    def __init__(self, embed_dim, depth=2, nhead=8, mlp_ratio=4.0,
                 pre_norm=True, max_tokens=3136, **kwargs):
        super().__init__()
        self.embed_dim = embed_dim[0] if isinstance(embed_dim, (list, tuple)) else embed_dim
        self.cls = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        nn.init.trunc_normal_(self.cls, std=0.02)
        self.pos = nn.Parameter(torch.zeros(1, max_tokens + 1, self.embed_dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.norm = nn.LayerNorm(self.embed_dim) if pre_norm else nn.Identity()
        self.linear = nn.Linear(16*self.embed_dim, self.embed_dim)
        if depth > 0:
            layer = nn.TransformerEncoderLayer(
                d_model=self.embed_dim, nhead=nhead,
                dim_feedforward=int(self.embed_dim * mlp_ratio),
                batch_first=True, norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(layer, num_layers=depth)
        else:
            self.encoder = nn.Identity()

    def forward(self, tokens):                              # (B, N, C), N = H*W
        h = w = int(tokens.shape[1] ** 0.5)
        x = self.encoder(self.norm(tokens))
        x = rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)
        x = F.adaptive_avg_pool2d(x, 4)
        x = rearrange(x, 'b c h w -> b (c h w)')         # (B, 16*C)
        return self.linear(x)